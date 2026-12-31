// MicroMaxxer v0.3 bounded tensor-tile stream (MicroMaxxer-owned).
// Producer thread prefetches tiles into up to two staging buffers; consumer
// leases tiles in deterministic order, releases by token. Backpressure occurs
// when no buffer is Free. Cancellation is atomic and checked between preads.
#include "mmx_engine.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <new>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace mmx {
namespace {

std::atomic<int> g_fault_io_mode{0};
std::atomic<int> g_fault_io_count{0};
std::atomic<int> g_fault_delay_us{0};
std::atomic<int> g_fault_producer{0};
std::atomic<int> g_fault_worker{0};

bool take_positive_counter(std::atomic<int>& counter) {
    int v = counter.load();
    while (v > 0) {
        if (counter.compare_exchange_weak(v, v - 1)) return true;
    }
    return false;
}

bool fault_take_io(int* mode, int* delay_us) {
    const int m = g_fault_io_mode.load();
    if (m == 0) return false;
    int c = g_fault_io_count.load();
    if (c == 0) return false;
    bool active = false;
    if (c < 0) {
        active = true;
    } else {
        while (c > 0) {
            if (g_fault_io_count.compare_exchange_weak(c, c - 1)) {
                active = true;
                break;
            }
        }
    }
    if (!active) return false;
    *mode = m;
    *delay_us = g_fault_delay_us.load();
    return true;
}

int parse_fadvise_mode() {
    const char* v = std::getenv("MMX_V06_FADVISE");
    if (!v || std::strcmp(v, "none") == 0) return 0;
    if (std::strcmp(v, "sequential") == 0) return 1;
    if (std::strcmp(v, "willneed") == 0) return 2;
    if (std::strcmp(v, "noreuse") == 0) return 3;
    if (std::strcmp(v, "dontneed_after") == 0) return 4;
    return 0;
}

} // namespace

bool fault_take_producer_start() { return take_positive_counter(g_fault_producer); }
bool fault_take_worker_start() { return take_positive_counter(g_fault_worker); }
void fault_reset() {
    g_fault_io_mode.store(0);
    g_fault_io_count.store(0);
    g_fault_delay_us.store(0);
    g_fault_producer.store(0);
    g_fault_worker.store(0);
}

std::unique_ptr<TileStream> TileStream::open(const std::string& path, uint64_t tensor_offset,
                                             uint64_t tensor_bytes, const StreamRange& range,
                                             MemoryBudget& budget, int* err,
                                             const int32_t* external_cancel) {
    auto fail = [err](int code) -> std::unique_ptr<TileStream> {
        if (err) *err = code;
        return nullptr;
    };
    if (err) *err = MMX_OK;
    if (range.length == 0 || range.tile_size == 0 || range.buffer_count < 1 || range.buffer_count > 2) {
        return fail(MMX_E_INVALID);
    }
    if (range.offset > tensor_bytes || range.length > tensor_bytes - range.offset) {
        return fail(MMX_E_RANGE);
    }
    if (tensor_offset > std::numeric_limits<uint64_t>::max() - tensor_bytes) {
        return fail(MMX_E_RANGE);
    }
    if (range.tile_size > std::numeric_limits<uint64_t>::max() / range.buffer_count) {
        return fail(MMX_E_BUDGET);
    }
    try {
        std::unique_ptr<TileStream> s(new (std::nothrow) TileStream());
        if (!s) return fail(MMX_E_BUDGET);
        s->budget_ = &budget;
        s->tensor_offset_ = tensor_offset;
        s->tensor_bytes_ = tensor_bytes;
        s->range_offset_ = range.offset;
        s->range_length_ = range.length;
        s->tile_size_ = range.tile_size;
        s->buffer_count_ = range.buffer_count;
        s->fadvise_mode_ = parse_fadvise_mode();
        s->external_cancel_ = external_cancel;
        s->total_tiles_ = range.length / range.tile_size +
                          (range.length % range.tile_size ? 1 : 0);
        s->staging_bytes_reserved_ = range.tile_size * range.buffer_count;

        s->fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (s->fd_ < 0) return fail(MMX_E_IO);
        struct stat st {};
        if (::fstat(s->fd_, &st) != 0) return fail(MMX_E_IO);
        if (!S_ISREG(st.st_mode) || st.st_size < 0) return fail(MMX_E_INVALID);
        s->file_size_ = static_cast<uint64_t>(st.st_size);
        if (tensor_offset > s->file_size_ || tensor_bytes > s->file_size_ - tensor_offset) {
            return fail(MMX_E_RANGE);
        }
        if (s->fadvise_mode_ >= 1 && s->fadvise_mode_ <= 3) {
            const int advice = s->fadvise_mode_ == 1 ? POSIX_FADV_SEQUENTIAL :
                               s->fadvise_mode_ == 2 ? POSIX_FADV_WILLNEED :
                                                      POSIX_FADV_NOREUSE;
            (void)::posix_fadvise(s->fd_,
                                  static_cast<off_t>(tensor_offset + range.offset),
                                  static_cast<off_t>(range.length), advice);
        }

        int rc = s->staging_hold_.acquire(&budget, kStaging, s->staging_bytes_reserved_);
        if (rc != MMX_OK) return fail(rc);
        rc = s->metadata_hold_.acquire(&budget, kSchedulerMetadata, kSchedulerMetadataReserve);
        if (rc != MMX_OK) return fail(rc);

        s->slots_.resize(s->buffer_count_);
        for (auto& slot : s->slots_) {
            slot.storage.resize(static_cast<size_t>(range.tile_size));
            slot.state = SlotState::Free;
        }

        if (fault_take_producer_start()) return fail(MMX_E_THREAD);
        s->producer_ = std::thread(&TileStream::producer_main, s.get());
        if (err) *err = MMX_OK;
        return s;
    } catch (const std::bad_alloc&) {
        return fail(MMX_E_BUDGET);
    } catch (...) {
        return fail(MMX_E_THREAD);
    }
}

TileStream::~TileStream() {
    cancel();
    if (producer_.joinable()) producer_.join();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    std::vector<Slot>().swap(slots_);
    staging_hold_.reset();
    metadata_hold_.reset();
}

int TileStream::pread_exact(uint8_t* dst, size_t n, uint64_t file_offset) {
    size_t done = 0;
    while (done < n) {
        if (cancel_flag_.load(std::memory_order_acquire) || cancel_requested(external_cancel_)) return MMX_E_CANCELLED;
        int mode = 0;
        int delay_us = 0;
        const bool faulted = fault_take_io(&mode, &delay_us);
        if (faulted && mode == 5) {
            const uint64_t end = now_ns() + static_cast<uint64_t>(delay_us) * 1000ULL;
            for (;;) {
                if (cancel_flag_.load(std::memory_order_acquire) || cancel_requested(external_cancel_)) return MMX_E_CANCELLED;
                const uint64_t now = now_ns();
                if (now >= end) break;
                const uint64_t remaining_us = (end - now) / 1000ULL;
                const uint64_t slice_us = std::min<uint64_t>(remaining_us, 2000ULL);
                std::this_thread::sleep_for(std::chrono::microseconds(slice_us ? slice_us : 1));
            }
        }
        if (faulted && mode == 2) continue; // injected EINTR, retried through loop
        if (faulted && mode == 3) return MMX_E_IO;
        if (faulted && mode == 4) return MMX_E_EOF;
        size_t want = n - done;
        if (faulted && mode == 1) want = std::max<size_t>(1, want / 3);
        const ssize_t k = ::pread(fd_, dst + done, want, static_cast<off_t>(file_offset + done));
        if (k < 0) {
            if (errno == EINTR) continue;
            return MMX_E_IO;
        }
        if (k == 0) return MMX_E_EOF;
        done += static_cast<size_t>(k);
    }
    return MMX_OK;
}

void TileStream::producer_main() {
    for (uint64_t tile = 0; tile < total_tiles_; ++tile) {
        int idx = -1;
        uint64_t file_offset = 0;
        uint64_t length = 0;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            for (;;) {
                if (stop_ || failed_ || cancel_flag_.load(std::memory_order_acquire) || cancel_requested(external_cancel_)) break;
                for (uint32_t i = 0; i < buffer_count_; ++i) {
                    if (slots_[i].state == SlotState::Free) {
                        idx = static_cast<int>(i);
                        break;
                    }
                }
                if (idx >= 0) break;
                const uint64_t t0 = now_ns();
                auto ready = [this] {
                    if (stop_ || failed_ || cancel_flag_.load(std::memory_order_acquire) ||
                        cancel_requested(external_cancel_)) return true;
                    for (uint32_t i = 0; i < buffer_count_; ++i) {
                        if (slots_[i].state == SlotState::Free) return true;
                    }
                    return false;
                };
                if (external_cancel_) cv_.wait_for(lock, std::chrono::milliseconds(5), ready);
                else cv_.wait(lock, ready);
                backpressure_wait_ns_.fetch_add(now_ns() - t0, std::memory_order_relaxed);
            }
            if (stop_ || failed_ || cancel_flag_.load(std::memory_order_acquire) ||
                cancel_requested(external_cancel_) || idx < 0) {
                if (cancel_flag_.load(std::memory_order_acquire) || cancel_requested(external_cancel_)) cancelled_ = true;
                cv_.notify_all();
                return;
            }
            Slot& slot = slots_[static_cast<size_t>(idx)];
            file_offset = tensor_offset_ + range_offset_ + tile * tile_size_;
            length = std::min<uint64_t>(tile_size_, range_length_ - tile * tile_size_);
            slot.state = SlotState::Reading;
            slot.file_offset = file_offset;
            slot.length = length;
            slot.tile_index = tile;
            ++occupied_now_;
            occupied_bytes_now_ += length;
            if (occupied_now_ > max_occupied_slots_) max_occupied_slots_ = occupied_now_;
            if (occupied_bytes_now_ > max_occupied_bytes_) max_occupied_bytes_ = occupied_bytes_now_;
        }

        const uint64_t t0 = now_ns();
        const int rc = pread_exact(slots_[static_cast<size_t>(idx)].storage.data(),
                                   static_cast<size_t>(length), file_offset);
        io_ns_.fetch_add(now_ns() - t0, std::memory_order_relaxed);

        if (rc != MMX_OK) {
            std::lock_guard<std::mutex> lock(mutex_);
            Slot& slot = slots_[static_cast<size_t>(idx)];
            slot.state = SlotState::Free;
            slot.length = 0;
            --occupied_now_;
            occupied_bytes_now_ -= length;
            if (rc == MMX_E_CANCELLED) {
                cancelled_ = true;
            } else {
                failed_ = true;
                if (error_ == MMX_OK) error_ = rc;
            }
            cv_.notify_all();
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            Slot& slot = slots_[static_cast<size_t>(idx)];
            slot.token = ++token_counter_;
            slot.state = SlotState::Ready;
            bytes_read_ += length;
        }
        cv_.notify_all();
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        producer_done_ = true;
    }
    cv_.notify_all();
}

int TileStream::next(TileView* out) {
    if (!out) return MMX_E_INVALID;
    std::unique_lock<std::mutex> lock(mutex_);
    if (held_slot_ >= 0) return MMX_E_BUSY;
    for (;;) {
        if (next_index_ >= total_tiles_) return 1;
        if (cancelled_ || cancel_flag_.load(std::memory_order_acquire) || cancel_requested(external_cancel_)) return MMX_E_CANCELLED;
        int found = -1;
        for (uint32_t i = 0; i < buffer_count_; ++i) {
            const Slot& slot = slots_[i];
            if (slot.state == SlotState::Ready && slot.tile_index == next_index_) {
                found = static_cast<int>(i);
                break;
            }
        }
        if (found >= 0) {
            Slot& slot = slots_[static_cast<size_t>(found)];
            slot.state = SlotState::Held;
            held_slot_ = found;
            held_token_ = slot.token;
            out->data = slot.storage.data();
            out->size = slot.length;
            out->file_offset = slot.file_offset;
            out->tile_index = slot.tile_index;
            out->token = slot.token;
            return MMX_OK;
        }
        if (failed_) return error_ != MMX_OK ? error_ : MMX_E_IO;
        if (producer_done_) return MMX_E_SHORT;
        const uint64_t t0 = now_ns();
        if (external_cancel_) cv_.wait_for(lock, std::chrono::milliseconds(5));
        else cv_.wait(lock);
        io_wait_ns_.fetch_add(now_ns() - t0, std::memory_order_relaxed);
    }
}

int TileStream::release(uint64_t token) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (held_slot_ < 0 || token != held_token_) return MMX_E_BAD_LEASE;
    Slot& slot = slots_[static_cast<size_t>(held_slot_)];
    if (slot.state != SlotState::Held) return MMX_E_BAD_LEASE;
    const uint64_t length = slot.length;
    const uint64_t released_offset = slot.file_offset;
    slot.state = SlotState::Free;
    slot.length = 0;
    slot.tile_index = 0;
    slot.token = 0;
    --occupied_now_;
    occupied_bytes_now_ -= length;
    ++tiles_consumed_;
    bytes_consumed_ += length;
    ++next_index_;
    held_slot_ = -1;
    held_token_ = 0;
    cv_.notify_all();
    if (fadvise_mode_ == 4 && fd_ >= 0) {
        (void)::posix_fadvise(fd_, static_cast<off_t>(released_offset),
                              static_cast<off_t>(length), POSIX_FADV_DONTNEED);
    }
    return MMX_OK;
}

void TileStream::cancel() {
    cancel_flag_.store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        cancelled_ = true;
    }
    cv_.notify_all();
}

int TileStream::close() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (closed_) return close_status_;
        if (held_slot_ >= 0) return MMX_E_BUSY;
    }
    cancel();
    if (producer_.joinable()) producer_.join();
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    std::vector<Slot>().swap(slots_);
    staging_hold_.reset();
    metadata_hold_.reset();
    std::lock_guard<std::mutex> lock(mutex_);
    closed_ = true;
    close_status_ = error_;
    return close_status_;
}

mmx_stream_stats TileStream::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    mmx_stream_stats out{};
    out.tiles_total = total_tiles_;
    out.tiles_consumed = tiles_consumed_;
    out.bytes_total = range_length_;
    out.bytes_consumed = bytes_consumed_;
    out.io_ns = io_ns_.load(std::memory_order_relaxed);
    out.io_wait_ns = io_wait_ns_.load(std::memory_order_relaxed);
    out.backpressure_wait_ns = backpressure_wait_ns_.load(std::memory_order_relaxed);
    out.tile_size = tile_size_;
    out.buffer_count = buffer_count_;
    out.max_occupied_slots = static_cast<uint32_t>(max_occupied_slots_);
    out.max_occupied_bytes = max_occupied_bytes_;
    out.error = error_;
    return out;
}

} // namespace mmx

extern "C" {

void mmx_fault_reset(void) {
    mmx::fault_reset();
}

void mmx_fault_set_io(int mode, int count, int delay_us) {
    mmx::fault_reset();
    if (mode < 0 || mode > 5) mode = 0;
    mmx::g_fault_io_mode.store(mode);
    mmx::g_fault_io_count.store(count);
    mmx::g_fault_delay_us.store(delay_us);
}

void mmx_fault_set_thread_fail(int kind, int count) {
    if (kind == 1) mmx::g_fault_producer.store(count);
    else if (kind == 2) mmx::g_fault_worker.store(count);
}

} // extern "C"
