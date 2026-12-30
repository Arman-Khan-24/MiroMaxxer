// MicroMaxxer v0.6 bounded Q6_K tensor operations (MicroMaxxer-owned, no ggml).
// Streamed matvec/tied-head/embedding-row paths reuse v0.4/v0.5 TileStream and
// MemoryBudget; outputs are committed only after complete success.
#include "mmx_q6k_v06.h"
#include "mmx_q6k_internal_v06.hpp"
#include "mmx_engine.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace mmx {
namespace {

bool mul_overflow_u64(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return true;
    *out = a * b;
    return false;
}

int validate_tensor(uint64_t tensor_offset, uint64_t tensor_bytes, uint64_t cols,
                    uint64_t rows, uint64_t* out_row_bytes) {
    uint64_t row_bytes = 0;
    const int rc = mmx_q6k_layout(MMX_Q6K_GGUF_TYPE, cols, nullptr, &row_bytes);
    if (rc != MMX_OK) return rc;
    if (rows == 0) return MMX_E_INVALID;
    if (cols > std::numeric_limits<uint64_t>::max() / 4) return MMX_E_RANGE;
    uint64_t total = 0;
    if (mul_overflow_u64(rows, row_bytes, &total)) return MMX_E_RANGE;
    if (total != tensor_bytes) return MMX_E_RANGE;
    if (tensor_offset > std::numeric_limits<uint64_t>::max() - tensor_bytes) {
        return MMX_E_RANGE;
    }
    if (out_row_bytes) *out_row_bytes = row_bytes;
    return MMX_OK;
}

void fill_budget_stats(MemoryBudget& budget, mmx_q6k_stats& st) {
    const mmx_budget_stats_v04 bs = budget.stats_v04();
    st.budget_peak_staging = bs.peak[MMX_BUDGET_STAGING];
    st.budget_peak_reader_workspace = bs.peak[MMX_BUDGET_READER_WORKSPACE];
    st.budget_peak_cache = bs.peak[MMX_BUDGET_CACHE];
    st.budget_peak_scheduler_metadata = bs.peak[MMX_BUDGET_SCHEDULER_METADATA];
    st.budget_peak_kernel_workspace = bs.peak[MMX_BUDGET_KERNEL_WORKSPACE];
    st.budget_peak_activations = bs.peak[MMX_BUDGET_ACTIVATIONS];
    st.budget_peak_hidden_io = bs.peak[MMX_BUDGET_HIDDEN_IO];
    st.budget_total_peak_bytes = bs.total_peak;
    st.budget_rejected = bs.rejected_reservations;
}

void finish_fail(mmx_q6k_stats& st, mmx_q6k_stats* out_stats, uint64_t wall_start,
                 int code) {
    st.error = code;
    st.wall_ns = now_ns() - wall_start;
    if (out_stats) *out_stats = st;
}

struct StreamRegistry {
    std::mutex mutex;
    TileStream* streams[2]{nullptr, nullptr};

    void set(uint32_t index, TileStream* stream) {
        std::lock_guard<std::mutex> lock(mutex);
        streams[index] = stream;
    }
    void clear(uint32_t index, TileStream* stream) {
        std::lock_guard<std::mutex> lock(mutex);
        if (streams[index] == stream) streams[index] = nullptr;
    }
    void cancel_all() {
        std::lock_guard<std::mutex> lock(mutex);
        for (TileStream* s : streams) {
            if (s) s->cancel();
        }
    }
};

struct WorkerResult {
    int error{MMX_OK};
    uint64_t compute_ns{0};
    uint64_t tiles{0};
    uint64_t bytes{0};
    uint64_t rows{0};
    uint64_t io_ns{0};
    uint64_t io_wait_ns{0};
    uint64_t backpressure_ns{0};
    uint32_t slots_peak{0};
    uint64_t bytes_peak{0};
};

struct WorkerCtx {
    const std::string* path{nullptr};
    uint64_t tensor_offset{0};
    uint64_t tensor_bytes{0};
    uint64_t cols{0};
    uint64_t row_bytes{0};
    uint64_t rows_sel{0};
    const float* x{nullptr};
    float* y_temp{nullptr};
    uint32_t n_positions{0};
    uint64_t row_start{0};
    uint64_t row_count{0};
    uint64_t range_offset{0};
    uint64_t tile_size{0};
    uint32_t buffer_count{0};
    uint32_t index{0};
    const int32_t* cancel_flag{nullptr};
    MemoryBudget* budget{nullptr};
    std::atomic<bool>* abort{nullptr};
    WorkerResult result;
};

void worker_run(WorkerCtx& c, StreamRegistry& registry) {
    WorkerResult& r = c.result;
    if (c.row_count == 0) return;
    if (c.abort->load() || cancel_requested(c.cancel_flag)) {
        r.error = MMX_E_CANCELLED;
        return;
    }

    BudgetHold kernel_hold;
    int rc = kernel_hold.acquire(c.budget, kKernelWorkspace, kKernelWorkspaceReserve);
    if (rc != MMX_OK) {
        r.error = rc;
        c.abort->store(true);
        registry.cancel_all();
        return;
    }

    std::unique_ptr<RowKernel> kernel;
    try {
        kernel = make_q6k_batch_kernel_v06(c.cols, c.rows_sel, c.row_start, c.row_count,
                                           c.n_positions, c.x, c.y_temp);
    } catch (const std::bad_alloc&) {
        r.error = MMX_E_BUDGET;
        c.abort->store(true);
        registry.cancel_all();
        return;
    } catch (...) {
        r.error = MMX_E_INVALID;
        c.abort->store(true);
        registry.cancel_all();
        return;
    }
    if (!kernel) {
        r.error = MMX_E_UNSUPPORTED;
        c.abort->store(true);
        registry.cancel_all();
        return;
    }
    if (c.abort->load() || cancel_requested(c.cancel_flag)) {
        r.error = MMX_E_CANCELLED;
        return;
    }

    const uint64_t range_base = c.range_offset + c.row_start * c.row_bytes;
    const uint64_t range_len = c.row_count * c.row_bytes;
    StreamRange range{range_base, range_len, c.tile_size, c.buffer_count};
    int err = MMX_OK;
    auto stream = TileStream::open(*c.path, c.tensor_offset, c.tensor_bytes, range,
                                   *c.budget, &err, c.cancel_flag);
    if (!stream) {
        r.error = err != MMX_OK ? err : MMX_E_IO;
        c.abort->store(true);
        registry.cancel_all();
        return;
    }
    registry.set(c.index, stream.get());
    if (c.abort->load() || cancel_requested(c.cancel_flag)) stream->cancel();

    uint64_t compute_ns = 0;
    for (;;) {
        if (c.abort->load() || cancel_requested(c.cancel_flag)) {
            err = MMX_E_CANCELLED;
            break;
        }
        TileView tile{};
        const int nrc = stream->next(&tile);
        if (nrc == 1) break;
        if (nrc < 0) {
            err = nrc;
            break;
        }
        const uint64_t t0 = now_ns();
        const int frc = kernel->feed(tile.data, static_cast<size_t>(tile.size));
        compute_ns += now_ns() - t0;
        const int rrc = stream->release(tile.token);
        ++r.tiles;
        r.bytes += tile.size;
        if (frc != MMX_OK) {
            err = frc;
            break;
        }
        if (rrc != MMX_OK) {
            err = rrc;
            break;
        }
    }
    if (err == MMX_OK && !c.abort->load() && !cancel_requested(c.cancel_flag)) {
        err = kernel->finish();
        r.rows = kernel->rows_done();
    } else if (err == MMX_OK) {
        err = MMX_E_CANCELLED;
    }
    if (err != MMX_OK) stream->cancel();
    const mmx_stream_stats ss = stream->stats();
    registry.clear(c.index, stream.get());
    const int close_rc = stream->close();
    if (err == MMX_OK && close_rc != MMX_OK) err = close_rc;

    r.error = err;
    r.compute_ns = compute_ns;
    r.io_ns = ss.io_ns;
    r.io_wait_ns = ss.io_wait_ns;
    r.backpressure_ns = ss.backpressure_wait_ns;
    r.slots_peak = ss.max_occupied_slots;
    r.bytes_peak = ss.max_occupied_bytes;
    if (err != MMX_OK) {
        c.abort->store(true);
        registry.cancel_all();
    }
    kernel_hold.reset();
}

int stream_core(const std::string& path, uint64_t tensor_offset, uint64_t tensor_bytes,
                uint64_t cols, uint64_t rows, uint64_t rows_sel,
                const float* x, float* y, uint32_t n_positions,
                uint64_t range_offset, uint64_t tile_size,
                uint32_t buffer_count, uint32_t workers, const int32_t* cancel_flag,
                uint64_t row_bytes, MemoryBudget& budget, mmx_q6k_stats* out_stats) {
    const uint64_t wall_start = now_ns();
    mmx_q6k_stats st{};
    st.workers = workers;
    st.buffer_count = buffer_count;
    st.tile_size = tile_size;

    uint64_t input_bytes = 0;
    uint64_t output_bytes = 0;
    uint64_t out_elems = 0;
    uint64_t temp_bytes = 0;
    if (mul_overflow_u64(n_positions, cols, &input_bytes) ||
        mul_overflow_u64(input_bytes, 4, &input_bytes) ||
        mul_overflow_u64(n_positions, rows, &output_bytes) ||
        mul_overflow_u64(output_bytes, 4, &output_bytes) ||
        mul_overflow_u64(rows_sel, n_positions, &out_elems) ||
        mul_overflow_u64(out_elems, sizeof(float), &temp_bytes) ||
        out_elems > std::numeric_limits<size_t>::max() / sizeof(float)) {
        finish_fail(st, out_stats, wall_start, MMX_E_RANGE);
        return MMX_E_RANGE;
    }
    st.caller_owned_input_bytes = input_bytes;
    st.caller_owned_output_bytes = output_bytes;
    st.logits_staging_bytes = temp_bytes;

    BudgetHold temp_hold;
    int rc = temp_hold.acquire(&budget, kHiddenIo, temp_bytes);
    if (rc != MMX_OK) {
        finish_fail(st, out_stats, wall_start, rc);
        return rc;
    }
    std::vector<float> temp;
    try {
        temp.resize(static_cast<size_t>(out_elems));
    } catch (const std::bad_alloc&) {
        finish_fail(st, out_stats, wall_start, MMX_E_BUDGET);
        return MMX_E_BUDGET;
    } catch (...) {
        finish_fail(st, out_stats, wall_start, MMX_E_BUDGET);
        return MMX_E_BUDGET;
    }

    const uint64_t base = rows_sel / workers;
    const uint64_t rem = rows_sel % workers;
    std::atomic<bool> abort{false};
    StreamRegistry registry;
    WorkerCtx ctx[2];
    uint64_t next_row = 0;
    for (uint32_t w = 0; w < workers; ++w) {
        const uint64_t count = base + (w < rem ? 1 : 0);
        WorkerCtx& c = ctx[w];
        c = WorkerCtx{};
        c.path = &path;
        c.tensor_offset = tensor_offset;
        c.tensor_bytes = tensor_bytes;
        c.cols = cols;
        c.row_bytes = row_bytes;
        c.rows_sel = rows_sel;
        c.x = x;
        c.y_temp = temp.data();
        c.n_positions = n_positions;
        c.row_start = next_row;
        c.row_count = count;
        c.range_offset = range_offset;
        c.tile_size = tile_size;
        c.buffer_count = buffer_count;
        c.index = w;
        c.cancel_flag = cancel_flag;
        c.budget = &budget;
        c.abort = &abort;
        next_row += count;
    }

    std::thread threads[2];
    bool started[2] = {false, false};
    int start_rc = MMX_OK;
    for (uint32_t w = 0; w < workers; ++w) {
        if (fault_take_worker_start()) {
            start_rc = MMX_E_THREAD;
            break;
        }
        try {
            threads[w] = std::thread(worker_run, std::ref(ctx[w]), std::ref(registry));
            started[w] = true;
        } catch (...) {
            start_rc = MMX_E_THREAD;
            break;
        }
    }
    if (start_rc != MMX_OK) {
        abort.store(true);
        registry.cancel_all();
    }
    for (uint32_t w = 0; w < workers; ++w) {
        if (started[w] && threads[w].joinable()) threads[w].join();
    }

    int first_non_cancel = MMX_OK;
    int first_any = MMX_OK;
    for (uint32_t w = 0; w < workers; ++w) {
        const int e = ctx[w].result.error;
        if (e == MMX_OK) continue;
        if (first_any == MMX_OK) first_any = e;
        if (e != MMX_E_CANCELLED && first_non_cancel == MMX_OK) first_non_cancel = e;
    }
    int err = start_rc != MMX_OK
                  ? start_rc
                  : (first_non_cancel != MMX_OK ? first_non_cancel : first_any);
    if (err == MMX_OK && cancel_requested(cancel_flag)) err = MMX_E_CANCELLED;

    if (err == MMX_OK) {
        const uint64_t dest_row_base = range_offset / row_bytes;
        for (uint32_t k = 0; k < n_positions; ++k) {
            std::memcpy(y + static_cast<size_t>(k) * rows + dest_row_base,
                        temp.data() + static_cast<size_t>(k) * rows_sel,
                        static_cast<size_t>(rows_sel) * sizeof(float));
        }
    }

    for (uint32_t w = 0; w < workers; ++w) {
        const WorkerResult& r = ctx[w].result;
        st.compute_ns += r.compute_ns;
        st.io_wait_ns += r.io_wait_ns;
        st.io_ns += r.io_ns;
        st.backpressure_wait_ns += r.backpressure_ns;
        st.tiles += r.tiles;
        st.bytes_read += r.bytes;
        st.rows_processed += r.rows * n_positions;
        st.staging_slots_peak_sum += r.slots_peak;
        st.staging_bytes_peak_sum += r.bytes_peak;
    }
    st.error = err;
    st.wall_ns = now_ns() - wall_start;
    fill_budget_stats(budget, st);
    if (out_stats) *out_stats = st;
    return err;
}

// Single-row decoding kernel used by embedding lookup (streamed block carry).
class Q6KDecodeRowKernel final : public RowKernel {
public:
    Q6KDecodeRowKernel(uint64_t blocks_per_row, float* out, bool use_avx2)
        : blocks_per_row_(blocks_per_row), out_(out), use_avx2_(use_avx2) {}

    int feed(const uint8_t* data, size_t len) override {
        if (!data && len > 0) return MMX_E_INVALID;
        size_t pos = 0;
        while (pos < len) {
            if (blocks_done_ >= blocks_per_row_) return MMX_E_RANGE;
            if (carry_len_ > 0) {
                const size_t take = std::min<size_t>(MMX_Q6K_BLOCK_BYTES - carry_len_,
                                                     len - pos);
                std::memcpy(carry_ + carry_len_, data + pos, take);
                carry_len_ += take;
                pos += take;
                if (carry_len_ == MMX_Q6K_BLOCK_BYTES) {
                    const int rc = consume_block(carry_);
                    carry_len_ = 0;
                    if (rc != MMX_OK) return rc;
                }
            } else if (len - pos >= MMX_Q6K_BLOCK_BYTES) {
                const int rc = consume_block(data + pos);
                pos += MMX_Q6K_BLOCK_BYTES;
                if (rc != MMX_OK) return rc;
            } else {
                const size_t take = len - pos;
                std::memcpy(carry_, data + pos, take);
                carry_len_ = take;
                pos = len;
            }
        }
        return MMX_OK;
    }

    int finish() override {
        if (carry_len_ != 0 || blocks_done_ != blocks_per_row_) return MMX_E_SHORT;
        return MMX_OK;
    }

    uint64_t rows_done() const override {
        return blocks_done_ == blocks_per_row_ ? 1 : 0;
    }

private:
    int consume_block(const uint8_t* p) {
        float* dst = out_ + static_cast<size_t>(blocks_done_) * MMX_Q6K_BLOCK_ELEMENTS;
        int rc;
        if (use_avx2_) {
            rc = mmx_q6k_decode_blocks_avx2(p, 1, dst, MMX_Q6K_BLOCK_ELEMENTS);
        } else {
            rc = mmx_q6k_decode_blocks_scalar(p, 1, dst, MMX_Q6K_BLOCK_ELEMENTS);
        }
        if (rc != MMX_OK) return rc;
        ++blocks_done_;
        return MMX_OK;
    }

    uint64_t blocks_per_row_;
    float* out_;
    bool use_avx2_;
    uint64_t blocks_done_{0};
    uint8_t carry_[MMX_Q6K_BLOCK_BYTES]{};
    size_t carry_len_{0};
};

static_assert(sizeof(Q6KDecodeRowKernel) <= mmx::kKernelWorkspaceReserve,
              "Q6_K decode row kernel must fit kernel workspace reserve");

int fail_stats(mmx_q6k_stats* out_stats, int code) {
    if (out_stats) {
        *out_stats = mmx_q6k_stats{};
        out_stats->error = code;
    }
    return code;
}

} // namespace
} // namespace mmx

extern "C" {

int mmx_q6k_stream_matvec(const char* path, uint64_t tensor_offset,
                          uint64_t tensor_bytes, void* budget,
                          const mmx_q6k_matvec_params* params,
                          mmx_q6k_stats* out_stats) {
    if (out_stats) *out_stats = mmx_q6k_stats{};
    if (!path || !budget || !params) return mmx::fail_stats(out_stats, MMX_E_INVALID);
    try {
        const mmx_q6k_matvec_params& p = *params;
        if (!p.x || !p.y || p.n_positions < 1 || p.n_positions > mmx::kMaxPositions ||
            p.range_length == 0 || p.tile_size == 0 || p.buffer_count < 1 ||
            p.buffer_count > 2 || p.workers < 1 || p.workers > 2) {
            return mmx::fail_stats(out_stats, MMX_E_INVALID);
        }
        if (p.cancel_flag &&
            (reinterpret_cast<uintptr_t>(p.cancel_flag) % alignof(int32_t)) != 0) {
            return mmx::fail_stats(out_stats, MMX_E_INVALID);
        }
        uint64_t row_bytes = 0;
        int rc = mmx::validate_tensor(tensor_offset, tensor_bytes, p.cols, p.rows,
                                      &row_bytes);
        if (rc != MMX_OK) return mmx::fail_stats(out_stats, rc);
        if (p.range_offset % row_bytes != 0 || p.range_length % row_bytes != 0) {
            return mmx::fail_stats(out_stats, MMX_E_RANGE);
        }
        if (p.range_offset > tensor_bytes ||
            p.range_length > tensor_bytes - p.range_offset) {
            return mmx::fail_stats(out_stats, MMX_E_RANGE);
        }
        const uint64_t rows_sel = p.range_length / row_bytes;
        if (rows_sel == 0) return mmx::fail_stats(out_stats, MMX_E_RANGE);
        return mmx::stream_core(
            std::string(path), tensor_offset, tensor_bytes, p.cols, p.rows, rows_sel,
            p.x, p.y, p.n_positions, p.range_offset, p.tile_size, p.buffer_count,
            p.workers, p.cancel_flag, row_bytes,
            *static_cast<mmx::MemoryBudget*>(budget), out_stats);
    } catch (const std::bad_alloc&) {
        return mmx::fail_stats(out_stats, MMX_E_BUDGET);
    } catch (...) {
        return mmx::fail_stats(out_stats, MMX_E_INVALID);
    }
}

int mmx_q6k_tied_head(const char* path, uint64_t tensor_offset,
                      uint64_t tensor_bytes, void* budget,
                      const mmx_q6k_head_params* params,
                      const float* hidden, float* logits,
                      mmx_q6k_stats* out_stats) {
    if (out_stats) *out_stats = mmx_q6k_stats{};
    if (!path || !budget || !params || !hidden || !logits) {
        return mmx::fail_stats(out_stats, MMX_E_INVALID);
    }
    try {
        const mmx_q6k_head_params& p = *params;
        if (p.tile_size == 0 || p.buffer_count < 1 || p.buffer_count > 2 ||
            p.workers < 1 || p.workers > 2) {
            return mmx::fail_stats(out_stats, MMX_E_INVALID);
        }
        if (p.cancel_flag &&
            (reinterpret_cast<uintptr_t>(p.cancel_flag) % alignof(int32_t)) != 0) {
            return mmx::fail_stats(out_stats, MMX_E_INVALID);
        }
        uint64_t row_bytes = 0;
        const int rc = mmx::validate_tensor(tensor_offset, tensor_bytes, p.cols, p.rows,
                                            &row_bytes);
        if (rc != MMX_OK) return mmx::fail_stats(out_stats, rc);
        return mmx::stream_core(
            std::string(path), tensor_offset, tensor_bytes, p.cols, p.rows, p.rows,
            hidden, logits, 1, 0, p.tile_size, p.buffer_count, p.workers,
            p.cancel_flag, row_bytes, *static_cast<mmx::MemoryBudget*>(budget),
            out_stats);
    } catch (const std::bad_alloc&) {
        return mmx::fail_stats(out_stats, MMX_E_BUDGET);
    } catch (...) {
        return mmx::fail_stats(out_stats, MMX_E_INVALID);
    }
}

int mmx_q6k_embed_row(const char* path, uint64_t tensor_offset,
                      uint64_t tensor_bytes, void* budget,
                      const mmx_q6k_embed_params* params,
                      uint64_t token_id, float* out,
                      mmx_q6k_stats* out_stats) {
    if (out_stats) *out_stats = mmx_q6k_stats{};
    if (!path || !budget || !params || !out) {
        return mmx::fail_stats(out_stats, MMX_E_INVALID);
    }
    const uint64_t wall_start = mmx::now_ns();
    mmx_q6k_stats st{};
    mmx::MemoryBudget& mb = *static_cast<mmx::MemoryBudget*>(budget);
    st.workers = 1;
    st.buffer_count = params->buffer_count;
    try {
        const mmx_q6k_embed_params& p = *params;
        if (p.buffer_count < 1 || p.buffer_count > 2 || p.reserved != 0) {
            return mmx::fail_stats(out_stats, MMX_E_INVALID);
        }
        if (p.cancel_flag &&
            (reinterpret_cast<uintptr_t>(p.cancel_flag) % alignof(int32_t)) != 0) {
            return mmx::fail_stats(out_stats, MMX_E_INVALID);
        }
        uint64_t row_bytes = 0;
        const int vrc = mmx::validate_tensor(tensor_offset, tensor_bytes, p.cols, p.rows,
                                             &row_bytes);
        if (vrc != MMX_OK) return mmx::fail_stats(out_stats, vrc);
        if (token_id >= p.rows) return mmx::fail_stats(out_stats, MMX_E_RANGE);
        const uint64_t tile = p.tile_size ? p.tile_size : row_bytes;
        st.tile_size = tile;
        uint64_t output_bytes = 0;
        if (mmx::mul_overflow_u64(p.cols, 4, &output_bytes)) {
            return mmx::fail_stats(out_stats, MMX_E_RANGE);
        }
        st.caller_owned_input_bytes = 0;
        st.caller_owned_output_bytes = output_bytes;
        st.embedding_output_bytes = output_bytes;
        st.logits_staging_bytes = 0;

        mmx::BudgetHold activation_hold;
        int rc = activation_hold.acquire(&mb, mmx::kActivations, output_bytes);
        if (rc != MMX_OK) {
            mmx::finish_fail(st, out_stats, wall_start, rc);
            return rc;
        }
        std::vector<float> temp;
        try {
            temp.resize(static_cast<size_t>(p.cols));
        } catch (...) {
            mmx::finish_fail(st, out_stats, wall_start, MMX_E_BUDGET);
            return MMX_E_BUDGET;
        }

        mmx::BudgetHold kernel_hold;
        rc = kernel_hold.acquire(&mb, mmx::kKernelWorkspace,
                                 mmx::kKernelWorkspaceReserve);
        if (rc != MMX_OK) {
            mmx::finish_fail(st, out_stats, wall_start, rc);
            return rc;
        }

        const uint64_t blocks_per_row = p.cols / MMX_Q6K_BLOCK_ELEMENTS;
        const bool use_avx2 = mmx::q6k_avx2_selected_v06();
        mmx::Q6KDecodeRowKernel kernel(blocks_per_row, temp.data(), use_avx2);

        const mmx::StreamRange range{token_id * row_bytes, row_bytes, tile,
                                     p.buffer_count};
        int err = MMX_OK;
        auto stream = mmx::TileStream::open(path, tensor_offset, tensor_bytes, range,
                                            mb, &err, p.cancel_flag);
        if (!stream) {
            int code = err != MMX_OK ? err : MMX_E_IO;
            mmx::finish_fail(st, out_stats, wall_start, code);
            return code;
        }
        uint64_t compute_ns = 0;
        for (;;) {
            if (mmx::cancel_requested(p.cancel_flag)) {
                err = MMX_E_CANCELLED;
                break;
            }
            mmx::TileView tile_view{};
            const int nrc = stream->next(&tile_view);
            if (nrc == 1) break;
            if (nrc < 0) {
                err = nrc;
                break;
            }
            const uint64_t t0 = mmx::now_ns();
            const int frc = kernel.feed(tile_view.data,
                                        static_cast<size_t>(tile_view.size));
            compute_ns += mmx::now_ns() - t0;
            const int rrc = stream->release(tile_view.token);
            ++st.tiles;
            st.bytes_read += tile_view.size;
            if (frc != MMX_OK) {
                err = frc;
                break;
            }
            if (rrc != MMX_OK) {
                err = rrc;
                break;
            }
        }
        if (err == MMX_OK && !mmx::cancel_requested(p.cancel_flag)) {
            err = kernel.finish();
        } else if (err == MMX_OK) {
            err = MMX_E_CANCELLED;
        }
        if (err == MMX_OK && mmx::cancel_requested(p.cancel_flag)) {
            err = MMX_E_CANCELLED;
        }
        if (err != MMX_OK) stream->cancel();
        const mmx_stream_stats ss = stream->stats();
        const int close_rc = stream->close();
        if (err == MMX_OK && close_rc != MMX_OK) err = close_rc;
        if (err == MMX_OK) {
            std::memcpy(out, temp.data(), static_cast<size_t>(p.cols) * sizeof(float));
        }
        st.compute_ns = compute_ns;
        st.io_ns = ss.io_ns;
        st.io_wait_ns = ss.io_wait_ns;
        st.backpressure_wait_ns = ss.backpressure_wait_ns;
        st.staging_bytes_peak_sum = ss.max_occupied_bytes;
        st.staging_slots_peak_sum = ss.max_occupied_slots;
        st.rows_processed = err == MMX_OK ? 1 : 0;
        st.tile_size = ss.tile_size;
        st.error = err;
        st.wall_ns = mmx::now_ns() - wall_start;
        mmx::fill_budget_stats(mb, st);
        if (out_stats) *out_stats = st;
        return err;
    } catch (const std::bad_alloc&) {
        return mmx::fail_stats(out_stats, MMX_E_BUDGET);
    } catch (...) {
        return mmx::fail_stats(out_stats, MMX_E_INVALID);
    }
}

} // extern "C"
