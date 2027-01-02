// MicroMaxxer v0.9 Stage 2A synchronous INT8 cold-block KV storage.
// Portable explicit-field on-disk format, two-phase metadata visibility,
// exclusive writer ownership, bounded accounted scratch, deterministic faults.
// No attention integration, no async I/O, no mmap/O_DIRECT, no fsync claim.
#include "mmx_kv_cold_store.h"
#include "mmx_fault_v09.h"
#include "mmx_engine.hpp"
#include "kv_cold_store_internal.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <new>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef MMX_E_STATE
#define MMX_E_STATE (-12)
#endif

namespace {

constexpr uint64_t kHeaderBytes = MMX_COLD_STORE_HEADER_BYTES;
constexpr uint64_t kRecordHeaderBytes = 144;
constexpr uint64_t kMarkerHeaderBytes = 64;
constexpr uint64_t kDescriptorBytes = 64;
constexpr uint64_t kAuxBytes = 8192;
constexpr uint64_t kWidth = MMX_COLD_STORE_WIDTH;
constexpr uint64_t kLayers = MMX_COLD_STORE_LAYERS;
constexpr uint64_t kHeads = MMX_COLD_STORE_HEADS;
constexpr uint64_t kHeadDim = MMX_COLD_STORE_HEAD_DIM;
constexpr uint64_t kCodesBytesPerToken = 2 * kWidth;            // 1024
constexpr uint64_t kScaleBytesPerToken = 2 * 2 * sizeof(float); // 16
constexpr uint64_t kPayloadBytesPerToken = kCodesBytesPerToken + kScaleBytesPerToken; // 1040
constexpr uint32_t kFormatVersion = MMX_COLD_STORE_FORMAT_VERSION;
constexpr uint32_t kRecordKindBlock = 1u;
constexpr uint32_t kBackendInt8 = 1u;
constexpr uint32_t kQuantInt8PerHead = 1u;
constexpr uint32_t kScaleEncodingF32Le = 1u;

constexpr char kSuperMagic[8] = {'M', 'M', 'X', 'C', 'O', 'L', 'D', '1'};
constexpr char kRecordMagic[8] = {'M', 'M', 'X', 'R', 'E', 'C', '0', '1'};
constexpr char kMarkerMagic[8] = {'M', 'M', 'X', 'C', 'M', 'T', '0', '1'};

inline uint64_t align64(uint64_t x) { return (x + 63u) & ~uint64_t(63u); }
inline uint64_t align8(uint64_t x) { return (x + 7u) & ~uint64_t(7u); }

void put_u32(uint8_t* p, uint32_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
    p[2] = uint8_t(v >> 16);
    p[3] = uint8_t(v >> 24);
}
uint32_t get_u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) |
           (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
void put_u64(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = uint8_t(v >> (8 * i));
}
uint64_t get_u64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}
void put_f32(uint8_t* p, float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    put_u32(p, u);
}
float get_f32(const uint8_t* p) {
    uint32_t u = get_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

const std::array<std::array<uint64_t, 256>, 8>& crc_tables() {
    static const std::array<std::array<uint64_t, 256>, 8> tables = [] {
        std::array<std::array<uint64_t, 256>, 8> t{};
        constexpr uint64_t poly = 0xC96C5795D7870F42ULL; // CRC-64/XZ
        for (uint32_t i = 0; i < 256; ++i) {
            uint64_t c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1u) ? ((c >> 1) ^ poly) : (c >> 1);
            t[0][i] = c;
        }
        for (uint32_t k = 1; k < 8; ++k) {
            for (uint32_t i = 0; i < 256; ++i) {
                const uint64_t c = t[k - 1][i];
                t[k][i] = (c >> 8) ^ t[0][c & 0xFFu];
            }
        }
        return t;
    }();
    return tables;
}
inline uint64_t load_le64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= uint64_t(p[i]) << (8 * i);
    return v;
}
uint64_t crc64_update(uint64_t state, const uint8_t* data, size_t n) {
    const auto& t = crc_tables();
    size_t i = 0;
    // Slicing-by-8 keeps the exact CRC-64/XZ polynomial/init/final semantics
    // of the byte-at-a-time loop (bit-identical output).
    while (n - i >= 8) {
        state ^= load_le64(data + i);
        state = t[7][(state) & 0xFFu] ^
                t[6][(state >> 8) & 0xFFu] ^
                t[5][(state >> 16) & 0xFFu] ^
                t[4][(state >> 24) & 0xFFu] ^
                t[3][(state >> 32) & 0xFFu] ^
                t[2][(state >> 40) & 0xFFu] ^
                t[1][(state >> 48) & 0xFFu] ^
                t[0][(state >> 56) & 0xFFu];
        i += 8;
    }
    for (; i < n; ++i)
        state = t[0][uint8_t(state ^ data[i])] ^ (state >> 8);
    return state;
}
constexpr uint64_t kCrcInit = 0xFFFFFFFFFFFFFFFFULL;
constexpr uint64_t kCrcXorOut = 0xFFFFFFFFFFFFFFFFULL;
uint64_t crc64_final(uint64_t state) { return state ^ kCrcXorOut; }
uint64_t crc64_bytes(const uint8_t* data, size_t n) {
    return crc64_final(crc64_update(kCrcInit, data, n));
}

// ---------------------------------------------------------------------------
// Deterministic test-only I/O fault state (process-wide; single-thread tests).
// ---------------------------------------------------------------------------
struct FaultRuntime {
    bool enabled{false};
    mmx_io_fault cfg{};
    uint32_t affected{0};
    bool short_done{false};
};
FaultRuntime g_fault;
int32_t g_reset_fault_countdown{-1};

ssize_t raw_pread(int fd, void* buf, size_t n, uint64_t off) {
    return ::pread(fd, buf, n, static_cast<off_t>(off));
}
ssize_t raw_pwrite(int fd, const void* buf, size_t n, uint64_t off) {
    return ::pwrite(fd, buf, n, static_cast<off_t>(off));
}

int faulted_ftruncate(int fd, uint64_t len) {
    if (len > uint64_t(std::numeric_limits<off_t>::max())) return MMX_E_RANGE;
    if (g_reset_fault_countdown >= 0) {
        if (g_reset_fault_countdown == 0) {
            g_reset_fault_countdown = -1;
            errno = EIO;
            return MMX_E_IO;
        }
        --g_reset_fault_countdown;
    }
    if (g_fault.enabled && g_fault.cfg.op == MMX_IO_FAULT_OP_FTRUNCATE) {
        if (g_fault.cfg.skip > 0) {
            --g_fault.cfg.skip;
        } else {
            const uint32_t repeat = g_fault.cfg.repeat;
            const bool apply = (repeat == 0) || (g_fault.affected < repeat);
            if (apply) {
                ++g_fault.affected;
                const int err_no =
                    g_fault.cfg.err_no > 0 ? g_fault.cfg.err_no : EIO;
                if (g_fault.cfg.mode == MMX_IO_FAULT_MODE_EINTR) {
                    errno = EINTR;
                } else {
                    errno = err_no;
                }
                return MMX_E_IO;
            }
        }
    }
    for (;;) {
        if (::ftruncate(fd, static_cast<off_t>(len)) == 0) return MMX_OK;
        if (errno == EINTR && !(g_fault.enabled &&
                                g_fault.cfg.op == MMX_IO_FAULT_OP_FTRUNCATE))
            continue;
        return MMX_E_IO;
    }
}

ssize_t faulted_io(uint32_t op, int fd, void* buf, size_t n, uint64_t off) {
    const bool is_write = (op == MMX_IO_FAULT_OP_PWRITE);
    if (g_fault.enabled && g_fault.cfg.op == op) {
        if (g_fault.cfg.skip > 0) {
            --g_fault.cfg.skip;
        } else {
            const uint32_t repeat = g_fault.cfg.repeat;
            const bool apply = (repeat == 0) || (g_fault.affected < repeat);
            if (apply) {
                const int err_no = g_fault.cfg.err_no > 0 ? g_fault.cfg.err_no : EIO;
                auto short_len = [&]() -> size_t {
                    size_t ret = g_fault.cfg.short_bytes
                                     ? size_t(g_fault.cfg.short_bytes)
                                     : std::max<size_t>(1, n / 3);
                    if (ret > n) ret = n;
                    return ret;
                };
                switch (g_fault.cfg.mode) {
                    case MMX_IO_FAULT_MODE_ERROR:
                        ++g_fault.affected;
                        errno = err_no;
                        return -1;
                    case MMX_IO_FAULT_MODE_EINTR:
                        ++g_fault.affected;
                        errno = EINTR;
                        return -1;
                    case MMX_IO_FAULT_MODE_SHORT:
                        ++g_fault.affected;
                        return is_write
                            ? raw_pwrite(fd, buf, short_len(), off)
                            : raw_pread(fd, buf, short_len(), off);
                    case MMX_IO_FAULT_MODE_SHORT_THEN_ERROR:
                        ++g_fault.affected;
                        if (!g_fault.short_done) {
                            g_fault.short_done = true;
                            return is_write
                                ? raw_pwrite(fd, buf, short_len(), off)
                                : raw_pread(fd, buf, short_len(), off);
                        }
                        errno = err_no;
                        return -1;
                    case MMX_IO_FAULT_MODE_SHORT_SET_CANCEL: {
                        ++g_fault.affected;
                        size_t ret = short_len();
                        if (g_fault.cfg.cancel_flag)
                            __atomic_store_n(g_fault.cfg.cancel_flag, 1,
                                             __ATOMIC_RELEASE);
                        return is_write
                            ? raw_pwrite(fd, buf, ret, off)
                            : raw_pread(fd, buf, ret, off);
                    }
                    default:
                        break;
                }
            }
        }
    }
    return is_write ? raw_pwrite(fd, buf, n, off) : raw_pread(fd, buf, n, off);
}

int sys_pread_exact(int fd, uint8_t* dst, size_t len, uint64_t off) {
    size_t done = 0;
    while (done < len) {
        if (off > uint64_t(std::numeric_limits<off_t>::max()) ||
            uint64_t(done) > uint64_t(std::numeric_limits<off_t>::max()) - off)
            return MMX_E_RANGE;
        ssize_t r = faulted_io(MMX_IO_FAULT_OP_PREAD, fd, dst + done,
                               len - done, off + done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return MMX_E_IO;
        }
        if (r == 0) return MMX_E_IO;
        done += static_cast<size_t>(r);
    }
    return MMX_OK;
}

// ---------------------------------------------------------------------------
// On-disk record / marker / descriptor serialization (all little-endian).
// ---------------------------------------------------------------------------
struct ColdDesc {
    uint64_t record_offset{0};
    uint64_t record_length{0};
    uint64_t record_id{0};
    uint64_t payload_bytes{0};
    uint64_t checksum{0};
    uint64_t start_token{0};
    uint32_t token_count{0};
    uint32_t layer{0};
    uint64_t reserved{0};
};
static_assert(sizeof(ColdDesc) == 64, "descriptor layout");

void encode_record_header(uint8_t* h, uint32_t layer, uint64_t start,
                          uint64_t count, uint64_t record_id,
                          uint64_t record_length, uint64_t checksum) {
    std::memset(h, 0, kRecordHeaderBytes);
    std::memcpy(h, kRecordMagic, 8);
    put_u32(h + 8, uint32_t(kRecordHeaderBytes));
    put_u32(h + 12, kFormatVersion);
    put_u32(h + 16, kRecordKindBlock);
    put_u32(h + 20, layer);
    put_u32(h + 24, kBackendInt8);
    put_u32(h + 28, kQuantInt8PerHead);
    put_u64(h + 32, start);
    put_u64(h + 40, count);
    put_u32(h + 48, uint32_t(kWidth));  // k_dim
    put_u32(h + 52, uint32_t(kWidth));  // v_dim
    put_u32(h + 56, uint32_t(kHeads));
    put_u32(h + 60, uint32_t(kHeadDim));
    put_u32(h + 64, 4u);                // scales_per_token (2 K + 2 V)
    put_u32(h + 68, kScaleEncodingF32Le);
    put_u64(h + 72, count * kWidth);
    put_u64(h + 80, count * kWidth);
    put_u64(h + 88, count * 2 * sizeof(float));
    put_u64(h + 96, count * 2 * sizeof(float));
    put_u64(h + 104, count * kPayloadBytesPerToken);
    put_u64(h + 112, record_id);
    put_u64(h + 120, record_length);
    put_u64(h + 128, checksum);
    put_u64(h + 136, 0);
}

void encode_descriptor(uint8_t* out, const ColdDesc& d) {
    std::memset(out, 0, kDescriptorBytes);
    put_u64(out + 0, d.record_offset);
    put_u64(out + 8, d.record_length);
    put_u64(out + 16, d.record_id);
    put_u64(out + 24, d.payload_bytes);
    put_u64(out + 32, d.checksum);
    put_u64(out + 40, d.start_token);
    put_u32(out + 48, d.token_count);
    put_u32(out + 52, d.layer);
    put_u64(out + 56, 0);
}

bool decode_descriptor(const uint8_t* in, ColdDesc* d) {
    d->record_offset = get_u64(in + 0);
    d->record_length = get_u64(in + 8);
    d->record_id = get_u64(in + 16);
    d->payload_bytes = get_u64(in + 24);
    d->checksum = get_u64(in + 32);
    d->start_token = get_u64(in + 40);
    d->token_count = get_u32(in + 48);
    d->layer = get_u32(in + 52);
    d->reserved = get_u64(in + 56);
    return d->reserved == 0;
}

void encode_marker_header(uint8_t* h, uint64_t generation,
                          uint64_t committed_token_end, uint32_t count,
                          uint64_t prev_marker_offset, uint64_t checksum) {
    std::memset(h, 0, kMarkerHeaderBytes);
    std::memcpy(h, kMarkerMagic, 8);
    put_u32(h + 8, uint32_t(kMarkerHeaderBytes));
    put_u32(h + 12, kFormatVersion);
    put_u64(h + 16, generation);
    put_u64(h + 24, committed_token_end);
    put_u32(h + 32, count);
    put_u32(h + 36, uint32_t(kDescriptorBytes));
    put_u64(h + 40, uint64_t(count) * kDescriptorBytes);
    put_u64(h + 48, prev_marker_offset);
    put_u64(h + 56, checksum);
}

void encode_superblock(uint8_t* b, uint32_t block_tokens) {
    std::memset(b, 0, kHeaderBytes);
    std::memcpy(b, kSuperMagic, 8);
    put_u32(b + 8, kFormatVersion);
    put_u32(b + 12, uint32_t(kHeaderBytes));
    put_u32(b + 16, kBackendInt8);
    put_u32(b + 20, kQuantInt8PerHead);
    put_u32(b + 24, uint32_t(kLayers));
    put_u32(b + 28, uint32_t(kHeads));
    put_u32(b + 32, uint32_t(kHeadDim));
    put_u32(b + 36, uint32_t(kWidth));
    put_u32(b + 40, block_tokens);
    put_u32(b + 44, 4u);
    put_u32(b + 48, kScaleEncodingF32Le);
    put_u32(b + 52, 0u);
    put_u64(b + 56, 0u);
    put_u64(b + 64, 0u);
    uint64_t crc = crc64_bytes(b, kHeaderBytes);
    put_u64(b + 64, crc);
}

} // namespace

struct mmx_cold_store {
    mmx::MemoryBudget* budget{nullptr};
    uint64_t meta_bytes{0};
    uint64_t scratch_bytes{0};
    mmx::BudgetHold meta_hold;
    mmx::BudgetHold scratch_hold;

    int fd{-1};
    uint32_t block_tokens{0};
    uint32_t max_blocks{0};
    uint32_t committed_count{0};
    uint32_t pending_count{0};
    bool tx_active{false};
    uint64_t generation{0};
    uint64_t committed_token_end{0};
    uint64_t last_marker_offset{0};
    uint64_t append_off{0};
    uint64_t next_record_id{1};
    uint64_t record_max_bytes{0};
    uint64_t io_buf_bytes{0};

    uint8_t* io_buf{nullptr};
    uint8_t* aux_buf{nullptr};
    ColdDesc* committed{nullptr};
    ColdDesc* pending{nullptr};

    uint64_t bytes_written{0};
    uint64_t bytes_read{0};
    uint64_t checksum_ns{0};
    uint64_t io_ns{0};
    uint64_t write_calls{0};
    uint64_t read_calls{0};

    // Stage 2B2 internal savepoint/reset bookkeeping (not persisted).
    bool savepoint_active{false};
    uint64_t sp_file_size{0};
    uint64_t sp_generation{0};
    uint64_t sp_committed_token_end{0};
    uint64_t sp_last_marker_offset{0};
    uint64_t sp_append_off{0};
    uint64_t sp_next_record_id{1};
    uint32_t sp_committed_count{0};
    uint64_t sp_marker_bytes_committed{0};
    uint64_t marker_bytes_committed{0};
    uint64_t bytes_truncated{0};
    uint64_t savepoint_aborts{0};
    uint64_t reset_count{0};
};

namespace {

void destroy_store(mmx_cold_store* s) {
    if (!s) return;
    if (s->fd >= 0) {
        ::close(s->fd);
        s->fd = -1;
    }
    delete[] s->io_buf;
    delete[] s->aux_buf;
    delete[] s->committed;
    delete[] s->pending;
    s->meta_hold.reset();
    s->scratch_hold.reset();
    delete s;
}

struct StoreGuard {
    mmx_cold_store* p{nullptr};
    ~StoreGuard() { if (p) destroy_store(p); }
    mmx_cold_store* release() { auto* q = p; p = nullptr; return q; }
};

int compute_layout(uint32_t max_blocks, uint32_t block_tokens,
                   uint64_t* meta_bytes, uint64_t* scratch_bytes) {
    if (max_blocks == 0 || max_blocks > MMX_COLD_STORE_MAX_BLOCKS)
        return MMX_E_INVALID;
    if (block_tokens == 0 || block_tokens > MMX_COLD_STORE_BLOCK_TOKENS_MAX)
        return MMX_E_INVALID;
    const uint64_t desc_bytes = uint64_t(max_blocks) * sizeof(ColdDesc);
    if (desc_bytes > std::numeric_limits<uint64_t>::max() / 2) return MMX_E_RANGE;
    const uint64_t meta = align64(sizeof(mmx_cold_store)) +
                          2 * align64(desc_bytes);
    const uint64_t record_bytes = kRecordHeaderBytes +
                                  uint64_t(block_tokens) * kPayloadBytesPerToken;
    const uint64_t scr = align64(record_bytes) + align64(kAuxBytes);
    *meta_bytes = meta;
    *scratch_bytes = scr;
    return MMX_OK;
}

int allocate_store_buffers(mmx_cold_store* s) {
    int rc = s->meta_hold.acquire(s->budget, mmx::kSchedulerMetadata,
                                  s->meta_bytes);
    if (rc != MMX_OK) return rc;
    rc = s->scratch_hold.acquire(s->budget, mmx::kCache, s->scratch_bytes);
    if (rc != MMX_OK) {
        s->meta_hold.reset();
        return rc;
    }
    s->committed = new (std::nothrow) ColdDesc[s->max_blocks]();
    s->pending = new (std::nothrow) ColdDesc[s->max_blocks]();
    s->io_buf_bytes = align64(kRecordHeaderBytes +
                              uint64_t(s->block_tokens) * kPayloadBytesPerToken);
    s->record_max_bytes = kRecordHeaderBytes +
                          uint64_t(s->block_tokens) * kPayloadBytesPerToken;
    s->io_buf = new (std::nothrow) uint8_t[s->io_buf_bytes]();
    s->aux_buf = new (std::nothrow) uint8_t[kAuxBytes]();
    if (!s->committed || !s->pending || !s->io_buf || !s->aux_buf) {
        s->meta_hold.reset();
        s->scratch_hold.reset();
        return MMX_E_BUDGET;
    }
    return MMX_OK;
}

int store_pread(mmx_cold_store* s, uint8_t* dst, size_t len, uint64_t off) {
    const uint64_t t0 = mmx::now_ns();
    size_t done = 0;
    auto finish = [&](int rc) {
        s->io_ns += mmx::now_ns() - t0;
        return rc;
    };
    if (off > uint64_t(std::numeric_limits<off_t>::max()) ||
        uint64_t(len) > uint64_t(std::numeric_limits<off_t>::max()) - off)
        return finish(MMX_E_RANGE);
    while (done < len) {
        ssize_t r = faulted_io(MMX_IO_FAULT_OP_PREAD, s->fd, dst + done,
                               len - done, off + done);
        ++s->read_calls;
        if (r < 0) {
            if (errno == EINTR) continue;
            return finish(MMX_E_IO);
        }
        if (r == 0) return finish(MMX_E_IO);
        done += static_cast<size_t>(r);
        s->bytes_read += uint64_t(r);
    }
    return finish(MMX_OK);
}

int store_pwrite(mmx_cold_store* s, const uint8_t* src, size_t len,
                 uint64_t off, const int32_t* cancel, size_t* out_written) {
    const uint64_t t0 = mmx::now_ns();
    size_t done = 0;
    auto finish = [&](int rc) {
        s->io_ns += mmx::now_ns() - t0;
        if (out_written) *out_written = done;
        return rc;
    };
    if (off > uint64_t(std::numeric_limits<off_t>::max()) ||
        uint64_t(len) > uint64_t(std::numeric_limits<off_t>::max()) - off)
        return finish(MMX_E_RANGE);
    while (done < len) {
        if (mmx::cancel_requested(cancel)) return finish(MMX_E_CANCELLED);
        if (off + done > uint64_t(std::numeric_limits<off_t>::max()))
            return finish(MMX_E_RANGE);
        ssize_t r = faulted_io(MMX_IO_FAULT_OP_PWRITE, s->fd,
                               const_cast<uint8_t*>(src) + done,
                               len - done, off + done);
        ++s->write_calls;
        if (r < 0) {
            if (errno == EINTR) continue;
            return finish(MMX_E_IO);
        }
        if (r == 0) return finish(MMX_E_IO);
        done += static_cast<size_t>(r);
        s->bytes_written += uint64_t(r);
    }
    return finish(MMX_OK);
}

bool validate_descriptor_structure(const ColdDesc& d, uint32_t block_tokens,
                                   uint64_t file_size, uint64_t max_end_off) {
    if (d.layer >= kLayers) return false;
    if (d.token_count == 0 || d.token_count > block_tokens) return false;
    if (d.start_token > std::numeric_limits<uint64_t>::max() - d.token_count)
        return false;
    const uint64_t expected_payload =
        uint64_t(d.token_count) * kPayloadBytesPerToken;
    if (d.payload_bytes != expected_payload) return false;
    if (d.record_length != kRecordHeaderBytes + expected_payload) return false;
    if (d.record_offset < kHeaderBytes) return false;
    if (d.record_offset % 16 != 0) return false;
    if (d.record_offset > std::numeric_limits<uint64_t>::max() - d.record_length)
        return false;
    if (d.record_length > max_end_off || d.record_offset + d.record_length > max_end_off)
        return false;
    if (d.record_offset + d.record_length > file_size) return false;
    return true;
}

bool ranges_overlap(uint64_t a_start, uint64_t a_count, uint64_t b_start,
                    uint64_t b_count) {
    if (a_start > std::numeric_limits<uint64_t>::max() - a_count ||
        b_start > std::numeric_limits<uint64_t>::max() - b_count)
        return true;
    return a_start < b_start + b_count && b_start < a_start + a_count;
}

struct MarkerInfo {
    uint64_t offset{0};
    uint64_t generation{0};
    uint64_t committed_token_end{0};
    uint64_t prev_marker_offset{0};
    uint32_t count{0};
};

enum MarkerCheck {
    kMarkerNot = 0,
    kMarkerOk = 1,
    kMarkerCorrupt = -1,
    kMarkerTorn = -2,
};

bool header_looks_like_marker(const uint8_t* h) {
    if (std::memcmp(h, kMarkerMagic, 8) != 0) return false;
    if (get_u32(h + 8) != kMarkerHeaderBytes) return false;
    if (get_u32(h + 12) != kFormatVersion) return false;
    if (get_u32(h + 36) != kDescriptorBytes) return false;
    const uint32_t count = get_u32(h + 32);
    if (count > MMX_COLD_STORE_MAX_BLOCKS) return false;
    if (get_u64(h + 40) != uint64_t(count) * kDescriptorBytes) return false;
    return true;
}

// Validate or inspect one candidate marker at offset. Uses stack staging so
// the caller's scan chunk in aux_buf is not clobbered.
int check_marker(mmx_cold_store* s, uint64_t file_size, uint64_t off,
                 MarkerInfo* out) {
    if (off < kHeaderBytes || off > file_size ||
        file_size - off < kMarkerHeaderBytes)
        return kMarkerNot;
    uint8_t h[kMarkerHeaderBytes];
    if (store_pread(s, h, sizeof(h), off) != MMX_OK) return kMarkerCorrupt;
    if (!header_looks_like_marker(h)) return kMarkerNot;
    const uint32_t count = get_u32(h + 32);
    const uint64_t desc_bytes = get_u64(h + 40);
    const uint64_t marker_len = kMarkerHeaderBytes + desc_bytes;
    if (marker_len < kMarkerHeaderBytes ||
        marker_len > std::numeric_limits<uint64_t>::max() - off)
        return kMarkerCorrupt;
    if (marker_len > file_size - off) return kMarkerTorn;

    const uint64_t stored_checksum = get_u64(h + 56);
    put_u64(h + 56, 0);
    uint64_t t0 = mmx::now_ns();
    uint64_t crc_state = crc64_update(kCrcInit, h, kMarkerHeaderBytes);
    uint8_t batch[kDescriptorBytes * 8];
    uint64_t cursor = off + kMarkerHeaderBytes;
    uint32_t remaining = count;
    while (remaining > 0) {
        const uint32_t n = std::min<uint32_t>(remaining, 8);
        const size_t bytes = size_t(n) * kDescriptorBytes;
        if (store_pread(s, batch, bytes, cursor) != MMX_OK) {
            s->checksum_ns += mmx::now_ns() - t0;
            return kMarkerCorrupt;
        }
        crc_state = crc64_update(crc_state, batch, bytes);
        cursor += bytes;
        remaining -= n;
    }
    const uint64_t calc = crc64_final(crc_state);
    s->checksum_ns += mmx::now_ns() - t0;
    if (calc != stored_checksum) return kMarkerCorrupt;

    out->offset = off;
    out->generation = get_u64(h + 16);
    out->committed_token_end = get_u64(h + 24);
    out->prev_marker_offset = get_u64(h + 48);
    out->count = count;
    return kMarkerOk;
}

int find_latest_marker(mmx_cold_store* s, uint64_t file_size, MarkerInfo* out,
                       bool* found) {
    *found = false;
    if (file_size < kHeaderBytes + kMarkerHeaderBytes) return MMX_OK;
    uint64_t hi = (file_size - kMarkerHeaderBytes) & ~uint64_t(7);
    if (hi < kHeaderBytes) return MMX_OK;
    while (hi >= kHeaderBytes) {
        uint64_t read_off = (hi + kMarkerHeaderBytes > 4096)
                                ? (hi + kMarkerHeaderBytes - 4096)
                                : kHeaderBytes;
        if (read_off < kHeaderBytes) read_off = kHeaderBytes;
        read_off &= ~uint64_t(7);
        const uint64_t read_end = hi + kMarkerHeaderBytes;
        const size_t read_len = size_t(read_end - read_off);
        if (read_len > kAuxBytes) return MMX_E_STATE;
        int rc = store_pread(s, s->aux_buf, read_len, read_off);
        if (rc != MMX_OK) return rc;
        uint64_t off = hi;
        for (;;) {
            const size_t rel = size_t(off - read_off);
            if (rel + 8 <= read_len &&
                std::memcmp(s->aux_buf + rel, kMarkerMagic, 8) == 0) {
                MarkerInfo info;
                const int mr = check_marker(s, file_size, off, &info);
                if (mr == kMarkerOk) {
                    *out = info;
                    *found = true;
                    return MMX_OK;
                }
                if (mr == kMarkerCorrupt) return MMX_E_INVALID;
                // kMarkerTorn or false-positive magic: keep scanning lower.
            }
            if (off <= read_off) break;
            off -= 8;
        }
        if (read_off <= kHeaderBytes) break;
        hi = read_off - 8;
    }
    return MMX_OK;
}

int load_marker(mmx_cold_store* s, uint64_t file_size, const MarkerInfo& info) {
    if (info.count > s->max_blocks) return MMX_E_RANGE;
    if (info.offset > file_size ||
        file_size - info.offset < kMarkerHeaderBytes ||
        uint64_t(info.count) * kDescriptorBytes >
            file_size - info.offset - kMarkerHeaderBytes)
        return MMX_E_INVALID;
    uint8_t batch[kDescriptorBytes * 8];
    uint64_t cursor = info.offset + kMarkerHeaderBytes;
    uint32_t remaining = info.count;
    uint32_t idx = 0;
    uint64_t prev_id = 0;
    uint64_t max_end = 0;
    while (remaining > 0) {
        const uint32_t n = std::min<uint32_t>(remaining, 8);
        const size_t bytes = size_t(n) * kDescriptorBytes;
        int rc = store_pread(s, batch, bytes, cursor);
        if (rc != MMX_OK) return rc;
        for (uint32_t i = 0; i < n; ++i) {
            ColdDesc d;
            if (!decode_descriptor(batch + i * kDescriptorBytes, &d))
                return MMX_E_INVALID;
            if (!validate_descriptor_structure(d, s->block_tokens, file_size,
                                               info.offset))
                return MMX_E_INVALID;
            if (idx > 0 && d.record_id <= prev_id) return MMX_E_INVALID;
            if (d.record_id == 0) return MMX_E_INVALID;
            // Non-overlap with previously loaded descriptors of same layer.
            for (uint32_t j = 0; j < idx; ++j) {
                const ColdDesc& o = s->committed[j];
                if (o.layer == d.layer &&
                    ranges_overlap(o.start_token, o.token_count,
                                   d.start_token, d.token_count))
                    return MMX_E_INVALID;
            }
            s->committed[idx++] = d;
            prev_id = d.record_id;
            const uint64_t end = d.start_token + d.token_count;
            if (end > max_end) max_end = end;
        }
        cursor += bytes;
        remaining -= n;
    }
    if (max_end != info.committed_token_end) {
        for (uint32_t i = 0; i < info.count; ++i)
            s->committed[i] = ColdDesc{};
        return MMX_E_INVALID;
    }
    if (idx > 0 && prev_id == std::numeric_limits<uint64_t>::max())
        return MMX_E_INVALID;
    s->committed_count = idx;
    s->generation = info.generation;
    s->committed_token_end = info.committed_token_end;
    s->last_marker_offset = info.offset;
    s->next_record_id = (idx > 0) ? (prev_id + 1) : 1;
    return MMX_OK;
}

int validate_superblock(uint8_t* sb, uint32_t* block_tokens) {
    if (std::memcmp(sb, kSuperMagic, 8) != 0) return MMX_E_INVALID;
    const uint32_t version = get_u32(sb + 8);
    if (version != kFormatVersion) return MMX_E_UNSUPPORTED;
    if (get_u32(sb + 12) != kHeaderBytes) return MMX_E_INVALID;
    if (get_u32(sb + 16) != kBackendInt8) return MMX_E_INVALID;
    if (get_u32(sb + 20) != kQuantInt8PerHead) return MMX_E_INVALID;
    if (get_u32(sb + 24) != kLayers) return MMX_E_INVALID;
    if (get_u32(sb + 28) != kHeads) return MMX_E_INVALID;
    if (get_u32(sb + 32) != kHeadDim) return MMX_E_INVALID;
    if (get_u32(sb + 36) != kWidth) return MMX_E_INVALID;
    const uint32_t bt = get_u32(sb + 40);
    if (bt == 0 || bt > MMX_COLD_STORE_BLOCK_TOKENS_MAX) return MMX_E_INVALID;
    if (get_u32(sb + 44) != 4u) return MMX_E_INVALID;
    if (get_u32(sb + 48) != kScaleEncodingF32Le) return MMX_E_INVALID;
    if (get_u32(sb + 52) != 0u) return MMX_E_INVALID;
    if (get_u64(sb + 56) != 0u) return MMX_E_INVALID;
    const uint64_t stored = get_u64(sb + 64);
    put_u64(sb + 64, 0);
    const uint64_t calc = crc64_bytes(sb, kHeaderBytes);
    put_u64(sb + 64, stored);
    if (calc != stored) return MMX_E_INVALID;
    *block_tokens = bt;
    return MMX_OK;
}

bool validate_committed_desc(const mmx_cold_store* s, const ColdDesc& d) {
    if (d.layer >= kLayers) return false;
    if (d.token_count == 0 || d.token_count > s->block_tokens) return false;
    if (d.start_token > std::numeric_limits<uint64_t>::max() - d.token_count)
        return false;
    if (d.start_token + d.token_count > s->committed_token_end) return false;
    const uint64_t expected_payload =
        uint64_t(d.token_count) * kPayloadBytesPerToken;
    if (d.payload_bytes != expected_payload) return false;
    if (d.record_length != kRecordHeaderBytes + expected_payload) return false;
    if (d.record_length > s->record_max_bytes) return false;
    if (d.record_offset < kHeaderBytes || (d.record_offset % 16u) != 0)
        return false;
    if (d.record_offset >
        std::numeric_limits<uint64_t>::max() - d.record_length)
        return false;
    if (d.record_id == 0) return false;
    return true;
}

// Validate every committed descriptor's bounded geometry and reject
// same-layer overlap/duplicate ranges. Metadata only; never touches payloads.
// Overlap detection sorts (layer, start_token) indices, O(n log n).
int validate_committed_metadata(const mmx_cold_store* s, uint32_t layer_filter,
                                const int32_t* cancel) {
    if (layer_filter != MMX_COLD_STORE_LAYER_ALL && layer_filter >= kLayers)
        return MMX_E_INVALID;
    // No heap scratch: committed descriptors are validated in place and
    // pairwise overlap-checked within the requested layer. Store open/append/
    // commit already reject overlaps, so this is defense in depth; the public
    // enumeration additionally sorts its caller-owned output by (layer,
    // start_token) and re-checks adjacency.
    for (uint32_t i = 0; i < s->committed_count; ++i) {
        if ((i & 255u) == 0 && mmx::cancel_requested(cancel))
            return MMX_E_CANCELLED;
        const ColdDesc& d = s->committed[i];
        if (!validate_committed_desc(s, d)) return MMX_E_INVALID;
        if (layer_filter != MMX_COLD_STORE_LAYER_ALL &&
            d.layer != layer_filter)
            continue;
        for (uint32_t j = 0; j < i; ++j) {
            if ((j & 1023u) == 0 && mmx::cancel_requested(cancel))
                return MMX_E_CANCELLED;
            const ColdDesc& o = s->committed[j];
            if (o.layer != d.layer) continue;
            if (o.start_token == d.start_token ||
                ranges_overlap(o.start_token, o.token_count, d.start_token,
                               d.token_count))
                return MMX_E_INVALID;
        }
    }
    if (cancel && mmx::cancel_requested(cancel)) return MMX_E_CANCELLED;
    return MMX_OK;
}

} // namespace

namespace mmx {

uint32_t cold_store_block_tokens(const mmx_cold_store* store) {
    return store ? store->block_tokens : 0;
}

uint64_t cold_store_committed_token_end(const mmx_cold_store* store) {
    return store ? store->committed_token_end : 0;
}

void cold_store_telemetry(const mmx_cold_store* store, uint64_t* bytes_read,
                          uint64_t* checksum_ns, uint64_t* io_ns,
                          uint64_t* read_calls) {
    if (!store) return;
    if (bytes_read) *bytes_read = store->bytes_read;
    if (checksum_ns) *checksum_ns = store->checksum_ns;
    if (io_ns) *io_ns = store->io_ns;
    if (read_calls) *read_calls = store->read_calls;
}

int cold_store_validate_prefix(const mmx_cold_store* store, uint32_t layer,
                               uint64_t cold_tokens, uint32_t* out_blocks,
                               uint64_t* out_record_bytes,
                               const int32_t* cancel) {
    if (!store || layer >= kLayers) return MMX_E_INVALID;
    if (cancel && __atomic_load_n(cancel, __ATOMIC_ACQUIRE))
        return MMX_E_CANCELLED;
    // Zero-allocation validation: geometry + pairwise overlap checks within
    // the prefix layer, then exact coverage by token-count sum. With
    // non-overlapping integer ranges all inside [0, cold_tokens), sum ==
    // cold_tokens iff the prefix is covered contiguously with no gaps.
    uint64_t covered = 0;
    uint64_t record_bytes = 0;
    uint32_t blocks = 0;
    for (uint32_t i = 0; i < store->committed_count; ++i) {
        if ((i & 255u) == 0 && cancel_requested(cancel))
            return MMX_E_CANCELLED;
        const ColdDesc& d = store->committed[i];
        if (!validate_committed_desc(store, d)) return MMX_E_INVALID;
        if (d.layer != layer) continue;
        const uint64_t d_end = d.start_token + uint64_t(d.token_count);
        if (d.start_token >= cold_tokens) continue;
        if (d_end > cold_tokens) return MMX_E_RANGE;
        for (uint32_t j = 0; j < i; ++j) {
            if ((j & 1023u) == 0 && cancel_requested(cancel))
                return MMX_E_CANCELLED;
            const ColdDesc& o = store->committed[j];
            if (o.layer != layer || o.start_token >= cold_tokens) continue;
            if (o.start_token == d.start_token ||
                ranges_overlap(o.start_token, o.token_count, d.start_token,
                               d.token_count))
                return MMX_E_INVALID;
        }
        covered += d.token_count;
        record_bytes += d.record_length;
        ++blocks;
    }
    if (cancel && cancel_requested(cancel)) return MMX_E_CANCELLED;
    if (covered != cold_tokens) return MMX_E_RANGE;
    if (out_blocks) *out_blocks = blocks;
    if (out_record_bytes) *out_record_bytes = record_bytes;
    return MMX_OK;
}

int cold_store_next_block(const mmx_cold_store* store, uint32_t layer,
                          uint32_t* cursor, ColdBlockRef* out, int* found,
                          const int32_t* cancel) {
    if (!store || !cursor || !out || !found || layer >= kLayers)
        return MMX_E_INVALID;
    *found = 0;
    if (*cursor > store->committed_count) return MMX_E_RANGE;
    uint32_t i = *cursor;
    while (i < store->committed_count) {
        if ((i & 255u) == 0 && cancel_requested(cancel))
            return MMX_E_CANCELLED;
        const ColdDesc& d = store->committed[i];
        if (!validate_committed_desc(store, d)) return MMX_E_INVALID;
        ++i;
        *cursor = i;
        if (d.layer != layer) continue;
        out->start_token = d.start_token;
        out->record_offset = d.record_offset;
        out->record_length = d.record_length;
        out->record_id = d.record_id;
        out->checksum = d.checksum;
        out->token_count = d.token_count;
        out->layer = d.layer;
        *found = 1;
        return MMX_OK;
    }
    return MMX_OK;
}

int cold_store_savepoint_begin(mmx_cold_store* store) {
    if (!store) return MMX_E_INVALID;
    if (store->savepoint_active || store->tx_active) return MMX_E_STATE;
    store->sp_file_size = store->append_off;
    store->sp_generation = store->generation;
    store->sp_committed_token_end = store->committed_token_end;
    store->sp_last_marker_offset = store->last_marker_offset;
    store->sp_append_off = store->append_off;
    store->sp_next_record_id = store->next_record_id;
    store->sp_committed_count = store->committed_count;
    store->sp_marker_bytes_committed = store->marker_bytes_committed;
    store->savepoint_active = true;
    return MMX_OK;
}

int cold_store_savepoint_commit(mmx_cold_store* store) {
    if (!store) return MMX_E_INVALID;
    if (!store->savepoint_active) return MMX_E_STATE;
    if (store->tx_active) return MMX_E_STATE;
    store->savepoint_active = false;
    return MMX_OK;
}

int cold_store_savepoint_abort(mmx_cold_store* store) {
    if (!store) return MMX_E_INVALID;
    if (!store->savepoint_active) return MMX_E_STATE;
    if (store->tx_active) {
        store->pending_count = 0;
        store->tx_active = false;
    }
    const uint64_t old_append_off = store->append_off;
    const uint32_t old_committed_count = store->committed_count;
    struct stat st{};
    uint64_t actual_size = old_append_off;
    if (::fstat(store->fd, &st) == 0 && st.st_size >= 0)
        actual_size = uint64_t(st.st_size);
    int rc = faulted_ftruncate(store->fd, store->sp_file_size);
    if (rc != MMX_OK) return rc;
    for (uint32_t i = store->sp_committed_count; i < old_committed_count; ++i)
        store->committed[i] = ColdDesc{};
    store->committed_count = store->sp_committed_count;
    store->pending_count = 0;
    store->tx_active = false;
    store->generation = store->sp_generation;
    store->committed_token_end = store->sp_committed_token_end;
    store->last_marker_offset = store->sp_last_marker_offset;
    store->append_off = store->sp_append_off;
    store->next_record_id = store->sp_next_record_id;
    store->marker_bytes_committed = store->sp_marker_bytes_committed;
    if (actual_size > store->sp_file_size)
        store->bytes_truncated += actual_size - store->sp_file_size;
    store->savepoint_active = false;
    ++store->savepoint_aborts;
    return MMX_OK;
}

int cold_store_reset_empty(mmx_cold_store* store) {
    if (!store) return MMX_E_INVALID;
    if (store->tx_active || store->savepoint_active) return MMX_E_STATE;
    struct stat st{};
    uint64_t actual_size = store->append_off;
    if (::fstat(store->fd, &st) == 0 && st.st_size >= 0)
        actual_size = uint64_t(st.st_size);
    int rc = faulted_ftruncate(store->fd, kHeaderBytes);
    if (rc != MMX_OK) return rc;
    if (actual_size > kHeaderBytes)
        store->bytes_truncated += actual_size - kHeaderBytes;
    store->committed_count = 0;
    store->pending_count = 0;
    store->tx_active = false;
    store->generation = 0;
    store->committed_token_end = 0;
    store->last_marker_offset = 0;
    store->append_off = kHeaderBytes;
    store->next_record_id = 1;
    store->marker_bytes_committed = 0;
    ++store->reset_count;
    return MMX_OK;
}

bool cold_store_savepoint_active(const mmx_cold_store* store) {
    return store && store->savepoint_active;
}

uint32_t cold_store_committed_count(const mmx_cold_store* store) {
    return store ? store->committed_count : 0;
}

uint32_t cold_store_max_blocks(const mmx_cold_store* store) {
    return store ? store->max_blocks : 0;
}

uint64_t cold_store_append_off(const mmx_cold_store* store) {
    return store ? store->append_off : 0;
}

int cold_store_ext_stats(const mmx_cold_store* cstore,
                         ColdStoreExtStats* out) {
    if (!cstore || !out) return MMX_E_INVALID;
    mmx_cold_store* s = const_cast<mmx_cold_store*>(cstore);
    struct stat st{};
    if (::fstat(s->fd, &st) != 0) return MMX_E_IO;
    *out = ColdStoreExtStats{};
    out->committed_token_end = s->committed_token_end;
    out->file_bytes = st.st_size >= 0 ? uint64_t(st.st_size) : 0;
    uint64_t recbytes = 0;
    for (uint32_t i = 0; i < s->committed_count; ++i)
        recbytes += s->committed[i].record_length;
    out->committed_record_bytes = recbytes;
    out->marker_bytes_committed = s->marker_bytes_committed;
    out->bytes_written = s->bytes_written;
    out->bytes_read = s->bytes_read;
    out->bytes_truncated = s->bytes_truncated;
    out->checksum_ns = s->checksum_ns;
    out->io_ns = s->io_ns;
    out->write_calls = s->write_calls;
    out->read_calls = s->read_calls;
    out->generation = s->generation;
    out->savepoint_aborts = s->savepoint_aborts;
    out->reset_count = s->reset_count;
    out->meta_bytes = s->meta_bytes;
    out->scratch_bytes = s->scratch_bytes;
    out->committed_blocks = s->committed_count;
    out->pending_blocks = s->pending_count;
    out->max_blocks = s->max_blocks;
    out->block_tokens = s->block_tokens;
    out->tx_active = s->tx_active ? 1u : 0u;
    out->savepoint_active = s->savepoint_active ? 1u : 0u;
    return MMX_OK;
}

uint64_t cold_store_crc64(const void* data, size_t n) {
    return crc64_bytes(static_cast<const uint8_t*>(data), n);
}

int cold_store_plan_footprint(uint32_t max_blocks, uint32_t block_tokens,
                              uint64_t* meta_bytes, uint64_t* scratch_bytes) {
    if (!meta_bytes || !scratch_bytes) return MMX_E_INVALID;
    return compute_layout(max_blocks, block_tokens, meta_bytes, scratch_bytes);
}

} // namespace mmx

extern "C" {

int mmx_cold_store_reset_fault_set(int32_t countdown) {
    g_reset_fault_countdown = countdown < 0 ? -1 : countdown;
    return MMX_OK;
}

int mmx_cold_store_fault_set(const mmx_io_fault* cfg) {
    if (!cfg) {
        g_fault = FaultRuntime{};
        return MMX_OK;
    }
    if (cfg->op != MMX_IO_FAULT_OP_PREAD &&
        cfg->op != MMX_IO_FAULT_OP_PWRITE &&
        cfg->op != MMX_IO_FAULT_OP_FTRUNCATE)
        return MMX_E_INVALID;
    if (cfg->mode < MMX_IO_FAULT_MODE_ERROR ||
        cfg->mode > MMX_IO_FAULT_MODE_SHORT_SET_CANCEL)
        return MMX_E_INVALID;
    if (cfg->err_no < 0) return MMX_E_INVALID;
    g_fault = FaultRuntime{};
    g_fault.enabled = true;
    g_fault.cfg = *cfg;
    return MMX_OK;
}

int mmx_cold_store_create(const char* path, void* budget_ptr,
                          const mmx_cold_store_config* cfg,
                          mmx_cold_store** out, int* err) {
    if (err) *err = MMX_E_INVALID;
    if (out) *out = nullptr;
    if (!path || !*path || !budget_ptr || !cfg || !out) return MMX_E_INVALID;
    if (cfg->flags != 0 || cfg->reserved != 0) return MMX_E_INVALID;
    uint64_t meta = 0, scratch = 0;
    int rc = compute_layout(cfg->max_blocks, cfg->block_tokens, &meta, &scratch);
    if (rc != MMX_OK) { if (err) *err = rc; return rc; }
    auto* budget = static_cast<mmx::MemoryBudget*>(budget_ptr);

    const int fd = ::open(path, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
    if (fd < 0) {
        rc = (errno == EEXIST) ? MMX_E_STATE : MMX_E_IO;
        if (err) *err = rc;
        return rc;
    }
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        const int e = errno;
        ::close(fd);
        rc = (e == EWOULDBLOCK || e == EAGAIN) ? MMX_E_BUSY : MMX_E_IO;
        if (err) *err = rc;
        return rc;
    }
    StoreGuard guard;
    guard.p = new (std::nothrow) mmx_cold_store();
    if (!guard.p) {
        ::close(fd);
        ::unlink(path);
        if (err) *err = MMX_E_BUDGET;
        return MMX_E_BUDGET;
    }
    mmx_cold_store* s = guard.p;
    s->budget = budget;
    s->fd = fd;
    s->block_tokens = cfg->block_tokens;
    s->max_blocks = cfg->max_blocks;
    s->meta_bytes = meta;
    s->scratch_bytes = scratch;
    rc = allocate_store_buffers(s);
    if (rc != MMX_OK) {
        destroy_store(guard.release());
        ::unlink(path);
        if (err) *err = rc;
        return rc;
    }
    encode_superblock(s->aux_buf, s->block_tokens);
    size_t written = 0;
    rc = store_pwrite(s, s->aux_buf, kHeaderBytes, 0, nullptr, &written);
    if (rc != MMX_OK || written != kHeaderBytes) {
        guard.p = s;
        destroy_store(guard.release());
        ::unlink(path);
        if (err) *err = (rc != MMX_OK) ? rc : MMX_E_IO;
        return (rc != MMX_OK) ? rc : MMX_E_IO;
    }
    s->append_off = kHeaderBytes;
    s->next_record_id = 1;
    *out = guard.release();
    if (err) *err = MMX_OK;
    return MMX_OK;
}

int mmx_cold_store_open(const char* path, void* budget_ptr, uint32_t max_blocks,
                        mmx_cold_store** out, int* err) {
    if (err) *err = MMX_E_INVALID;
    if (out) *out = nullptr;
    if (!path || !*path || !budget_ptr || !out) return MMX_E_INVALID;
    if (max_blocks == 0 || max_blocks > MMX_COLD_STORE_MAX_BLOCKS)
        return MMX_E_INVALID;
    auto* budget = static_cast<mmx::MemoryBudget*>(budget_ptr);

    const int fd = ::open(path, O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        int rc = MMX_E_IO;
        if (err) *err = rc;
        return rc;
    }
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        const int e = errno;
        ::close(fd);
        int rc = (e == EWOULDBLOCK || e == EAGAIN) ? MMX_E_BUSY : MMX_E_IO;
        if (err) *err = rc;
        return rc;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        if (err) *err = MMX_E_IO;
        return MMX_E_IO;
    }
    if (st.st_size < static_cast<off_t>(kHeaderBytes)) {
        ::close(fd);
        if (err) *err = MMX_E_INVALID;
        return MMX_E_INVALID;
    }
    const uint64_t file_size = uint64_t(st.st_size);
    uint8_t sb[kHeaderBytes];
    int rc = sys_pread_exact(fd, sb, sizeof(sb), 0);
    if (rc != MMX_OK) {
        ::close(fd);
        if (err) *err = rc;
        return rc;
    }
    uint32_t block_tokens = 0;
    rc = validate_superblock(sb, &block_tokens);
    if (rc != MMX_OK) {
        ::close(fd);
        if (err) *err = rc;
        return rc;
    }
    uint64_t meta = 0, scratch = 0;
    rc = compute_layout(max_blocks, block_tokens, &meta, &scratch);
    if (rc != MMX_OK) {
        ::close(fd);
        if (err) *err = rc;
        return rc;
    }
    StoreGuard guard;
    guard.p = new (std::nothrow) mmx_cold_store();
    if (!guard.p) {
        ::close(fd);
        if (err) *err = MMX_E_BUDGET;
        return MMX_E_BUDGET;
    }
    mmx_cold_store* s = guard.p;
    s->budget = budget;
    s->fd = fd;
    s->block_tokens = block_tokens;
    s->max_blocks = max_blocks;
    s->meta_bytes = meta;
    s->scratch_bytes = scratch;
    rc = allocate_store_buffers(s);
    if (rc != MMX_OK) {
        destroy_store(guard.release());
        if (err) *err = rc;
        return rc;
    }
    s->append_off = file_size;
    MarkerInfo info;
    bool found = false;
    rc = find_latest_marker(s, file_size, &info, &found);
    if (rc == MMX_OK && found) rc = load_marker(s, file_size, info);
    if (rc != MMX_OK) {
        destroy_store(guard.release());
        if (err) *err = rc;
        return rc;
    }
    *out = guard.release();
    if (err) *err = MMX_OK;
    return MMX_OK;
}

int mmx_cold_store_close(mmx_cold_store* store) {
    if (!store) return MMX_E_INVALID;
    const int fd = store->fd;
    int rc = MMX_OK;
    if (fd >= 0) {
        if (::close(fd) != 0) rc = MMX_E_IO;
        store->fd = -1;
    }
    delete[] store->io_buf;
    delete[] store->aux_buf;
    delete[] store->committed;
    delete[] store->pending;
    store->meta_hold.reset();
    store->scratch_hold.reset();
    delete store;
    return rc;
}

int mmx_cold_store_begin_tx(mmx_cold_store* store) {
    if (!store) return MMX_E_INVALID;
    if (store->tx_active) return MMX_E_STATE;
    store->pending_count = 0;
    store->tx_active = true;
    return MMX_OK;
}

int mmx_cold_store_rollback_tx(mmx_cold_store* store) {
    if (!store) return MMX_E_INVALID;
    if (!store->tx_active) return MMX_E_STATE;
    store->pending_count = 0;
    store->tx_active = false;
    return MMX_OK;
}

int mmx_cold_store_append_block(mmx_cold_store* store, uint32_t layer,
                                uint64_t start_token, uint32_t token_count,
                                const int8_t* k_codes, const int8_t* v_codes,
                                const float* k_scales, const float* v_scales,
                                const int32_t* cancel) {
    if (!store || !k_codes || !v_codes || !k_scales || !v_scales)
        return MMX_E_INVALID;
    if (layer >= kLayers) return MMX_E_INVALID;
    if (token_count == 0 || token_count > store->block_tokens)
        return MMX_E_RANGE;
    if (start_token > std::numeric_limits<uint64_t>::max() - token_count)
        return MMX_E_RANGE;
    if (!store->tx_active) return MMX_E_STATE;
    if (mmx::cancel_requested(cancel)) return MMX_E_CANCELLED;
    if (uint64_t(store->committed_count) + store->pending_count >=
        store->max_blocks)
        return MMX_E_RANGE;
    for (uint32_t i = 0; i < store->committed_count; ++i) {
        const ColdDesc& d = store->committed[i];
        if (d.layer == layer &&
            ranges_overlap(d.start_token, d.token_count, start_token,
                           token_count))
            return MMX_E_STATE;
    }
    for (uint32_t i = 0; i < store->pending_count; ++i) {
        const ColdDesc& d = store->pending[i];
        if (d.layer == layer &&
            ranges_overlap(d.start_token, d.token_count, start_token,
                           token_count))
            return MMX_E_STATE;
    }
    const uint64_t count = token_count;
    const uint64_t kcodes_bytes = count * kWidth;
    const uint64_t payload_bytes = count * kPayloadBytesPerToken;
    const uint64_t record_length = kRecordHeaderBytes + payload_bytes;
    if (record_length > store->record_max_bytes ||
        record_length > store->io_buf_bytes)
        return MMX_E_RANGE;

    uint8_t* buf = store->io_buf;
    encode_record_header(buf, layer, start_token, count, store->next_record_id,
                         record_length, 0);
    uint8_t* p = buf + kRecordHeaderBytes;
    std::memcpy(p, k_codes, size_t(kcodes_bytes));
    p += kcodes_bytes;
    std::memcpy(p, v_codes, size_t(kcodes_bytes));
    p += kcodes_bytes;
    for (uint64_t i = 0; i < count; ++i) {
        put_f32(p, k_scales[i * 2 + 0]);
        put_f32(p + 4, k_scales[i * 2 + 1]);
        p += 8;
    }
    for (uint64_t i = 0; i < count; ++i) {
        put_f32(p, v_scales[i * 2 + 0]);
        put_f32(p + 4, v_scales[i * 2 + 1]);
        p += 8;
    }
    const uint64_t t_crc = mmx::now_ns();
    uint64_t crc_state = crc64_update(kCrcInit, buf, kRecordHeaderBytes);
    crc_state = crc64_update(crc_state, buf + kRecordHeaderBytes,
                             size_t(payload_bytes));
    const uint64_t checksum = crc64_final(crc_state);
    store->checksum_ns += mmx::now_ns() - t_crc;
    put_u64(buf + 128, checksum);
    if (mmx::cancel_requested(cancel)) return MMX_E_CANCELLED;

    const uint64_t rec_off = store->append_off;
    size_t written = 0;
    int rc = store_pwrite(store, buf, size_t(record_length), rec_off, cancel,
                          &written);
    if (rc != MMX_OK) {
        if (written > 0) store->append_off = rec_off + record_length;
        return rc;
    }
    store->append_off = rec_off + record_length;
    ColdDesc d{};
    d.record_offset = rec_off;
    d.record_length = record_length;
    d.record_id = store->next_record_id;
    d.payload_bytes = payload_bytes;
    d.checksum = checksum;
    d.start_token = start_token;
    d.token_count = token_count;
    d.layer = layer;
    d.reserved = 0;
    store->pending[store->pending_count++] = d;
    ++store->next_record_id;
    return MMX_OK;
}

int mmx_cold_store_commit_tx(mmx_cold_store* store) {
    if (!store) return MMX_E_INVALID;
    if (!store->tx_active) return MMX_E_STATE;
    if (store->pending_count == 0) {
        store->tx_active = false;
        return MMX_OK;
    }
    const uint32_t total = store->committed_count + store->pending_count;
    if (total > store->max_blocks) return MMX_E_RANGE;
    uint64_t new_end = store->committed_token_end;
    for (uint32_t i = 0; i < store->pending_count; ++i) {
        const uint64_t e = store->pending[i].start_token +
                           store->pending[i].token_count;
        if (e > new_end) new_end = e;
    }
    const uint64_t generation = store->generation + 1;
    const uint64_t desc_bytes = uint64_t(total) * kDescriptorBytes;
    const uint64_t marker_len = kMarkerHeaderBytes + desc_bytes;
    const uint64_t marker_off = store->append_off;

    uint8_t header[kMarkerHeaderBytes];
    encode_marker_header(header, generation, new_end, total,
                         store->last_marker_offset, 0);
    const uint64_t t_crc = mmx::now_ns();
    uint64_t crc_state = crc64_update(kCrcInit, header, kMarkerHeaderBytes);
    uint8_t desc_buf[kDescriptorBytes];
    for (uint32_t i = 0; i < total; ++i) {
        const ColdDesc& d = (i < store->committed_count)
                                ? store->committed[i]
                                : store->pending[i - store->committed_count];
        encode_descriptor(desc_buf, d);
        crc_state = crc64_update(crc_state, desc_buf, kDescriptorBytes);
    }
    const uint64_t checksum = crc64_final(crc_state);
    store->checksum_ns += mmx::now_ns() - t_crc;
    put_u64(header + 56, checksum);

    size_t written_total = 0;
    int rc = MMX_OK;
    auto write_chunk = [&](const uint8_t* data, size_t len, uint64_t off) {
        size_t w = 0;
        int r = store_pwrite(store, data, len, off, nullptr, &w);
        written_total += w;
        return r;
    };
    rc = write_chunk(header, kMarkerHeaderBytes, marker_off);
    if (rc == MMX_OK) {
        uint8_t batch[kDescriptorBytes * 64];
        uint32_t batch_count = 0;
        uint64_t cursor = marker_off + kMarkerHeaderBytes;
        for (uint32_t i = 0; i < total && rc == MMX_OK; ++i) {
            const ColdDesc& d = (i < store->committed_count)
                                    ? store->committed[i]
                                    : store->pending[i - store->committed_count];
            encode_descriptor(batch + size_t(batch_count) * kDescriptorBytes, d);
            ++batch_count;
            if (batch_count == 64 || i + 1 == total) {
                const size_t bytes = size_t(batch_count) * kDescriptorBytes;
                rc = write_chunk(batch, bytes, cursor);
                cursor += bytes;
                batch_count = 0;
            }
        }
    }
    if (rc != MMX_OK) {
        if (written_total > 0) store->append_off = marker_off + marker_len;
        return rc;
    }
    for (uint32_t i = 0; i < store->pending_count; ++i)
        store->committed[store->committed_count + i] = store->pending[i];
    store->committed_count = total;
    store->pending_count = 0;
    store->committed_token_end = new_end;
    store->generation = generation;
    store->last_marker_offset = marker_off;
    store->append_off = marker_off + marker_len;
    store->marker_bytes_committed += marker_len;
    store->tx_active = false;
    return MMX_OK;
}

int mmx_cold_store_read_block(mmx_cold_store* store, uint32_t layer,
                              uint64_t start_token, uint32_t token_count,
                              int8_t* k_codes, size_t k_codes_bytes,
                              int8_t* v_codes, size_t v_codes_bytes,
                              float* k_scales, size_t k_scales_bytes,
                              float* v_scales, size_t v_scales_bytes) {
    if (!store || !k_codes || !v_codes || !k_scales || !v_scales)
        return MMX_E_INVALID;
    if (layer >= kLayers) return MMX_E_INVALID;
    if (token_count == 0 || token_count > store->block_tokens)
        return MMX_E_RANGE;
    if (start_token > std::numeric_limits<uint64_t>::max() - token_count)
        return MMX_E_RANGE;
    const size_t exp_codes = size_t(token_count) * size_t(kWidth);
    const size_t exp_scales = size_t(token_count) * 2 * sizeof(float);
    if (k_codes_bytes != exp_codes || v_codes_bytes != exp_codes ||
        k_scales_bytes != exp_scales || v_scales_bytes != exp_scales)
        return MMX_E_INVALID;

    const ColdDesc* found = nullptr;
    for (uint32_t i = 0; i < store->committed_count; ++i) {
        const ColdDesc& d = store->committed[i];
        if (d.layer == layer && d.start_token == start_token &&
            d.token_count == token_count) {
            found = &d;
            break;
        }
    }
    if (!found) return MMX_E_STATE;
    const ColdDesc desc = *found;
    const uint64_t expected_payload =
        uint64_t(token_count) * kPayloadBytesPerToken;
    const uint64_t expected_len = kRecordHeaderBytes + expected_payload;
    if (desc.payload_bytes != expected_payload ||
        desc.record_length != expected_len ||
        desc.record_length > store->record_max_bytes)
        return MMX_E_INVALID;
    int rc = store_pread(store, store->io_buf, size_t(desc.record_length),
                         desc.record_offset);
    if (rc != MMX_OK) return rc;
    const uint8_t* b = store->io_buf;
    if (std::memcmp(b, kRecordMagic, 8) != 0) return MMX_E_INVALID;
    if (get_u32(b + 8) != kRecordHeaderBytes) return MMX_E_INVALID;
    if (get_u32(b + 12) != kFormatVersion) return MMX_E_INVALID;
    if (get_u32(b + 16) != kRecordKindBlock) return MMX_E_INVALID;
    if (get_u32(b + 20) != layer) return MMX_E_INVALID;
    if (get_u32(b + 24) != kBackendInt8) return MMX_E_INVALID;
    if (get_u32(b + 28) != kQuantInt8PerHead) return MMX_E_INVALID;
    if (get_u64(b + 32) != start_token) return MMX_E_INVALID;
    if (get_u64(b + 40) != token_count) return MMX_E_INVALID;
    if (get_u32(b + 48) != kWidth || get_u32(b + 52) != kWidth)
        return MMX_E_INVALID;
    if (get_u32(b + 56) != kHeads || get_u32(b + 60) != kHeadDim)
        return MMX_E_INVALID;
    if (get_u32(b + 64) != 4u || get_u32(b + 68) != kScaleEncodingF32Le)
        return MMX_E_INVALID;
    if (get_u64(b + 72) != uint64_t(token_count) * kWidth ||
        get_u64(b + 80) != uint64_t(token_count) * kWidth)
        return MMX_E_INVALID;
    if (get_u64(b + 88) != uint64_t(token_count) * 2 * sizeof(float) ||
        get_u64(b + 96) != uint64_t(token_count) * 2 * sizeof(float))
        return MMX_E_INVALID;
    if (get_u64(b + 104) != expected_payload) return MMX_E_INVALID;
    if (get_u64(b + 112) != desc.record_id) return MMX_E_INVALID;
    if (get_u64(b + 120) != desc.record_length) return MMX_E_INVALID;
    if (get_u64(b + 136) != 0) return MMX_E_INVALID;
    const uint64_t stored_checksum = get_u64(b + 128);
    uint8_t header_zero[kRecordHeaderBytes];
    std::memcpy(header_zero, b, kRecordHeaderBytes);
    put_u64(header_zero + 128, 0);
    const uint64_t t_crc = mmx::now_ns();
    uint64_t crc_state = crc64_update(kCrcInit, header_zero, kRecordHeaderBytes);
    crc_state = crc64_update(crc_state, b + kRecordHeaderBytes,
                             size_t(expected_payload));
    const uint64_t calc = crc64_final(crc_state);
    store->checksum_ns += mmx::now_ns() - t_crc;
    if (calc != stored_checksum || stored_checksum != desc.checksum)
        return MMX_E_INVALID;

    const uint8_t* p = b + kRecordHeaderBytes;
    std::memcpy(k_codes, p, exp_codes);
    p += exp_codes;
    std::memcpy(v_codes, p, exp_codes);
    p += exp_codes;
    for (uint32_t i = 0; i < token_count; ++i) {
        k_scales[i * 2 + 0] = get_f32(p);
        k_scales[i * 2 + 1] = get_f32(p + 4);
        p += 8;
    }
    for (uint32_t i = 0; i < token_count; ++i) {
        v_scales[i * 2 + 0] = get_f32(p);
        v_scales[i * 2 + 1] = get_f32(p + 4);
        p += 8;
    }
    return MMX_OK;
}

int mmx_cold_store_inspect(const mmx_cold_store* cstore,
                           mmx_cold_store_info* out) {
    if (!cstore || !out) return MMX_E_INVALID;
    mmx_cold_store* s = const_cast<mmx_cold_store*>(cstore);
    struct stat st{};
    if (::fstat(s->fd, &st) != 0) return MMX_E_IO;
    std::memset(out, 0, sizeof(*out));
    out->committed_token_end = s->committed_token_end;
    out->file_bytes = uint64_t(st.st_size);
    out->scratch_bytes = s->scratch_bytes;
    out->metadata_bytes = s->meta_bytes;
    uint64_t recbytes = 0;
    for (uint32_t i = 0; i < s->committed_count; ++i)
        recbytes += s->committed[i].record_length;
    out->committed_record_bytes = recbytes;
    out->generation = s->generation;
    out->bytes_written = s->bytes_written;
    out->bytes_read = s->bytes_read;
    out->checksum_ns = s->checksum_ns;
    out->io_ns = s->io_ns;
    out->write_calls = s->write_calls;
    out->read_calls = s->read_calls;
    out->format_version = kFormatVersion;
    out->block_tokens = s->block_tokens;
    out->layers = uint32_t(kLayers);
    out->heads = uint32_t(kHeads);
    out->head_dim = uint32_t(kHeadDim);
    out->width = uint32_t(kWidth);
    out->max_blocks = s->max_blocks;
    out->committed_blocks = s->committed_count;
    out->pending_blocks = s->pending_count;
    out->tx_active = s->tx_active ? 1u : 0u;
    return MMX_OK;
}

int mmx_cold_store_count_blocks(const mmx_cold_store* store, uint32_t layer,
                                uint32_t* out_count) {
    if (!store || !out_count) return MMX_E_INVALID;
    *out_count = 0;
    if (layer != MMX_COLD_STORE_LAYER_ALL && layer >= kLayers)
        return MMX_E_INVALID;
    int rc = validate_committed_metadata(store, layer, nullptr);
    if (rc != MMX_OK) return rc;
    uint32_t n = 0;
    for (uint32_t i = 0; i < store->committed_count; ++i) {
        if (layer == MMX_COLD_STORE_LAYER_ALL ||
            store->committed[i].layer == layer)
            ++n;
    }
    *out_count = n;
    return MMX_OK;
}

int mmx_cold_store_enumerate_blocks(const mmx_cold_store* store,
                                    uint32_t layer,
                                    mmx_cold_block_desc* out,
                                    uint32_t capacity,
                                    uint32_t* out_count,
                                    const int32_t* cancel) {
    if (!store || !out_count) return MMX_E_INVALID;
    *out_count = 0;
    if (layer != MMX_COLD_STORE_LAYER_ALL && layer >= kLayers)
        return MMX_E_INVALID;
    if (cancel && __atomic_load_n(cancel, __ATOMIC_ACQUIRE))
        return MMX_E_CANCELLED;
    int rc = validate_committed_metadata(store, layer, cancel);
    if (rc != MMX_OK) return rc;
    uint32_t n = 0;
    for (uint32_t i = 0; i < store->committed_count; ++i) {
        if (layer == MMX_COLD_STORE_LAYER_ALL ||
            store->committed[i].layer == layer)
            ++n;
    }
    if (!out) {
        *out_count = n;
        return MMX_OK;
    }
    if (capacity < n) {
        *out_count = n;
        return MMX_E_RANGE;
    }
    uint32_t k = 0;
    for (uint32_t i = 0; i < store->committed_count; ++i) {
        if ((i & 255u) == 0 && cancel && __atomic_load_n(cancel, __ATOMIC_ACQUIRE))
            return MMX_E_CANCELLED;
        const ColdDesc& d = store->committed[i];
        if (layer != MMX_COLD_STORE_LAYER_ALL && d.layer != layer) continue;
        out[k].start_token = d.start_token;
        out[k].record_offset = d.record_offset;
        out[k].record_length = d.record_length;
        out[k].record_id = d.record_id;
        out[k].checksum = d.checksum;
        out[k].token_count = d.token_count;
        out[k].layer = d.layer;
        ++k;
    }
    std::sort(out, out + n, [](const mmx_cold_block_desc& a,
                               const mmx_cold_block_desc& b) {
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.start_token < b.start_token;
    });
    // Post-sort adjacency check catches duplicates/overlap independent of
    // record order (defensive; metadata validation above already checked).
    for (uint32_t i = 1; i < n; ++i) {
        if (out[i - 1].layer == out[i].layer &&
            out[i - 1].start_token + out[i - 1].token_count >
                out[i].start_token)
            return MMX_E_INVALID;
    }
    *out_count = n;
    return MMX_OK;
}

} // extern "C"
