// MicroMaxxer v0.4 unified streaming matvec executor (MicroMaxxer-owned).
// Splits selected rows deterministically across 1..2 workers; every worker runs
// its own TileStream + batch RowKernel over its own fd and budget share.
// Supports F32/Q4_0/Q4_1 and 1..16 token positions per weight pass.
#include "mmx_engine.hpp"

#include <atomic>
#include <limits>
#include <mutex>
#include <thread>

namespace mmx {
namespace {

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

// Held at worker startup so every worker has acquired its kernel/stream budget
// reservations before any worker begins streaming. Keeps the peak observed by
// exact-fit budget tests deterministic instead of depending on thread overlap.
struct LaunchGate {
    std::atomic<uint32_t> arrived{0};
    uint32_t expected{0};
    std::atomic<bool> open{false};
};

struct WorkerCtx {
    const std::string* path{nullptr};
    uint64_t tensor_offset{0};
    uint64_t tensor_bytes{0};
    int type{0};
    uint64_t cols{0};
    uint64_t row_bytes{0};
    const float* x{nullptr};
    float* y_base{nullptr};
    uint64_t plane_rows{0};
    uint32_t n_positions{0};
    uint64_t row_start{0};
    uint64_t row_count{0};
    uint64_t range_base{0}; // byte offset within tensor payload for this worker
    uint64_t tile_size{0};
    uint32_t buffer_count{0};
    uint32_t index{0};
    const int32_t* cancel_flag{nullptr};
    MemoryBudget* budget{nullptr};
    std::atomic<bool>* abort{nullptr};
    LaunchGate* gate{nullptr};
    WorkerResult result;
};

// Registered stream pointers are cancelled under the registry lock; workers
// unregister before closing/freeing their stream, so cancel_all cannot race
// with destruction.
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

void worker_run(WorkerCtx& c, StreamRegistry& registry) {
    WorkerResult& r = c.result;
    if (c.row_count == 0) return;
    if (c.abort->load() || cancel_requested(c.cancel_flag)) {
        r.error = MMX_E_CANCELLED;
        c.abort->store(true);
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

    int err = MMX_OK;
    auto kernel = make_batch_row_kernel(c.type, c.cols, c.plane_rows, c.row_start,
                                        c.row_count, c.n_positions, c.x, c.y_base, &err);
    if (!kernel) {
        r.error = err != MMX_OK ? err : MMX_E_INVALID;
        c.abort->store(true);
        registry.cancel_all();
        return;
    }
    if (c.abort->load() || cancel_requested(c.cancel_flag)) {
        r.error = MMX_E_CANCELLED;
        c.abort->store(true);
        return;
    }

    StreamRange range{c.range_base, c.row_count * c.row_bytes,
                      c.tile_size, c.buffer_count};
    auto stream = TileStream::open(*c.path, c.tensor_offset, c.tensor_bytes, range,
                                   *c.budget, &err, c.cancel_flag);
    if (!stream) {
        r.error = err != MMX_OK ? err : MMX_E_IO;
        c.abort->store(true);
        registry.cancel_all();
        return;
    }
    registry.set(c.index, stream.get());
    if (c.gate) {
        LaunchGate& g = *c.gate;
        const uint32_t n = g.arrived.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (n >= g.expected) {
            g.open.store(true, std::memory_order_release);
        } else {
            while (!g.open.load(std::memory_order_acquire) &&
                   !c.abort->load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
    }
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

int fail_exec(mmx_exec_stats* out, int code, uint64_t wall_start) {
    if (out) {
        *out = mmx_exec_stats{};
        out->error = code;
        out->wall_ns = now_ns() - wall_start;
    }
    return code;
}

int run_matvec_core(const std::string& path, uint64_t tensor_offset, uint64_t tensor_bytes,
                    int type, uint64_t cols, uint64_t rows, const float* x, float* y,
                    uint32_t n_positions, uint64_t range_offset, uint64_t range_length,
                    uint64_t tile_size, uint32_t buffer_count, uint32_t workers,
                    const int32_t* cancel_flag, uint64_t row_bytes, bool full_plane_y,
                    MemoryBudget& budget, mmx_exec_stats* out_stats) {
    const uint64_t wall_start = now_ns();
    if (out_stats) *out_stats = mmx_exec_stats{};
    if (!x || !y || cols == 0 || rows == 0 || row_bytes == 0 ||
        n_positions < 1 || n_positions > kMaxPositions ||
        range_length == 0 || tile_size == 0 || buffer_count < 1 || buffer_count > 2 ||
        workers < 1 || workers > 2) {
        return fail_exec(out_stats, MMX_E_INVALID, wall_start);
    }
    if (cancel_flag &&
        (reinterpret_cast<uintptr_t>(cancel_flag) % alignof(int32_t)) != 0) {
        return fail_exec(out_stats, MMX_E_INVALID, wall_start);
    }
    if (rows > std::numeric_limits<uint64_t>::max() / row_bytes ||
        rows * row_bytes != tensor_bytes) {
        return fail_exec(out_stats, MMX_E_RANGE, wall_start);
    }
    if (tensor_offset > std::numeric_limits<uint64_t>::max() - tensor_bytes) {
        return fail_exec(out_stats, MMX_E_RANGE, wall_start);
    }
    if (range_offset % row_bytes != 0 || range_length % row_bytes != 0) {
        return fail_exec(out_stats, MMX_E_RANGE, wall_start);
    }
    if (range_offset > tensor_bytes || range_length > tensor_bytes - range_offset) {
        return fail_exec(out_stats, MMX_E_RANGE, wall_start);
    }
    const uint64_t rows_sel = range_length / row_bytes;
    if (rows_sel == 0) return fail_exec(out_stats, MMX_E_RANGE, wall_start);
    const uint64_t dest_row_base = full_plane_y ? range_offset / row_bytes : 0;
    const uint64_t plane_rows = full_plane_y ? rows : rows_sel;
    if (dest_row_base > plane_rows || rows_sel > plane_rows - dest_row_base) {
        return fail_exec(out_stats, MMX_E_RANGE, wall_start);
    }

    // Early total-budget check before spawning anything; category checks are
    // enforced atomically by reservations inside each stream/kernel.
    if (tile_size > std::numeric_limits<uint64_t>::max() / buffer_count) {
        return fail_exec(out_stats, MMX_E_BUDGET, wall_start);
    }
    const uint64_t per_stream_staging = tile_size * buffer_count;
    if (per_stream_staging > std::numeric_limits<uint64_t>::max() / workers) {
        return fail_exec(out_stats, MMX_E_BUDGET, wall_start);
    }
    const uint64_t staging_total = per_stream_staging * workers;
    const uint64_t per_worker_overhead = kSchedulerMetadataReserve + kKernelWorkspaceReserve;
    if (per_worker_overhead > std::numeric_limits<uint64_t>::max() / workers) {
        return fail_exec(out_stats, MMX_E_BUDGET, wall_start);
    }
    const uint64_t overhead = per_worker_overhead * workers;
    if (staging_total > std::numeric_limits<uint64_t>::max() - overhead ||
        staging_total + overhead > std::numeric_limits<uint64_t>::max() - 0x100000000ULL) {
        return fail_exec(out_stats, MMX_E_BUDGET, wall_start);
    }
    // Reject up front when the worst-case concurrent reservation cannot fit
    // the total limit, so no worker starts and no bytes are read. Without
    // this, rejection depends on whether workers overlap in time.
    if (staging_total + overhead > budget.total_limit()) {
        budget.note_rejected();
        return fail_exec(out_stats, MMX_E_BUDGET, wall_start);
    }

    const uint64_t base = rows_sel / workers;
    const uint64_t rem = rows_sel % workers;
    std::atomic<bool> abort{false};
    StreamRegistry registry;
    LaunchGate gate;
    WorkerCtx ctx[2];
    uint64_t next_row = 0;
    uint32_t active_workers = 0;
    for (uint32_t w = 0; w < workers; ++w) {
        const uint64_t count = base + (w < rem ? 1 : 0);
        if (count > 0) ++active_workers;
        WorkerCtx& c = ctx[w];
        c = WorkerCtx{};
        c.path = &path;
        c.tensor_offset = tensor_offset;
        c.tensor_bytes = tensor_bytes;
        c.type = type;
        c.cols = cols;
        c.row_bytes = row_bytes;
        c.x = x;
        c.y_base = y + dest_row_base;
        c.plane_rows = plane_rows;
        c.n_positions = n_positions;
        c.row_start = next_row;
        c.row_count = count;
        c.range_base = range_offset + next_row * row_bytes;
        c.tile_size = tile_size;
        c.buffer_count = buffer_count;
        c.index = w;
        c.cancel_flag = cancel_flag;
        c.budget = &budget;
        c.abort = &abort;
        c.gate = count > 0 ? &gate : nullptr;
        next_row += count;
    }
    gate.expected = active_workers;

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
    const int err = start_rc != MMX_OK
                        ? start_rc
                        : (first_non_cancel != MMX_OK ? first_non_cancel : first_any);

    mmx_exec_stats agg{};
    agg.wall_ns = now_ns() - wall_start;
    agg.workers = workers;
    agg.buffer_count = buffer_count;
    agg.tile_size = tile_size;
    for (uint32_t w = 0; w < workers; ++w) {
        const WorkerResult& r = ctx[w].result;
        agg.compute_ns += r.compute_ns;
        agg.io_wait_ns += r.io_wait_ns;
        agg.io_ns += r.io_ns;
        agg.backpressure_wait_ns += r.backpressure_ns;
        agg.tiles += r.tiles;
        agg.bytes_read += r.bytes;
        agg.rows_processed += r.rows * n_positions;
        agg.staging_slots_peak_sum += r.slots_peak;
        agg.staging_bytes_peak_sum += r.bytes_peak;
    }
    agg.error = err;
    if (out_stats) *out_stats = agg;
    return err;
}

} // namespace

int run_stream_matvec(const std::string& path, uint64_t tensor_offset, uint64_t tensor_bytes,
                      const mmx_stream_matvec_params& p, MemoryBudget& budget,
                      mmx_exec_stats* out_stats) {
    const uint64_t wall_start = now_ns();
    if (out_stats) *out_stats = mmx_exec_stats{};
    if (!p.x || !p.y || p.cols == 0 || p.rows == 0 || p.range_length == 0 ||
        p.tile_size == 0 || p.buffer_count < 1 || p.buffer_count > 2 ||
        p.workers < 1 || p.workers > 2) {
        return fail_exec(out_stats, MMX_E_INVALID, wall_start);
    }
    uint64_t row_bytes = 0;
    const int rc = kernel_row_bytes(p.type, p.cols, &row_bytes);
    if (rc != MMX_OK) return fail_exec(out_stats, rc, wall_start);
    return run_matvec_core(path, tensor_offset, tensor_bytes, p.type, p.cols, p.rows,
                           p.x, p.y, 1, p.range_offset, p.range_length, p.tile_size,
                           p.buffer_count, p.workers, nullptr, row_bytes, false,
                           budget, out_stats);
}

int run_stream_matvec_batch(const std::string& path, uint64_t tensor_offset,
                            uint64_t tensor_bytes, const mmx_stream_batch_params& p,
                            MemoryBudget& budget, mmx_exec_stats* out_stats) {
    const uint64_t wall_start = now_ns();
    if (out_stats) *out_stats = mmx_exec_stats{};
    if (!p.x || !p.y || p.cols == 0 || p.rows == 0 || p.n_positions < 1 ||
        p.n_positions > kMaxPositions || p.range_length == 0 || p.tile_size == 0 ||
        p.buffer_count < 1 || p.buffer_count > 2 || p.workers < 1 || p.workers > 2) {
        return fail_exec(out_stats, MMX_E_INVALID, wall_start);
    }
    uint64_t row_bytes = 0;
    const int rc = kernel_row_bytes_v04(p.type, p.cols, &row_bytes);
    if (rc != MMX_OK) return fail_exec(out_stats, rc, wall_start);
    return run_matvec_core(path, tensor_offset, tensor_bytes, p.type, p.cols, p.rows,
                           p.x, p.y, p.n_positions, p.range_offset, p.range_length,
                           p.tile_size, p.buffer_count, p.workers, p.cancel_flag,
                           row_bytes, true, budget, out_stats);
}

} // namespace mmx
