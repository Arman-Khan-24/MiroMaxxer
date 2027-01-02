// MicroMaxxer v0.4 native streaming engine (MicroMaxxer-owned).
#ifndef MMX_ENGINE_HPP
#define MMX_ENGINE_HPP

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "mmx_tensor.h"

namespace mmx {

enum Category : int {
    kStaging = MMX_BUDGET_STAGING,
    kReaderWorkspace = MMX_BUDGET_READER_WORKSPACE,
    kCache = MMX_BUDGET_CACHE,
    kSchedulerMetadata = MMX_BUDGET_SCHEDULER_METADATA,
    kKernelWorkspace = MMX_BUDGET_KERNEL_WORKSPACE,
    kActivations = MMX_BUDGET_ACTIVATIONS,
    kRecurrentConvState = MMX_BUDGET_RECURRENT_CONV_STATE,
    kAttentionKv = MMX_BUDGET_ATTENTION_KV,
    kHiddenIo = MMX_BUDGET_HIDDEN_IO,
};

constexpr int kBudgetCategoryCount = MMX_BUDGET_V04_CATEGORIES;
constexpr uint64_t kMaxPositions = 16; // batch matvec / block position cap

constexpr uint64_t kSchedulerMetadataReserve = 4096; // fixed bookkeeping reserve per stream
constexpr uint64_t kKernelWorkspaceReserve = 512;    // per-kernel carry + state reserve

// Monotonic clock in nanoseconds (steady_clock).
uint64_t now_ns();

// Atomic poll of an optional caller-owned aligned int32 cancel flag.
inline bool cancel_requested(const int32_t* flag) {
    return flag && __atomic_load_n(flag, __ATOMIC_ACQUIRE) != 0;
}

// Thread-safe budget accountant shared by streams and kernels.
// Snapshot extension for UAIM admission/inspection (additive, no layout or C
// ABI change): exposes the immutable configured limits alongside usage.
struct BudgetLimitsSnapshot {
    uint64_t total_limit{0};
    uint64_t category_limit[kBudgetCategoryCount]{};
    uint64_t current[kBudgetCategoryCount]{};
    uint64_t peak[kBudgetCategoryCount]{};
    uint64_t total_current{0};
    uint64_t total_peak{0};
    uint64_t rejected{0};
};

class MemoryBudget {
public:
    explicit MemoryBudget(const mmx_budget_config& cfg);
    explicit MemoryBudget(const mmx_budget_config_v04& cfg);
    int reserve(Category category, uint64_t bytes);
    int release(Category category, uint64_t bytes);
    uint64_t total_limit() const { return total_limit_; }
    void note_rejected();
    mmx_budget_stats stats() const;
    mmx_budget_stats_v04 stats_v04() const;
    // Consistent mutex-protected snapshot of limits + current/peak/rejected.
    BudgetLimitsSnapshot snapshot() const;

private:
    mutable std::mutex mutex_;
    uint64_t total_limit_{0};
    uint64_t category_limit_[kBudgetCategoryCount]{};
    uint64_t current_[kBudgetCategoryCount]{};
    uint64_t peak_[kBudgetCategoryCount]{};
    uint64_t total_current_{0};
    uint64_t total_peak_{0};
    uint64_t rejected_{0};
};

// Extended stats helper used by v0.4 / tests; always available on the same
// MemoryBudget object returned by either create path.
int reserve_category(MemoryBudget& budget, int category, uint64_t bytes);
int release_category(MemoryBudget& budget, int category, uint64_t bytes);

// RAII reservation that releases on destruction.
class BudgetHold {
public:
    BudgetHold() = default;
    BudgetHold(MemoryBudget* budget, Category category, uint64_t bytes) : budget_(budget), category_(category), bytes_(bytes) {}
    ~BudgetHold() { reset(); }
    BudgetHold(const BudgetHold&) = delete;
    BudgetHold& operator=(const BudgetHold&) = delete;
    BudgetHold(BudgetHold&& other) noexcept : budget_(other.budget_), category_(other.category_), bytes_(other.bytes_) {
        other.budget_ = nullptr;
        other.bytes_ = 0;
    }
    int acquire(MemoryBudget* budget, Category category, uint64_t bytes);
    void reset();
    uint64_t bytes() const { return bytes_; }

private:
    MemoryBudget* budget_{nullptr};
    Category category_{kStaging};
    uint64_t bytes_{0};
};

// Kernel interface: consumes streamed encoded bytes in order and writes
// completed row dot products to caller-owned y. No full-row decode buffer.
class RowKernel {
public:
    virtual ~RowKernel() = default;
    virtual int feed(const uint8_t* data, size_t len) = 0;
    virtual int finish() = 0;
    virtual uint64_t rows_done() const = 0;
};

struct KernelDescriptor {
    int gguf_type;
    const char* name;
    size_t block_elements;
    size_t type_size;
    bool native;
};

// Returns nullptr for unknown types. Only native descriptors return supported.
const KernelDescriptor* kernel_descriptor(int gguf_type);
int kernel_row_bytes(int gguf_type, uint64_t cols, uint64_t* out_row_bytes);
std::unique_ptr<RowKernel> make_row_kernel(int gguf_type, uint64_t cols, uint64_t rows,
                                           const float* x, float* y, int* err);

// v0.4: adds native Q4_1 and multi-position accumulation. x is [n_positions,
// cols], y is [n_positions, total_rows]; this worker writes rows
// [row_offset, row_offset + row_count) in every position.
int kernel_row_bytes_v04(int gguf_type, uint64_t cols, uint64_t* out_row_bytes);
std::unique_ptr<RowKernel> make_batch_row_kernel(int gguf_type, uint64_t cols,
                                                 uint64_t total_rows, uint64_t row_offset,
                                                 uint64_t row_count, uint32_t n_positions,
                                                 const float* x, float* y, int* err);

// Tile stream: two (or one) bounded staging buffers, async prefetch, in-order
// consumer leases, backpressure, cancellation, per-stream error codes.
struct StreamRange {
    uint64_t offset{0};
    uint64_t length{0};
    uint64_t tile_size{0};
    uint32_t buffer_count{2};
};

struct TileView {
    const uint8_t* data{nullptr};
    uint64_t size{0};
    uint64_t file_offset{0};
    uint64_t tile_index{0};
    uint64_t token{0};
};

class TileStream {
public:
    ~TileStream();
    TileStream(const TileStream&) = delete;
    TileStream& operator=(const TileStream&) = delete;

    // Returns nullptr and sets *err on failure; *err is MMX_OK when valid.
    static std::unique_ptr<TileStream> open(const std::string& path, uint64_t tensor_offset,
                                            uint64_t tensor_bytes, const StreamRange& range,
                                            MemoryBudget& budget, int* err,
                                            const int32_t* external_cancel = nullptr);
    int next(TileView* out);
    int release(uint64_t token);
    void cancel();
    int close();
    mmx_stream_stats stats() const;
    bool closed() const { return closed_; }

private:
    enum class SlotState : uint8_t { Free, Reading, Ready, Held };
    struct Slot {
        SlotState state{SlotState::Free};
        uint64_t file_offset{0};
        uint64_t length{0};
        uint64_t tile_index{0};
        uint64_t token{0};
        std::vector<uint8_t> storage;
    };

    TileStream() = default;
    void producer_main();
    int pread_exact(uint8_t* dst, size_t n, uint64_t file_offset);

    int fd_{-1};
    uint64_t file_size_{0};
    const int32_t* external_cancel_{nullptr};
    uint64_t tensor_offset_{0};
    uint64_t tensor_bytes_{0};
    uint64_t range_offset_{0};
    uint64_t range_length_{0};
    uint64_t tile_size_{0};
    uint64_t total_tiles_{0};
    uint32_t buffer_count_{0};
    int fadvise_mode_{0}; /* 0 none, 1 sequential, 2 willneed, 3 noreuse, 4 evict-after */

    MemoryBudget* budget_{nullptr};
    BudgetHold staging_hold_;
    BudgetHold metadata_hold_;
    uint64_t staging_bytes_reserved_{0};

    std::vector<Slot> slots_;
    std::thread producer_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    uint64_t next_index_{0};
    uint64_t token_counter_{0};
    int held_slot_{-1};
    uint64_t held_token_{0};
    bool producer_done_{false};
    bool failed_{false};
    bool cancelled_{false};
    bool stop_{false};
    bool closed_{false};
    int error_{MMX_OK};
    int close_status_{MMX_OK};

    std::atomic<bool> cancel_flag_{false};
    std::atomic<uint64_t> io_ns_{0};
    std::atomic<uint64_t> io_wait_ns_{0};
    std::atomic<uint64_t> backpressure_wait_ns_{0};
    uint64_t bytes_read_{0};
    uint64_t tiles_consumed_{0};
    uint64_t bytes_consumed_{0};
    uint64_t occupied_now_{0};
    uint64_t occupied_bytes_now_{0};
    uint64_t max_occupied_slots_{0};
    uint64_t max_occupied_bytes_{0};
};

// Unified streaming matvec execution across 1..2 workers on a shared budget.
int run_stream_matvec(const std::string& path, uint64_t tensor_offset, uint64_t tensor_bytes,
                      const mmx_stream_matvec_params& params, MemoryBudget& budget,
                      mmx_exec_stats* out_stats);
int run_stream_matvec_batch(const std::string& path, uint64_t tensor_offset, uint64_t tensor_bytes,
                            const mmx_stream_batch_params& params, MemoryBudget& budget,
                            mmx_exec_stats* out_stats);

// Block-0 executor implementation behind mmx_qwen35_block_run.
int run_qwen35_block(const mmx_qwen35_block_params& params,
                     const mmx_qwen35_inputs& inputs,
                     const mmx_qwen35_outputs& outputs,
                     const mmx_qwen35_trace* trace,
                     MemoryBudget& budget,
                     mmx_qwen35_block_stats* out_stats);

// Test-only fault hook helpers (defined in stream.cpp).
bool fault_take_producer_start();
bool fault_take_worker_start();
void fault_reset();

} // namespace mmx

#endif
