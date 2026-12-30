#ifndef MMX_TENSOR_H
#define MMX_TENSOR_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Opaque reader. One operation at a time; cancel may run concurrently.
 * Close only after operations finish. Buffers owned by caller except stream callback.
 * Budget: 1..16 MiB; read/stream workspace bounded. Callbacks must not retain pointers.
 * Controllers own global memory accounting, scheduling and output allocation.
 * Return 0 success, negative failure; no exceptions cross ABI. */
void* mmx_reader_open(const char*, size_t);
void mmx_reader_close(void*);
void mmx_reader_cancel(void*);
int mmx_reader_read(void*, uint64_t, void*, size_t);
int mmx_reader_stream(void*, uint64_t, uint64_t, int (*)(const void*,size_t,void*), void*);
int mmx_decode(int,const void*,float*,size_t);
int mmx_matvec(void*,uint64_t,int,size_t,size_t,const float*,float*);

/* ---------------------------------------------------------------------------
 * v0.3 unified tensor streaming C ABI (MicroMaxxer-owned implementation).
 * Preserves all v0.2 symbols above. All new functions return 0 on success,
 * positive non-error status where documented (stream end = 1), or negative
 * MMX_E_* codes. No exceptions cross this boundary.
 * ------------------------------------------------------------------------- */

#define MMX_OK 0
#define MMX_E_INVALID (-1)
#define MMX_E_RANGE (-2)
#define MMX_E_BUDGET (-3)
#define MMX_E_IO (-4)
#define MMX_E_EOF (-5)
#define MMX_E_CANCELLED (-6)
#define MMX_E_BAD_LEASE (-7)
#define MMX_E_THREAD (-8)
#define MMX_E_UNSUPPORTED (-9)
#define MMX_E_SHORT (-10)
#define MMX_E_BUSY (-11)

#define MMX_BUDGET_CATEGORIES 5
/* Categories in order: staging, reader workspace, cache, scheduler metadata,
 * kernel workspace. */
enum {
    MMX_BUDGET_STAGING = 0,
    MMX_BUDGET_READER_WORKSPACE = 1,
    MMX_BUDGET_CACHE = 2,
    MMX_BUDGET_SCHEDULER_METADATA = 3,
    MMX_BUDGET_KERNEL_WORKSPACE = 4
};

typedef struct {
    uint64_t total_limit;
    uint64_t category_limit[MMX_BUDGET_CATEGORIES];
} mmx_budget_config;

typedef struct {
    uint64_t current[MMX_BUDGET_CATEGORIES];
    uint64_t peak[MMX_BUDGET_CATEGORIES];
    uint64_t total_current;
    uint64_t total_peak;
    uint64_t total_limit;
    uint64_t rejected_reservations;
} mmx_budget_stats;

/* Resident-accounting object. Thread-safe. Destroy only after all users closed. */
void* mmx_budget_create(const mmx_budget_config*);
void mmx_budget_destroy(void*);
int mmx_budget_reserve(void*, int category, uint64_t bytes);
int mmx_budget_release(void*, int category, uint64_t bytes);
int mmx_budget_get_stats(const void*, mmx_budget_stats*);

/* Bounded tile stream over one tensor payload byte range. Two staging buffers
 * max; deterministic tile order; prefetch while active tile is held. */
typedef struct {
    uint64_t offset;       /* byte offset within tensor payload */
    uint64_t length;       /* requested range length, > 0 */
    uint64_t tile_size;    /* bytes per tile, > 0 */
    uint32_t buffer_count; /* 1 or 2 staging buffers */
} mmx_stream_range;

typedef struct {
    const uint8_t* data;   /* valid only while this lease is held */
    uint64_t size;
    uint64_t file_offset;  /* absolute file offset */
    uint64_t tile_index;
    uint64_t token;        /* pass to mmx_stream_release */
} mmx_tile_view;

typedef struct {
    uint64_t tiles_total;
    uint64_t tiles_consumed;
    uint64_t bytes_total;
    uint64_t bytes_consumed;
    uint64_t io_ns;                 /* producer pread time */
    uint64_t io_wait_ns;            /* consumer blocked waiting for tile */
    uint64_t backpressure_wait_ns;  /* producer blocked waiting for free slot */
    uint64_t tile_size;
    uint32_t buffer_count;
    uint32_t max_occupied_slots;
    uint64_t max_occupied_bytes;
    int error;
} mmx_stream_stats;

/* mmx_stream_open validates tensor/range against the file and the budget.
 * range.offset/length are relative to tensor_offset (absolute file base).
 * Returns null on failure; no fd/thread/budget leak on error. */
void* mmx_stream_open(const char* path, uint64_t tensor_offset, uint64_t tensor_bytes,
                      const mmx_stream_range* range, void* budget);
/* 0 = tile acquired, 1 = end of stream, negative = error/cancelled. One lease
 * at a time per stream; calling while a lease is held returns MMX_E_BUSY. */
int mmx_stream_next(void* stream, mmx_tile_view* out);
/* Validates token of the held lease; releases buffer for reuse. */
int mmx_stream_release(void* stream, uint64_t token);
void mmx_stream_cancel(void* stream);
/* Joins producer, closes fd, releases budget, frees handle. Returns first
 * stream error (0 if none). Returns MMX_E_BUSY without freeing if a lease is held. */
int mmx_stream_close(void* stream);
int mmx_stream_get_stats(const void* stream, mmx_stream_stats* out);

/* Unified streaming matvec over a row-aligned byte range of a 2D tensor.
 * Supports GGUF types F32 (0) and Q4_0 (2) only; other types return
 * MMX_E_UNSUPPORTED without reading the file. Worker ranges are contiguous
 * and deterministic; each worker owns its own stream/buffers on the shared
 * budget. Range must be a multiple of the encoded row size; y receives
 * range_length/row_bytes results. */
typedef struct {
    int type;
    uint64_t cols;          /* elements per row (GGUF dims[0]) */
    uint64_t rows;          /* tensor rows (GGUF dims[1]) */
    const float* x;         /* cols floats, caller-owned */
    float* y;               /* selected rows, caller-owned */
    uint64_t range_offset;  /* bytes within tensor payload, row aligned */
    uint64_t range_length;  /* bytes, whole rows, > 0 */
    uint64_t tile_size;
    uint32_t buffer_count;  /* 1 or 2 per worker */
    uint32_t workers;       /* 1 or 2 */
} mmx_stream_matvec_params;

typedef struct {
    uint64_t wall_ns;
    uint64_t compute_ns;              /* sum of kernel feed time across workers */
    uint64_t io_wait_ns;              /* sum of consumer tile waits */
    uint64_t io_ns;                   /* sum of producer pread time */
    uint64_t backpressure_wait_ns;    /* sum of producer free-slot waits */
    uint64_t tiles;
    uint64_t bytes_read;
    uint64_t rows_processed;
    uint64_t tile_size;
    uint32_t workers;
    uint32_t buffer_count;
    uint32_t staging_slots_peak_sum;  /* sum of per-stream peak occupied slots */
    uint64_t staging_bytes_peak_sum;
    int error;
} mmx_exec_stats;

int mmx_stream_matvec(const char* path, uint64_t tensor_offset, uint64_t tensor_bytes,
                      void* budget, const mmx_stream_matvec_params* params,
                      mmx_exec_stats* out_stats);

/* Kernel capability query. type is a GGUF tensor type id. */
int mmx_kernel_supported(int type);
int mmx_kernel_row_bytes(int type, uint64_t cols, uint64_t* out_row_bytes);

/* Process-global test fault injection. Reset to zero in production use.
 * I/O modes: 1=short reads, 2=EINTR, 3=EIO, 4=EOF, 5=delay (delay_us per
 * affected pread call). count < 0 means unlimited. Thread kinds: 1=stream
 * producer, 2=executor worker; each fails the next <count> starts. */
void mmx_fault_reset(void);
void mmx_fault_set_io(int mode, int count, int delay_us);
void mmx_fault_set_thread_fail(int kind, int count);

/* ---------------------------------------------------------------------------
 * v0.4 native Qwen3.5 block-0 executor (MicroMaxxer-owned).
 * All v0.2/v0.3 symbols above keep their original semantics: legacy
 * mmx_kernel_supported/mmx_stream_matvec remain F32/Q4_0-only. The v0.4
 * registry and batch reactive path add native Q4_1 and multi-position input.
 * ------------------------------------------------------------------------- */

#define MMX_BUDGET_V04_CATEGORIES 9
/* Categories 0..4 match the legacy enum above; categories 5..8 extend it. */
enum {
    MMX_BUDGET_ACTIVATIONS = 5,
    MMX_BUDGET_RECURRENT_CONV_STATE = 6,
    MMX_BUDGET_ATTENTION_KV = 7,
    MMX_BUDGET_HIDDEN_IO = 8
};

typedef struct {
    uint64_t total_limit;
    uint64_t category_limit[MMX_BUDGET_V04_CATEGORIES];
} mmx_budget_config_v04;

typedef struct {
    uint64_t current[MMX_BUDGET_V04_CATEGORIES];
    uint64_t peak[MMX_BUDGET_V04_CATEGORIES];
    uint64_t total_current;
    uint64_t total_peak;
    uint64_t total_limit;
    uint64_t rejected_reservations;
} mmx_budget_stats_v04;

/* Same opaque object as mmx_budget_create; 9-category limit validation. */
void* mmx_budget_v04_create(const mmx_budget_config_v04*);
int mmx_budget_v04_reserve(void*, int category, uint64_t bytes);
int mmx_budget_v04_release(void*, int category, uint64_t bytes);
int mmx_budget_v04_get_stats(const void*, mmx_budget_stats_v04*);
/* Also works on a legacy budget object (extra category limits defaulted to
 * total_limit by mmx_budget_create). */
int mmx_budget_get_stats_v04(const void*, mmx_budget_stats_v04*);

/* v0.4 native kernel registry: F32 (0), Q4_0 (2), Q4_1 (3). */
int mmx_kernel_supported_v04(int type);
int mmx_kernel_row_bytes_v04(int type, uint64_t cols, uint64_t* out_row_bytes);

/* Multi-position streamed matvec over a full tensor payload (or row-aligned
 * subset). x is [n_positions, cols] token-major; y is [n_positions, rows]
 * token-major. Only the selected row range [range_offset/row_bytes,
 * +range_length/row_bytes) is written in each position's row; other rows are
 * untouched. n_positions is 1..16; buffer_count 1..2; workers 1..2;
 * cancel_flag is an optional aligned int32 polled atomically (nonzero=abort). */
typedef struct {
    int type;
    uint64_t cols;
    uint64_t rows;
    const float* x;
    float* y;
    uint32_t n_positions;
    uint64_t range_offset;
    uint64_t range_length;
    uint64_t tile_size;
    uint32_t buffer_count;
    uint32_t workers;
    const int32_t* cancel_flag;
} mmx_stream_batch_params;

int mmx_stream_matvec_batch(const char* path, uint64_t tensor_offset, uint64_t tensor_bytes,
                            void* budget, const mmx_stream_batch_params* params,
                            mmx_exec_stats* out_stats);

/* Qwen3.5 2B block-0 tensor schema. Descriptors are ordered by this enum. */
#define MMX_QWEN35_TENSOR_COUNT 14
enum {
    MMX_Q35_T_ATTN_NORM = 0,
    MMX_Q35_T_ATTN_QKV = 1,
    MMX_Q35_T_ATTN_GATE = 2,
    MMX_Q35_T_SSM_BETA = 3,
    MMX_Q35_T_SSM_ALPHA = 4,
    MMX_Q35_T_SSM_CONV1D = 5,
    MMX_Q35_T_SSM_DT = 6,
    MMX_Q35_T_SSM_A = 7,
    MMX_Q35_T_SSM_NORM = 8,
    MMX_Q35_T_SSM_OUT = 9,
    MMX_Q35_T_POST_ATTN_NORM = 10,
    MMX_Q35_T_FFN_GATE = 11,
    MMX_Q35_T_FFN_UP = 12,
    MMX_Q35_T_FFN_DOWN = 13
};

typedef struct {
    uint64_t file_offset; /* absolute file offset of tensor payload */
    uint64_t bytes;       /* payload bytes */
    uint64_t ne0;         /* GGUF dims[0] (contiguous columns) */
    uint64_t ne1;         /* GGUF dims[1], or 1 for a vector */
    int32_t type;         /* GGUF type id: 0 F32, 2 Q4_0, 3 Q4_1 */
    int32_t reserved;
} mmx_qwen35_tensor_desc;

typedef struct {
    const char* path;
    mmx_qwen35_tensor_desc tensors[MMX_QWEN35_TENSOR_COUNT];
    uint32_t block_index;  /* must be 0 */
    uint32_t n_positions;  /* 1..16; delivered validation uses 4 */
    uint64_t tile_size;    /* bytes per TileStream tile, > 0 */
    uint32_t buffer_count; /* 1..2 */
    uint32_t workers;      /* 1..2 */
    float rms_eps;         /* GGUF layer_norm_rms_epsilon */
    const int32_t* cancel_flag; /* optional aligned int32, atomic poll */
} mmx_qwen35_block_params;

typedef struct {
    const float* x;               /* [n_positions, 2048] token-major */
    const float* conv_state_init; /* [3, 6144] time-major, NULL = zeros */
    const float* rec_state_init;  /* [16, 128, 128], index h*16384+j*128+i;
                                     NULL = zeros */
} mmx_qwen35_inputs;

typedef struct {
    float* block_out;      /* [n_positions, 2048] token-major */
    float* conv_state_out; /* [3, 6144] time-major */
    float* rec_state_out;  /* [16, 128, 128] llama.cpp layout */
} mmx_qwen35_outputs;

/* Optional caller-owned trace buffers, all token-major. Any pointer may be
 * NULL to skip that copy. Sizes: beta/gate [P,16]; qkv/conv_out/ffn_gate/
 * ffn_up/ffn_act [P,6144]; every other field [P,2048]. Traces are copied only
 * on success. */
typedef struct {
    float* attn_norm;
    float* qkv;
    float* z;
    float* beta;
    float* gate;
    float* conv_out;
    float* q_norm;
    float* k_norm;
    float* v;
    float* gdn_out;
    float* gated_norm;
    float* attn_out;
    float* residual1;
    float* post_norm;
    float* ffn_gate;
    float* ffn_up;
    float* ffn_act;
    float* ffn_down;
    float* block_out;
} mmx_qwen35_trace;

#define MMX_QWEN35_PHASES 8
enum {
    MMX_Q35_PHASE_INPUT_NORM = 0, /* small weight loads + input RMSNorm */
    MMX_Q35_PHASE_PROJECTIONS = 1, /* qkv, z, beta, alpha projections + gates */
    MMX_Q35_PHASE_CONV = 2,
    MMX_Q35_PHASE_GDN = 3, /* L2 norm + recurrence + gated RMSNorm */
    MMX_Q35_PHASE_OUT_PROJ = 4,
    MMX_Q35_PHASE_RESIDUAL_POSTNORM = 5,
    MMX_Q35_PHASE_FFN_PROJ = 6, /* gate, up, SwiGLU */
    MMX_Q35_PHASE_FFN_DOWN = 7
};

typedef struct {
    uint64_t wall_ns;
    uint64_t phase_ns[MMX_QWEN35_PHASES];
    uint64_t io_ns;               /* sum producer pread time */
    uint64_t io_wait_ns;          /* sum consumer tile waits */
    uint64_t compute_ns;          /* sum kernel feed time */
    uint64_t backpressure_ns;
    uint64_t stream_calls;        /* TileStream opens (small loads + workers) */
    uint64_t matvec_calls;        /* 8 batch matvecs */
    uint64_t tiles;
    uint64_t weight_bytes_read;   /* all streamed weight bytes */
    uint64_t matrix_bytes_read;   /* 8 streamed matrix tensors */
    uint64_t small_weight_bytes_read;
    uint64_t rows_processed;      /* matrix rows processed across matvecs */
    uint64_t staging_slots_peak;  /* max simultaneous occupied staging slots */
    uint64_t staging_bytes_peak;  /* max occupied staging bytes */
    uint64_t caller_owned_input_bytes;
    uint64_t caller_owned_output_bytes;
    uint64_t caller_owned_initial_state_bytes;
    uint64_t caller_owned_final_state_bytes;
    uint64_t caller_owned_trace_bytes;
    uint64_t runtime_owned_activation_bytes;
    uint64_t runtime_owned_state_bytes;
    uint64_t runtime_owned_small_weight_cache_bytes;
    uint64_t runtime_total_peak_bytes; /* budget total_peak after run */
    uint64_t runtime_budget_rejected;  /* budget rejected_reservations delta */
    uint64_t tile_size;
    uint32_t n_positions;
    uint32_t workers;
    uint32_t buffer_count;
    int32_t error;
} mmx_qwen35_block_stats;

/* Runs one complete Qwen3.5 2B block-0 (linear-attention gated delta net +
 * SwiGLU FFN) on the real GGUF tensors described by params. Caller-owned
 * x/state inputs are read-only; block_out and final states are written only
 * on success. Returns 0 or negative MMX_E_*; out_stats is always initialized. */
int mmx_qwen35_block_run(const mmx_qwen35_block_params* params,
                         const mmx_qwen35_inputs* inputs,
                         const mmx_qwen35_outputs* outputs,
                         const mmx_qwen35_trace* trace,
                         void* budget,
                         mmx_qwen35_block_stats* out_stats);

#ifdef __cplusplus
}
#endif
#endif
