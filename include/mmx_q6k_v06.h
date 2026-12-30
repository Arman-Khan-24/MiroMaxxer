/* MicroMaxxer v0.6 native Q6_K decoding and tensor operations.
 *
 * Q6_K (GGUF type 14): 256 elements per 210-byte block
 *   uint8_t  ql[128];
 *   uint8_t  qh[64];
 *   int8_t   scales[16];
 *   uint16_t d;             (IEEE binary16, little-endian)
 * All entry points return MMX_OK or a negative MMX_E_* code; no exception
 * crosses this C boundary. Caller-owned buffers are touched only on success
 * for streamed/output-transform operations. The v0.4/v0.5 kernel registry is
 * intentionally frozen (type 14 remains unsupported there); these v0.6
 * symbols are the native Q6_K surface.
 */
#ifndef MMX_Q6K_V06_H
#define MMX_Q6K_V06_H
#include <stdint.h>
#include "mmx_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MMX_Q6K_GGUF_TYPE 14
#define MMX_Q6K_BLOCK_ELEMENTS 256u
#define MMX_Q6K_BLOCK_BYTES 210u

/* Runtime dispatch: AVX2 build/CPU availability and MMX_FORCE_SCALAR=1
 * selection. Explicit *_avx2 functions return MMX_E_UNSUPPORTED when AVX2 is
 * not available in the build/CPU; dispatch functions fall back to scalar. */
int mmx_q6k_avx2_available(void);
int mmx_q6k_avx2_selected(void);

/* Validates a native Q6_K layout. type must be 14, cols > 0 and a multiple of
 * 256. Returns blocks_per_row and encoded row bytes (overflow-checked). */
int mmx_q6k_supported(int gguf_type);
int mmx_q6k_layout(int gguf_type, uint64_t cols,
                   uint64_t* out_blocks_per_row, uint64_t* out_row_bytes);

/* Decode contiguous packed blocks (src may be unaligned). out_capacity is in
 * floats and must be >= n_blocks*256. No allocation, no out-of-bounds access. */
int mmx_q6k_decode_blocks_scalar(const uint8_t* src, uint64_t n_blocks,
                                 float* out, uint64_t out_capacity);
int mmx_q6k_decode_blocks_avx2(const uint8_t* src, uint64_t n_blocks,
                               float* out, uint64_t out_capacity);
int mmx_q6k_decode_blocks(const uint8_t* src, uint64_t n_blocks,
                          float* out, uint64_t out_capacity);

/* Decode one complete encoded row of cols elements. cols must be a multiple
 * of 256; out_capacity must be >= cols. */
int mmx_q6k_decode_row_scalar(const uint8_t* row, uint64_t cols,
                              float* out, uint64_t out_capacity);
int mmx_q6k_decode_row_avx2(const uint8_t* row, uint64_t cols,
                            float* out, uint64_t out_capacity);
int mmx_q6k_decode_row(const uint8_t* row, uint64_t cols,
                       float* out, uint64_t out_capacity);

/* Dot product of one encoded Q6_K row with x[cols] (double accumulation, one
 * final rounding to float). row and x may be unaligned. */
int mmx_q6k_row_dot_scalar(const uint8_t* row, uint64_t cols,
                           const float* x, float* out);
int mmx_q6k_row_dot_avx2(const uint8_t* row, uint64_t cols,
                         const float* x, float* out);
int mmx_q6k_row_dot(const uint8_t* row, uint64_t cols,
                    const float* x, float* out);

/* Per-operation execution and memory-accounting snapshot. Budget peak fields
 * come from the caller's MemoryBudget stats at return; reader_workspace and
 * cache remain 0 because TileStream uses only bounded staging plus metadata.
 * caller_owned_* describe buffers the caller provided (not budget-reserved);
 * embedding_output_bytes / logits_staging_bytes describe internal temporary
 * buffers reserved in MMX_BUDGET_ACTIVATIONS / MMX_BUDGET_HIDDEN_IO. */
typedef struct {
    uint64_t wall_ns;
    uint64_t compute_ns;
    uint64_t io_wait_ns;
    uint64_t io_ns;
    uint64_t backpressure_wait_ns;
    uint64_t tiles;
    uint64_t bytes_read;
    uint64_t rows_processed;
    uint64_t tile_size;
    uint64_t staging_bytes_peak_sum;
    uint64_t caller_owned_input_bytes;
    uint64_t caller_owned_output_bytes;
    uint64_t embedding_output_bytes;
    uint64_t logits_staging_bytes;
    uint64_t budget_peak_staging;
    uint64_t budget_peak_reader_workspace;
    uint64_t budget_peak_cache;
    uint64_t budget_peak_scheduler_metadata;
    uint64_t budget_peak_kernel_workspace;
    uint64_t budget_peak_activations;
    uint64_t budget_peak_hidden_io;
    uint64_t budget_total_peak_bytes;
    uint64_t budget_rejected;
    uint32_t workers;
    uint32_t buffer_count;
    uint32_t staging_slots_peak_sum;
    int32_t error;
} mmx_q6k_stats;

/* Streamed Q6_K matrix-vector / batch matvec. Tensor is rows x cols, stored
 * row-major in GGUF order; tensor_bytes must equal rows * encoded_row_bytes.
 * x is [n_positions, cols] token-major, y is [n_positions, rows] token-major.
 * range_offset/range_length select whole rows within the payload; only those
 * rows are written into y, other rows are untouched. Results are staged
 * internally and copied to y only after full success (transactional). */
typedef struct {
    uint64_t cols;
    uint64_t rows;
    const float* x;
    float* y;
    uint32_t n_positions;   /* 1..16 */
    uint64_t range_offset;  /* bytes within tensor payload, row aligned */
    uint64_t range_length;  /* bytes, whole rows, > 0 */
    uint64_t tile_size;     /* TileStream tile bytes, > 0 */
    uint32_t buffer_count;  /* 1 or 2 */
    uint32_t workers;       /* 1 or 2 */
    const int32_t* cancel_flag; /* optional aligned int32, atomic poll */
} mmx_q6k_matvec_params;

int mmx_q6k_stream_matvec(const char* path, uint64_t tensor_offset,
                          uint64_t tensor_bytes, void* budget,
                          const mmx_q6k_matvec_params* params,
                          mmx_q6k_stats* out_stats);

/* Embedding-row lookup for one token id in [0, rows): reads exactly one
 * encoded row through TileStream and decodes into out[cols] only on success. */
typedef struct {
    uint64_t cols;
    uint64_t rows;
    uint64_t tile_size;     /* 0 => encoded row size */
    uint32_t buffer_count;  /* 1 or 2 */
    uint32_t reserved;      /* must be 0 */
    const int32_t* cancel_flag; /* optional aligned int32, atomic poll */
} mmx_q6k_embed_params;

int mmx_q6k_embed_row(const char* path, uint64_t tensor_offset,
                      uint64_t tensor_bytes, void* budget,
                      const mmx_q6k_embed_params* params,
                      uint64_t token_id, float* out,
                      mmx_q6k_stats* out_stats);

/* Tied LM-head projection: one position, full rows x cols Q6_K tensor read
 * once through the same bounded streaming path; logits[rows] written only on
 * success. The tensor is not copied or duplicated. */
typedef struct {
    uint64_t cols;
    uint64_t rows;
    uint64_t tile_size;
    uint32_t buffer_count;
    uint32_t workers;
    const int32_t* cancel_flag;
} mmx_q6k_head_params;

int mmx_q6k_tied_head(const char* path, uint64_t tensor_offset,
                      uint64_t tensor_bytes, void* budget,
                      const mmx_q6k_head_params* params,
                      const float* hidden, float* logits,
                      mmx_q6k_stats* out_stats);

#ifdef __cplusplus
}
#endif
#endif
