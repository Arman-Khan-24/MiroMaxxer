#ifndef MMX_ATTENTION_V06_H
#define MMX_ATTENTION_V06_H
#include "mmx_attention_v05.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Layer-general full-attention block executor for all 6 Qwen3.5 2B
 * full-attention blocks: 3, 7, 11, 15, 19, 23. Each call operates on one
 * layer's independent K/V cache slices. When in.k_cache == out.k_cache and
 * in.v_cache == out.v_cache, committed rows [0, past_length) are not
 * rewritten; rows [past_length, past_length + n_positions) are appended.
 * Otherwise the full valid prefix [0, past_length + n_positions) is written
 * to the output cache. Tail beyond the valid prefix is never written. */
typedef struct {
    const char* path;
    mmx_qwen35_tensor_desc tensors[MMX_Q35_ATTN_TENSOR_COUNT];
    uint32_t block_index;      /* one of 3,7,11,15,19,23 */
    uint32_t n_positions;      /* 1..16 */
    uint64_t tile_size;
    uint32_t buffer_count;     /* 1..2 */
    uint32_t workers;          /* 1..2 */
    float rms_eps;             /* 1e-6 */
    float rope_freq_base;      /* 10000000 */
    uint32_t rope_dimensions;  /* 64 */
    uint64_t cache_capacity;   /* tokens; capacity >= past_length + P */
    uint64_t past_length;      /* cached tokens; next absolute position */
    const int32_t* cancel_flag;
} mmx_attention_v06_params;

int mmx_qwen35_attention_v06_run(const mmx_attention_v06_params*,
                                 const mmx_qwen35_attention_inputs*,
                                 const mmx_qwen35_attention_outputs*,
                                 const mmx_qwen35_attention_trace*,
                                 void* budget, mmx_qwen35_block_stats*);

#ifdef __cplusplus
}
#include "mmx_engine.hpp"
namespace mmx {
int validate_qwen35_attention_v06(const mmx_attention_v06_params&);
}
#endif
#endif
