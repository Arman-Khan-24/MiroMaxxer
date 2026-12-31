#ifndef MMX_RECURRENT_V06_H
#define MMX_RECURRENT_V06_H
#include "mmx_tensor.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Layer-general recurrent (gated DeltaNet + SwiGLU) block executor for all 18
 * recurrent Qwen3.5 2B blocks: 0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22.
 * Blocks 0-2 require Q4_1 ffn_down.weight (7,864,320 B); blocks 4-22 require
 * Q4_0 (7,077,888 B). All other tensor schemas are identical per block. */
typedef struct {
    const char* path;
    mmx_qwen35_tensor_desc tensors[MMX_QWEN35_TENSOR_COUNT];
    uint32_t block_index;  /* one of the 18 recurrent block indices */
    uint32_t n_positions;  /* 1..16 */
    uint64_t tile_size;
    uint32_t buffer_count; /* 1..2 */
    uint32_t workers;      /* 1..2 */
    float rms_eps;         /* 1e-6 */
    const int32_t* cancel_flag;
} mmx_recurrent_v06_params;

/* Outputs and optional trace commit only on success. stats always
 * initialized. Reuses v0.5 mmx_qwen35_inputs/outputs/trace/block_stats. */
int mmx_qwen35_recurrent_v06_run(const mmx_recurrent_v06_params*,
    const mmx_qwen35_inputs*, const mmx_qwen35_outputs*,
    const mmx_qwen35_trace*, void* budget, mmx_qwen35_block_stats*);

#ifdef __cplusplus
}
#include "mmx_engine.hpp"
namespace mmx {
int validate_qwen35_recurrent_v06(const mmx_recurrent_v06_params&);
int run_qwen35_recurrent_v06(const mmx_recurrent_v06_params&,
    const mmx_qwen35_inputs&, const mmx_qwen35_outputs&,
    const mmx_qwen35_trace*, MemoryBudget&, mmx_qwen35_block_stats*);
bool v06_is_attention_block(uint32_t block_index);
}
#endif
#endif
