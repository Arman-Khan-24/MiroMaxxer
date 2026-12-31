#ifndef MMX_PIPELINE_V05_H
#define MMX_PIPELINE_V05_H
#include "mmx_tensor.h"
#include "mmx_recurrent_v05.h"
#include "mmx_attention_v05.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Fixed target Qwen3.5 2B blocks 0 -> 1 -> 2 -> 3 pipeline.
 * blocks[0..2] are recurrent blocks (same schema), attention is block 3.
 * All three recurrent blocks and block 3 must use the same n_positions P.
 * Input x is [P,2048]; each recurrent block owns independent conv/recurrent
 * state; block 3 owns the only KV cache. Past K/V are [past_length,2,256].
 * Outputs and final states/cache/next-position are staged internally and
 * committed together only after block 3 succeeds and a final cancel poll.
 * Output buffers must be pairwise disjoint and may alias inputs. */
typedef struct {
    mmx_qwen35_block_params blocks[3];
    mmx_qwen35_attention_params attention;
} mmx_pipeline_v05_params;

typedef struct {
    const float* x;
    const float* conv_state_init[3];
    const float* rec_state_init[3];
    const float* k_cache; /* [attention.past_length,2,256] or NULL when 0 */
    const float* v_cache; /* separate layout from K */
} mmx_pipeline_v05_inputs;

typedef struct {
    float* block_out; /* [P,2048] final block-3 output */
    float* conv_state_out[3];
    float* rec_state_out[3];
    float* k_cache; /* [cache_capacity,2,256]; only valid prefix written */
    float* v_cache; /* separate allocation from K */
    uint64_t* length_out; /* receives past_length+P on success */
} mmx_pipeline_v05_outputs;

/* Managed runtime staging is reserved in kHiddenIo (hidden),
 * kRecurrentConvState (3 final states) and kAttentionKv (final K/V staging).
 * Caller-owned fields: input x, initial recurrent states if non-NULL, past K/V
 * prefix p.past_length*512*8, output hidden, 3 final recurrent states, final
 * KV capacity p.cache_capacity*512*8 and the 8-byte length slot.
 * Stats are diagnostic and may change on failure; outputs never change on
 * failure/cancel. blocks_completed counts successful blocks 0..4. */
typedef struct {
    mmx_recurrent_chain_stats chain;
    mmx_qwen35_block_stats block3;
    uint64_t wall_ns;
    uint64_t runtime_owned_staged_hidden_bytes;
    uint64_t runtime_owned_staged_state_bytes;
    uint64_t runtime_owned_staged_kv_bytes;
    uint64_t runtime_total_peak_bytes;
    uint64_t runtime_budget_rejected;
    uint64_t caller_owned_input_bytes;
    uint64_t caller_owned_output_bytes;
    uint64_t caller_owned_initial_state_bytes;
    uint64_t caller_owned_final_state_bytes;
    uint32_t blocks_completed;
    int32_t error;
} mmx_pipeline_v05_stats;

int mmx_pipeline_v05_run(const mmx_pipeline_v05_params* params,
                         const mmx_pipeline_v05_inputs* inputs,
                         const mmx_pipeline_v05_outputs* outputs,
                         void* budget, mmx_pipeline_v05_stats* stats);
#ifdef __cplusplus
}
#endif
#endif
