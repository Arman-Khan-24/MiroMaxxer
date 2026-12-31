#ifndef MMX_RECURRENT_V05_H
#define MMX_RECURRENT_V05_H
#include "mmx_tensor.h"
#ifdef __cplusplus
extern "C" {
#endif
#define MMX_RECURRENT_V05_BLOCKS 3
/* Reuses v04 layouts; this symbol accepts block_index 0, 1 or 2.
 * Outputs and optional traces commit only on success. */
int mmx_qwen35_recurrent_run(const mmx_qwen35_block_params*,
    const mmx_qwen35_inputs*, const mmx_qwen35_outputs*,
    const mmx_qwen35_trace*, void* budget, mmx_qwen35_block_stats*);
typedef struct {
    mmx_qwen35_block_params blocks[3];
} mmx_recurrent_chain_params;
typedef struct {
    const float* x;
    const float* conv_state_init[3];
    const float* rec_state_init[3];
} mmx_recurrent_chain_inputs;
typedef struct {
    float* block_out;
    float* conv_state_out[3];
    float* rec_state_out[3];
} mmx_recurrent_chain_outputs;
typedef struct {
    mmx_qwen35_block_stats blocks[3];
    uint64_t wall_ns;
    uint64_t runtime_owned_hidden_bytes;
    uint64_t runtime_owned_state_bytes;
    uint64_t runtime_total_peak_bytes;
    uint64_t runtime_budget_rejected;
    uint64_t caller_owned_input_bytes;
    uint64_t caller_owned_output_bytes;
    uint64_t caller_owned_initial_state_bytes;
    uint64_t caller_owned_final_state_bytes;
    uint32_t blocks_completed;
    int32_t error;
} mmx_recurrent_chain_stats;
/* blocks[i].block_index == i; matching position counts (1..16).
 * Each block has its own path, stream settings, epsilon and cancel flag.
 * NULL initial states mean zero. Final buffers must be pairwise disjoint;
 * they may alias inputs, including in-place state continuation.
 * All seven output buffers commit after all blocks succeed and a final
 * cancellation poll. Cancellation after that poll does not abort commit.
 * No chain trace. Nested block stats count staging as caller-owned; top-level
 * fields describe external ownership. Stats are diagnostic and may change
 * on failure. Caller supplies float buffer sizes specified by v04. */
int mmx_qwen35_recurrent_chain_run(const mmx_recurrent_chain_params*,
    const mmx_recurrent_chain_inputs*, const mmx_recurrent_chain_outputs*,
    void* budget, mmx_recurrent_chain_stats*);
#ifdef __cplusplus
}
#include "mmx_engine.hpp"
namespace mmx {
int validate_qwen35_recurrent(const mmx_qwen35_block_params&);
int run_qwen35_recurrent(const mmx_qwen35_block_params&,
    const mmx_qwen35_inputs&, const mmx_qwen35_outputs&,
    const mmx_qwen35_trace*, MemoryBudget&, mmx_qwen35_block_stats*);
}
#endif
#endif
