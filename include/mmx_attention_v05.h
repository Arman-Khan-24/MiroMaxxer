#ifndef MMX_ATTENTION_V05_H
#define MMX_ATTENTION_V05_H
#include "mmx_tensor.h"
#ifdef __cplusplus
extern "C" {
#endif

#define MMX_Q35_ATTN_TENSOR_COUNT 11
enum {
    MMX_Q35_A_NORM, MMX_Q35_A_Q, MMX_Q35_A_K, MMX_Q35_A_V,
    MMX_Q35_A_Q_NORM, MMX_Q35_A_K_NORM, MMX_Q35_A_OUTPUT,
    MMX_Q35_A_POST_NORM, MMX_Q35_A_FFN_GATE, MMX_Q35_A_FFN_UP,
    MMX_Q35_A_FFN_DOWN
};
/* Fixed local Qwen3.5 2B block 3, one text sequence, consecutive positions.
 * Text MRoPE has equal t/h/w positions and reduces to partial split-half RoPE.
 * No multimodal position IDs, sequence packing, cache eviction or scaling.
 * Parameters rms_eps/rope_freq_base/rope_dimensions must match local metadata.
 */
typedef struct {
    const char* path;
    mmx_qwen35_tensor_desc tensors[MMX_Q35_ATTN_TENSOR_COUNT];
    uint32_t block_index;      /* 3 */
    uint32_t n_positions;     /* 1..16; validation targets 1,2,4 */
    uint64_t tile_size;
    uint32_t buffer_count;    /* 1..2 */
    uint32_t workers;         /* 1..2 */
    float rms_eps;            /* 1e-6 */
    float rope_freq_base;     /* 10000000 */
    uint32_t rope_dimensions; /* 64 of each 256-wide head */
    uint64_t cache_capacity;  /* tokens, <=262144; capacity >= past_length+P */
    uint64_t past_length;     /* cached tokens; next absolute position */
    const int32_t* cancel_flag;
} mmx_qwen35_attention_params;

typedef struct {
    const float* x;           /* [P,2048] */
    const float* k_cache;     /* [past_length,2,256], post-norm, post-RoPE */
    const float* v_cache;     /* [past_length,2,256], unnormalized */
} mmx_qwen35_attention_inputs;

typedef struct {
    float* block_out;         /* [P,2048] */
    float* k_cache;           /* [cache_capacity,2,256]; only valid prefix written */
    float* v_cache;           /* separate allocation/layout from K */
    uint64_t* length_out;     /* receives past_length+P on success */
} mmx_qwen35_attention_outputs;

/* Token-major, head-major, channel-major. All optional; only copied on success.
 * scores/probabilities are [P,8,past_length+P], masked scores=-INFINITY,
 * masked probabilities=0. All others have widths documented below. */
typedef struct {
    float* attn_norm;    /* 2048 */
    float* q_gate;       /* 4096: per-head [query256,gate256] */
    float* q;            /* 2048: split raw query */
    float* gate;         /* 2048: split raw gate */
    float* k;            /* 512: raw K projection */
    float* v;            /* 512: raw V projection */
    float* q_norm;       /* 2048 */
    float* k_norm;       /* 512 */
    float* q_rope;       /* 2048 */
    float* k_rope;       /* 512 */
    float* scores;
    float* probabilities;
    float* attn_context; /* 2048: before gate */
    float* gate_sigmoid; /* 2048 */
    float* attn_gated;   /* 2048 */
    float* attn_out;     /* 2048 */
    float* residual1;    /* 2048 */
    float* post_norm;    /* 2048 */
    float* ffn_gate;     /* 6144 */
    float* ffn_up;       /* 6144 */
    float* ffn_act;      /* 6144 */
    float* ffn_down;     /* 2048 */
    float* block_out;    /* 2048 */
} mmx_qwen35_attention_trace;

/* Uses existing nine-category stats layout. phase_ns: small loads/input norm,
 * QG/K/V projections, split/norm/RoPE, causal GQA/gate, output projection,
 * residual/postnorm, FFN gate/up/activation, FFN down/residual.
 * runtime_owned_state_bytes counts the staged valid K/V prefix, not capacity.
 * Caller state-byte fields count used initial prefix / final capacity.
 * No state/output/trace/length writes on failure. Stats always initialized.
 * Input/output exact aliasing is supported (including in-place KV); distinct
 * writable buffers must not overlap, except trace.block_out == block_out.
 * Buffers remain caller-owned and valid throughout call. Stats cannot alias
 * inputs/outputs. Cancellation is polled up to commit; commit is not interruptible.
 */
int mmx_qwen35_attention_run(const mmx_qwen35_attention_params*,
                            const mmx_qwen35_attention_inputs*,
                            const mmx_qwen35_attention_outputs*,
                            const mmx_qwen35_attention_trace*,
                            void* budget, mmx_qwen35_block_stats*);
#ifdef __cplusplus
}
#endif
#endif
