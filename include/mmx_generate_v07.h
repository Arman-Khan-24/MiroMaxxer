/* MicroMaxxer v0.7 sampler and autoregressive text generation over the
 * allocation-free eval workspace and pluggable tokenizer callbacks.
 *
 * The hot path performs no heap allocation: the generator owns its history,
 * workspace, and sampler arrays from create; logits are sampled in place from
 * the eval workspace view (no 248,320-float copy unless repetition penalty is
 * enabled, which uses the sampler's preallocated copy buffer). Sampling is
 * greedy at temperature 0, otherwise temperature/top-k/top-p with a seeded
 * SplitMix64 stream. Stop reasons: EOS, stop_id, max_new, context full,
 * cancellation.
 */
#ifndef MMX_GENERATE_V07_H
#define MMX_GENERATE_V07_H
#include <stddef.h>
#include <stdint.h>
#include "mmx_eval_v07.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mmx_tokenizer_v07 mmx_tokenizer_v07;

/* Pluggable tokenizer boundary. encode/decode use the native tokenizer v07
 * signatures. encode is called with flags=1 (parse special tokens) for text
 * prompts; decode is called with flags=0 (valid UTF-8, specials skipped). */
typedef struct {
    void* ctx;
    int (*encode)(void* ctx, const char* text, size_t len, int32_t* ids,
                  size_t cap, size_t* n_out, uint32_t flags);
    int (*decode)(void* ctx, const int32_t* ids, size_t n, char* out,
                  size_t cap, size_t* n_out, uint32_t flags);
    int32_t eos_id;      /* -1 disables EOS stop */
    uint32_t vocab_size; /* must equal 248320 for generation */
} mmx_tokenizer_v07_callbacks;

/* Fills callbacks backed by a native v0.7 tokenizer (does not take ownership). */
void mmx_tokenizer_v07_fill_callbacks(const mmx_tokenizer_v07* tok,
                                      mmx_tokenizer_v07_callbacks* cb);

typedef struct {
    float temperature;        /* 0 => greedy; finite >= 0 */
    uint32_t top_k;           /* 0 => disabled; otherwise clamped to vocab */
    float top_p;              /* (0,1); <=0 or >=1 disables nucleus filter */
    float repetition_penalty; /* 1.0 disables; finite > 0 */
} mmx_sampler_v07_params;

#define MMX_SAMPLER_V07_DEFAULT_TEMPERATURE 0.0f
#define MMX_SAMPLER_V07_DEFAULT_TOP_K 0u
#define MMX_SAMPLER_V07_DEFAULT_TOP_P 1.0f
#define MMX_SAMPLER_V07_DEFAULT_REPETITION_PENALTY 1.0f

typedef struct mmx_sampler_v07 mmx_sampler_v07;

void mmx_sampler_v07_default_params(mmx_sampler_v07_params* params);

/* Reserves 16 * vocab_size bytes under kKernelWorkspace (indices, probs,
 * adjusted logits, repetition marks). Use a small vocab for synthetic tests;
 * the generator creates a model-vocab (248320) sampler. */
int mmx_sampler_v07_create(void* budget, uint32_t vocab_size,
                           mmx_sampler_v07** out, int* err);
void mmx_sampler_v07_destroy(mmx_sampler_v07* sampler);
int mmx_sampler_v07_seed(mmx_sampler_v07* sampler, uint64_t seed);

/* Samples one token from logits[0..vocab). logits must remain valid for the
 * call and are never modified. Non-finite logits return MMX_E_STATE.
 * history (optional) is the prior context for repetition penalty; each
 * distinct token is penalized once per call: logit>0 ? logit/p : logit*p.
 * Greedy ties break to the lowest token ID. RNG state advances only when
 * stochastic sampling is used. */
int mmx_sampler_v07_sample(mmx_sampler_v07* sampler,
                           const mmx_sampler_v07_params* params,
                           const float* logits,
                           const int32_t* history, size_t history_len,
                           int32_t* out_token);

#define MMX_GEN_V07_STOP_NONE 0
#define MMX_GEN_V07_STOP_EOS 1
#define MMX_GEN_V07_STOP_ID 2
#define MMX_GEN_V07_STOP_MAX_NEW 3
#define MMX_GEN_V07_STOP_CONTEXT_FULL 4
#define MMX_GEN_V07_STOP_CANCELLED 5

typedef void (*mmx_generate_v07_token_fn)(void* ctx, int32_t token,
                                          uint64_t index);

typedef struct {
    const char* prompt;      /* UTF-8 prompt bytes when prompt_ids == NULL */
    size_t prompt_len;
    const int32_t* prompt_ids; /* optional pre-tokenized prompt (overrides text) */
    size_t prompt_id_count;
    uint32_t max_new_tokens; /* >= 1 */
    int32_t stop_id;         /* -1 disables additional stop token */
    mmx_sampler_v07_params sampling;
    uint64_t seed;
    int32_t* cancel_flag;    /* optional aligned int32; nonzero cancels */
    int32_t* out_tokens;     /* required; capacity >= max_new_tokens */
    size_t out_token_cap;
    char* out_text;          /* optional; decoded valid UTF-8 of out_tokens */
    size_t out_text_cap;
    size_t* out_text_len;    /* required when out_text != NULL */
    mmx_generate_v07_token_fn on_token; /* optional, after each commit */
    void* on_token_ctx;
    uint32_t flags;          /* reserved, must be 0 */
} mmx_generate_v07_params;

typedef struct {
    uint64_t prompt_tokens;
    uint64_t generated_tokens;   /* committed emitted tokens */
    int32_t stop_reason;         /* MMX_GEN_V07_STOP_* */
    int32_t error;               /* MMX_OK or negative MMX_E_* */
    uint64_t total_ns;
    uint64_t encode_ns;
    uint64_t prefill_ns;         /* prompt eval (model prompt time) */
    uint64_t generation_ns;      /* total - encode - prefill (per-token loop + decode) */
    uint64_t sampling_ns;
    uint64_t eval_ns;            /* per-token eval only (excludes prefill) */
    uint64_t decode_ns;
    uint64_t weights_bytes_read; /* logical weight bytes streamed in this call */
    uint64_t tokens_evaluated;   /* committed positions evaluated in this call */
    uint64_t context_length_after;
} mmx_generate_v07_stats;

typedef struct mmx_generator_v07 mmx_generator_v07;

/* Binds a session, budget, and tokenizer callbacks; creates the eval
 * workspace (shadow/key hidden/logits) and sampler once. session and
 * callbacks' objects must outlive the generator. */
int mmx_generate_v07_create(mmx_session_v06* session, void* budget,
                            const mmx_tokenizer_v07_callbacks* callbacks,
                            mmx_generator_v07** out, int* err);
void mmx_generate_v07_destroy(mmx_generator_v07* gen);

/* Resets the session, encodes/prefills the prompt, then samples one token at a
 * time. Each emitted token is committed into the session (evaluated) before
 * the next step, so context_length_after == prompt_tokens + generated_tokens.
 * Stop conditions:
 *   - sampled token == callbacks.eos_id -> STOP_EOS (not emitted)
 *   - sampled token == stop_id          -> STOP_ID (not emitted)
 *   - generated_tokens == max_new       -> STOP_MAX_NEW (after commit)
 *   - session context full              -> STOP_CONTEXT_FULL (after commit)
 *   - cancel_flag set before a sample or during eval -> STOP_CANCELLED
 * Cancellation and normal stops return MMX_OK with stop_reason set; hard
 * failures return a negative MMX_E_* with stop_reason NONE; decode-stage
 * failures keep the generation stop_reason. Out tokens are emitted/committed
 * tokens only. If decode fails because out_text_cap is too small, generation
 * has already committed: MMX_E_RANGE is returned with stats.generated_tokens
 * and out_tokens valid, stop_reason preserved, and out_text_len set to 0. */
int mmx_generate_v07_generate(mmx_generator_v07* gen,
                              const mmx_generate_v07_params* params,
                              mmx_generate_v07_stats* stats);

#ifdef __cplusplus
}
#endif
#endif
