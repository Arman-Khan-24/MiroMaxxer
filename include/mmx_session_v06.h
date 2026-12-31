/* MicroMaxxer v0.6 Stage 2 session: explicit token-ID evaluation over the
 * 24-block Qwen3.5 2B graph, persistent 18 recurrent states + 6 attention
 * placed KV caches, transactional eval, final RMSNorm + tied Q6_K LM head.
 * No tokenizer, sampling, or text generation in Stage 2.
 */
#ifndef MMX_SESSION_V06_H
#define MMX_SESSION_V06_H
#include <stddef.h>
#include <stdint.h>
#include "mmx_model_v06.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mmx_session_v06 mmx_session_v06;

typedef struct {
    uint32_t prefill_chunk;  /* 1..16; 0 => 16 */
    int32_t* cancel_flag;    /* optional aligned int32, polled during eval */
    uint32_t flags;          /* reserved; must be 0 */
} mmx_session_v06_config;

typedef struct {
    uint64_t wall_ns;
    uint64_t tokenizer_ns;        /* 0: tokenizer is out of Stage 2 scope */
    uint64_t io_ns;
    uint64_t io_wait_ns;
    uint64_t compute_ns;
    uint64_t weights_bytes_read;  /* logical weight bytes streamed */
    uint64_t tokens_evaluated;    /* committed new positions in this call */
    uint64_t prefill_chunks;      /* chunks executed on success */
    uint64_t context_length_after;/* committed length; valid after success */
    uint64_t budget_peak_bytes;   /* managed engine-owned budget total peak */
    uint64_t budget_rejected;     /* budget rejections during this call */
    int32_t error;
} mmx_session_v06_eval_stats;

/* Creates a session with zeroed recurrent state and K/V caches. Persistent
 * state is reserved against budget (kRecurrentConvState, kAttentionKv,
 * kSchedulerMetadata). Returns MMX_OK or negative MMX_E_*; *out NULL on error. */
int mmx_session_v06_create(mmx_model_v06* model, void* budget,
                           const mmx_session_v06_config* config,
                           mmx_session_v06** out, int* err);
void mmx_session_v06_destroy(mmx_session_v06* session);

/* Zeroes all 18 recurrent states and 6 K/V caches and sets length = 0. */
int mmx_session_v06_reset(mmx_session_v06* session);

/* Transactional evaluation of explicit token IDs.
 * - token_ids: n_tokens ids in [0, 248320), n_tokens >= 1.
 * - length + n_tokens <= context capacity (overflow rejected before mutation).
 * - If logits_out != NULL, logits_capacity must be >= 248320 and the final
 *   position's logits are copied to logits_out only on success.
 * - Internally runs chunks of at most prefill_chunk (<=16) positions through
 *   all 24 layers. Recurrent states update in a shadow copy; attention appends
 *   only positions >= old_length so the committed KV prefix is immutable.
 * - Any error/cancel before the final poll leaves session state, length, and
 *   caller logits untouched (transactional). Stats are always initialized. */
int mmx_session_v06_eval(mmx_session_v06* session,
                         const int32_t* token_ids, size_t n_tokens,
                         float* logits_out, size_t logits_capacity,
                         mmx_session_v06_eval_stats* stats);

/* Diagnostic breakdown of the most recent eval call (zeroed at call start).
 * Timing is wall time per graph stage as measured inside the session; bytes
 * and tiles are the kernels' logical counters. Does not affect eval. */
typedef struct {
    uint64_t embed_ns;
    uint64_t embed_bytes;
    uint64_t embed_tiles;
    uint64_t block_ns[24];
    uint64_t block_bytes[24];
    uint64_t block_tiles[24];
    uint64_t final_norm_ns;
    uint64_t final_norm_bytes;
    uint64_t tied_head_ns;
    uint64_t tied_head_bytes;
    uint64_t tied_head_tiles;
    uint64_t chunks;
    uint64_t tokens;
} mmx_session_v06_profile;

int mmx_session_v06_last_profile(const mmx_session_v06* session,
                                 mmx_session_v06_profile* out);

#ifdef __cplusplus
}
#endif
#endif
