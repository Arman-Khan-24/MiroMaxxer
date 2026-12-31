/* MicroMaxxer v0.7 allocation-free evaluation workspace layered over the
 * verified v0.6 session contract. The workspace pre-reserves the shadow
 * recurrent state (20,201,472 B), hidden ping-pong buffers, and logits
 * scratch once at create; the per-token generation hot path reuses them with
 * no heap allocation and can view the logits in place without a 248,320-float
 * copy. v0.6 mmx_session_v06_eval semantics are unchanged.
 */
#ifndef MMX_EVAL_V07_H
#define MMX_EVAL_V07_H
#include <stddef.h>
#include <stdint.h>
#include "mmx_session_v06.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mmx_eval_v07_workspace mmx_eval_v07_workspace;

/* Creates workspace bound to session; reserves shadow recurrent state
 * (kRecurrentConvState), hidden ping-pong (kHiddenIo), logits scratch
 * (kActivations) in budget. Returns MMX_OK or negative MMX_E_*. */
int mmx_eval_v07_workspace_create(mmx_session_v06* session, void* budget,
                                  mmx_eval_v07_workspace** out, int* err);
void mmx_eval_v07_workspace_destroy(mmx_eval_v07_workspace* ws);

/* Transactional eval using preallocated workspace. Same argument validation,
 * chunking, rollback, and stats as mmx_session_v06_eval. Additionally, if
 * logits_view is non-null, the final logits are computed into workspace
 * scratch and *logits_view is set on success (valid until next eval/destroy);
 * no copy is made to caller memory. logits_out (if non-null) still receives a
 * copy with logits_capacity >= 248320. */
int mmx_session_v07_eval(mmx_session_v06* session, mmx_eval_v07_workspace* ws,
                         const int32_t* token_ids, size_t n_tokens,
                         float* logits_out, size_t logits_capacity,
                         const float** logits_view,
                         mmx_session_v06_eval_stats* stats);

/* Reports current committed length, context capacity, and prefill chunk. Any
 * output pointer may be NULL. */
int mmx_session_v07_context_info(const mmx_session_v06* session,
                                 uint64_t* length, uint64_t* capacity,
                                 uint32_t* prefill_chunk);

#ifdef __cplusplus
}
#endif
#endif
