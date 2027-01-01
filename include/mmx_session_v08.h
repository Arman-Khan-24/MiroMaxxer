/* MicroMaxxer v0.8 session extension: KV-cache backend selection, inspection,
 * rollback and KV capture for codec training. Sessions are the same opaque
 * mmx_session_v06 handle; existing eval/reset/destroy/generate APIs apply. */
#ifndef MMX_SESSION_V08_H
#define MMX_SESSION_V08_H
#include "mmx_session_v06.h"
#include "mmx_kv_cache.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t prefill_chunk; /* 1..16; 0 => 16 */
    int32_t* cancel_flag;   /* optional aligned int32, polled during eval */
    mmx_kv_config kv;       /* backend selection and options */
} mmx_session_v08_config;

/* Create a session with the selected KV backend. With kv.kind == EXACT and
 * no shared options this reproduces v0.7 logits through the backend path. */
int mmx_session_v08_create(mmx_model_v06* model, void* budget,
                           const mmx_session_v08_config* config,
                           mmx_session_v06** out, int* err);

int mmx_session_v08_inspect(const mmx_session_v06* session,
                            mmx_kv_inspect* out);

/* Truncates committed context to new_length (<= current length). Exact/INT8/
 * INT4 rollback is exact; shared restores the last transaction exactly when
 * it is still retained and otherwise re-decodes evicted window rows from the
 * shared code. */
int mmx_session_v08_rollback(mmx_session_v06* session, uint64_t new_length);

/* Runs token ids through the model in an internal exact session and captures
 * post-RoPE keys and values for all 6 attention layers. Layout
 * [layer][token][512] (layer-major). Does not modify session state. */
int mmx_session_v08_capture_kv(const mmx_model_v06* model, void* budget,
                               const int32_t* token_ids, size_t n_tokens,
                               float* k_out, float* v_out,
                               mmx_session_v06_eval_stats* stats);

#ifdef __cplusplus
}
#endif
#endif
