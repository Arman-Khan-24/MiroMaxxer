// MicroMaxxer v0.9 Stage 2B2 internal hot/cold coordinator.
// SessionImpl is the sole owner of the hot mmx_kv_cache; the coordinator
// borrows that pointer and owns only the cold store, cold-attention context
// and lazily budgeted eval undo buffers. Not a public header.
#ifndef MMX_KV_HOT_COLD_INTERNAL_HPP
#define MMX_KV_HOT_COLD_INTERNAL_HPP

#include "mmx_kv_cache.h"
#include "mmx_kv_cold_store.h"
#include "mmx_kv_cold_attention.h"
#include "mmx_session_v09.h"

#include <cstdint>

struct mmx_hot_cold;

/* Creates coordinator + fresh exclusive cold store + batched cold attention
 * context. On failure returns negative MMX_E_* and leaves no file created by
 * this call, no fd/lock and no budget hold. meta_hold covers the coordinator
 * and fixed undo-record array under kSchedulerMetadata. */
int mmx_hot_cold_create(void* budget, mmx_kv_cache* hot,
                        uint64_t context_capacity, uint64_t hot_capacity,
                        uint32_t block_tokens, uint32_t evict_tokens,
                        uint32_t max_positions, uint32_t max_blocks,
                        const char* cold_path, mmx_hot_cold** out);

/* Frees undo -> destroys cold attention ctx -> closes cold store -> releases
 * coordinator metadata. Never destroys or replaces the borrowed hot cache. */
void mmx_hot_cold_destroy(mmx_hot_cold* hc);

/* Eval transaction. begin validates the tier partition and opens the hot
 * cache transaction + O(1) cold savepoint. */
int mmx_hot_cold_begin_eval(mmx_hot_cold* hc, uint64_t logical_length);
bool mmx_hot_cold_tx_active(const mmx_hot_cold* hc);
int mmx_hot_cold_commit_eval(mmx_hot_cold* hc);
/* Restores pre-eval hot rows/length from undo, closes hot tx, truncates cold
 * file/savepoint and frees undo. Returns MMX_E_* if savepoint abort failed
 * (caller poisons session), MMX_OK otherwise. */
int mmx_hot_cold_abort_eval(mmx_hot_cold* hc);

/* Layer attention dispatch: validates global past_length == C + hot_len;
 * C==0 uses the existing resident INT8 cache path, C>0 the batched cold
 * decode with hot-local hot cache rows and causal local rows. */
int mmx_hot_cold_attention(mmx_hot_cold* hc, uint32_t layer,
                           const float* q_rope, uint64_t global_past,
                           const float* local_k, const float* local_v,
                           uint32_t n_positions, float* context_out,
                           const int32_t* cancel);

/* Demote if needed, then append the chunk at hot-local past hot_len. The
 * incoming chunk_start must equal C + hot_len (global domain check). */
int mmx_hot_cold_append(mmx_hot_cold* hc, uint64_t chunk_start,
                        uint64_t n_positions, const float* const* k_layers,
                        const float* const* v_layers, const int32_t* cancel);

/* Truncates cold store to the empty superblock first; on failure leaves all
 * state unchanged. On success resets C=0 and frees any undo state. Hot cache
 * and recurrent state are reset by SessionImpl only after this succeeds. */
int mmx_hot_cold_reset(mmx_hot_cold* hc);

int mmx_hot_cold_fill_info(mmx_hot_cold* hc, mmx_kv_cache* hot,
                           uint64_t logical_length, int32_t poison_error,
                           mmx_session_v09_info* out);

/* Deterministic admission footprint for the coordinator (struct + fixed undo
 * record array under kSchedulerMetadata; lazy undo data excluded). Pure. */
int mmx_hot_cold_plan_footprint(uint64_t hot_capacity, uint32_t block_tokens,
                                uint64_t* meta_bytes,
                                uint64_t* undo_records_max);

/* Test-only introspection for shims/debug (not used by session API). */
uint64_t mmx_hot_cold_cold_tokens(const mmx_hot_cold* hc);
uint64_t mmx_hot_cold_max_undo_records(const mmx_hot_cold* hc);
uint64_t mmx_hot_cold_undo_peak(const mmx_hot_cold* hc);
mmx_cold_store* mmx_hot_cold_store(mmx_hot_cold* hc);

#endif
