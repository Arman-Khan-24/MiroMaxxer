/* MicroMaxxer v0.9 Stage 2B2 opt-in hot/cold KV session.
 *
 * A v0.9 session is the existing opaque mmx_session_v06 handle: eval, reset,
 * destroy, last_profile, v0.7 workspace eval, v0.8 inspect and v0.8 rollback
 * all apply. What changes is the KV backend: the resident INT8 hot cache has
 * capacity H (hot_capacity) instead of the full context capacity and complete
 * blocks are demoted synchronously to a session-owned Stage 2A cold store file
 * on the same engine budget. The v0.8 resident path is unchanged and remains
 * the fallback when a caller does not opt in here.
 *
 * Position domains: session length, RoPE positions, cold record start_token
 * and reported logical length are global logical positions G = C + hot_len.
 * The hot cache index/length, hot append offset and hot truncation length are
 * hot-local positions hot_len. Callers never pass global positions to the
 * hot cache.
 *
 * Cold path ownership: cold_path must name a file that does not yet exist.
 * The session creates it exclusively (Stage 2A flock/lock + on-disk format
 * version 1) and owns it until destroy. The path is caller-owned: the file is
 * NOT unlinked on destroy or reset; reset truncates it to the 4096-byte
 * superblock. Create failure unlinks only the file that this create created.
 * No process-crash or power-loss durability is claimed.
 *
 * Reset/rollback failure contract: an explicit reset truncates the cold store
 * first; if that fails, session length, recurrent state, hot rows, cold
 * descriptors and file bytes are unchanged and the error is returned. If a
 * rollback replay fails, a cleanup reset is attempted; the rollback reports
 * length zero with the replay error only when that cleanup reset succeeds.
 * If cleanup reset (or an eval abort savepoint truncate) fails, the session
 * is poisoned: further eval/reset/rollback return the stored error without
 * mutating state, mmx_session_v09_inspect reports poisoned=1 and
 * poison_error, and destroy still releases all resources.
 *
 * No MoE, weight streaming, async I/O, io_uring, O_DIRECT or scheduler/Blood
 * integration is introduced by this API. */
#ifndef MMX_SESSION_V09_H
#define MMX_SESSION_V09_H
#include "mmx_session_v06.h"
#include "mmx_kv_cache.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t prefill_chunk;   /* 1..16; 0 => 16; effective Pmax */
    int32_t* cancel_flag;     /* optional aligned int32, polled during eval */
    mmx_kv_config kv;         /* must be MMX_KV_KIND_INT8 with flags == 0 */
    uint64_t hot_capacity;    /* H tokens: bounded hot cache capacity */
    uint32_t block_tokens;    /* B: 1..256 cold record/block granularity */
    uint32_t evict_tokens;    /* E: multiple of B, E >= B, H >= E + Pmax */
    uint64_t cold_max_blocks; /* 0 => 6 * ceil(context_capacity / B) */
    const char* cold_path;    /* caller-owned path; must not exist */
    uint32_t flags;           /* must be 0 */
} mmx_session_v09_config;

/* Create an opt-in hot/cold session. Returns MMX_OK and a session handle
 * usable with the existing v0.6/v0.7/v0.8 APIs, or a negative MMX_E_* with
 * *out = nullptr. Validation:
 *   - kv.kind == MMX_KV_KIND_INT8, kv.flags == 0  (else MMX_E_INVALID)
 *   - B in 1..256, E >= B, E % B == 0             (else MMX_E_INVALID)
 *   - H >= E + Pmax, H >= B, H <= context_capacity (else MMX_E_INVALID)
 *   - cold_max_blocks: 0 or >= 6*ceil(cap/B) and <= MMX_COLD_STORE_MAX_BLOCKS
 *   - cold_path non-empty; an existing path fails with MMX_E_STATE (Stage 2A
 *     create contract); missing/unwritable parent fails with MMX_E_IO.
 *   - insufficient budget fails with MMX_E_BUDGET; no file, fd/lock or budget
 *     hold is left behind. */
int mmx_session_v09_create(mmx_model_v06* model, void* budget,
                           const mmx_session_v09_config* config,
                           mmx_session_v06** out, int* err);

/* Hot/cold configuration, state, ownership and telemetry snapshot. All fields
 * are outputs; *out is zeroed before filling. logical_length == cold_tokens +
 * hot_tokens always holds for a non-poisoned session. */
typedef struct {
    uint32_t prefill_chunk;
    uint32_t block_tokens;
    uint32_t evict_tokens;
    uint32_t flags;
    uint32_t max_positions;
    int32_t poison_error;

    uint64_t hot_capacity;
    uint64_t cold_max_blocks;
    uint64_t context_capacity;
    uint64_t logical_length;
    uint64_t cold_tokens;
    uint64_t hot_tokens;

    uint64_t poisoned;
    uint64_t savepoint_active;
    uint64_t eval_tx_active;

    uint64_t demotions;
    uint64_t demoted_tokens;
    uint64_t evals_committed;
    uint64_t hot_attention_calls;
    uint64_t demotion_failures;
    uint64_t savepoint_abort_failures;

    uint64_t undo_records_max;
    uint64_t undo_bytes_current;
    uint64_t undo_bytes_peak;
    uint64_t undo_bytes_last_eval;
    uint64_t coordinator_meta_bytes;

    /* Stage 2A cold store (internal savepoint/reset extensions counted). */
    uint64_t cold_store_meta_bytes;
    uint64_t cold_store_scratch_bytes;
    uint64_t cold_file_bytes;
    uint64_t cold_committed_blocks;
    uint64_t cold_pending_blocks;
    uint64_t cold_generation;
    uint64_t cold_committed_token_end;
    uint64_t cold_record_bytes;
    uint64_t cold_marker_bytes;
    uint64_t cold_bytes_written;
    uint64_t cold_bytes_read;
    uint64_t cold_bytes_truncated;
    uint64_t cold_write_calls;
    uint64_t cold_read_calls;
    uint64_t cold_savepoint_aborts;
    uint64_t cold_resets;
    uint64_t cold_checksum_ns;
    uint64_t cold_io_ns;

    /* Batched cold attention context counters. */
    uint64_t cold_attention_meta_bytes;
    uint64_t cold_attention_scratch_bytes;
    uint64_t decode_calls;
    uint64_t chunk_decode_calls;
    uint64_t cold_blocks_read;
    uint64_t cold_attention_bytes_read;
    uint64_t cold_attention_ns;
    uint64_t cold_attention_checksum_ns;
    uint64_t cold_attention_io_ns;
    uint64_t cold_attention_read_io_ns;
    uint64_t cold_attention_last_blocks;
    uint64_t cold_attention_last_positions;
    uint64_t cold_tokens_processed;
    uint64_t hot_tokens_processed;

    /* Bounded hot INT8 cache (H capacity), from mmx_kv_cache_inspect. */
    uint64_t hot_data_bytes;
    uint64_t hot_metadata_bytes;
    uint64_t hot_scratch_bytes;
    uint64_t hot_attention_ns;
    uint64_t hot_append_count;
} mmx_session_v09_info;

/* Returns MMX_E_INVALID for null args or a non-v0.9 session. Works while
 * poisoned so callers can inspect the stored error. */
int mmx_session_v09_inspect(const mmx_session_v06* session,
                            mmx_session_v09_info* out);

#ifdef __cplusplus
}
#endif
#endif
