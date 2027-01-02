# MicroMaxxer v0.9 Stage 2B2 — Hot/Cold KV Eviction Design and Risk Assessment

**Date:** 2027-01-01
**Repository:** `/home/aakaa/Projects/micromaxxer-v0.1`
**Baseline:** `88e3a6ecee8c3e0a95d4092139f1a8308a16f533` (clean worktree; no implementation changed by this document)
**Status:** Design revised per review and approved in principle (see §13); Stage 2B2 implementation proceeds immediately after this revision. Implementation files are not yet changed at the time of this revision.

Evidence labels: `[Repo fact]` read from source; `[Measured]` from existing result logs; `[Proposal]` design decision not yet implemented; `[Risk]` known hazard with mitigation; `[Unverified]` not measured.

---

## 0. Scope and what this design refuses to do

In scope when approved:

- Opt-in session-level hot/cold KV tier on top of the existing v0.8 INT8 backend, Stage 2A cold store and Stage 2B1 streaming cold attention.
- Bounded hot-window token residency (`H` tokens), full-block demotion to the cold store, transactional multi-layer demotion, rollback/replay/reset/destruction cleanup, explicit budget accounting, CRC/I/O overhead controls, and a session-level benchmark/test harness.
- C API documentation, focused tests, full regression runs, reproducible benchmarks and final GO/NO-GO report.

Explicitly out of scope:

- MoE, expert caches, weight streaming, weight residency changes, model/recurrent architecture changes.
- Asynchronous I/O, background prefetch, `io_uring`, `O_DIRECT`, scheduler/Blood integration.
- Unverified KV compression or cross-layer codecs.
- Applying Workstream B patches (`/tmp/mmx-v09-b/` remains unapplied).
- Modifying model files or any historical benchmark/test results.
- Claiming crash/power-loss durability (Stage 2A does not claim it; Stage 2B2 does not add fsync).

The v0.8 resident path (`mmx_session_v08_create` and `mmx_kv_cache_attention`) remains the reference and fallback. A caller that does not opt into the v0.9 hot/cold API gets bit-for-bit the existing v0.8 lifecycle and allocation.

---

## 1. Phase 0 findings that constrain the design

### 1.1 Resident v0.8 KV cache `[Repo fact]`

- `mmx_kv_cache` allocates resident INT8 storage for the full `capacity` at create time:
  - `data_bytes` = `2 * 6 * capacity * 512` INT8 codes + `4 * 6 * capacity * 2 * 4` bytes scales = **6,240 B/token** across 6 layers (plus 64-byte alignments).
  - `scores` scratch = `capacity * sizeof(float)` under `kCache`.
  - Metadata under `kSchedulerMetadata`.
  - Source: `src/kv_cache.cpp:346-520`.
- INT8 layout is `[layer][capacity][width]` for `kq8`, `vq8`, `kscale`, `vscale`; scales are `[layer][capacity][head]` (`src/kv_cache.cpp:156-182`, `src/kv_cache.cpp:500-518`).
- `mmx_kv_cache` has one global `length`; there is no per-layer truncation, no eviction, no row move, no capacity shrink. `rollback_tx` restores only `tx_start_length`; `reset` zeroes the full data allocation (`src/kv_cache.cpp:619-650`).
- Attention (`mmx_kv_cache_attention`) requires `past == cache->length` and reads rows `[0, past)` directly. It cannot represent an external cold prefix or a hot tail whose physical rows start at zero (`src/kv_cache.cpp:657-690`).
- Quantization is deterministic per row; copying already-quantized INT8 codes/scales to the cold store does not re-encode and preserves the exact resident INT8 oracle values (`src/kv_cache.cpp:156-182`).

### 1.2 Session lifecycle `[Repo fact]`

- `mmx_session_v08_create` always creates a full-capacity cache with `capacity = model->context_capacity` (`src/session_v06.cpp:800-845`). Session owns `rec_states`, `token_history`, `chunk_k/v`, budget holds, and `cache` (`src/session_v06.cpp:38-72`).
- `eval_impl` begins a cache transaction; runs chunks of up to `prefill_chunk` (<=16) through all 24 blocks; each attention layer calls `mmx_kv_cache_attention(cache, layer, q_rope, chunk_start, local_k, local_v, P)` before the chunk is appended; after all blocks the chunk's K/V for all 6 layers is appended once (`src/session_v06.cpp:293-406`); on success commits the cache tx; on error/cancel the `BackendTx` destructor rolls back the cache tx and session length/recurrent state/token history are untouched (`src/session_v06.cpp:151-168`, `src/session_v06.cpp:448-465`).
- `mmx_session_v08_rollback` resets the session then re-decodes `token_history[0,new_length)` from zero; on replay failure it resets again (`src/session_v06.cpp:784-820`). Reset zeroes recurrent state and cache (`src/session_v06.cpp:617-635`).
- `mmx_session_v06_reset` and `mmx_session_v06_destroy` currently know only the resident cache/raw float KV (`src/session_v06.cpp:42-68`, `src/session_v06.cpp:617-635`).

### 1.3 Cold store Stage 2A `[Repo fact]`

- File: 4096-byte superblock; append-only records (144-byte header + 1040 B/token payload, CRC-64 per record); commit markers (64-byte header + full snapshot of all committed 64-byte descriptors, CRC-64 over marker). Open scans backward for latest valid marker; incomplete trailing bytes ignored (`include/mmx_kv_cold_store.h`, `src/kv_cold_store.cpp`).
- `mmx_cold_store_commit_tx` rewrites **all** committed descriptors into every marker, so total marker write bytes over `N` commit operations is `O(N^2)` descriptors; failed marker writes advance `append_off` leaving unreachable bytes (`src/kv_cold_store.cpp:1180-1260`).
- `mmx_cold_store_read_block` performs a fresh `pread` and full-record CRC-64 check on every call; it validates descriptor identity and checksum (`src/kv_cold_store.cpp:1270-1365`).
- There is no truncate/reset/savepoint/remove API. Pending blocks are invisible until commit. `tx_active` is exclusive. Exclusive writer ownership uses `flock(LOCK_EX|LOCK_NB)` (`src/kv_cold_store.cpp:1043-1100`).
- Metadata/scratch are budgeted: store metadata under `kSchedulerMetadata`, one record buffer + 8192-byte aux buffer under `kCache`.
- Cold attention (`src/kv_cold_attention.cpp`) expects:
  - committed cold blocks of `layer` exactly covering logical prefix `[0,cold_tokens)` with no gaps/overlaps/straddles;
  - `hot_kv` as an INT8 cache whose `length == hot_tokens` and whose rows `[0,hot_tokens)` hold logical positions `[cold_tokens, cold_tokens+hot_tokens)`;
  - one explicit local K/V row for the current token;
  - single-token `P=1` decode only; output copied to caller only after all reads/math and final cancel poll succeed.
- Stage 2B1 measurement `[Measured]` (`results/v09-stage2b1-report.md` §4): at context 4096 a single layer's cold attention rereads 4.26–4.30 MB per decode and costs ~55–65 ms median on the real HDD for one layer, of which CRC is 14–19 ms; all 6 layers would be ~25.6 MB/token and roughly 6× the single-layer cost. This is a trade-off, not a speedup.

### 1.4 Existing tests/benchmarks and gaps `[Repo fact]`

- Stage 2A tests (`tests/test_cold_store_v09.py`) cover transaction visibility, corruption, I/O faults/cancel, reopen.
- Stage 2B1 tests (`tests/test_cold_attention_v09.py`) cover streaming decode vs resident INT8 oracle, block sizes, missing/straddling/overlap, corruption, cancel/failure isolation, budget accounting.
- v0.8 tests cover exact/INT8/INT4/shared backends and session rollback (`tests/test_kv_cache_v08.py`, `tests/test_session_v08.py`).
- No existing test covers hot/cold migration, session ownership of a cold store, multi-layer demotion atomicity, rollback across demoted blocks, or budgeted undo state.

### 1.5 Phase 0 conclusion

The smallest safe integration is a **session-owned coordinator** that:

1. replaces the full-capacity INT8 hot cache with a bounded-capacity INT8 hot cache (`H` tokens), so resident KV memory is actually smaller at create time;
2. owns a fresh exclusive cold store file + cold-attention context;
3. demotes only complete block ranges from the front of the hot cache to the cold store, atomically across all 6 layers, committing cold data **before** releasing hot rows;
4. keeps the existing v0.8 cache, cold store format, and cold-attention math intact, adding only the small APIs needed for session transactions, snapshots, batch decode, and inspection.

---

## 2. State model and invariants `[Proposal]`

At every stable point (after create, successful eval, reset, rollback):

- `L` = committed session length (`s.length`).
- `C` = `cold_tokens`: number of logical history tokens resident in the cold store, always a multiple of `block_tokens` `B`.
- `hot_len = L - C`, with `0 <= hot_len <= H`.
- For **each** of the 6 layers, the cold store's committed descriptors form an exact contiguous cover of `[0, C)` by full blocks of `B` tokens (no gaps, no overlaps, no straddles). All 6 layers have the same block boundaries and token counts.
- The hot INT8 cache has physical rows `[0, hot_len)` encoding logical tokens `[C, L)`, with all 6 layers present. Its `length` is `hot_len`, not `L`.
- Attention for query position `p = C + hot_len + j` (local chunk index `j`) sees:
  - cold blocks layer rows `[0,C)`;
  - hot rows `[0,hot_len)` representing `[C,C+hot_len)`;
  - local chunk rows `0..j` of the current chunk, logically at `[C+hot_len, ...)`.
- The current chunk's new K/V is not yet in the hot cache during its attention pass; it is appended after all 6 attention layers finish the chunk. This matches existing session ordering and eliminates intra-chunk layer skew.

Invariants enforced by assertions/tests:

- **I1 (tier partition):** cold blocks cover exactly `[0,C)` for all layers; hot rows cover exactly `[C,L)` reindexed from 0.
- **I2 (atomic visible advance):** cold store committed view never contains a block subset for only some layers/blocks of a demotion batch.
- **I3 (commit-before-release):** hot rows are not shifted/overwritten until the cold marker for those rows has been successfully committed.
- **I4 (transaction isolation):** failed/cancelled `eval` and failed `reset` leave the prior stable `(L,C,hot rows,recurrent states,cold committed descriptors,on-disk cold bytes)` unchanged. For rollback, an initial cold reset failure leaves the session unchanged and returns the error. If rollback replay fails, the cleanup reset must succeed before reporting length zero; if that cleanup reset also fails (e.g. cold-store `ftruncate`/reset error), the session is marked **poisoned** and the explicit cleanup error is returned (no false zero-length claim; further eval/reset/rollback return the poison error until destroy).
- **I5 (bounded memory):** all persistent/temporary allocations are reserved under existing `MemoryBudget` categories; no allocation is hidden from budget or from inspection.
- **I6 (no silent eviction):** a budget/I/O/cancel error during demotion never drops resident rows without a successful cold commit; it returns an error and leaves the session unchanged.

---

### 2.1 Separate position domains (hard rule) `[Proposal]`

Two distinct position domains must never be conflated:

| Domain | Value | Used for |
|---|---|---|
| **Global logical position** | `G = cold_tokens + hot_len` (before a chunk) / `chunk_start + i` during a chunk | RoPE absolute positions (`p.past_length + i`), session reporting/inspection (`length`), cold block `start_token` positions, local chunk row absolute positions, token history indexing, response length |
| **Hot-local position** | `Hpos = hot_len` (before append) / `hot_len - D` after demotion | `mmx_kv_cache` row indexing, `mmx_kv_cache_attention` `past` when `C==0`, `mmx_kv_cache_append` `past` argument, `mmx_kv_cache_rollback` length, hot cache `length` field, hot row shifting |

Audit of every path that touches position domains:

- **Initial cache-length validation (eval entry):** must NOT compare `hot->length` with `s.length`. Validate `hot->length == s.length - C` and `C <= s.length`, i.e. hot cache length is the hot-local token count, not the global session length. Existing v0.8 check `ci.length != s.length` remains unchanged only when coordinator is absent.
- **Layer attention dispatch:** `params->base.past_length` is the global `chunk_start` used by RoPE; the coordinator validates `past_length == C + hot_len`, then:
  - `C == 0`: `mmx_kv_cache_attention(hot, layer, q_rope, past=hot_len, ...)`; here global equals hot-local (`C=0`, `chunk_start=hot_len`) by construction;
  - `C > 0`: cold chunk decode receives `cold_tokens=C` and `hot_tokens=hot_len`; it constructs global positions as `C + hot_len + local_j`, while hot rows are read at hot-local indices `[0, hot_len)`. Cold record `start_token` is global.
- **Append after attention/demotion:** `mmx_kv_cache_append(hot, past=hot_len_after_demotion, P, kp, vp, cancel)` uses **hot-local** offset only. Must never pass global `chunk_start` as the hot cache append offset after any eviction (`cold_tokens > 0`); passing global would write out of bounds or fail `past != cache->length`.
- **Rollback/eval abort:** hot cache length restored to `hot_len0 = L0 - C0` via hot-local `mmx_kv_cache_rollback_tx` / explicit length; coordinator restores undo rows at hot-local indices. Cold store descriptors are restored/truncated in global positions.
- **Reset/rollback:** after cold reset success, `C=0`, `s.length=0`, hot cache length reset to `0`; both domains coincide. Replay advances logical global `L` and hot-local `hot_len`, with `C` increased by demotions.
- **Inspect/stats:** `mmx_session_v09_inspect` reports both `logical_length` (global `L`), `cold_tokens` (global prefix count `C`), `hot_tokens` (hot-local `hot_len`), and `hot_capacity`; invariant `logical_length == cold_tokens + hot_tokens`. `mmx_kv_cache_inspect`/`v08_inspect` reports hot local `length=hot_len`, `capacity=H`.
- **Cold store:** all `start_token`/descriptor offsets and commit markers are global token positions; cold-attention prefix validation requires exact coverage of global `[0,C)`.

Any code path that needs a cache `past` or append offset must derive it from coordinator `hot_len`, never from `s.length` or `chunk_start`.

---

## 3. Ownership boundary and configuration

### 3.1 New opt-in session API `[Proposal]`

New header `include/mmx_session_v09.h` (existing v0.8 ABI and structs unchanged):

```c
typedef struct {
    uint32_t prefill_chunk;   /* 1..16; 0 => 16; effective max chunk P */
    int32_t* cancel_flag;     /* optional aligned int32 */
    mmx_kv_config kv;         /* must be MMX_KV_KIND_INT8; flags=0 */
    uint64_t hot_capacity;    /* H tokens; bounded hot cache capacity */
    uint32_t block_tokens;    /* B: 1..256; cold record/block granularity */
    uint32_t evict_tokens;    /* E: multiple of B, <= H; batch demotion target */
    uint64_t cold_max_blocks; /* 0 => 6 * ceil(context_capacity / B) */
    const char* cold_path;    /* caller-owned path; must not exist */
    uint32_t flags;           /* must be 0 */
} mmx_session_v09_config;

int mmx_session_v09_create(mmx_model_v06* model, void* budget,
                           const mmx_session_v09_config* cfg,
                           mmx_session_v06** out, int* err);

typedef struct { /* hot/cold-specific counters + config */ } mmx_session_v09_info;
int mmx_session_v09_inspect(const mmx_session_v06* session,
                            mmx_session_v09_info* out);
```

- The returned handle is the existing `mmx_session_v06*`; existing `eval`, `reset`, `destroy`, `last_profile`, `v07` workspace eval, `v08_inspect`, and `v08_rollback` APIs apply to it (documented behavior below). No existing struct is resized.
- `mmx_session_v08_create` never sets a coordinator; its behavior and allocation stay identical.
- Creation validates:
  - `kv.kind == MMX_KV_KIND_INT8`, `kv.flags == 0`; rejects exact/INT4/shared in hot/cold mode with `MMX_E_INVALID` (no silent conversion).
  - `B` in `1..256`; `E` multiple of `B`, `E >= B`; `H` such that `H >= E + effective_prefill_chunk` (guarantees a demotable full block always exists when append would overflow) and `H <= context_capacity` and `H >= B`; `cold_max_blocks >= 6 * ceil(capacity/B)` if provided, bounded by `MMX_COLD_STORE_MAX_BLOCKS`.
  - `cold_path` nonempty and not existing: session creates a fresh cold store using `mmx_cold_store_create(path, budget, cfg, ...)` and owns it exclusively for its whole lifetime. Resume/open-existing-store is not supported in Stage 2B2; the path is never a model directory (caller supplies it; API docs state caller owns path and must remove it if desired after destroy).
- Failure cleanup: any failed step destroys already-created objects, closes fd/lock, releases holds, unlinks only the file this create just created (consistent with Stage 2A create), and returns negative `MMX_E_*` with `*out = nullptr`.

### 3.2 Ownership, borrowing, and destruction order `[Proposal]`

**Single ownership:** `SessionImpl` remains the sole owner of the hot `mmx_kv_cache` (`SessionImpl.cache`) and destroys it exactly once. The coordinator (`mmx_kv_hot_cold`) **borrows** the hot-cache pointer; it must never destroy, free, or replace it, and its destructor must not touch the borrowed pointer after release. The coordinator owns only the cold store, cold-attention context, and transaction undo state.

| Resource | Sole owner | Coordinator role | Destruction order / lifecycle |
|---|---|---|---|
| Hot INT8 `mmx_kv_cache` (`capacity = H`, `length = hot_len`) | **SessionImpl (`s.cache`)** | Borrowed raw pointer only; reads/appends/shifts via existing cache APIs, resets on session reset | Destroyed by `SessionImpl` destructor **after** coordinator is detached/destroyed; exactly one `mmx_kv_cache_destroy(s.cache)` call |
| Coordinator (`mmx_kv_hot_cold`) | SessionImpl (`unique_ptr`/raw owned field) | Owns cold tier resources and borrows `s.cache` | Destroyed before `s.cache`; destructor frees undo, cold ctx, cold store, releases its own holds; does not destroy hot cache |
| Cold `mmx_cold_store` (fresh file, exclusive flock) | Coordinator | Owns store exclusively | Closed/destroyed inside coordinator destructor (after cold-attention context, before coordinator memory); releases fd/lock and budget holds |
| Cold attention context (`block_tokens=B`, max chunk `P`) | Coordinator | Owns context | Destroyed inside coordinator destructor before cold store |
| Undo buffers for pre-eval hot rows | Coordinator, lazy per demotion batch, budgeted | Owns temporary transaction state | Released at end of every eval (success or abort) and in coordinator destructor safety fallback |
| Cold-store savepoint (scalar metadata + pre-eval file size) | Cold store internal | Uses via coordinator | Active during eval transaction only; inactive by coordinator destruction after successful/aborted eval |
| Session metadata (`coordinator` pointer etc.) | SessionImpl meta hold extended | — | Destroyed with session |

Destruction order in `SessionImpl::~SessionImpl` / `mmx_session_v06_destroy`:

1. Assert/ensure no in-flight eval (session API is single-threaded; destructor not called concurrently with eval).
2. Free/release any undo state if present.
3. Destroy cold-attention context (releases its `kSchedulerMetadata`/`kCache` holds).
4. Destroy cold store (closes fd/lock, deletes buffers, releases its `kSchedulerMetadata`/`kCache` holds).
5. Destroy coordinator object (must not destroy `s.cache`).
6. Destroy hot cache once: `mmx_kv_cache_destroy(s.cache)` then null `s.cache` (releases `kAttentionKv`/`kSchedulerMetadata`/`kCache` holds).
7. Delete/free session arrays (`rec_states`, `chunk_k`, `chunk_v`, `token_history`, raw `kv` if any) and release remaining session holds (`rec_hold`, `meta_hold`, `chunk_hold`).
8. No double free, no use-after-free, no leaked budget category. A repeated create/eval/destroy loop test must verify exact budget baseline and run clean under ASan/TSan.

Existing `SessionImpl.cache` points at the **hot** cache so all existing accessors (`v08_inspect`, chunk buffers) remain meaningful. `mmx_session_v08_inspect` on a hot/cold session reports the bounded hot cache; `mmx_session_v09_inspect` reports combined logical/cold/hot counters.

### 3.3 Hot/cold attention dispatch `[Proposal]`

- Add an ABI-safe entry point instead of resizing `mmx_attention_v08_params`: `mmx_qwen35_attention_v09_run(const mmx_attention_v08_params* params, void* hot_cold, ...)` in a new/internal header; `mmx_qwen35_attention_v08_run` remains unchanged and calls the shared implementation with `hot_cold = nullptr`.
- Inside the attention step:
  - If `hot_cold` is null: existing `mmx_kv_cache_attention` path exactly as v0.8.
  - If `hot_cold` is present:
    - Validate `params->base.past_length == C + hot_len` and that all 6 layers share the same partition.
    - If `C == 0`: call existing `mmx_kv_cache_attention(hot, layer, q_rope, chunk_start=hot_len, local_k, local_v, P, out, cancel)` (resident fast path, exact v0.8 numerical path).
    - If `C > 0`: call the new batched cold decode `mmx_cold_attention_decode_chunk(...)` with `cold_tokens=C`, `hot_kv=hot`, `hot_tokens=hot_len`, `P<=max_positions`, local rows `[P]`. It reads each committed cold block once for all `P` queries, folds hot rows and triangular local rows, and writes `context_out` only after full success and a final cancel poll.
- Session eval in hot/cold mode keeps the existing chunk loop (`P = min(prefill_chunk, n_tokens - pos_done)`) and 24-block order. It does not force `P=1`. This preserves model prefill parallelism and makes chunked cold attention a bounded linear extension of Stage 2B1.

### 3.4 Batched cold attention extension `[Proposal]`

Additions to `include/mmx_kv_cold_attention.h` (existing API unchanged):

```c
int mmx_cold_attention_create_ex(void* budget, uint32_t block_tokens,
                                 uint32_t max_positions,
                                 mmx_kv_cold_attention** out, int* err);
int mmx_cold_attention_decode_chunk(
    mmx_kv_cold_attention* ctx, mmx_cold_store* store, uint32_t layer,
    uint64_t cold_tokens, const float* q_rope, /* [P][2048] */
    mmx_kv_cache* hot_kv, uint64_t hot_tokens,
    const float* local_k, const float* local_v, /* [P][512] */
    uint32_t n_positions, /* 1..max_positions */
    float* context_out,   /* [P][2048], written only on full success */
    const int32_t* cancel);
```

- Scratch is sized from `B` and `max_positions` (not from history or block count):
  - one block buffer `align64(B * 1040)`;
  - per-query online-softmax state `P * (8*256*8 B acc + 16 B max/l)` and output staging `P * 8192 B`;
  - context metadata under `kSchedulerMetadata`; scratch under `kCache`.
- `max_positions` is bounded to `MMX_COLD_ATTN_MAX_POSITIONS` (16, matching session `prefill_chunk`). Existing `mmx_cold_attention_create` is equivalent to `max_positions=1` and keeps its current info layout/behavior. New inspect fields (or a v2 inspect struct) report `max_positions`, state/output bytes, decode calls, etc.
- Math is the same double-precision online softmax over INT8 codes/scales and current local rows; scalar/AVX2 INT8 dot dispatch is reused unchanged. Existing single-token tests remain the oracle; chunk outputs for each query match the resident INT8 oracle within the same declared tolerances.
- Error/cancel leaves all `P` output rows untouched, hot cache/store/budget unmodified.

---

## 4. Eviction policy and demotion eligibility

### 4.1 Configured policy `[Proposal]`

- `H` (`hot_capacity`): maximum resident hot tokens across all 6 layers = `H * 6,240 B` data (plus cache metadata/scratch), replacing `capacity * 6,240 B`.
- `B` (`block_tokens`): cold record size and demotion alignment; one cold record per layer per block.
- `E` (`evict_tokens`): target demotion batch, multiple of `B`; default recommendations in docs/tests: `B=64`, `E=256`, `H=512` (or `H=1024`); users may choose others within validation rules.
- No time-based or background eviction. Eviction happens synchronously at chunk append time, inside the eval transaction, only when space is needed.
- Hysteresis: after a demotion at least `E` tokens are removed, so the next `E - P` appended tokens do not trigger another demotion/commit.

### 4.2 Demotion trigger

After a chunk's attention pass completes for all 24 blocks and before appending that chunk's K/V to the hot cache for all layers:

1. `hot_len` currently represents pre-chunk history `[C, chunk_start)`.
2. If `hot_len + P > H`:
   - `need = hot_len + P - H` tokens must be freed.
   - Maximum demotable from the front without touching the pending chunk is `full = floor(hot_len / B) * B` (only full blocks whose 6 layers are present).
   - `D = round_up(max(E, need), B)`; if `D > full`, `D = full`.
   - Validation guarantees `D >= need` and `D > 0` whenever triggered: if `hot_len < B`, then `hot_len + P <= (B-1) + P <= H - 1` because `H >= B + P`, so no demotion is needed. If `hot_len >= B`, `full >= B` and demoting all full blocks leaves remainder `< B <= H - P`, so all needed space is available.
3. Demote exactly `D` tokens `[C, C+D)` (all 6 layers, full blocks of `B`). Note: `C+D <= chunk_start <= L_tentative` always because `D <= hot_len`.
4. After successful demotion, append the chunk's K/V for all 6 layers to hot rows `[hot_len-D, hot_len-D+P)` using existing `mmx_kv_cache_append(hot, past=hot_len-D, P, ...)`; new `hot_len = old hot_len - D + P`.
5. `C += D`; session logical length advances only at eval commit.

During a chunk, `C`/`hot_len` do not change, so all 6 attention layers see identical `(C, hot_len, chunk_start)` positions and local rows; this is the positional-consistency invariant across layers.

### 4.3 Demotion eligibility rules (hard)

A range `[C, C+D)` is eligible only if all hold:

- `D > 0`, `D % B == 0`, `D <= hot_len`, `C % B == 0`;
- all 6 layers have hot rows `[0,D)` populated and synchronized (guaranteed by chunk-boundary append; never demote mid-chunk between layers);
- no cold-store transaction active from an earlier operation (each demotion owns its own tx; savepoint may be active);
- `store.committed_count + (layers * blocks_in_D) <= max_blocks` (checked before writes; error `MMX_E_RANGE` otherwise);
- cancel flag not set before starting the batch (checked before cold writes and before commit);
- the batch will not be "evicted" by a budget failure: all required temporary/undo allocations are acquired before cold commit or before releasing any hot row.

Tokens from the pending chunk being evaluated are never eligible (they are still in session chunk arrays). Partial blocks are never demoted; only the oldest full blocks are removed.

### 4.4 Demotion protocol (commit-before-release barrier)

For each demotion batch of `D` tokens = `D/B` blocks × 6 layers:

1. **Prepare undo (if pre-eval rows overlap):** compute `p = max(0, min(L0, C+D) - C)` where `L0` is session length at eval begin. If `p > 0`, acquire a lazy undo buffer sized `6 * align64(p * 1040)` under `kCache` and copy the hot rows for logical positions `[C, C+p)` from all 6 layers before any shift (`new[]` failure releases hold and returns `MMX_E_BUDGET`). If budget acquisition fails, return `MMX_E_BUDGET` immediately; no cold write occurs, no hot row is released, session eval abort path restores any earlier batches.
2. **Cold transaction writes:** `mmx_cold_store_begin_tx(store)` (if not already; per-batch commit ends it). For each block `b` in `[0, D/B)` and each layer `l` in `0..5`, copy the already-quantized INT8 rows `[C - C0? no: hot row index b*B ..]` — concretely hot rows `[b*B, (b+1)*B)` for layer `l` — and call `mmx_cold_store_append_block(store, l, C + b*B, B, k_codes, v_codes, k_scales, v_scales, cancel)`. No re-quantization, no float recomputation. Any append error/cancel: call `mmx_cold_store_rollback_tx(store)`, return the error; committed state and hot rows untouched.
3. **Cold commit:** call `mmx_cold_store_commit_tx(store)`. This writes the single marker snapshot containing all previous committed descriptors plus the entire 6-layer × blocks batch. On failure (or active tx after failure), call `mmx_cold_store_rollback_tx(store)` if active and return the error. **No hot row has been modified or released yet.** Partial/unreachable record/marker bytes are handled by the eval savepoint abort (file truncated to pre-eval size, §5).
4. **Release hot rows:** only after `commit_tx` returns `MMX_OK`:
   - copy/shift per layer for `kq8`, `vq8`, `kscale`, `vscale`: move rows `[D, hot_len)` to `[0, hot_len-D)` (`memmove`), set `hot->length = hot_len - D`;
   - update coordinator `C += D`, `hot_len -= D`.
   - If cancel was raised during commit, finish the release (commit is already durable-in-process) and let the eval transaction notice cancellation; eval abort then restores pre-eval hot rows from undo and truncates the cold savepoint so callers observe an unchanged session.
5. **Free undo only at eval end** (success or abort), not per batch, because multiple batches may accumulate pre-eval undo records.

If a step fails before step 3 commits, no resident data was lost. If step 3 commits, the data exists in cold store before any hot row is overwritten, satisfying I3. The only non-fallible work after commit is memory copying/pointer updates.

### 4.5 Multi-layer commit atomicity

- All 6 layers and all blocks of a batch are appended as one cold transaction and published by one `mmx_cold_store_commit_tx` marker. Stage 2A `commit_tx` either publishes a marker that makes all pending descriptors visible in memory, or leaves `committed` unchanged and `tx_active` true on failure.
- Incomplete multi-layer writes before marker (e.g., layer 0..3 written, layer 4 `append_block` fails, or marker pwrite fails partway) never affect `committed` descriptors; coordinator rolls back the cold tx; eval aborts and truncates the savepoint, so neither cold metadata nor file bytes expose a partial batch.
- Because `C` advances only when all 6 layers' blocks for the batch are committed, `I1`/`I2` hold for every observable state.

---

## 5. Session transaction, failure/cancel, savepoint and undo

### 5.1 Eval transaction sequence

At entry to `eval_impl` when a coordinator exists:

1. Validate args / capacity / cancellation as today (no state mutation on overflow/invalid/cancel).
2. Validate invariant: `hot->length == s.length - C`, cold store committed prefix matches `C` for all layers (metadata-only check).
3. Start **hot transaction:** `mmx_kv_cache_begin_tx(hot)` snapshots `hot_len`.
4. Start **cold savepoint:** `cold_store_savepoint_begin(store)` records in O(1) scalar metadata:
   - pre-eval `file_size = append_off` (stable file ends at append_off),
   - `committed_count`, `committed_token_end`, `generation`, `last_marker_offset`, `append_off`, `next_record_id`,
   - coordinator `C0 = C`, `L0 = s.length`, `hot_len0 = hot->length`,
   - clears undo record list.
   No I/O, no descriptor copy (existing `committed[0..committed_count)` entries are never modified in place by later appends; only entries at indices >= count are written by commits).
5. Run chunks. Each chunk:
   - attention (cold chunk decode or resident if C==0) — no coordinator state change except telemetry counters;
   - if `hot_len + P > H`, demotion protocol (§4.4), possibly multiple? `D` computed once per trigger; if batch demotion size D computed as above covers need, one batch per chunk suffices (unless cancel/failure); note if `D` capped to `full` it is still >= need by proof.
   - append chunk K/V for all 6 layers to hot cache at `past = hot_len`; update coordinator hot_len and session tentative length. (Session `s.length` itself remains old until success; local `chunk_start` tracks tentative positions.)
   - logits path unchanged.
6. On success:
   - final cancel poll as today;
   - `cold_store_savepoint_commit(store)` (drops savepoint; committed records/markers remain);
   - `mmx_kv_cache_commit_tx(hot)` (no fallible ops);
   - free all undo buffers (release budget holds);
   - commit session recurrent shadow state, `s.length = old + n_tokens`, token history, logits (existing code).
   - Ordering: cold savepoint commit and hot cache commit are non-fallible (just flag clear); if a last-moment cancellation/error is detected before this, abort path runs instead.
7. On any error/cancel at any point before success commit:
   - **abort eval transaction** helper:
     a. If cold `tx_active`, `mmx_cold_store_rollback_tx`; ignore state errors to proceed to truncate.
     b. Restore hot pre-eval contents using undo records: let `p_total = max(0, min(C_current, L0) - C0)` (number of pre-eval tokens demoted this eval), `suf = max(0, L0 - max(C_current, C0))` (pre-eval rows still in hot at rows `[0, suf)`):
        - per layer, memmove rows `[0,suf)` to `[p_total, p_total+suf)` (right shift; backward copy);
        - per layer, copy undo batch records (in position order, `[C0, C0+p_total)`) into rows `[0,p_total)`;
        - set `hot->length = hot_len0` (uncommitted tentative rows discarded, even if some were demoted to cold during this eval).
     c. `mmx_cold_store_savepoint_abort(store)`: `ftruncate(store->fd, pre_file_size)` then restore scalar metadata (`committed_count`, `committed_token_end`, `generation`, `last_marker_offset`, `append_off`, `next_record_id`), clear pending/tx state. This removes all records and markers written during the failed eval from disk, so reopen also sees the pre-eval committed state and no stale blocks remain. If `ftruncate` fails (`MMX_E_IO`), mark the session/cold store poisoned (`MMX_E_IO` on further operations) rather than pretending recovery; this is a hardware/OS failure path outside deterministic pwrite/pread faults.
     d. `mmx_kv_cache_rollback_tx(hot)` to close tx (length already restored; double-safe).
     e. free undo buffers and reset coordinator `C = C0`, `L = L0`.
   - Session `s.length`, recurrent states (shadow copy only), token history, logits remain untouched because existing commit copy never ran.
   - Return the original error/cancel code; `stats->error` records it; `stats->context_length_after == old length`.
8. Undo buffer budget failure in a demotion returns `MMX_E_BUDGET`; abort helper restores earlier demotions of this eval and truncates cold file; session unchanged; no eviction happened.

### 5.2 Why not keep the cold store transaction open for the whole eval?

- Requirement: cold **commit before resident release**. The cold marker must be written before hot rows are shifted out, otherwise a later failure could find resident rows overwritten without committed cold data. Per-batch commit gives that guarantee.
- Session-level savepoint/truncate makes those intermediate commits invisible/reverted if the enclosing eval fails or is cancelled. It uses O(1) metadata and `ftruncate` rather than writing a compensating full-snapshot marker; no rollback read-back from disk is needed.

### 5.3 Cold store extensions (internal)

New internal operations (declared in `src/kv_cold_store_internal.hpp`; no public Stage 2A ABI change required, optional read-only info counters exposed via inspect):

```cpp
int cold_store_savepoint_begin(mmx_cold_store* s);
int cold_store_savepoint_commit(mmx_cold_store* s);
int cold_store_savepoint_abort(mmx_cold_store* s);
int cold_store_reset_empty(mmx_cold_store* s); /* exclusive writer only */
```

- `savepoint_begin`: rejects if savepoint or append tx active; O(1).
- `savepoint_commit`: rejects if append tx active; clears savepoint; no I/O.
- `savepoint_abort`: rolls back active append tx in memory; `ftruncate(fd, pre_file_size)`; restores scalar fields and descriptor count; clears savepoint. Zeroes descriptor slots beyond restored count (cheap loop over count..old_count) to avoid stale metadata if later code misreads; optional.
- `reset_empty`: requires no active tx/savepoint/active write; `ftruncate(fd, 4096)` keeps superblock; resets in-memory committed/pending/generation/append_off/next_record_id/last_marker_offset; keeps fd/flock. On failure leaves fields unchanged, returns `MMX_E_IO`.
- New telemetry fields in `mmx_cold_store_info` (append-only struct extension would break ABI; use new `mmx_cold_store_info_v2`/inspect function or internal counters surfaced via session v0.9 inspect): committed marker bytes, aborted bytes truncated, savepoint active, record/write bytes. Keep old `mmx_cold_store_inspect` unchanged.
- All savepoint/reset operations are single-writer under the existing flock; nested savepoint rejected. `ftruncate` does not claim crash durability; it only makes in-process failure abort restore file bytes.

### 5.4 Reset, rollback/replay, destruction (failure ordering)

- **`mmx_session_v06_reset` (hot/cold session):**
  1. Validate session; if poisoned, return the stored poison error without touching any state.
  2. Call `cold_store_reset_empty` **first** (requires no active tx/savepoint, ftruncates to the 4096-byte superblock, resets committed/pending descriptors and scalar fields). If it fails (`MMX_E_IO`), return that error immediately: session length, recurrent states, hot cache rows/length, coordinator `C`, and cold file metadata/bytes remain exactly as before. The session is not poisoned by a failed explicit reset because nothing was modified.
  3. Only after cold reset succeeds: clear recurrent states, reset hot cache (`mmx_kv_cache_reset`, zeroes bounded H allocation, length 0), set `s.length=0`, coordinator `C=0`, release any undo state (eval is not concurrent).
  4. Return `MMX_OK`.
- **`mmx_session_v08_rollback(session, new_length)` (hot/cold session):**
  - Validate; if poisoned return poison error. `new_length > s.length` -> `MMX_E_RANGE`; equal -> no-op `MMX_OK`.
  - Call the reset path first. If that initial reset fails, restore `cancel_flag` and return its error with the session unchanged (no cleanup reset attempt that could mutate state).
  - On reset success (cold file empty, hot/recurrent cleared, length 0), when `new_length > 0` re-decode `token_history[0,new_length)` through `eval_impl` with `cancel_flag` temporarily cleared as in v0.8. No stale cold blocks can be served: the cold file and committed descriptor set are empty before replay, so replay rebuilds every demotion deterministically from token history.
  - If replay fails (rc != MMX_OK), attempt a **cleanup reset** and track its result:
    - **Cleanup reset succeeds:** session is genuinely at length 0 (cold store truncated/empty, hot/recurrent zeroed); restore `cancel_flag` and return the original replay error. Reporting length zero is truthful here.
    - **Cleanup reset fails:** do not claim length zero. Mark `SessionImpl` poisoned with the cleanup error (e.g. `MMX_E_IO` from cold-store reset/ftruncate), restore `cancel_flag`, return the cleanup error explicitly (not the original replay error). Further `eval`, `reset`, and `rollback` on the poisoned session return the stored poison error without state mutation; `inspect` reports the poisoned flag/error; `destroy` still runs full cleanup/release and is the recovery path. Tests inject a truncate/reset failure to exercise this branch.
  - Rollback performance includes model replay cost, as in v0.8; report honestly.
- **`mmx_session_v06_destroy` / `SessionImpl` destructor (single-ownership order):**
  - Destroy order: free/release coordinator undo buffers/holds -> destroy cold attention ctx -> destroy cold store (close fd/lock, buffers, holds) -> destroy coordinator object (which only borrowed the hot cache) -> destroy hot cache exactly once via `mmx_kv_cache_destroy(SessionImpl.cache)` -> free session arrays (`rec_states`, `chunk_k`, `chunk_v`, `token_history`, legacy `kv`) -> release remaining session holds. All budget returns to zero; the coordinator destructor never frees or replaces the borrowed `hot` pointer. `close` errors cannot fail a void destructor (reported as telemetry/debug if needed). The cold file remains on disk (caller owns path); no unlink on destroy.
  - Add a repeated create/eval/destroy loop test (and failed-create cleanup tests) asserting exact budget current/peak restoration and ASan/TSan cleanliness to catch double-free or leaked holds.
- **Active eval on destroy/reset:** not permitted concurrently (session API is single-threaded/serialized); document and test basic TSan runs, no shared global mutable state besides existing test fault runtime.
- **Reopen after destroy:** standalone `mmx_cold_store_open` can open the file and validate the last committed marker; if the last eval failed and savepoint abort succeeded, truncated file reflects pre-eval state (old marker intact). If last eval succeeded, marker contains all demotions; file is consistent with final committed session state. Session resume from file is out of scope.

---

## 6. Budget accounting `[Proposal]`

All allocations use existing categories; no new budget category is needed. Exact byte formulas are asserted in tests.

| Buffer / object | Category | Formula / size | When |
|---|---|---|---|
| Hot INT8 cache data | `kAttentionKv` | `align64(6*H*512) *2` + `align64(6*H*2*4)*2` (≈ `H * 6,240 B`) | Create, persistent |
| Hot cache metadata (`mmx_kv_cache` etc.) | `kSchedulerMetadata` | existing formula with `capacity=H` | Create, persistent |
| Hot cache score scratch | `kCache` | `align64(H * sizeof(float))` | Create, persistent |
| Cold store metadata | `kSchedulerMetadata` | `align64(sizeof(mm_cold_store)) + 2*align64(max_blocks*64)` | Create, persistent |
| Cold store record + aux scratch | `kCache` | `align64(144 + B*1040) + align64(8192)` | Create, persistent |
| Cold attention ctx metadata | `kSchedulerMetadata` | `align64(sizeof(ctx))` (v2 struct includes config/info) | Create, persistent |
| Cold attention block buffer | `kCache` | `align64(B*1040)` | Create, persistent |
| Cold attention per-query state | `kCache` | `P_max * (8*256*8 + 2*8*8)`, aligned | Create, persistent |
| Cold attention output staging | `kCache` | `P_max * 2048 * 4`, aligned | Create, persistent |
| Session chunk K/V and recovery state | existing `kHiddenIo` / `kRecurrentConvState` | unchanged | Create, persistent |
| Undo buffer per demotion batch | `kCache` | `6 * align64(p * 1040)` where `p <= D` pre-eval tokens demoted; bounded across eval by `hot_len0 * 6,240 B` (≤ `H * 6,240 B`) | Lazily acquired inside eval before demotion; released at eval end |
| Undo metadata records | `kSchedulerMetadata` | fixed array for at most `ceil(H/B)+1` batch records, created at create | Create, persistent |

Properties:

- **No hidden allocation:** create-time allocations reserve holds before `new[]`; lazy undo reserves hold before `new[]` and releases on failure. If any reserve fails, operation aborts with `MMX_E_BUDGET`; no `std::vector` growth in hot path.
- **No silent eviction on budget failure:** if undo buffer reservation or any demotion-side reserve fails, no cold commit is published and no hot row is released; eval transaction abort returns state unchanged. If create-time budget is too small for hot cache+cold scratch, create fails cleanly with all holds released/file unlinked.
- **Worst-case peak category (all 6 layers, `H`, `B`, `P_max`, `E`):**
  - Persistent `kAttentionKv` during hot/cold session = `H*6,240 B` (vs `capacity*6,240 B` resident) — this is the source of real memory reduction.
  - Worst-case transient `kCache` during an eval = hot cache scores `H*4` + cold store record+aux + cold attention `block + state(P_max)+output(P_max)` + session existing? + undo up to `H*6,240`. Undo is the dominant temporary; for default `H=512`, full undo worst-case ~3.19 MB, but typical single-token eval allocates only one demotion batch `E=256` → ~1.6 MB, and only on evals that actually demote pre-eval rows. Benchmark/report must show category peaks so this is transparent, not hidden.
  - Note `kCache` transient undo can equal hot KV size; this is a deliberate correctness trade for fast, disk-free rollback. A future optimization could read back pre-eval rows from cold blocks during abort, but that adds rollback disk I/O and failure modes; not chosen for Stage 2B2.
- **Restoration:** every error path resets holds; `mmx_budget` category current returns to persistent baseline; tests assert exact zero delta on destroy and exact current/peak deltas on failed demotion/budget rejection.

---

## 7. CRC and disk-read/write overhead controls (without weakening integrity)

### 7.1 CRC cost

- `[Measured]` Stage 2B1 at context 4096 tmpfs: CRC is 13.5–13.7 ms of ~22.8 ms (~60%); on HDD cold CRC 14.3–19.0 ms of 55–65 ms; all 6 layers multiply this.
- Control chosen, preserving exact integrity:
  1. **Slicing-by-8 CRC-64/XZ** in `src/kv_cold_store.cpp`: replace byte-at-a-time table loop with 8-way interleaved lookup using the same reflected polynomial `0xC96C5795D7870F42` and init/xorout. Bit-identical output verified against current vectors and property tests. This reduces CRC CPU time without skipping a single byte/record check.
  2. Keep full record CRC check on every `read_block`; no “verified-once” trust cache that would allow undetected on-disk corruption or external file mutation. (Explicit non-goal: skipping CRC on unchanged blocks is rejected because the store is a file that can be modified outside the process and we claim no memory-mapping/durability protection.)
  3. Validation metadata reuse within one decode/prefix: `cold_store_validate_prefix` currently O(n²) per layer per decode (`src/kv_cold_store.cpp:790-835`). Stage 2B2 can keep existing correctness checks; if profiling shows meaningful metadata overhead at 4096 blocks, add a store-generation-keyed validated geometry cache in the cold-attention/coordinator (metadata-only, invalidated on any commit/reset/savepoint abort) so overlap/coverage validation runs once per generation rather than every decode. This never caches payload/CRC; it is a metadata optimization with explicit invalidation and tests. (Optional; only if measured.)

### 7.2 Disk reads

- Policy: `H` determines how much KV stays resident; cold bytes per token = `(L - H_effective) * 6,240 B` across 6 layers. Raising `H` reduces cold reads linearly at cost of RAM; lowering `H` saves RAM but pays per-token rereads. Default policy is caller-configured; benchmarks run multiple `H` values so the tradeoff is measured rather than asserted.
- Chunked prefill/batched cold attention reads each committed cold block **once per chunk per layer** for up to `P` queries, amortizing pread/CRC by `P` for prefill instead of reading per token. Autoregressive `P=1` decode necessarily rereads all cold KV each token; this is reported plainly as the cost of eviction and is the key Phase 4 acceptance input.
- Block size `B`: larger blocks reduce read calls and marker descriptor count, but increase scratch (`B*1040`) and read granularity; defaults/docs guide `B=64`/`256`; tests cover `1..256`. No `O_DIRECT`, no prefetch, no async.
- Sequential append layout: within a demotion batch, write records in block-major order with all 6 layers per block or layer-major? Choose **layer-major within each block?** Attention per layer streams descriptors in record order filtered by layer; if records are written layer-major for the batch (layer 0 all D/B blocks, then layer 1...), descriptors for a layer in a batch are contiguous in file order while descriptors from earlier batches interleave per layer across file. Cold attention reads one record at a time via `pread` regardless; choose layer-major (conventional, descriptor sorted by layer in commit order) and document. `mmx_cold_store_next_block` skips earlier layers linearly (`committed_count` scan) per decode; O(committed_count) per layer; acceptable at hundreds of blocks, optional metadata cursor cache if measured.
- File size: each record has 144-byte header; per token cold storage = `1040 + 144/B` B (plus marker/descriptor overhead); report cold file bytes separately from resident INT8 bytes. At `B=64`, overhead ~2.25 B/token + markers.

### 7.3 Commit marker write amplification (corrected calculation)

Stage 2A writes a full descriptor snapshot per commit marker: marker bytes = `64 + 64 * total_committed_descriptors` (marker header 64 B, each descriptor 64 B; verified `ColdDesc` 64 B / `STAGE_DESCRIPTOR_BYTES = 64`). One demotion batch of `E` tokens across 6 layers adds `6 * (E/B)` descriptors. Suppose `K` demotions occur by context `L`; cumulative marker bytes over the run are:

`markers(K) = K * 64 + 64 * [6*(E/B)] * K*(K+1)/2`

Cold record bytes written are `records = 6 * (C/B)` records × `(144 + B*1040)` bytes = `6*C*1040 + 144*6*(C/B)` (payload + record headers). The effective `(C, K)` values below come from simulating the configured `(H, B, E, Pmax=16)` demotion rule through context `L` (e.g. `H=512,E=256,B=64` at `L=4096` has `C=3584=14*256`, `K=14`, not 16):

| Config (B/E/H, Pmax=16) | L | C (cold tokens) | K demotions | Records bytes | Marker bytes | Marker % of record bytes |
|---|---|---:|---:|---:|---:|---:|
| B16/E64/H256 | 2048 | 1792 | 28 | 11,278,848 (10.76 MiB) | 625,408 (610.8 KiB) | 5.54% |
| B16/E64/H256 | 4096 | 3840 | 60 | 24,168,960 (23.05 MiB) | 2,814,720 (2748.8 KiB) | 11.65% |
| B64/E128/H256 | 2048 | 1792 | 14 | 11,206,272 (10.69 MiB) | 81,536 (79.6 KiB) | 0.73% |
| B64/E128/H256 | 4096 | 3840 | 30 | 24,013,440 (22.90 MiB) | 359,040 (350.6 KiB) | 1.50% |
| B64/E256/H512 | 2048 | 1536 | 6 | 9,605,376 (9.16 MiB) | 32,640 (31.9 KiB) | 0.34% |
| B64/E256/H512 | 4096 | 3584 | 14 | 22,412,544 (21.37 MiB) | 162,176 (158.4 KiB) | 0.72% |
| B64/E256/H1024 | 2048 | 1024 | 4 | 6,403,584 (6.11 MiB) | 15,616 (15.2 KiB) | 0.24% |
| B64/E256/H1024 | 4096 | 3072 | 12 | 19,210,752 (18.32 MiB) | 120,576 (117.8 KiB) | 0.63% |
| B256/E256/H512 | 2048 | 1536 | 6 | 9,589,824 (9.15 MiB) | 8,448 (8.2 KiB) | 0.09% |
| B256/E256/H512 | 4096 | 3584 | 14 | 22,376,256 (21.34 MiB) | 41,216 (40.2 KiB) | 0.18% |
| B256/E512/H1024 | 2048 | 1024 | 2 | 6,393,216 (6.10 MiB) | 2,432 (2.4 KiB) | 0.04% |
| B256/E512/H1024 | 4096 | 3072 | 6 | 19,179,648 (18.29 MiB) | 16,512 (16.1 KiB) | 0.09% |

Earlier draft figures (786 KB/~3% and 16 batches for B64/E256/H512) were wrong: they assumed 16 batches and a uniform context-independent approximation. Corrected: at 4096 for B64/E256/H512 it is **14 batches, 162,176 B (158.4 KiB) marker bytes, 0.72% of 22,412,544 B record bytes**. Marker overhead is configuration-sensitive: small blocks/frequent demotions (`B16/E64`) reach 5.54% at 2048 and **11.65%** at 4096 (exceeds the 5% review threshold); larger batches/blocks stay below 1.6%.

Stage 2B2 mitigations and reporting:

1. **Batched demotions:** one commit per demotion batch of `D >= E` tokens across all 6 layers, not per layer/per token. Choose defaults `B=64, E=256, H=512` (0.72% at 4096) or `H=1024` (0.63% at 4096); every benchmark config records exact marker/record bytes from inspect/bench JSON.
2. **Savepoint truncate on failed/cancelled eval:** tentative marker/record bytes from aborted evals are removed by `ftruncate`, preventing unbounded growth after failures.
3. **Threshold/reporting and delta-marker follow-up:** no Stage 2A on-disk format change in Stage 2B2. If Phase 4 measured marker bytes exceed 5% of record bytes for the chosen production defaults, report it explicitly as a Stage 2B2b condition and evaluate a delta-marker format extension (new marker kind/version referencing `prev_marker_offset`, chain validation at open, periodic full base marker) in a separately reviewed change; do not silently change the format. The 5% rule is a reporting/decision threshold, not a hidden acceptance claim.

---

## 8. Rollback/replay and stale-KV prevention

- On-demand rollback requires no cold-store surgery at new_length: `mmx_session_v08_rollback` resets the entire session (cold store truncated to empty superblock, hot cache zeroed, recurrent state zeroed) then replays token history from position 0. Every demotion during replay is rebuilt from freshly computed K/V, so no stale cold block or hot row from before rollback can be read for replayed positions.
- Because reset truncates the cold file before replay, a replay position cannot collide with old committed descriptors (`append_block` overlap check would otherwise reject `MMX_E_STATE`); this is why a cold-store `reset_empty` operation is mandatory, not optional.
- If `new_length == current length`, no reset (fast return, existing behavior). If `new_length > current` returns `MMX_E_RANGE`.
- If replay fails (model I/O error/budget/cancel), rollback attempts a cleanup reset. Only if that cleanup reset succeeds is the session genuinely at length 0 (cold store empty superblock, hot cache/recurrent state zeroed) and the original replay error returned. If the cleanup reset fails (e.g. `ftruncate` reset error injected via test hook/shim), rollback does not claim length zero: it marks `SessionImpl` poisoned with the cleanup error and returns that explicit failure; further eval/reset/rollback return the poison error until destroy, which still releases all resources; `inspect` exposes the poisoned flag/error. The same reset-first rule applies to the initial reset in rollback: if that initial reset fails, the session is untouched and the error is returned.
- `eval` failure/cancel does **not** reset the session; abort path restores exact pre-eval `(L,C,hot rows,cold descriptors,file bytes)` via undo + savepoint truncate, so subsequent eval sees no stale blocks and no partial demotions. If savepoint-abort `ftruncate` itself fails, the session is marked poisoned with `MMX_E_IO` rather than pretending recovery.

---

## 9. Positional and numerical consistency across layers

- All 6 layers are bound to the same `C` and `hot_len` at every chunk boundary; demotion shifts all layers identically in the same operation only after a single commit marker includes all 6 layers for the block range. Attention for a chunk uses that fixed partition plus local rows `[0..i]` for query `i`; local rows are already the same layer's `new_k/new_v` computed earlier in the same block runner call.
- Query positions (global domain) are derived from `chunk_start = s.length + pos_done`; layer runner still computes RoPE with `p.past_length + i` absolute positions, unchanged across demotions (global logical position = `cold_tokens + hot_len + i`). Cold attention uses prefix ordering by token position (`start_token`), not file order, and validates exact coverage `[0,C)`. Hot cache append/attention indices always use the hot-local `hot_len` domain per §2.1, never global `chunk_start` after eviction.
- INT8 values are copied byte-for-byte from resident hot rows into records (codes and scales); cold attention's scalar/AVX2 dot dispatch is the same as resident v0.8. The only numerical difference is online-softmax block/chunk accumulation order, already validated in Stage 2B1 against the resident INT8 oracle with declared tolerances (`max_abs <= 1.5e-5`, `rms <= 3e-6`, `cosine >= 0.9999999`); tests will re-check both single-token and chunk (`P=1..16`) paths against resident oracle across all layers, block sizes, and full 6-layer partitions without relaxing thresholds.
- When `C==0`, coordinator deliberately uses the existing resident INT8 attention path, preserving exact v0.8 results before the first demotion and serving as fallback check.

---

## 10. Risks and mitigations

| Risk | Type | Mitigation / acceptance |
|---|---|---|
| Real RAM savings eaten by undo buffer or page cache | `[Risk]` | Lazy per-batch undo only when pre-eval rows demoted; report `kCache`/`kAttentionKv` peaks; prove savings with process RSS and cgroup anon/file (not just budget); fadvise cold file for best-effort cold and report warm separately. If undo peak undermines savings at default H, tune `H/E` or promote cold read-back rollback as future work, not hidden. |
| HDD latency makes cold tier impractical at long context | `[Risk]` / prior `[Measured]` | Report per-layer and 6-layer cold attention latency at 128..4096 on real HDD; state plainly that at 4096 every decode rereads ~25 MB and costs hundreds of ms per token; no tok/s extrapolation; `H` tradeoff in benchmark matrix; GO/NO-GO can be NO-GO for production long context. |
| Commit marker O(N²) write amplification | `[Risk]` | Batch demotions (E tokens), count marker bytes in inspect/bench; abort savepoint truncates failed writes; delta-marker plan/format-threshold documented; if threshold exceeded, report and stage 2B2b before adopting format change. |
| Cold store format/ABI compatibility | `[Risk]` | No on-disk format change in Stage 2B2; existing Stage 2A tests and open validation must pass; new cold store ops internal; no struct resize of existing public ABI (use new entry points/inspect v2). |
| Rollback after demotion serves stale KV | `[Risk]` | Reset truncates owned cold file to empty and clears hot/recurrent, then full replay from token history; test rollback into cold/hot/boundary then compare to fresh eval; verify no stale reads and no overlap append error. |
| Failed eval leaves partial 6-layer commit or modified hot rows | `[Risk]` | Per-batch cold tx commit publishes all 6 layers atomically; undo saves pre-eval rows before shift; savepoint abort truncates cold file + restores metadata; deterministic fault tests inject errors at every layer append/marker/read/cancel point and assert exact unchanged state/bytes/RSS/budget. |
| `ftruncate`/reset failure during abort, reset or rollback | `[Risk]` | Reset order (§5.4): cold `reset_empty` first while hot/recurrent untouched; failure leaves state unchanged and returns `MMX_E_IO`. Abort/rollback cleanup failure marks session poisoned with explicit error (no false zero-length); further ops return poison error, destroy still cleans up. For deterministic tests add a test-only fault op/shim for `ftruncate`/reset (existing pread/pwrite fault runtime unchanged); real OS failure limitation documented without claiming impossible recovery. |
| Budget-level failure silently drops KV | `[Risk]` | All allocations budgeted; lazy undo acquired before cold tx/shift; failure returns `MMX_E_BUDGET` and transaction abort restores everything; test tight budgets + rejection counters + zero leaks. |
| Multi-token batched cold attention bugs | `[Risk]` | New bounded `decode_chunk` tested for P=1..16 vs resident and single-token oracle, partial/missing blocks, cancel/error output untouched, scratch formula; existing single API kept as wrapper/oracle. |
| Undo buffer memory/copy cost during large prefill eval | `[Risk]` | Batch-sized lazy undos, bounded by pre-eval `H`; report peak; copy occurs only on eviction events; budget rejection explicit. |
| Page cache from cold file counted in cgroup peak/available | `[Risk]` | Benchmark reports cgroup `memory.current`/`peak` plus `memory.stat` anon/file; uses per-file `fadvise(DONTNEED)` best-effort cold labelling, warm vs cold separate; model page cache conditioned/dropped like bench_v08 and reported; no claims from internal budget alone. |
| `cold_store_validate_prefix` O(n²) per decode | `[Risk]` | Existing behavior acceptable at tested sizes; optional generation-keyed metadata validation cache (no CRC caching) if measured; not on correctness path. |
| Session/chunk API ABI break | `[Risk]` | New header/functions only; v0.8 struct/entry unchanged; existing tests build and pass unchanged; Python ctypes sees new optional APIs only. |
| Workstream B patches accidentally mixed in | `[Risk]` | Explicitly not applied; all hot/cold implementation in main repo files; v0.8 regression confirms baseline behavior; report lists diff. |
| Tests too synthetic / benchmark misleading | `[Risk]` | Two-tier benchmark: synthetic attention micro at all contexts 128..4096 plus real-model session e2e at feasible contexts; actual 4 GB HDD host serialized via `v06-safe-run.sh`; record all required counters, warm/cold, repeats, variance/outliers; disclose impossible full-model 4096 prefill time if it arises instead of extrapolating tok/s. |

---

## 11. Test plan (Phase 3) `[Proposal]`

New focused suite `tests/test_hot_cold_v09.py` using ctypes + independent Python oracle helpers (no engine code for expected values); keep existing 20 CTest tests and thresholds unchanged.

**Targeted review-required tests (explicit, must exist by name):**

- **T1 — Single ownership and destruction loop:** repeated create → eval across at least one demotion → reset/rollback → destroy loop (and failed-create cleanup) proving `SessionImpl` alone destroys the hot `mmx_kv_cache` once, coordinator never frees/replaces it, exact budget current returns to zero and peak returns to baseline, fd/lock released, cold file remains valid for standalone `mmx_cold_store_open`; clean under ASan+UBSan and TSan.
- **T2 — First demotion boundary:** fill exactly `H` tokens with no demotion (`C==0`, resident path exact); next token/chunk triggers first demotion at `hot_len + P > H`; assert `D = round_up(max(E, need), B) <= floor(hot_len/B)*B`, `D > 0`, full-block alignment, no partial block demotion, cold descriptors exactly `[0,D)` across all 6 layers, hot tail length `hot_len - D + P`; also test boundary where `H == E + Pmax` and chunks at max `P`.
- **T3 — Global RoPE position across demotions:** evaluate through at least two demotions across chunk boundaries (`P=1` and `P=16`/prefill chunks) and assert all 6-layer logits/attention match resident v0.8 INT8 oracle at unchanged thresholds, proving query positions use global `cold_tokens + hot_len + j` and RoPE does not restart at 0 or shift after demotion; verify distinct logits/results from a wrongly reset-position oracle.
- **T4 — Hot-local append offsets:** after `C > 0`, eval appends new chunk K/V at `past = hot_len` (post-demotion hot-local), never global `chunk_start = C + hot_len`; inspect hot bytes/`hot->length` and verify append succeeds with `P=1,2,4,16`, including chunk that triggers demotion before append, and that row layout matches resident oracle; test catches any `past != cache->length`/out-of-bounds attempt.
- **T5 — Rollback after multiple demotions:** after at least 2–3 demotions, rollback to target lengths inside cold prefix (`< C`), exactly at `C`, inside hot tail (`C < new_length < L`), and before any cold; compare logits/KV and subsequent eval to fresh session on same token prefix; assert cold store truncated/rebuilt, no stale cold block reads (oracle/blob dump and telemetry), no overlap append error.
- **T6 — Reset failure (fault/shim):** inject failure of cold-store `reset_empty`/`ftruncate` via test-only fault hook or shim: (a) explicit `reset` failure returns error and leaves length/recurrent/hot rows/cold metadata/file bytes exactly unchanged; (b) rollback initial reset failure leaves session unchanged; (c) rollback replay failure with cleanup reset success reports length 0 and replay error; (d) rollback replay failure plus cleanup reset failure marks session poisoned, returns cleanup error explicitly (not success/not length 0), subsequent eval/reset/rollback return poison error, inspect reports poisoned state/error, destroy still releases everything.
- **T7 — Invalid configuration rejection:** reject non-INT8 kind, nonzero flags, `B` outside `1..256`, `E < B` or `E % B != 0`, `H < E + effective_prefill_chunk`, `H > context_capacity`, `H < B`, invalid/too-small `cold_max_blocks`, existing/nonexistent-empty/invalid `cold_path`, too-small budget; each returns documented `MMX_E_*`, `*out=nullptr`, leaves no file/fd/lock/budget hold; valid boundary configs accepted.

Required cases:

1. **Create/config/ownership**
   - reject non-INT8 kind, invalid `H/B/E`, `E` not multiple `B`, `H` too small, existing cold path, `cold_max_blocks` too small, budget too small; failed create leaves no file/leak/file lock held.
   - destroy releases fd/lock and budget to exact baseline; standalone `mmx_cold_store_open` validates file after destroy; reset truncates cold file and clears hot/recurrent.
2. **Demotion basic/multiple/partial boundaries**
   - fill through H with no demotion (`cold_tokens==0`, resident path exact); first demotion at threshold; multiple consecutive demotions; `B=1,16,64,256`; `E` single block and multi-block; `H=512/1024`; partial final chunk/final tokens remain hot; cold descriptors form contiguous full-block partition `[0,C)` for all 6 layers; no zero/partial block demotion.
   - verify hot rows after shifting re-encode logical `[C,L)` exactly (INT8 byte dump vs resident oracle rows).
3. **Multi-layer consistency**
   - inspect cold blocks per layer: same count, same start/token_count ranges, same record lengths; no layer advances more than another; attention output each layer matches resident v0.8 INT8 oracle within tolerance before/after demotion; positional consistency for query positions across chunk boundaries and `P=1,2,4,16`.
4. **Transaction/failure/cancel isolation**
   - inject `MMX_E_BUDGET` at create and lazy undo acquisition; inject pread/pwrite error/short/EINTR/short-then-error at every append layer index (0..5), block index, marker write, cold attention read; cancel pre-set, before demotion, mid-append (fault `SHORT_SET_CANCEL` and explicit flag), during commit, during cold read, after commit before release, mid-chunk; assert:
     - return is expected error/cancel;
     - session length, hot row bytes for `[C0,L0)`, cold committed descriptor set, cold file size/bytes, budget current, and subsequent eval results all equal pre-eval baseline;
     - no partial layer commit visible; output/logits sentinel untouched;
     - retry succeeds after clearing fault/cancel.
5. **Rollback/replay** (T5/T6)
   - eval tokens across multiple demotions, rollback to length inside cold prefix, exactly at C boundary, inside hot tail, before any cold, `new_length == length` no-op, `new_length > length` error;
   - compare rollback logits/KV and subsequent eval to fresh session on same token prefix; verify no stale cold block reads (oracle count/telemetry and cold file truncated/rebuilt), no overlap append error; failed replay with cleanup reset success leaves session at reset length 0; cleanup reset failure paints poisoned state and explicit cleanup error (T6).
6. **Corruption and store errors**
   - after hot/cold demotions, corrupt record payload/header, checksum field, marker header/descriptor, truncate file; attempt eval/attention; expect `MMX_E_INVALID`/propagated error, no output modification, abort leaves session consistent/usable for hot? If cold file corrupted and eval aborted, report state; subsequent eval error expected until reset/repair. Verify corrupt payload never accepted due to checksum.
7. **Reset/destruction**
   - reset after partial demotions, during populated hot/cold state, then new eval matches fresh session; destroy during no eval releases all budget; repeated create/destroy loop; cold file reset/final bytes match expected.
8. **Budget/accounting**
   - exact category deltas for persistent creation (`kAttentionKv` = hot `H*6240` vs resident capacity formula, `kSchedulerMetadata`, `kCache` formulas);
   - lazy undo exact delta `6*align64(p*1040)`, peak tracking, release on success and abort;
   - tight budget rejects demotion at undo/record allocation with no silent eviction and restored session; `rejected_reservations` increments; zero leak across all error paths.
9. **Numerical equivalence**
   - synthetic INT8 oracle all 6 layers, all heads, contexts up to 4096 (or accelerated synthetic loops), B sizes 1/16/64/256, P=1/4/16, scalar and AVX2 builds; cold/evicted attention vs resident v0.8 INT8 attention at initial/final tokens matches declared tolerances; cold record payloads byte-exact vs resident INT8 rows; `C==0` path exact resident result.
10. **Batched cold attention unit tests**
    - `create_ex` bounds/max_positions 1..16/scratch formula; `decode_chunk` vs repeated single decode/independent oracle for all layers, partial blocks, missing/overlap/gap, cancel/error output untouched, hot tail sizes, local triangular positions, corrupted record, budget zero/leak.
11. **Cold store internal savepoint/reset/CRC**
    - direct internal helper tests through test shim if needed: savepoint begin/commit/abort restores file size and committed descriptors; nested rejection; reset_empty; CRC slicing-by-8 bit-exact against known CRC-64/XZ vectors (empty, short, marker/record bytes, multiple lengths) and old scalar implementation for random buffers.
12. **Regression**
    - existing `test_kv_cache_v08.py` (10), `test_session_v08.py`, `test_cold_store_v09.py` (6), `test_cold_attention_v09.py` (12), all v0.6/v0.7/v0.8 tests and full CTest pass unchanged; `v08_session` with real model if feasible; no threshold weakened.
13. **Builds/modes**
    - Release AVX2, forced scalar, ASan+UBSan, TSan (serialized heavy runs under `scripts/v06-safe-run.sh`, cgroup limits, swap disabled); new tests in CTest.

---

## 12. Benchmark and acceptance plan (Phases 4–5) `[Proposal]`

### 12.1 New harness

- `scripts/bench_hot_cold_v09.py` (ctypes, uses real engine and model where applicable; no historical result overwrite) plus optional micro-driver helper.
- Serialized through `scripts/v06-safe-run.sh` with cgroup `MemoryMax`/memory snapshot; explicit cold store temp directory on `/home/aakaa` `/dev/sda2` ext4 HDD (unique temp subdir removed after) and optionally tmpfs `/tmp` for contrast. Never writes into model directory.
- Matrix:
  - Resident-only v0.8 INT8 session (full capacity) vs v0.9 hot/cold sessions. Every benchmark config must satisfy the hard configuration rules **`H >= E + Pmax` with `Pmax = 16`, `E >= B`, `E % B == 0`**; invalid combinations are rejected by create and excluded from the matrix.
  - Valid hot/cold matrix (all at contexts `128/512/1024/2048/4096`; each config records exact `C`, `K` demotions, marker/record bytes):
    - `B=16, E=64, H=256` (small-block stress; highest marker overhead)
    - `B=64, E=128, H=256` (tight hot window)
    - `B=64, E=256, H=512` (**default**)
    - `B=64, E=256, H=1024`
    - `B=64, E=512, H=1024`
    - `B=256, E=256, H=512`
    - `B=256, E=512, H=1024`
  - **Excluded combinations (documented in report):** naive `E=min(H,4B)` or `H` sweep pairs that fail `H >= E+16`, e.g. `B64/E256/H256`, `B256/E256/H256`, `B16/E256/H256`, `B64/E512/H256` (also `.../H512` for E512), `B256/E1024/H1024`; any `E` not divisible by `B` (e.g. `B64/E96`) or `E < B`; any `H > context_capacity` or `B < 1/ > 256`. Create returns `MMX_E_INVALID` for each and tests cover them (T7). If any `(B,E,H)` is added later, the matrix validation helper must assert the three rules before running.
  - Two measurement tiers:
    - **A. KV attention microbenchmark (all 5 contexts):** synthetic committed cold blocks, all 6 layers per decode/token, resident INT8 attention vs coordinator hot/cold attention; per-token decode latency and per-chunk prefill amortized latency; isolates RAM vs HDD tier tradeoff, CRC/IO/arith; no full-model tok/s claim from this tier.
    - **B. Real-model session e2e:** actual 2B model on host, resident INT8 session vs hot/cold session(s), prompt prefill + greedy decode; measure logits/correctness, eval wall, decode latency/tok/s, RSS/cgroup delta. Run at feasible contexts; document actual contexts reached and wall time. If 4096 full-model e2e is infeasible due to 1.2 GB weight streaming per chunk/token, report the gap and do not extrapolate micro numbers as end-to-end tok/s. (Batched cold attention keeps chunked prefill viable in principle; actual runtime decides coverage.)
  - Warm-cache and best-effort cold-disk passes separated: per-file `fsync` + `posix_fadvise(DONTNEED)` on separate fd for cold store; condition model page cache similarly to `bench_v08.py`; report both warm and cold medians/ranges/outliers; repeats (e.g., 5–9 passes) and background load notes.
- Required recorded metrics per run/pass:
  - process `VmRSS`, `VmHWM` (`/proc/self/status`);
  - cgroup v2 `memory.current`, `memory.peak`, `memory.stat` anon/file/slab, swap `memory.swap.current`, host `MemAvailable`, `SwapFree`/`MemFree` before/after;
  - MemoryBudget `stats_v04`: total current/peak and per-category current/peak (kAttentionKv/kSchedulerMetadata/kCache etc.) and rejected reservations;
  - hot KV bytes (`H`, hot `data_bytes`, hot `length`), cold file bytes (stat size, committed records/marker bytes), cold committed blocks/generation;
  - HDD bytes read/written: store `bytes_read`/`bytes_written`/read/write calls plus `/proc/self/io` read_bytes/write_bytes deltas and optionally `/sys/block/sda/stat` sector deltas;
  - CRC time, pread/I/O time, attention arithmetic time, total wall/latency, tokens/s (session tier only), demotion count, undo peak bytes, cold blocks per decode;
  - filesystem/device/rotational info, mount info, block size, kernel/host details.
- Outputs to new `results/v09-stage2b2-*.json` and `.log` with script invocation and environment; raw pass data retained.

### 12.2 Acceptance gate for Phase 5 report

- Implementation + C API docs (`include/mmx_session_v09.h`, cold attention chunk addition, cold store internal ops documented in report/README if requested later; no README edit until implementation accepted).
- Focused tests pass in Release AVX2, forced scalar, ASan+UBSan, TSan; full existing CTest suite passes without threshold changes.
- Demonstrated/measured:
  1. resident memory reduced: hot/cold session `kAttentionKv`/RSS/cgroup proves smaller resident KV than resident-only at same context, with numbers from process/cgroup (not internal budget alone), accounting for undo transient and page cache;
  2. transaction invariants: failed/cancelled eval leaves session/hot/cold/file/budget unchanged; multi-layer demotion atomic; rollback/replay has no stale KV; reset/destroy cleanup/leaks zero;
  3. resident inference intact: v0.8 path and logits unchanged; hot/cold correctness vs resident INT8 oracle within unchanged thresholds;
  4. no unbounded/hidden allocation: all buffers budgeted, bounded by H/B/P max, peak reported; budget rejection fails cleanly;
  5. honest HDD reporting: real host/device measurements, warm vs best-effort cold separated, marker/record overhead reported, latency/tok/s reported plainly with confounds; if cold long-context HDD latency is impractical, say so explicitly.
- Final `results/v09-stage2b2-report.md` with explicit **GO / NO-GO** for next UAIM stage and conditions; no RAM-savings claim before measured; no historical results altered.

---

## 13. Approved decisions and implementation plan

Design approved in principle by Ritmada with six required revisions; all six are resolved in this revised document and implementation proceeds under the existing Stage 2B2 scope without further approval wait:

1. **Single ownership (§3.2, T1):** `SessionImpl` remains sole owner of hot `mmx_kv_cache`; coordinator borrows pointer and owns cold store/cold-attention ctx; explicit destruction order (undo → cold attention ctx → cold store → coordinator → hot cache once → arrays/holds); repeated create/eval/destroy loop test.
2. **Separate position domains (§2.1, §9, T3/T4):** global logical `cold_tokens + hot_len` for RoPE/session/cold descriptors; hot-local `hot_len` for hot cache attention/append/rollback; audit all paths; append uses hot-local offset, never global `chunk_start` after eviction; targeted tests for global RoPE across demotions and hot-local append offsets.
3. **Reset/rollback failures (§5.4, §8, T6):** cold-store `reset_empty` succeeds before recurrent/hot modification; reset failure leaves state unchanged; rollback replay failure reports length zero only if cleanup reset succeeds; cleanup reset failure marks session poisoned with explicit error; test hook/shim covers truncate/reset failure.
4. **Marker overhead (§7.3):** recalculated with actual 64-byte descriptor/header, configured `B/E/H`, and simulated cold-token/demotion counts; 786 KB/~3% error corrected (default `B64/E256/H512`, L=4096: 14 demotions, 162,176 B [158.4 KiB], 0.72%); small-block stress `B16/E64/H256` reaches 11.65% and is reported as a format-threshold condition (delta-marker follow-up only if chosen defaults exceed 5%).
5. **Benchmark matrix (§12.1):** valid configs listed with hard rules `H >= E + Pmax(16)`, `E >= B`, `E % B == 0`; excluded combinations documented and tested.
6. **Targeted tests (§11 T1–T7):** single ownership/destruction, first demotion boundary, global RoPE across demotions, hot-local append offsets, rollback after multiple demotions, reset failure, invalid config rejection.

Other approved decisions retained:

- New opt-in session API in `include/mmx_session_v09.h` (`mmx_session_v09_create` returning existing session handle, `mmx_session_v09_inspect`, internal v0.9 attention runner entry); no change to existing v0.8 structs/ABI; v0.8 resident path and thresholds unchanged.
- Batched cold attention `decode_chunk` (`P <= 16`, bounded scratch) to keep chunked prefill feasible; existing single-token API kept unchanged as wrapper/oracle.
- Cold-store internal savepoint + `ftruncate` reset/rollback semantics (exclusive owned file, no power-loss durability claim); Stage 2A on-disk format version 1 unchanged; no format change in Stage 2B2.
- Lazy budgeted undo buffers under `kCache` (bounded by `H*6,240 B`, per-batch typical `E*6,240 B`); budget failure aborts cleanly.
- CRC slicing-by-8 (same CRC-64/XZ, bit-identical) and optional generation-keyed metadata validation cache only if measured; full per-read CRC retained.
- Workstream B patches (`/tmp/mmx-v09-b/`) remain unapplied/separate; Workstream C UAIM untouched; model files and historical results unmodified.

Implementation proceeds in repo source/headers/CMake/tests/scripts; Phase 3 test matrix Release AVX2, scalar, ASan+UBSan, TSan; Phase 4 benchmarks on real 4 GiB HDD host; Phase 5 explicit GO/NO-GO report. No implementation files, tests, model files, `/tmp/mmx-v09-b/` patches or historical results were modified for this design revision itself.
