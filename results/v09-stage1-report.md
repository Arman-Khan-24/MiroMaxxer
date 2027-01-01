# MicroMaxxer v0.9 Stage 1 — Shared Transaction Atomicity Repair

**Date:** 2027-01-01
**Repository:** `/home/aakaa/Projects/micromaxxer-v0.1`
**Baseline commit:** `15558117aa7467ecd9c929ddf9829ce4f1175dd0` (HEAD preserved)
**Status:** Stage 1 implemented and validated; source/test changes remain
**uncommitted**.
**Scope:** shared KV-cache transaction partial-failure repair and regression
coverage only. No cold-block KV tier, async prefetch, O_DIRECT, HDD tier,
weight residency, or scheduler work was started.
**Model (read-only, unchanged):**
`/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf`

---

## 1. Result

The shared-backend transaction bug is reproduced deterministically, repaired
with a minimal two-phase append change, and verified across Release AVX2,
forced scalar, ASan+UBSan, TSan, relevant v0.8 real-model tests, and the full
18-entry CTest suite.

All Stage 1 tests passed with no skipped or aborted Stage 1 test. No model,
ABI, public interface, numerical tolerance, dependency, or v0.6 legacy
behavior was changed.

---

## 2. Root cause

`shared_append` (`src/kv_codec_runtime.cpp`) previously interleaved three
operations per token: encode into the shared code array, copy exact K/V rows
into sinks/window, and snapshot touched window slots into the transaction
undo buffer. On any cancellation or encode failure it called
`restore_touched(c)`.

`restore_touched` is a **transaction-level** rollback helper: it restores every
saved window slot to its transaction-start value and clears all undo flags. It
does not know about `c->length`, and it does not preserve earlier successful
appends in the same transaction. Therefore, with:

1. committed prefix length `P`, then `begin_tx`;
2. successful append A of `n_A` tokens → `length = P + n_A`, window and
   transaction undo updated;
3. later append B cancelled or failing after A;

the failure path restored all touched window rows to the **pre-transaction**
state while `length` remained `P + n_A`, and cleared the undo state needed by
`rollback_tx`. Attention at the new length then observed window rows whose
positions no longer matched logical history and returned `MMX_E_INVALID`
(observed `rc = -1` at `past = 9` in the regression). The cache was wedged
between transaction states until an explicit rollback happened to repair
length, and the intermediate transaction state was corrupted.

Two additional defensive gaps in `src/kv_cache.cpp` were adjacent to the same
contract:

- `mmx_kv_cache_begin_tx` set `tx_active = true` before calling
  `shared_begin_tx`; if the shared call returned an error, the cache could be
  left with `tx_active` set despite a failed begin.
- `mmx_kv_cache_rollback_tx` ignored the return code from
  `shared_rollback_tx`; a failed shared rollback could still clear
  `tx_active` and overwrite `length`.

---

## 3. Minimal source diff

Only two source files changed; total source change: 22 lines adjusted
(`src/kv_cache.cpp` 9 insertions / 3 deletions; `src/kv_codec_runtime.cpp`
13 insertions / 9 deletions).

### 3.1 `src/kv_codec_runtime.cpp` — two-phase `shared_append`

Phase 1 encodes all `n_positions` tokens into `codes[past .. past+n)`. Those
code rows are beyond the logical length and are not visible to attention until
`length` advances. Any cancel check or `encode_token` failure returns before
touching sink rows, window rows, transaction undo state, `length`, or
telemetry. A final cancel check runs after the encode loop and before phase 2.

Phase 2 is an infallible copy pass: it writes exact sink/window rows, captures
the first pre-transaction value of each newly touched window slot into the
existing transaction undo buffer, then advances `length` and updates
append/telemetry counters. Successful append and transaction rollback
semantics are unchanged.

```cpp
// Phase 1: encode all tokens into invisible rows >= length; fail atomically.
for (uint64_t i = 0; i < n_positions; ++i) {
    if (cancel_requested(cancel)) return MMX_E_CANCELLED;
    const int rc = encode_token(c, k_layers, v_layers, i, past + i, cancel);
    if (rc != MMX_OK) return rc;
}
if (cancel_requested(cancel)) return MMX_E_CANCELLED;

// Phase 2: infallible exact-row copy + first-touch transaction undo.
for (uint64_t i = 0; i < n_positions; ++i) {
    // existing sink/window memcpy and undo snapshot logic
}
c->length = past + n_positions;
```

No per-append undo buffer, full-cache copy, allocation, or new state field was
added. Failed appends may leave encoded bytes in code slots at or beyond the
logical length; those slots are invisible and are overwritten by the next
encoding before they can become visible.

### 3.2 `src/kv_cache.cpp` — defensive transaction error propagation

- `mmx_kv_cache_begin_tx`: call `shared_begin_tx` first and return its error
  before setting `tx_start_length`/`tx_active`.
- `mmx_kv_cache_rollback_tx`: check `shared_rollback_tx` and return its error
  without changing `length` or clearing `tx_active` if rollback fails.

---

## 4. Deterministic regression test

Added `KVBackendTests.test_shared_transaction_partial_failure_atomicity` to
`tests/test_kv_cache_v08.py` (uses a deterministic synthetic 6-layer, 2-head,
head-dim-256, width-512 KV fixture and an early-stopped native shared codec).

Sequence:

1. Create a shared cache with `memory` window=4, sinks=2, capacity=32 and a
   second independent clean reference cache. Append a committed prefix of
   7 tokens (sinks 0..1, coded token 2, window 3..6).
2. Snapshot full attention output for all six layers at the current length;
   snapshot budget stats and verified expected length.
3. `begin_tx` (second nested begin must return `MMX_E_STATE`).
4. Successful append A of 2 tokens mutates all layers/window; snapshot full
   attention output at `length = 9`.
5. Exercise invalid in-transaction appends (`STATE` for wrong `past`,
   `RANGE` for overflow); assert length remains 9.
6. Append B of 2 tokens with `cancel = 1`; assert `MMX_E_CANCELLED`,
   length remains 9, and full attention output still matches append-A
   snapshot **before** any rollback. This is the exact failing step before the
   fix.
7. `rollback_tx` restores exact prefix length 7 and prefix attention output.
8. Repeated `rollback_tx` and `commit_tx` return `MMX_E_STATE` and leave state
   unchanged; budget stats match pre-transaction values.
9. Start another transaction with successful appends wrapping/overwriting
   window slots, cancel a later append, check visible state unchanged,
   rollback to prefix, and verify restoration.
10. Start a new valid multi-append transaction, commit it, and assert its
    attention output matches the clean reference cache over the same token
    sequence within `1e-7` absolute error.
11. Verify rollback after commit returns `MMX_E_STATE`; verify a cancelled
    non-transaction append leaves state usable and a following valid append
    matches the reference.

### Before / after reproduction (measured)

- **Before fix** — unmodified HEAD build `/tmp/mmx-audit-build/libmmx-tensor.so`:
  1/1 regression test **failed** in 0.646 s at the post-cancel attention check
  (`AssertionError: -1 != 0 : shared attention layer=0 past=9 rc=-1`). Log:
  `results/v09-stage1-before-repro.log`.
- **After fix** — patched Release AVX2 build `/tmp/mmx-v09-build`:
  1/1 regression test **passed**; full synthetic suite 9/9 passed in 2.595 s.
  Logs: `results/v09-stage1-after-regression-release.log`,
  `results/v09-stage1-synth-release.log`.

---

## 5. Invariant and failure-path verification

| Path / invariant | Evidence | Classification |
|---|---|---|
| Failed/cancelled append preserves current length | Regression asserts length 9 after append B cancel inside tx; non-tx cancel length unchanged | **Measured** |
| Failed append preserves previously committed tx appends (append A visible) | Full 6-layer attention snapshot after cancel matches snapshot immediately after A | **Measured** |
| Failed append preserves exact sink/window rows, not stale local data | Attention snapshot check across all layers at current length; regression fails on pre-fix code | **Measured** |
| Failed append leaves transaction undo valid for later rollback | Rollback after cancelled B restores exact prefix length and prefix attention | **Measured** |
| Multi-append transaction wrapping over window slots rolls back cleanly | Successful A+B (5 appended tokens), cancelled C, visible snapshot unchanged, rollback restores prefix | **Measured** |
| Invalid input inside transaction does not mutate | Wrong `past` returns `STATE`; capacity overflow returns `RANGE`; length/snapshots unchanged | **Measured** |
| Cancellation outside transaction leaves next valid append correct | Cancel returns `CANCELLED`; length unchanged; retry matches clean reference | **Measured** |
| Allocation / MemoryBudget | Cache create validates config/budget and restores all budget bytes on failure (`test_create_validation_and_budget_accounting`); append/attention/commit/rollback paths allocate no heap (code inspection); budget tuple unchanged across failed tx | **Measured** for budget accounting; **inferred** for no-allocation claim from code inspection |
| Codec encode failure | Current native `encode_token` failure mode is cancellation (no other error return); all failure returns occur in phase 1 before any state write | **Measured** via cancel path; **inferred** for any future new encode error |
| Partial append / failure after layers modified | Append A modifies rows, later append B cancel leaves A's rows intact; rollback restores pre-tx state | **Measured** |
| Session-level cancellation / rollback / replay | `tests/test_session_v08.py` (Release and forced scalar) exercises transactional cancellation, rollback, replay, multi-turn, reset, and budget cleanup | **Measured** (session real-model suite passed) |
| Commit failure | `commit_tx` rejects null/inactive with `INVALID`/`STATE`; shared commit is void/non-fallible; repeated commit after rollback/commit rejected in regression | **Measured** for public state checks; **inferred** no fallible work inside shared commit from code inspection |
| Rollback failure / repeated rollback / cleanup | `rollback_tx` now propagates shared rollback errors before touching length/flags; repeated rollback/commit return `STATE` and leave state intact; `tearDown` verifies zero budget leak | **Measured** for repeated paths; rollback error propagation checked by code inspection (shared undo buffer exists in valid caches) |
| Next valid transaction matches clean session/cache | Committed multi-append tx matches clean reference attention across all 6 layers (`max_abs <= 1e-7`) | **Measured** |

No Stage 1 failure path or test was skipped or aborted.

---

## 6. Validation results

All heavy runs used `scripts/v06-safe-run.sh` with `MemorySwapMax=0`, host
`MemAvailable >= 1 GiB`, serialized lock, and reported cgroup swap 0 B.
Builds were fresh outside the repository:

- `/tmp/mmx-v09-build`: Release AVX2 (`-O3 -DNDEBUG`)
- `/tmp/mmx-v09-asan`: Release + `-O2 -g -fsanitize=address,undefined
  -fno-sanitize-recover=all -fno-omit-frame-pointer`
- `/tmp/mmx-v09-tsan`: Debug + `-fsanitize=thread -fno-omit-frame-pointer -g`

### 6.1 Synthetic KV backend suite (9 tests, including new regression)

| Mode | Result | Test time | Cgroup peak | Log |
|---|---:|---:|---:|---|
| Release AVX2 | 9/9 passed | 2.595 s | 55.7 MB | `results/v09-stage1-synth-release.log` |
| Forced scalar (`MMX_FORCE_SCALAR=1`) | 9/9 passed | 2.663 s | 48.5 MB | `results/v09-stage1-synth-scalar.log` |
| ASan+UBSan | 9/9 passed, zero diagnostics | 5.204 s | 391.1 MB | `results/v09-stage1-synth-asan-ubsan.log` |
| TSan | 9/9 passed, zero diagnostics | 14.545 s | 145.5 MB | `results/v09-stage1-synth-tsan.log` |

### 6.2 Real-model v0.8 tests

| Test | Mode | Result | Test time | Cgroup peak | Log |
|---|---|---:|---:|---:|---|
| `tests/test_session_v08.py` | Release AVX2 | 3/3 passed | 216.277 s | 578.7 MB | `results/v09-stage1-session-real-release.log` |
| `tests/test_session_v08.py` | Forced scalar | 3/3 passed | 154.133 s | 828.8 MB | `results/v09-stage1-session-real-scalar.log` |
| `tests/test_shared_codec_v08.py` | Release AVX2 | 1/1 passed | 96.288 s | 745.2 MB | `results/v09-stage1-shared-real-release.log` |
| `tests/test_shared_codec_v08.py` | Forced scalar | 1/1 passed | 62.141 s | 863.2 MB | `results/v09-stage1-shared-real-scalar.log` |
| `tests/test_shared_codec_v08.py` | ASan+UBSan | 1/1 passed, zero diagnostics | 231.333 s | 701.7 MB | `results/v09-stage1-shared-real-asan-ubsan.log` |

### 6.3 Complete 18-entry CTest suite (final patched Release build)

Run from `/tmp/mmx-v09-build` in safe-run batches. All 18 entries passed;
`MMX_V07_TASK1_JSON=/tmp/mmx-v09-v07-task1.json` redirected the v0.7 report
so repository benchmark artifacts were not overwritten.

| Entries | Tests | Result | Batch time | Log |
|---|---|---:|---:|---|
| 1–11 | v02 through v06 attention-full | 11/11 passed | 141.01 s | `results/v09-stage1-ctest-1-11.log` |
| 12–13 | v06-session, v07-tokenizer | 2/2 passed | 171.35 s | `results/v09-stage1-ctest-12-13.log` |
| 14 | v07-generate | 1/1 passed | 224.85 s | `results/v09-stage1-ctest-14.log` |
| 15 | v07-fullgraph | 1/1 passed | 240.31 s | `results/v09-stage1-ctest-15.log` |
| 16–18 | v08-kv, v08-session, v08-shared-codec | 3/3 passed | 67.65 s | `results/v09-stage1-ctest-16-18.log` |

Total measured CTest wall time: 845.17 s (14 min 5 s); driver log:
`results/v09-stage1-ctest-driver.log`.

Note: earlier v0.8 real-model final e2e conditioning abort remains unchanged
from the prior audit; it was not part of Stage 1 and was not re-run. No
Stage 1 result was skipped or aborted.

---

## 7. Scope and isolation check

- Baseline HEAD remains `15558117aa7467ecd9c929ddf9829ce4f1175dd0`; no commit,
  reset, clean, checkout, stash, or rebase was performed.
- Working tree changes: `src/kv_cache.cpp`, `src/kv_codec_runtime.cpp`, and
  `tests/test_kv_cache_v08.py`, plus new v0.9 report/log files under
  `results/`. Existing v0.8 benchmark artifacts were not modified.
- No change to public headers, C ABI, EXACT/INT8/INT4/SHARED interfaces,
  numerical tolerances, v0.6 legacy session path, CMake configuration, or
  model files.
- No cold-block KV tier, async prefetch, O_DIRECT, HDD tier, weight-residency
  manager, or scheduler implementation was added.

---

## 8. Conclusion: readiness for synchronous INT8 cold-block storage

**Measured:** the shared backend now fails atomically on cancellation/encode
failure inside a multi-append transaction, preserves earlier successful
appends, restores pre-transaction state through `rollback_tx`, rejects
repeated rollback/cleanup without mutation, and matches a clean reference on
the next valid transaction. This held under Release AVX2, forced scalar,
ASan+UBSan, TSan, real-model session/shared tests, and all 18 CTest entries.

**Inferred:** because transaction operations allocate no heap and all failure
checks precede the infallible row-copy/length-update phase, the same
transaction boundary is a sound foundation for a future synchronous INT8
cold-block KV tier, provided that future tier writes keep failed writes
invisible until commit and do not call transaction-level undo restoration
from inside a sub-append failure path.

**Not yet verified:** no synchronous INT8 cold-block storage exists yet, so
cold-block write/read failure modes, block eviction/pinning, and end-to-end
cold-tier retry behavior remain for Stage 2 or later work.
