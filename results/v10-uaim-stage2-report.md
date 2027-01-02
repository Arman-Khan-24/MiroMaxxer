# MicroMaxxer v10 — UAIM Stage 2 Report: Adaptive KV Backend Selection and Resource-Aware Session Creation

**Date:** 2027-01-02
**Repository:** `/home/aakaa/Projects/micromaxxer-v0.1`
**Baseline:** `fc9372e` (UAIM Stage 1, pushed)
**Design/architecture:** `docs/v10-uaim-stage2.md`, `docs/v09-uaim-resource-plane.md`
**Status:** Implemented, validated, benchmarked. **GO for UAIM Stage 3 only within the stated scope** — see §6.

Evidence labels: `[Measured]` from logs/JSON in this report; `[Repo fact]` read
from source; `[Inference]` arithmetic/projection from cited numbers;
`[Unverified]` not measured.

---

## 0. Executive summary

UAIM Stage 2 adds an additive, versioned KV backend selection and
resource-aware admission layer in `include/mmx_resource_v10.h`, implemented in
`src/uaim_resource_v10.cpp`, `src/uaim_v10_internal.hpp` and wired into
`src/session_v06.cpp`. It selects between the two existing INT8 KV backends —
v0.8 resident `mmx_kv_cache` and v0.9 Stage 2B2 hot/cold coordinator + Stage 2A
cold store — using the real nine-category `MemoryBudget` as the sole
accounting authority.

Delivered surface:

- **Planner:** `mmx_uaim_admission_plan_v10` (live budget snapshot) and
  `mmx_uaim_admission_plan_v10_with_budget` (pure view) with backends
  `RESIDENT_INT8`, `HOT_COLD_INT8`, `AUTO` and preferences `LATENCY_FIRST`,
  `MEMORY_FIRST`, `AUTOMATIC`. Every decision reports an explicit reason code
  and complete predicted create/evaluation-reserve/peak footprints per
  category; validation is deterministic and checks exact `H/B/E/P` geometry.
- **Admitted create:** `mmx_session_uaim_create_v10` re-plans against the live
  budget, rejects stale/forged/rejected plans with `MMX_E_STATE`, rejects
  model/path mismatches with `MMX_E_INVALID`, creates only the selected
  backend, attaches the v10 admission record, and cleans up all partial
  allocations/file/fd/lock on failure. Existing v0.8/v0.9 APIs and disk format
  are unchanged.
- **Inspection:** `mmx_uaim_kv_provider_inspect_v10`,
  `mmx_uaim_resident_kv_provider_inspect_v10` and
  `mmx_session_uaim_resource_inspect_v10` cover both backends. Resident mode
  borrows `SessionImpl.cache`, never creates a cold file/lock, reports every
  cold/undo field as zero, and both backends reconcile byte-for-byte with
  `MemoryBudget`. Inspection is side-effect-free and valid while poisoned.
- **Tests:** 25 focused tests covering all 24 required Stage 2 scenarios plus a
  request/geometry/C-NULL validation matrix. Green in Release AVX2, forced
  scalar, ASan+UBSan and TSan with zero sanitizer diagnostics; real-model
  Release run green 25/25.
- **Regression:** full 23-entry CTest suite (the prior 22 entries plus new
  Stage 2 entry #23) green — see §3.
- **Benchmarks:** five-variant real-model end-to-end run at the feasible
  context plus synthetic all-six-layer KV Tier A matrix across contexts
  64/128/512/1024/2048/4096, with warm and best-effort cold-HDD passes,
  planning decision tables, predicted-vs-actual footprints, telemetry and
  memory snapshots (`results/v10-uaim-stage2-bench.json`).

Measured highlights:

| Item | Result |
|---|---|
| Stage 2 suite Release / scalar / ASan+UBSan / TSan | 25/25 each (4 real-model-gated cases skipped outside real mode), zero sanitizer diagnostics |
| Stage 2 real-model Release suite (`MMX_V10_REAL_SESSION=1`) | 25/25 passed in 582.79 s |
| Full CTest suite after Stage 2 | 23/23 entries passed (§3) |
| ctx64 P16 B16 E16 exact footprints | resident `20,999,403` create / `52,431,798` peak; hot/cold H=48 `21,340,651` create / `53,073,718` peak; memory-first H=32 `21,240,747` create / `52,873,686` peak |
| Logits hot/cold vs resident INT8 | `max_abs = 1.9073486328125e-06`, `rel_rms = 3.156217543675487e-10`, `cos = 0.9999999999999876` (T21, unchanged tolerance) |
| Real-model benchmark | 15/15 E2E runs `rc=ok`; create prediction = actual in all runs; actual peak within prediction; Tier A 42 cells × 5 repeats; see §4 |

---

## 1. Implemented surface and ownership `[Repo fact]`

### 1.1 Files changed/added in Stage 2

- `include/mmx_resource_v10.h` — versioned Stage 2 public contract (request,
  budget view, feasibility, decision, snapshot structs and five entry points).
- `src/uaim_resource_v10.cpp` — deterministic planner, checked footprint
  arithmetic, evaluation reserve, candidate search, plan equality.
- `src/uaim_v10_internal.hpp` — internal planner helpers (`not public`).
- `src/session_v06.cpp` — v10 create path (resident backend builder reusing
  existing holds/cache create; hot/cold backend delegating to shared v0.9
  create), resident/hot-cold v10 provider inspection, unified v10 snapshot,
  recorded admission state in `SessionImpl`.
- `CMakeLists.txt` — compiles `src/uaim_resource_v10.cpp`; registers CTest
  entry #23 `v10-uaim-stage2-correctness`.
- `tests/v10_stage2_common.py` — ctypes ABI bindings and harness helpers.
- `tests/test_resource_v10.py` — 25-test Stage 2 focused suite.
- `scripts/bench_resource_v10.py` — five-variant e2e + synthetic Tier A +
  planner decision-table benchmark driver.
- `docs/v10-uaim-stage2.md` — Stage 2 architecture/contract document.
- `results/v10-uaim-stage2-*` — focused test logs, CTest logs, benchmark
  JSON/log and this report.

No existing public struct layout or function signature was modified. Existing
v0.8 resident and v0.9 legacy session paths are untouched behaviorally; the
new v10 create path adds a separate resident builder that performs the same
budget holds/allocations as v0.8 (verified byte-for-byte in T19) and delegates
hot/cold creation to the shared v0.9 create implementation.

### 1.1a Public API definitions `[Repo fact]`

All additions are in `include/mmx_resource_v10.h` (`extern "C"`), versioned by
`MMX_RESOURCE_V10_ABI_VERSION = 1`, `MMX_UAIM_PLAN_V10_VERSION = 1`,
`MMX_UAIM_SNAPSHOT_V10_VERSION = 1`:

```c
enum { MMX_UAIM_BACKEND_RESIDENT_INT8 = 0, MMX_UAIM_BACKEND_HOT_COLD_INT8 = 1,
       MMX_UAIM_BACKEND_AUTO = 2, MMX_UAIM_BACKEND_NONE = 255 };
enum { MMX_UAIM_PREF_LATENCY_FIRST = 0, MMX_UAIM_PREF_MEMORY_FIRST = 1,
       MMX_UAIM_PREF_AUTOMATIC = 2 };
/* Reasons: 1 EXPLICIT_RESIDENT, 2 EXPLICIT_HOT_COLD, 3 LATENCY_RESIDENT,
 * 4 LATENCY_HOT_COLD_FALLBACK, 5 MEMORY_HOT_COLD_PREFERRED,
 * 6 MEMORY_RESIDENT_FALLBACK, 7 AUTOMATIC_RESIDENT,
 * 8 AUTOMATIC_HOT_COLD_FALLBACK, 9 NOT_EVALUATED, 10 CANDIDATE_FITS,
 * 100 INVALID_REQUEST, 101 INVALID_GEOMETRY, 102 ARITHMETIC_OVERFLOW,
 * 103 RESIDENT_BUDGET_INFEASIBLE, 104 HOT_COLD_BUDGET_INFEASIBLE,
 * 105 NO_BACKEND_FITS, 106 PLAN_STALE, 107 MODEL_MISMATCH. */

typedef struct { /* mmx_uaim_admission_request_v10 */
    uint32_t abi_version, backend, preference, prefill_chunk;
    uint32_t block_tokens, evict_tokens, flags;
    uint64_t context_capacity, model_path_bytes, hot_capacity;
    uint64_t cold_max_blocks, reserve_bytes;
    const char* cold_path;
    int32_t* cancel_flag;
    uint32_t reserved0, reserved1;
} mmx_uaim_admission_request_v10;

typedef struct { /* mmx_uaim_budget_view_v10 */
    uint64_t total_limit, total_current, total_peak, rejected;
    uint64_t category_limit[9], category_current[9];
} mmx_uaim_budget_view_v10;

int mmx_uaim_admission_plan_v10(
    const void* budget, const mmx_uaim_admission_request_v10* request,
    mmx_uaim_admission_decision_v10* out);
int mmx_uaim_admission_plan_v10_with_budget(
    const mmx_uaim_budget_view_v10* budget_view,
    const mmx_uaim_admission_request_v10* request,
    mmx_uaim_admission_decision_v10* out);
int mmx_session_uaim_create_v10(
    mmx_model_v06* model, void* budget,
    const mmx_uaim_admission_request_v10* request,
    const mmx_uaim_admission_decision_v10* plan,
    mmx_session_v06** out, int* err);
int mmx_uaim_kv_provider_inspect_v10(
    const mmx_session_v06* session, mmx_uaim_kv_provider_info* out);
int mmx_uaim_resident_kv_provider_inspect_v10(
    const mmx_session_v06* session, mmx_uaim_kv_provider_info* out);
int mmx_session_uaim_resource_inspect_v10(
    const mmx_session_v06* session, mmx_uaim_resource_snapshot_v10* out);
```

Two data records are returned: `mmx_uaim_backend_feasibility_v10` (per
backend: evaluated/feasible/geometry_valid, reason, error,
`limited_by_category`, candidates checked, resolved geometry, evaluation
reserve and create/peak totals + per-category bytes) and
`mmx_uaim_admission_decision_v10` (full request echo, selected backend,
preference, explicit reason, limited category, resolved geometry, selected
reserve/create/peak totals and per-category arrays, budget snapshot/remaining
bytes, and both backend feasibility records). The 9 categories are
`[staging, reader, cache, schedulerMetadata, kernelWorkspace, activations,
recurrentConvState, attentionKv, hiddenIo]`.

`mmx_session_uaim_resource_inspect_v10` returns
`mmx_uaim_resource_snapshot_v10`: admission fields, selected configuration,
resident/hot-cold/selected create and peak footprints per category, current
managed footprint and `session_overhead_by_category`, resident data/metadata/
scratch/capacity/occupancy, cold-storage fields (only hot/cold), temporary and
peak working bytes, authoritative budget snapshot, `resources[4]`, embedded
`plan`, and embedded `kv` provider view. Provider inspection returns the
existing `mmx_uaim_kv_provider_info` from `mmx_resource_v09.h`; resident
inspection fills the borrowed-cache fields and zeroes every cold/undo field.

### 1.2 Ownership

```text
mmx_session_uaim_create_v10 (admission; owns no bytes)
        │ creates exactly one backend
        ├── RESIDENT_INT8
        │     SessionImpl (single owner)
        │     ├── mmx_kv_cache cache    ← borrowed by v10 provider; no cold state
        │     ├── recurrent/conv state  20,201,472 B kRecurrentConvState
        │     ├── session metadata/history kSchedulerMetadata
        │     └── chunk K/V staging     kHiddenIo
        │
        └── HOT_COLD_INT8
              SessionImpl (single owner)
              ├── hot INT8 mmx_kv_cache cache ← borrowed by coordinator/provider
              ├── recurrent state, metadata/history, chunk staging
              └── Stage 2B2 mmx_hot_cold coordinator (borrows hot cache)
                    ├── Stage 2A cold store file/fd/lock + metadata
                    ├── cold-attention context metadata/scratch
                    └── lazy undo records (temporary kCache holds)
              UAIM v10 provider (observation only, allocates nothing)
```

- `SessionImpl` owns the hot KV cache in both backends. The v10 provider never
  creates, resizes or releases it.
- Resident provider reports `ownership_flags = MMX_UAIM_KV_BORROWS_HOT_CACHE`
  and all cold-file/block/record/marker/attention/undo fields and counters
  exactly zero; no cold file, fd or lock is created.
- Hot/cold provider returns the existing Stage 2B2 provider fields/flags
  (`cold_file_bytes` and cold store owned by the coordinator).
- Destroy releases holds once via existing `SessionImpl` destruction order.
  A successful hot/cold session leaves its cold file on disk as Stage 2A
  defines; failed admission leaves `*out = nullptr` and no file/fd/lock/hold.
- Planner, admitted-create validation and inspection are non-allocating,
  side-effect-free, and inspection remains valid while poisoned.

### 1.3 Planner and selection semantics

Request fields: `abi_version`, `backend`, `preference`, `prefill_chunk`
(0 → 16), `block_tokens` B, `evict_tokens` E, `flags`, `context_capacity`,
`model_path_bytes`, `hot_capacity` (0 = planner-selected; >0 exact),
`cold_max_blocks` (0 = `6*ceil(capacity/B)`), `reserve_bytes`, `cold_path`
(create only), `cancel_flag` (create only), reserved fields.

Validation: request fields, `backend` in {0,1,2}, preference in {0,1,2},
capacity `1..4096`, path bytes `>= 1`, `Pmax <= 16`; for hot/cold or AUTO:
`B in 1..256`, `E >= B`, `E % B == 0`, required blocks `6*ceil(C/B)`,
`cold_max_blocks` in `[required, 1048576]`, `min H = E + Pmax <= C`, and exact
`H` in `[min H, C]`. All arithmetic is overflow-checked (`MMX_E_RANGE`,
reason 102). Invalid request/geometry gives `MMX_E_INVALID` (reason 100/101).

Feasibility requires for each candidate:

```
create = exact predicted create reservations of the selectable create path
reserve = worst-case evaluation working-memory reserve
peak = create + reserve  (per category and total)
peak[c] <= limit[c] - current[c] for all 9 categories
peak.total <= total_limit - total_current
reserve_bytes <= (total_limit - total_current) - peak.total
```

Selection:

| Backend request | Preference | Decision |
|---|---|---|
| RESIDENT | any | resident (reason 1) or reject 103 |
| HOT_COLD | any | exact H or searched H (reason 2) or reject 104 |
| AUTO | LATENCY_FIRST | resident fits → reason 3; else hot/cold fits → reason 4; else 105 |
| AUTO | MEMORY_FIRST | hot/cold smallest H fits → reason 5; else resident → reason 6; else 105 |
| AUTO | AUTOMATIC | resident fits → reason 7; else hot/cold largest fitting H → reason 8; else 105 |

`LATENCY_FIRST`/`AUTOMATIC`/explicit HOT_COLD binary-search the largest fitting
H when `hot_capacity == 0`; `MEMORY_FIRST` evaluates only minimum H (smallest
resident KV). Nonzero H is an exact constraint never silently changed.
`candidates_checked` counts evaluations; both `resident` and `hot_cold`
feasibility records are filled for AUTO; explicit paths mark the unneeded
backend `NOT_EVALUATED` (reason 9). On `MMX_E_BUDGET`, the attempted candidate's
footprints/reserve are copied to the top-level decision and
`limited_by_category` is `0..8`, `0xFE` for total, or `0xFFFFFFFF` none.
Reason codes: 1–8 success, 9 not evaluated, 10 candidate fits, 100–105
invalid/geometry/overflow/infeasible/no-fit, 106/107 reserved for stale/model
mismatch markers (admitted create returns `MMX_E_STATE`/`MMX_E_INVALID`).

### 1.4 Exact footprint examples `[Measured]`

Context 64, P=16, B=16, E=16, model path bytes 75 (Qwen3.5 2B path), category
order `[staging, reader, cache, meta, kernel, activations, rec, kv, hidden]`:

| Candidate | Predicted create total and categories | Eval reserve total and categories | Predicted peak total and categories |
|---|---|---|---|
| Resident INT8 | `20,999,403` `[0,0,256,5099,0,0,20201472,399360,393216]` | `31,432,395` `[4194304,0,115328,8267,1024,4534272,21323776,0,1255424]` | `52,431,798` `[4194304,0,115584,13366,1024,4534272,41525248,399360,1648640]` |
| Hot/cold H=32 (memory-first) | `21,240,747` `[0,0,437056,9323,0,0,20201472,199680,393216]` | `31,632,939` `[4194304,0,315872,8267,1024,4534272,21323776,0,1255424]` | `52,873,686` `[4194304,0,752928,17590,1024,4534272,41525248,199680,1648640]` |
| Hot/cold H=48 | `21,340,651` `[0,0,437120,9323,0,0,20201472,299520,393216]` | `31,733,067` `[4194304,0,416000,8267,1024,4534272,21323776,0,1255424]` | `53,073,718` `[4194304,0,853120,17590,1024,4534272,41525248,299520,1648640]` |

Fixed components: recurrent/conv state 20,201,472 B; resident KV data
`6240*C` (`399,360` at C=64); hot KV data `6240*H` (`199,680` H=32, `299,520`
H=48); KV metadata 672; resident scratch `align64(4*C)` = 256 at C=64;
coordinator/cold-store/cold-attention metadata and scratch under `meta`/`cache`;
chunk staging `2*6*P*512*4` = 393,216; logits 993,280; stream staging
4,194,304; hot/cold undo reserve in `cache` is `200,544` at H=32
(`315,872 = 115,328 base + 200,544`) and `300,672` at H=48
(`416,000 = 115,328 + 300,672`). [Measured from planner; derived components.]

Per-context pure-planner table (P16/B16/E16, generous budget):

| Context | Resident create / peak | Hot/cold H=48 create / peak | Memory-first H=32 create / peak |
|---:|---:|---:|---:|
| 16 | 20,699,499 / 52,131,894 | n/a (min H=32 > C) | n/a |
| 64 | 20,999,403 / 52,431,798 | 21,340,651 / 53,073,718 | 21,240,747 / 52,873,686 |
| 128 | 21,399,275 / 52,831,670 | 21,343,979 / 53,077,046 | 21,244,075 / 52,877,014 |
| 512 | 23,798,507 / 55,230,902 | 21,363,947 / 53,097,014 | 21,264,043 / 52,896,982 |
| 1024 | 26,997,483 / 58,429,878 | 21,390,571 / 53,123,638 | 21,290,667 / 52,923,606 |
| 2048 | 33,395,435 / 64,827,830 | 21,443,819 / 53,176,886 | 21,343,915 / 52,976,854 |
| 4096 | 46,191,339 / 77,623,734 | 21,550,315 / 53,283,382 | 21,450,411 / 53,083,350 |

At C=64 under a `CAT_KV=300,000` cap: resident KV 399,360 rejected
(`limited_by_category=7`); AUTO H=0 selects hot/cold H=48 (KV 299,520,
reason 8, 7 candidate checks); exact H=40 stays 40; exact H=49 rejects with
reason 105 (`NO_BACKEND_FITS`, both infeasible, limited category 7);
memory-first picks H=32; latency-first picks H=48. Pure total-limit case
`total=52,873,686`, `CAT_KV=320,000`: AUTO H=0 falls back to hot/cold H=32
(reason 8, 2 candidates) because resident fails KV while hot/cold H=32 fits
total exactly; caller H=40 fails total (`peak 52,973,878`) and resident fails
KV → reason 105.

### 1.5 Accounting rules and invariants

- `MemoryBudget` is authoritative; UAIM adds no independent byte counter.
- `kv_budget_current[9]` (provider) covers KV-owned holds (`kCache`, KV
  metadata portion of `kSchedulerMetadata`, `kAttentionKv`);
  `session_overhead_by_category[9]` covers recurrent state, session metadata
  reserve/path/history, and chunk staging. Their sum equals the plan
  `predicted_create_by_category` and the actual live budget delta after
  create, and is the same for resident and hot/cold.
- `session_managed_resident_bytes = kv.kv_resident_bytes +
  session_overhead_bytes`.
- Cold file bytes/record/marker are file-backed; never in resident/persistent/
  temporary/peak, session-managed or `MemoryBudget` totals.
- Snapshot budget fields equal the live `MemoryBudget` snapshot at inspection
  time; snapshot `poisoned/poison_error/health` mirror provider state; both
  remain valid during poisoning without mutation.
- Failed create leaves budget current/fd/lock/file unchanged and returns no
  session; destroy returns budget current to the model baseline; model close
  returns to zero.

---

## 2. Stage 2 focused test matrix `[Measured]`

Command shape (run under `scripts/v06-safe-run.sh`):

```bash
python3 tests/test_resource_v10.py \
  /tmp/mmx-v10-build/libmmx-tensor.so \
  /tmp/mmx-v10-build/libmmx-oracle-recurrent-v05.so \
  /tmp/mmx-v10-build/libmmx-oracle-attention-v05.so \
  /tmp/mmx-v10-build/libmmx-oracle-v06.so
```

Modes: Release AVX2 (`/tmp/mmx-v10-build`), forced scalar
(`MMX_FORCE_SCALAR=1` on Release build), ASan+UBSan build `/tmp/mmx-v09-asan`
with `LD_PRELOAD=libasan.so`, `ASAN_OPTIONS=detect_leaks=1`,
`UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`; TSan build
`/tmp/mmx-v09-tsan` with `LD_PRELOAD=libtsan.so`, `TSAN_OPTIONS=halt_on_error=1`;
real-model Release with `MMX_V10_REAL_SESSION=1`.

| # | Required case | Test | Non-real modes | Real model |
|---:|---|---|---|---|
| 1 | Resident selection | `test_01_resident_selection` | pass | pass |
| 2 | Hot/cold selection | `test_02_hot_cold_selection` | pass | pass |
| 3 | Latency-first preference | `test_03_latency_first` | pass | pass |
| 4 | Memory-first preference | `test_04_memory_first` | pass | pass |
| 5 | Small-context selection | `test_05_small_context` | pass | pass |
| 6 | Large-context budget fallback | `test_06_large_context_budget_fallback` | pass | pass |
| 7 | Total-budget rejection | `test_07_total_budget_rejection` | pass | pass |
| 8 | Category-budget rejection | `test_08_category_budget_rejection` | pass | pass |
| 9 | Stale plan rejected | `test_09_stale_plan` | pass | pass |
| 10 | Forged plan rejected | `test_10_forged_plan` | pass | pass |
| 11 | Model/path mismatch rejected | `test_11_model_path_mismatch` | pass | pass |
| 12 | Resident provider inspection | `test_12_resident_provider_inspect` | pass | pass |
| 13 | Hot/cold provider inspection | `test_13_hot_cold_provider_inspect` | pass | pass |
| 14 | Ownership and destruction | `test_14_ownership_destruction` | pass | pass |
| 15 | No cold file in resident mode | `test_15_no_cold_file_in_resident_mode` | pass | pass |
| 16 | No file/fd/lock leak on failed admission | `test_16_no_file_fd_lock_leak_failed_admission` | pass | pass |
| 17 | Accounting reconciliation | `test_17_accounting_reconciliation` | pass | pass |
| 18 | Budget reserve correctness in real eval | `test_18_budget_reserve_real_eval` | skipped (gated) | pass |
| 19 | v0.8 API/behavior compatibility | `test_19_v08_compatibility` | pass | pass |
| 20 | v0.9 API/behavior compatibility | `test_20_v09_compatibility` | pass | pass |
| 21 | Logits equivalence vs resident INT8 | `test_21_logits_equivalence` | skipped (gated) | pass |
| 22 | Repeated create/eval/destroy | `test_22_repeated_create_eval_destroy` | skipped (gated) | pass |
| 23 | Poisoned-session inspection | `test_23_poisoned_session_inspect` | skipped (gated) | pass |
| 24 | Automatic plan determinism | `test_24_automatic_plan_determinism` | pass | pass |
| + | Validation matrix + C NULL handling | `test_25_request_geometry_validation_matrix` | pass | pass |

| Mode | Result | Time | Log |
|---|---|---:|---|
| Release AVX2 | 25 run, OK (4 skipped) | 0.776 s | `results/v10-uaim-stage2-tests-release.log` |
| Forced scalar (Release build) | 25 run, OK (4 skipped) | 0.501 s | `results/v10-uaim-stage2-tests-scalar.log` |
| ASan+UBSan | 25 run, OK (4 skipped), zero diagnostics | 4.726 s | `results/v10-uaim-stage2-tests-asan-ubsan.log` |
| TSan | 25 run, OK (4 skipped), zero diagnostics | 11.760 s | `results/v10-uaim-stage2-tests-tsan.log` |
| Release AVX2 + real model | 25/25 OK | 582.788 s | `results/v10-uaim-stage2-tests-release-real.log` |

Sanitizer logs were scanned for `AddressSanitizer`, `LeakSanitizer`,
`UndefinedBehaviorSanitizer`, `ThreadSanitizer`, `runtime error`, `ERROR:` and
`WARNING:` — no matches.

Key observed assertions:

- **Footprint/accounting:** ctx64 P16 resident creates exactly `20,999,403`
  with categories `[0,0,256,5099,0,0,20201472,399360,393216]`; H32 hot/cold
  creates exactly `21,240,747` with `[0,0,437056,9323,0,0,20201472,199680,393216]`;
  H48 creates `21,340,651`; provider + session overhead per category equals
  the live budget delta exactly and snapshot budget fields equal live
  `MemoryBudget`.
- **Compatibility:** v0.8 INT8 create delta matches the v10 resident plan
  categories byte-for-byte; old v0.9 HOT_COLD ctx64 H32 create matches the v10
  explicit HOT_COLD plan categories; v10 resident logits vs v0.8 INT8 max
  difference `0.0`.
- **Logits equivalence:** hot/cold vs resident INT8 at ctx32 P4 H8 B4 E4,
  9 tokens: `max_abs=1.9073486328125e-06`, `rel_rms=3.156217543675487e-10`,
  `cos=0.9999999999999876` (existing v0.9 tolerances `max_abs <= 1.5e-5`,
  `rms <= 3.0e-6`, `cos >= 0.9999999`, unchanged).
- **Failure cleanup:** nonexistent parent dir cold path → `MMX_E_IO`; existing
  file/dir cold path → `MMX_E_STATE`; forged/stale plan → `MMX_E_STATE`;
  invalid request → `MMX_E_INVALID`; model/path mismatch → `MMX_E_INVALID`;
  budget current and open fd count returned to baseline in every failed case,
  no cold file left created by the call.
- **Poisoning:** T23 forces rollback cleanup failure (`MMX_E_IO`), verifies
  `poisoned=1`, `health=POISONED`, stored error; repeated resource/provider
  inspection raw bytes unchanged, budget unchanged; further eval/reset/
  rollback return `MMX_E_IO` without mutating state; destroy still returns
  budget to baseline and the cold file remains.
- **Determinism:** five live plans byte-identical; pure-view plan byte-identical
  to live plan for the equivalent snapshot; tight pure case selects H=32 with
  2 candidates while exact H=40/49 reject consistently; live KV=300,000 budget
  selects H=48, exact H=40 stays 40, H=49 rejects; repeated pure plans
  byte-identical.

---

## 3. Full CTest regression `[Measured]`

All 23 CTest entries in `/tmp/mmx-v10-build` (Release AVX2) were run under
`MMX_TEST_MEMORY_MAX=1280M scripts/v06-safe-run.sh` in three serialized
ranges. Every entry passed, including the new entry #23.

| Range | Entry | Result | Time (s) |
|---:|---|---|---:|
| 1 | `v02-correctness` | Passed | 0.44 |
| 1 | `v03-correctness` | Passed | 4.42 |
| 1 | `v04-correctness` | Passed | 11.49 |
| 1 | `v05-kernels-correctness` | Passed | 0.76 |
| 1 | `v05-recurrent-correctness` | Passed | 26.97 |
| 1 | `v05-attention-correctness` | Passed | 7.71 |
| 1 | `v05-pipeline-correctness` | Passed | 26.08 |
| 1 | `v06-q6k-correctness` | Passed | 8.24 |
| 1 | `v06-model-correctness` | Passed | 4.37 |
| 1 | `v06-recurrent-full-correctness` | Passed | 33.33 |
| 1 | `v06-attention-full-correctness` | Passed | 16.51 |
| 2 | `v06-session-correctness` | Passed | 191.73 |
| 2 | `v07-tokenizer-correctness` | Passed | 6.18 |
| 2 | `v07-generate-correctness` | Passed | 200.65 |
| 2 | `v07-fullgraph-correctness` | Passed | 238.98 |
| 3 | `v08-kv-backend-correctness` | Passed | 3.50 |
| 3 | `v08-session-correctness` | Passed | 35.54 |
| 3 | `v08-shared-codec-correctness` | Passed | 26.94 |
| 3 | `v09-cold-store-correctness` | Passed | 1.74 |
| 3 | `v09-cold-attention-correctness` | Passed | 2.40 |
| 3 | `v09-hot-cold-session-correctness` | Passed | 7.15 |
| 3 | `v10-uaim-resource-correctness` | Passed | 0.46 |
| 3 | `v10-uaim-stage2-correctness` | Passed | 0.76 |

Range totals: 11/11 in 140.32 s
(`results/v10-uaim-stage2-ctest-1-11.log`), 4/4 in 637.76 s
(`results/v10-uaim-stage2-ctest-12-15.log`), 8/8 in 78.60 s
(`results/v10-uaim-stage2-ctest-16-23.log`). Total: **23/23 entries passed**.
Prior v0.8/v0.9/v10 Stage 1 entries are unaffected.

---

## 4. Benchmarks `[Measured]`

### 4.1 Environment, method and limits

Measured on the target 4 GB Linux host (`Linux-6.18.71-2-lts-x86_64-with-glibc2.44`, 4 logical CPUs, Python 3.14.10). Backing storage for `/home/aakaa` is `/dev/sda2` ext4, `rotational=1` (HDD); each run records `mount_info` in the JSON. Both tiers ran serially under `scripts/v06-safe-run.sh`, which enforces one heavy job at a time:

- E2E: `MemoryMax=1280M`, swap 0; service runtime 18m 20.254s, CPU 13m 53.563s, peak 1.2G. Host pressure at run start: `/proc/pressure/memory` `some avg10=0.44 avg60=4.99 avg300=6.13`.
- Tier A synthetic: `MemoryMax=1536M`, swap 0; service runtime 3m 3.491s, CPU 2m 17.347s, peak 64.6M. Host pressure at run start: `some avg10=0.71 avg60=1.02 avg300=2.20`.

Five session variants were benchmarked:

| Key | Construction path | KV backend |
|---|---|---|
| `v0.8_resident` | legacy v0.8 `mmx_session_v08_create` | resident INT8 `mmx_kv_cache` (`capacity == C`) |
| `v0.9_fixed` | legacy v0.9 `mmx_session_v09_create` | explicit hot/cold INT8 (Stage 2B2 coordinator + Stage 2A cold store), fixed H |
| `uaim_stage1_fixed` | Stage 1 `mmx_session_v09_create_admitted` | explicit hot/cold with Stage 1 admission plan |
| `uaim_stage1_automatic` | Stage 1 `mmx_session_v09_create_admitted` | automatic Stage 1 hot/cold search (`hot_capacity=0`) |
| `uaim_stage2_auto` | Stage 2 `mmx_session_uaim_create_v10` | Stage 2 `AUTO` / `AUTOMATIC` selection and admission plan |

E2E method: full model `/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf`, context capacity 64, deterministic identical token sequence split as 56 prefill tokens (phase 1) + 8 continuation tokens (phase 2). Each variant ran 2 warm passes plus 1 `best_effort_cold` pass (15/15 runs `rc=ok`, zero evaluation errors; all hot/cold cold files were removed between runs and the harness temp dir was removed). Warm passes alternated variant order: pass 0 `v0.8_resident, v0.9_fixed, uaim_stage1_fixed, uaim_stage1_automatic, uaim_stage2_auto`; pass 1 reverse. The single cold pass ran in forward order. The cold condition applies `fsync` + `posix_fadvise(POSIX_FADV_DONTNEED)` to the cold-store file only; shared OS page cache and HDD state are not isolated, so cold numbers are best-effort. Logits for the same token sequence match the v0.8 resident baseline for every hot/cold variant (`max_abs=2.86102294921875e-06`, `rel_rms=3.796886669660787e-10`, `cos=0.9999999999999821`; hot/cold variants have identical logits SHA-256).

Real-model E2E was limited to context 64 on this host (observed 0.38–2.38 tok/s, multi-minute passes, heavy I/O wait); synthetic Tier A covers all six contexts 64/128/512/1024/2048/4096 across the full six-attention-layer KV matrix. Tier A is a synthetic block-attention benchmark only — no model weights, no prefill of a real model, no real-model tok/s claim. Warm vs best-effort cold results are reported separately; RSS/VmHWM/cgroup are process/cgroup observations, never admission authority. No lower-total-RAM or speedup claim is made from these measurements.

E2E budget configuration (`ctx64`):

| Variant | Request | Total limit | Category limits | Admission result |
|---|---|---:|---|---|
| `v0.8_resident` | resident | 1,073,741,824 | 268,435,456 each | legacy v0.8 path, no UAIM plan |
| `v0.9_fixed` | explicit hot/cold H=48 | 54,960,619 | 67,108,864 each | legacy v0.9 path; selected hot/cold H=48 |
| `uaim_stage1_fixed` | Stage 1 explicit hot/cold H=48 | 54,960,619 | 67,108,864 each | admitted; selected hot/cold H=48, 1 candidate (Stage 1 reason 0) |
| `uaim_stage1_automatic` | Stage 1 automatic H=0 | 54,960,619 | 67,108,864 each | admitted; selected hot/cold H=48 after 6 candidates (Stage 1 reason 0) |
| `uaim_stage2_auto` | Stage 2 `AUTO`/`AUTOMATIC`, H=0 | 86,693,686 | 67,108,864 each; `CAT_KV=350,000` | admitted; resident infeasible on KV (399,360 > 350,000); hot/cold H=48 selected with reason 8 (7 candidates) |

`54,960,619 = 65,536 baseline model metadata + 21,340,651 H=48 create + 33,554,432 (32 MiB) reserve`. `86,693,686 = 65,536 + 53,073,718 predicted H=48 peak + 33,554,432 reserve`. The Stage 1 total was sized only for create + margin; the Stage 2 total explicitly reserves the worst-case evaluation working-memory peak, so the totals are not directly comparable as budgets, only as admission inputs.

### 4.2 E2E footprint predictions vs actuals

| Variant | Backend (H) | Predicted create | Actual create Δ | Predicted peak | Actual peak Δ | Live budget peak | Cold file final |
|---|---|---:|---:|---:|---:|---:|---:|
| `v0.8_resident` | 0 H=64 | 20,999,403 | 20,999,403 | 52,431,798 | 50,445,238 | 50,510,774 | 0 |
| `v0.9_fixed` | 1 H=48 | 21,340,651 | 21,340,651 | 53,073,718 | 50,786,486 | 50,852,022 | 105,248 |
| `uaim_stage1_fixed` | 1 H=48 | 21,340,651 | 21,340,651 | n/a | 50,786,486 | 50,852,022 | 105,248 |
| `uaim_stage1_automatic` | 1 H=48 | 21,340,651 | 21,340,651 | n/a | 50,786,486 | 50,852,022 | 105,248 |
| `uaim_stage2_auto` | 1 H=48 | 21,340,651 | 21,340,651 | 53,073,718 | 50,786,486 | 50,852,022 | 105,248 |

All 15 E2E runs: create category vector matched predicted exactly; actual peak was ≤ predicted peak both in total and in every category; `budget_rejected_reservations=0` during create and evaluation; budget current after destroy returned to the 65,536 baseline model metadata and to 0 after model close. The legacy v0.8/v0.9 rows use their legacy APIs, with predicted values computed from the same v10 pure planner for comparison; Stage 1 rows expose create prediction only (no evaluation-peak planner). Every hot/cold run ended with a 105,248-byte cold file; every resident run kept cold file bytes at 0 for create, phase 1, evaluation and final state.

Stage 2 `uaim_stage2_auto` selected-plan and live-budget reconciliation (ctx64, 9 categories in canonical order):

| Vector | Staging | Reader | Cache | Meta | Kernel | Activations | Recurrent | KV | Hidden | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Plan create (predicted = actual Δ) | 0 | 0 | 437,120 | 9,323 | 0 | 0 | 20,201,472 | 299,520 | 393,216 | 21,340,651 |
| Provider `kv_budget_current` after eval | 0 | 0 | 437,120 | 4,896 | 0 | 0 | 0 | 299,520 | 0 | 741,536 |
| Snapshot `session_overhead_by_category` | 0 | 0 | 0 | 4,427 | 0 | 0 | 20,201,472 | 0 | 393,216 | 20,599,115 |
| Provider + session overhead | 0 | 0 | 437,120 | 9,323 | 0 | 0 | 20,201,472 | 299,520 | 393,216 | 21,340,651 |
| Plan eval reserve | 4,194,304 | 0 | 416,000 | 8,267 | 1,024 | 4,534,272 | 21,323,776 | 0 | 1,255,424 | 31,733,067 |
| Plan peak | 4,194,304 | 0 | 853,120 | 17,590 | 1,024 | 4,534,272 | 41,525,248 | 299,520 | 1,648,640 | 53,073,718 |
| Live budget peak after eval (incl. 65,536 baseline in Meta) | 4,194,304 | 0 | 552,448 | 83,126 | 1,024 | 3,540,992 | 41,525,248 | 299,520 | 1,517,568 | 50,852,022 |

Actual session peak delta = live budget peak minus the 65,536 baseline metadata = `[4,194,304, 0, 552,448, 17,590, 1,024, 3,540,992, 41,525,248, 299,520, 1,517,568]` total `50,786,486`, below predicted peak `53,073,718` in total and every category. With the `33,554,432` reserve, remaining budget after actual peak is `2,287,232` (total limit 86,693,686 − baseline 65,536 − actual peak delta 50,786,486 − reserve 33,554,432). Live budget current after eval = `21,406,187` = baseline 65,536 + create delta 21,340,651; after destroy it returned to 65,536.

Stage 2 provider/snapshot after eval (all three Stage 2 runs identical on these fields): `hot_capacity=48`, `hot_tokens=48`, `cold_tokens=16`, `logical_length=64`, `cold_committed_blocks=6`, `cold_record_bytes=100,704`, `cold_marker_bytes=448`, `cold_store_file_bytes=105,248`; `hot_data_bytes=299,520`, `hot_metadata_bytes=672`, `hot_scratch_bytes=192`, `kv_resident_bytes=kv_persistent_bytes=kv_peak_bytes=741,536`, `kv_temporary_bytes=0`; `cold_attention_meta_bytes=320`, `cold_attention_scratch_bytes=411,904`, `cold_undo_current_bytes=0`, `cold_undo_peak_bytes=0`, `ownership_flags=15`, `health=0`, `poisoned=0`. `total_managed_resident_bytes=total_managed_peak_bytes=741,536`, `temporary_working_bytes=0`, `total_managed_file_backed_bytes=105,248`; resident KV data 299,520 = `6240*48`; cold file 105,248 = record 100,704 + marker 448 + 4,096 header; cold file bytes are file-backed and absent from resident/persistent/temporary/peak and `MemoryBudget` totals.

### 4.3 E2E wall time, token throughput and phase latency

`eval` = total 64 tokens over the sum of phase 1 (56-token prefill) and phase 2 (8-token continuation) wall times; `tok/s = 64 / eval_wall`. Values are median (min–max) over 2 warm passes, or the single cold pass.

| Variant | Condition | n | Eval wall ms median (range) | tok/s median (range) | Phase 1 ms median (range) | Phase 2 ms median (range) |
|---|---|---:|---:|---:|---:|---:|
| `v0.8_resident` | best_effort_cold | 1 | 32198.7 (32198.7–32198.7) | 1.988 (1.988–1.988) | 25186.9 (25186.9–25186.9) | 7011.8 (7011.8–7011.8) |
| `v0.9_fixed` | best_effort_cold | 1 | 30269.7 (30269.7–30269.7) | 2.114 (2.114–2.114) | 25996.6 (25996.6–25996.6) | 4273.1 (4273.1–4273.1) |
| `uaim_stage1_fixed` | best_effort_cold | 1 | 132158.2 (132158.2–132158.2) | 0.484 (0.484–0.484) | 109083.1 (109083.1–109083.1) | 23075.1 (23075.1–23075.1) |
| `uaim_stage1_automatic` | best_effort_cold | 1 | 121966.7 (121966.7–121966.7) | 0.525 (0.525–0.525) | 92769.7 (92769.7–92769.7) | 29197.1 (29197.1–29197.1) |
| `uaim_stage2_auto` | best_effort_cold | 1 | 166749.0 (166749.0–166749.0) | 0.384 (0.384–0.384) | 129621.2 (129621.2–129621.2) | 37127.8 (37127.8–37127.8) |
| `v0.8_resident` | warm | 2 | 74491.1 (48249.0–100733.2) | 0.981 (0.635–1.326) | 53273.6 (26057.4–80489.8) | 21217.5 (20243.4–22191.6) |
| `v0.9_fixed` | warm | 2 | 82565.9 (57924.8–107206.9) | 0.851 (0.597–1.105) | 58846.3 (28249.9–89442.7) | 23719.6 (17764.2–29674.9) |
| `uaim_stage1_fixed` | warm | 2 | 56405.4 (53916.3–58894.6) | 1.137 (1.087–1.187) | 30816.7 (28123.7–33509.6) | 25588.8 (20406.7–30770.9) |
| `uaim_stage1_automatic` | warm | 2 | 45634.0 (44026.0–47242.0) | 1.404 (1.355–1.454) | 31429.8 (22486.6–40372.9) | 14204.2 (6869.1–21539.4) |
| `uaim_stage2_auto` | warm | 2 | 34777.2 (26896.6–42657.8) | 1.940 (1.500–2.379) | 26456.3 (22198.7–30714.0) | 8320.8 (4697.9–11943.8) |

Interpretation and limits: pass 0 warm runs took 42.7–107.2 s while pass 1 warm runs took 26.9–58.9 s; the single cold pass took 30.3–166.7 s across variants in forward order. This is dominated by shared-host I/O and page-cache state, not by the KV backend: for example Stage 2 warm pass 0 phase 1 wall was 30.7 s (compute 39.4 s counter-time, I/O counter 11.0 s) and phase 2 wall 11.9 s (compute 6.6 s, I/O counter 15.6 s), while pass 1 was much faster; the cold pass phase 1 wall was 129.6 s (I/O 161.7 s) and phase 2 wall 37.1 s (I/O 57.5 s). The wall numbers therefore do not establish a speedup for any variant; the useful signal is the explicit cold-tier telemetry below. Full per-run values are in the JSON.

Stage 2 cold/hot telemetry (phase 2 delta = continuation call; writes happen in phase 1 when 16 tokens are demoted):

| Condition/pass | Phase 1 wall ms | Phase 2 wall ms | Cold writes phase 1 | Cold reads phase 2 Δ | CRC phase 2 Δ ms | Cold I/O phase 2 Δ ms | Cold attention phase 2 Δ ms | Hot attention phase 1 ms | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| warm p0 | 30714.0 | 11943.8 | 105,248 B / 9 calls | 100,704 B / 6 calls | 0.131 | 0.058 | 9.043 | 16.421 | 1.500 |
| warm p1 | 22198.7 | 4697.9 | 105,248 B / 9 calls | 100,704 B / 6 calls | 0.198 | 0.118 | 7.069 | 15.990 | 2.379 |
| best_effort_cold p0 | 129621.2 | 37127.8 | 105,248 B / 9 calls | 100,704 B / 6 calls | 0.140 | 274.487 | 283.060 | 16.573 | 0.384 |

Each Stage 2 run demoted 16 tokens to 6 committed cold blocks (105,248 B written in 9 writes: header + records + markers), then phase 2 read back 100,704 B across 6 calls (one record read per block) with 448 B committed markers; total provider read/write counters ended at 100,704 B / 105,248 B. Phase 2 cold attention was 9.043 ms (warm p0), 7.069 ms (warm p1), and 283.060 ms (best-effort cold), of which cold I/O was 0.058, 0.118 and 274.487 ms; CRC per phase 2 was 0.131, 0.198 and 0.140 ms. Phase 1 hot attention was 16.421/15.990/16.573 ms. The cold condition's cost is clearly visible in the cold I/O component even though host noise masks it in whole-run wall time.

### 4.4 E2E process and cgroup memory observations

| Variant | Condition | n | RSS after create KB median (range) | VmHWM after destroy KB median (range) | Cgroup peak bytes after phase 2 median (range) |
|---|---|---:|---:|---:|---:|
| `v0.8_resident` | best_effort_cold | 1 | 105,724 (105,724–105,724) | 124,140 (124,140–124,140) | 1,318,699,008 (1,318,699,008–1,318,699,008) |
| `v0.8_resident` | warm | 2 | 76,474 (48,904–104,044) | 104,508 (86,012–123,004) | 1,105,201,152 (891,703,296–1,318,699,008) |
| `v0.9_fixed` | best_effort_cold | 1 | 107,744 (107,744–107,744) | 125,100 (125,100–125,100) | 1,325,740,032 (1,325,740,032–1,325,740,032) |
| `v0.9_fixed` | warm | 2 | 84,050 (66,172–101,928) | 120,392 (118,508–122,276) | 1,111,814,144 (904,929,280–1,318,699,008) |
| `uaim_stage1_fixed` | best_effort_cold | 1 | 109,992 (109,992–109,992) | 126,204 (126,204–126,204) | 1,331,097,600 (1,331,097,600–1,331,097,600) |
| `uaim_stage1_fixed` | warm | 2 | 95,782 (90,932–100,632) | 120,074 (118,928–121,220) | 1,111,814,144 (904,929,280–1,318,699,008) |
| `uaim_stage1_automatic` | best_effort_cold | 1 | 111,888 (111,888–111,888) | 127,008 (127,008–127,008) | 1,331,097,600 (1,331,097,600–1,331,097,600) |
| `uaim_stage1_automatic` | warm | 2 | 96,498 (93,436–99,560) | 120,458 (119,856–121,060) | 1,240,369,152 (1,162,039,296–1,318,699,008) |
| `uaim_stage2_auto` | best_effort_cold | 1 | 112,844 (112,844–112,844) | 128,028 (128,028–128,028) | 1,331,097,600 (1,331,097,600–1,331,097,600) |
| `uaim_stage2_auto` | warm | 2 | 96,524 (95,492–97,556) | 120,302 (119,856–120,748) | 1,253,888,000 (1,206,517,760–1,301,258,240) |

E2E start/end process snapshot: RSS 115,004 KB, VmHWM 128,028 KB both; cgroup peak 1,331,097,600 B with 946,565,120 B `stat_file` (shared model/page cache charged to the service). Cgroup peaks (0.89–1.33 GB) are page-cache dominated and near the 1.28 GiB `MemoryMax`, while process RSS after create was 49–113 MB depending on pass and already-resident model pages. VmHWM does not fall after destroy because the process keeps its high-water mark. These observations are not admission authority, not per-session residency, and support no lower-total-RAM claim.

### 4.5 Synthetic Tier A KV matrix — planning

Tier A ran the full valid six-attention-layer `(B, E, H)` matrix at contexts 64/128/512/1024/2048/4096, 5 repeats per cell and condition, 42 result cells. Matrix rules: `H >= E + 16`, `E >= B`, `E % B == 0`, `H <= 4096`; each coordinator session is created at capacity `max(contexts)=4096` and evaluated at the listed context token length. All 42 result cells completed 5 warm + 5 cold passes (42 × 2 × 5 = 420 passes) with no recorded errors and all cell-level plan checks passed. The 7 valid configs are `(B,E,H)` = `(16,64,256)`, `(64,128,256)`, `(64,256,512)`, `(64,256,1024)`, `(64,512,1024)`, `(256,256,512)`, `(256,512,1024)`; 42 pure Stage 2 matrix plans (7 configs × 6 contexts, capacity 4096) all returned `rc=0`, selected hot/cold with the requested exact `H`.

Pure planner decisions per evaluated context (P16/B16/E16, 32 MiB reserve; legend `R`=resident, `HC`=hot/cold, `rN`=explicit reason code, `cN`=candidates_checked):

| Scenario | ctx64 | ctx128 | ctx512 | ctx1024 | ctx2048 | ctx4096 |
|---|---|---|---|---|---|---|
| AUTO / automatic, unbounded | R r7 c8 | R r7 c9 | R r7 c11 | R r7 c12 | R r7 c13 | R r7 c14 |
| AUTO / latency-first, unbounded | R r3 c8 | R r3 c9 | R r3 c11 | R r3 c12 | R r3 c13 | R r3 c14 |
| AUTO / memory-first, unbounded | HC H32 r5 c2 | HC H32 r5 c2 | HC H32 r5 c2 | HC H32 r5 c2 | HC H32 r5 c2 | HC H32 r5 c2 |
| AUTO / automatic, CAT_KV=300,000 | HC H48 r8 c7 | HC H48 r8 c9 | HC H48 r8 c11 | HC H48 r8 c12 | HC H48 r8 c13 | HC H48 r8 c14 |
| AUTO / automatic, CAT_KV=100,000 | fail rc=-3 r105 lim=7 c2 | fail rc=-3 r105 lim=7 c2 | fail rc=-3 r105 lim=7 c2 | fail rc=-3 r105 lim=7 c2 | fail rc=-3 r105 lim=7 c2 | fail rc=-3 r105 lim=7 c2 |
| AUTO / automatic, tight total = min-H peak | R r7 c7 | R r7 c8 | HC H32 r8 c10 | HC H32 r8 c11 | HC H32 r8 c12 | HC H32 r8 c13 |
| AUTO / latency-first, tight total = min-H peak | R r3 c7 | R r3 c8 | HC H32 r4 c10 | HC H32 r4 c11 | HC H32 r4 c12 | HC H32 r4 c13 |
| explicit hot/cold H = min (E+P=32) | HC H32 r2 c1 | HC H32 r2 c1 | HC H32 r2 c1 | HC H32 r2 c1 | HC H32 r2 c1 | HC H32 r2 c1 |

At ctx64/128 resident peak (`52,431,798` / `52,831,670`) is below the hot/cold minimum-H peak (`52,873,686` / `52,877,014`), so automatic under the tight total selects resident; from ctx512 resident peak (`55,230,902`) exceeds the hot/cold minimum-H peak (`52,896,982`), so automatic falls back to hot/cold H=32 with reason 8 while latency-first falls back with reason 4. `CAT_KV=100,000` is below both backends' KV requirements, giving `MMX_E_BUDGET` (rc=-3), reason 105, `limited_by_category=7` (attention KV), after two candidates. `CAT_KV=300,000` excludes resident KV (399,360 at ctx64, growing to 25,559,040 at ctx4096) and picks hot/cold H=48 (299,520) for all contexts.

Stage 2 matrix plans at capacity 4096 (identical across the six evaluated contexts; all `rc=0`, backend hot/cold):

| B / E / H | Selected backend | Create bytes | Eval reserve bytes | Peak bytes |
|---|---:|---:|---:|---:|
| 16 / 64 / 256 | hot/cold H=256 | 22,849,707 | 33,034,731 | 55,884,438 |
| 64 / 128 / 256 | hot/cold H=256 | 22,801,515 | 33,031,275 | 55,832,790 |
| 64 / 256 / 512 | hot/cold H=512 | 24,400,171 | 34,629,867 | 59,030,038 |
| 64 / 256 / 1024 | hot/cold H=1024 | 27,597,483 | 37,827,051 | 65,424,534 |
| 64 / 512 / 1024 | hot/cold H=1024 | 27,597,483 | 37,827,051 | 65,424,534 |
| 256 / 256 / 512 | hot/cold H=512 | 24,762,411 | 34,628,139 | 59,390,550 |
| 256 / 512 / 1024 | hot/cold H=1024 | 27,959,403 | 37,823,595 | 65,782,998 |

### 4.6 Synthetic Tier A KV matrix — timing, cold I/O and memory

Resident baseline is the same synthetic attention measured against a resident `mmx_kv_cache` (`capacity=context`), warm only, median per-token wall over 5 passes. Hot/cold ranges are across the 7 valid configs (each a median of 5 passes) for 1-query (`P1`) and 16-query (`P16`, reported per token) evaluations.

| Context | Resident P1 ms/tok | Resident P16 ms/tok | HC P1 warm ms/tok | HC P1 cold ms/tok | HC P16 warm ms/tok | HC P16 cold ms/tok |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 1.063 | 0.839 | 0.611–0.697 | 0.647–0.812 | 0.715–0.931 | 0.710–0.879 |
| 128 | 1.157 | 1.392 | 1.145–2.328 | 1.167–2.150 | 1.339–2.087 | 1.363–1.528 |
| 512 | 4.547 | 4.928 | 4.689–7.243 | 4.591–13.909 | 5.066–5.882 | 5.093–6.061 |
| 1024 | 9.348 | 10.277 | 10.849–17.195 | 10.338–112.946 | 11.356–12.099 | 10.911–15.918 |
| 2048 | 21.918 | 22.701 | 30.445–35.365 | 110.379–333.873 | 22.269–23.452 | 24.407–34.161 |
| 4096 | 53.173 | 48.466 | 62.378–93.585 | 255.384–726.878 | 45.063–46.898 | 52.235–75.560 |

What this shows: at ctx64/128 no config evicts (cold tokens C=0), so hot/cold timing is close to resident and cold conditioning has no cold blocks to read. From ctx512 upward, spilled blocks are reread synchronously on every attention pass; cold conditioning raises P1 cold I/O at ctx4096 to 181.675–582.737 ms and P16 cold I/O to 92.002–420.113 ms, while warm I/O is 3.618–6.588 ms (P1) and 5.738–9.559 ms (P16). P1 cold wall worsens from 62.378–93.585 ms/tok warm to 255.384–726.878 ms/tok cold at ctx4096; P16 amortizes each block read over 16 queries, giving 45.063–46.898 ms/tok warm vs 52.235–75.560 ms/tok cold. CRC is 17.459–34.333 ms (P1 cold) at ctx4096. Resident P1/P16 baseline at ctx4096 is 53.173/48.466 ms/tok.

Cold behavior by context (ranges across the 7 configs; warm/cold values are medians across 5 passes):

| Context | Spilled tokens C | Cold blocks K | P1 cold bytes read | P1 cold I/O warm ms | P1 cold I/O cold ms | P16 cold I/O warm ms | P16 cold I/O cold ms | P1 cold CRC cold ms | P1 cold attention cold ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0–0 | 0–0 | 0–0 | 0.000–0.000 | 0.000–0.000 | 0.000–0.000 | 0.000–0.000 | 0.000–0.000 | 0.000–0.000 |
| 128 | 0–0 | 0–0 | 0–0 | 0.000–0.000 | 0.000–0.000 | 0.000–0.000 | 0.000–0.000 | 0.000–0.000 | 0.000–0.000 |
| 512 | 0–256 | 0–96 | 0–1,611,264 | 0.000–0.337 | 0.000–4.760 | 0.000–0.642 | 0.000–3.253 | 0.000–1.348 | 0.000–13.275 |
| 1024 | 0–768 | 0–288 | 0–4,833,792 | 0.000–1.468 | 0.000–84.926 | 0.000–2.616 | 0.000–33.252 | 0.000–6.613 | 10.236–112.345 |
| 2048 | 1024–1792 | 24–672 | 6,393,216–11,278,848 | 1.453–3.116 | 69.559–263.350 | 1.788–4.370 | 33.648–158.752 | 6.869–16.786 | 109.998–333.482 |
| 4096 | 3072–3840 | 72–1440 | 19,179,648–24,168,960 | 3.618–6.588 | 181.675–582.737 | 5.738–9.559 | 92.002–420.113 | 17.459–34.333 | 255.078–726.294 |

Spill geometry across the full 7-config × 6-context matrix, `C/K` = spilled tokens and cold committed blocks (all six attention layers):

| Config (B/E/H) | ctx64 | ctx128 | ctx512 | ctx1024 | ctx2048 | ctx4096 |
|---|---:|---:|---:|---:|---:|---:|
| 16/64/256 | 0/0 | 0/0 | 256/96 | 768/288 | 1792/672 | 3840/1440 |
| 64/128/256 | 0/0 | 0/0 | 256/24 | 768/72 | 1792/168 | 3840/360 |
| 64/256/512 | 0/0 | 0/0 | 0/0 | 512/48 | 1536/144 | 3584/336 |
| 64/256/1024 | 0/0 | 0/0 | 0/0 | 0/0 | 1024/96 | 3072/288 |
| 64/512/1024 | 0/0 | 0/0 | 0/0 | 0/0 | 1024/96 | 3072/288 |
| 256/256/512 | 0/0 | 0/0 | 0/0 | 512/12 | 1536/36 | 3584/84 |
| 256/512/1024 | 0/0 | 0/0 | 0/0 | 0/0 | 1024/24 | 3072/72 |

Tier A memory observations: start/end RSS 42,044→42,052 KB, VmHWM 66,364 KB unchanged, cgroup peak 67,796,992 B, cgroup `stat_file` 10,887,168 B; end budget current is all zeros (`[0,0,0,0,0,0,0,0,0]`, total 0), rejected reservations 0, recorded budget peak 25,676,000 B. The synthetic temp dir and all cold files were removed (temp dir absent at verification). These are Tier A KV-only observations, not full-model memory or tok/s.

---

## 5. Accounting reconciliation summary `[Measured]`

`MemoryBudget` remains the sole accounting authority. The Stage 2 benchmark and
tests reconcile at four levels:

| Check | Result | Evidence |
|---|---|---|
| Create footprint prediction = actual live budget delta, total and all 9 categories | exact for all 15 E2E runs and both backends | E2E `predicted_vs_actual.create_total_matches` / `create_categories_match` all true; T17/T19/T20 |
| Provider + session overhead = predicted create footprint | exact per category; Stage 2 ctx64 provider `741,536` + overhead `20,599,115` = `21,340,651` | §4.2 table; T12/T13/T17; resident `kv_budget_current` + overhead = `20,999,403` in T17 |
| Predicted peak / reserve bounds actual evaluation peak | actual peak ≤ predicted total and every category in all E2E runs; `budget_rejected_reservations=0`; live peak after eval `50,852,022` ≤ limit `86,693,686`; residual after `33,554,432` reserve `2,287,232` | §4.2 table; T18 real evaluation |
| Cold file and cold bytes excluded from resident/budget accounting | Stage 2 resident/persistent/temporary/peak/category budget current sums carry no cold bytes; `total_managed_file_backed_bytes=105,248` separately; cold file 105,248 B remains on disk after destroy; failed admission leaves no file/fd/lock and budget unchanged | §4.2 provider fields; T12/T13/T15/T16; E2E failed-create observations |

Additional benchmark invariants observed:

- **Resident mode (v0.8 E2E):** create delta `20,999,403` =
  `[0,0,256,5099,0,0,20201472,399360,393216]`, cold file 0 at create,
  phase 1, evaluation and final; provider inspection in v10 resident tests
  reports `cold_file_bytes=0`, `cold_record_bytes=0`, `cold_marker_bytes=0`,
  `cold_attention_meta_bytes=0`, `cold_attention_scratch_bytes=0`,
  `undo_bytes_current=0`, `undo_bytes_peak=0`, `file_backed_bytes=0`, and
  `ownership_flags` marking the borrowed `SessionImpl.cache` (owned by
  `SessionImpl`, never created/released by the provider).
- **Hot/cold mode:** create delta `21,340,651` =
  `[0,0,437120,9323,0,0,20201472,299520,393216]` for H=48 (H=32 create
  `21,240,747`); provider `kv_budget_current` at create sums to 741,536
  (`[0,0,437120,4896,0,0,0,299520,0]`), session overhead to 20,599,115
  (`[0,0,0,4427,0,0,20201472,0,393216]`), summing exactly per category to the
  plan. Cold attention metadata 320 B and scratch 411,904 B are accounted in
  the KV provider budget; worst-case undo (300,672 B at H=48) is in the
  planned reservation and remained 0 B current/peak in this committed E2E
  trace.
- **Destroy/close:** all E2E runs returned budget current to the 65,536 B
  model-metadata baseline after session destroy and to 0 after model close;
  the cold file was not unlinked by destroy (existing Stage 2A behavior),
  and the harness removed it between runs. Tier A ended with all category
  current and total current 0, rejected reservations 0, recorded total peak
  25,676,000 B.
- **Snapshot equality:** in every E2E Stage 2 run the snapshot's embedded
  budget fields equal the post-eval live `MemoryBudget` (`total_current`
  21,406,187, `total_peak` 50,852,022, category current/peak vectors and
  `budget_rejected_reservations=0`), and the embedded `kv` view equals the
  independent provider-inspection call. Inspection does not allocate or
  mutate budget; the poisoned-session case (T23) returned byte-identical
  snapshots before and after repeated inspection.
- **Accounting separation:** cold read/write bytes and checksum/IO/attention
  telemetry are file/coordinator telemetry and never enter resident, persistent,
  temporary, peak or session-managed resident totals; cgroup `stat_file`/page
  cache and process RSS/VmHWM are OS observations outside `MemoryBudget`.

---

## 6. Limitations, non-goals and remaining work

- **KV selection only:** UAIM Stage 2 selects between existing INT8 KV
  backends. It does not manage weights (`WeightResidencyManager`), recurrent
  state (`RecurrentStateManager`), MoE/expert caches, or a general scheduler.
  Every memory reduction statement is about resident KV/session allocations
  and exclusion of file-backed cold bytes from RAM/budget — never a claim of
  lower total process RAM, weights footprint or OS page cache.
- **Selection only at create:** no runtime KV resize, hot/cache eviction policy
  change, background migration, or dynamic hot-cache growth/shrink.
- **Synchronous cold I/O:** no async I/O, `io_uring`, `O_DIRECT`, background
  prefetch or Blood integration; cold attention still synchronously rereads
  and CRCs committed blocks.
- **Cold file lifetime:** a successful hot/cold session's cold file remains on
  disk after destroy (Stage 2A contract); failed admission creates none.
- **Benchmark scope:** real-model e2e is feasible only for small contexts on
  this 4 GB/HDD host at ~0.38–2.38 tok/s observed with large host-contention
  variance; synthetic Tier A all-six-layer KV
  attention covers the full context and config matrix without claiming model
  tok/s. Cold-conditioned passes use advisory `fsync` +
  `posix_fadvise(POSIX_FADV_DONTNEED)` on the cold file only; shared host/HDD
  page cache is not isolated, so cold numbers are best-effort.
- **RSS/VmHWM/cgroup memory** are process/cgroup observations, not admission
  authority and not per-session residency claims.
- **Remaining work:** Stage 2B2 long-context cold-tier I/O cost and eviction
  policy tuning; possible future `WeightResidencyManager` /
  `RecurrentStateManager` only if a measured case needs them; async cold I/O
  and scheduler-driven cross-session policy remain out of scope unless scoped
  separately; controlled cold-conditioned measurements on the target laptop
  HDD for long contexts.

### Explicit Stage 3 GO / NO-GO

**GO (conditional) for UAIM Stage 3 — scoped to cold-tier / long-context
execution efficiency. NO-GO for adding speculative weight, recurrent-state,
MoE/expert-cache, general-scheduler, or Blood surfaces in this step.**

Rationale from the measured gate:

- Stage 2 passes every functional, sanitizer, regression, accounting and
  benchmark gate; no correctness or budget-accounting blocker was found.
- The planner's long-context table shows why selection matters: at ctx4096
  resident create/peak is `46,191,339 / 77,623,734` with `25,559,040` B of
  resident KV, while hot/cold H=48 is `21,550,315 / 53,283,382` with
  `299,520` B hot KV data; a `CAT_KV=300,000` cap rejects resident for all
  contexts and selects hot/cold H=48. This is a KV/session-footprint result,
  not a total-RAM claim.
- The same measurements identify the dominant remaining hot/cold execution
  cost: synchronous cold-block rereads. At ctx4096 synthetic P1 cold I/O is
  `181.675–582.737 ms` (cold per-token `255.384–726.878 ms` vs warm
  `62.378–93.585 ms`); in E2E Stage 2 phase 2 cold attention is `283.060 ms`
  (cold I/O `274.487 ms`) versus `7.069–9.043 ms` warm. Stage 3 should target
  this measured cost rather than add new ownership layers.

Conditions for Stage 3 GO:

1. Scope Stage 3 to cold-tier/long-context execution efficiency (for example
   explicitly scoped cold I/O overlap/prefetch, direct cold-attention work, or
   eviction/hot-cache policy tuning after its own admission/format design).
   Stage 2 non-goals (async I/O, `io_uring`, `O_DIRECT`, dynamic hot resize,
   Stage 2A format changes) remain off unless Stage 3 explicitly scopes,
   versions and tests them.
2. Preserve additive/versioned ABI discipline (`v0.6`–`v10` structs and
   signatures unchanged), existing backend ownership, and `MemoryBudget` as
   sole accounting authority with cold file bytes excluded from resident RAM/
   budget.
3. Before any Stage 3 performance claim, run controlled cold-conditioned
   measurements on the target 5400 RPM HDD, separating warm and best-effort
   cold results and reporting RSS/VmHWM/cgroup observations separately.
4. Keep the full Stage 2 test suite, sanitizers and CTest regression green;
   add targeted tests for every new Stage 3 path.
5. Keep weight/`WeightResidencyManager`, recurrent-state
   `RecurrentStateManager`, MoE/expert cache, general scheduler and Blood
   integration out of scope: Stage 2 evidence covers KV selection/admission
   only and does not establish a measured need for those layers.

---

## 7. Reproduction commands and artifacts

```bash
# Release AVX2 build (current repo build dir after the /tmp build dirs were
# cleaned by the host; the sanitizer builds were separate CMake trees under
# /tmp/mmx-v09-asan and /tmp/mmx-v09-tsan during the recorded runs):
cmake --build build-v09 -j2

# Focused Stage 2 suite (Release; tested build path was /tmp/mmx-v10-build)
MMX_TEST_MEMORY_MAX=1280M scripts/v06-safe-run.sh \
  python3 tests/test_resource_v10.py \
  build-v09/libmmx-tensor.so \
  build-v09/libmmx-oracle-recurrent-v05.so \
  build-v09/libmmx-oracle-attention-v05.so \
  build-v09/libmmx-oracle-v06.so

# Real-model gated Stage 2 suite
MMX_TEST_MEMORY_MAX=1280M scripts/v06-safe-run.sh \
  env MMX_V10_REAL_SESSION=1 python3 tests/test_resource_v10.py \
  build-v09/libmmx-tensor.so \
  build-v09/libmmx-oracle-recurrent-v05.so \
  build-v09/libmmx-oracle-attention-v05.so \
  build-v09/libmmx-oracle-v06.so

# Stage 2 benchmark: run the two tiers serially under safe-run, then merge
# the e2e and synthetic JSON objects into results/v10-uaim-stage2-bench.json
# (the merged artifact's e2e/tier_a keys are the exact tier results).
MMX_TEST_MEMORY_MAX=1280M scripts/v06-safe-run.sh \
  python3 scripts/bench_resource_v10.py \
  --lib build-v09/libmmx-tensor.so --helper build-v09/libmmx-test-v09.so \
  --work-dir /home/aakaa --tier e2e --contexts 64 \
  --warm-runs 2 --cold-runs 1 --out results/v10-uaim-stage2-bench-e2e.json
MMX_TEST_MEMORY_MAX=1536M scripts/v06-safe-run.sh \
  python3 scripts/bench_resource_v10.py \
  --lib build-v09/libmmx-tensor.so --helper build-v09/libmmx-test-v09.so \
  --work-dir /home/aakaa --tier synthetic \
  --synthetic-contexts 64,128,512,1024,2048,4096 --synthetic-runs 5 \
  --out results/v10-uaim-stage2-bench-synth.json
```

Artifacts:

- `results/v10-uaim-stage2-tests-release.log`
- `results/v10-uaim-stage2-tests-scalar.log`
- `results/v10-uaim-stage2-tests-asan-ubsan.log`
- `results/v10-uaim-stage2-tests-tsan.log`
- `results/v10-uaim-stage2-tests-release-real.log`
- `results/v10-uaim-stage2-ctest-1-11.log`
- `results/v10-uaim-stage2-ctest-12-15.log`
- `results/v10-uaim-stage2-ctest-16-23.log`
- `results/v10-uaim-stage2-bench.json`
- `scripts/bench_resource_v10.py`
- `results/v10-uaim-stage2-bench-e2e-hdd.log`
- `results/v10-uaim-stage2-bench-synth-hdd.log`
- `docs/v10-uaim-stage2.md`
- `results/v10-uaim-stage2-report.md`
