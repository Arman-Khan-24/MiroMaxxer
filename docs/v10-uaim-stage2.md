# MicroMaxxer v10 — UAIM Stage 2: adaptive KV backend selection and resource-aware session creation

## Scope

This document specifies the additive Stage 2 contract in
`include/mmx_resource_v10.h` and the selection, admission, ownership and
accounting rules implemented in `src/uaim_resource_v10.cpp` and
`src/session_v06.cpp`.

Stage 2 selects between the two existing INT8 KV backends at session creation:

- **Resident INT8** — the v0.8 `mmx_kv_cache` with capacity equal to
  `context_capacity`. Fully resident in RAM; no cold file, no cold lock, no
  cold-attention scratch, no undo records.
- **Hot/cold INT8** — the v0.9 Stage 2B2 `mmx_hot_cold` coordinator with a
  bounded hot `mmx_kv_cache`, Stage 2A cold store file, cold-attention context
  and lazy undo records. File-backed cold bytes are never counted as resident
  RAM or `MemoryBudget` bytes.

It does not add a third KV format, eviction policy, cold-store format, cold
attention kernel or dynamic runtime resize. `MemoryBudget` remains the sole
accounting authority. Every planner decision reports an explicit reason code
and complete predicted per-category footprints, and `RSS`/`VmHWM`/cgroup
memory are observation only — never admission authority.

Non-goals preserved: `WeightResidencyManager`, `RecurrentStateManager`,
MoE/expert cache, async I/O, `io_uring`, `O_DIRECT`, background prefetch, a
general scheduler, Blood integration, new quantization formats, dynamic
hot-cache resizing, Stage 2A format changes, and Workstream B CPU patches.
UAIM Stage 2 does not manage weights or recurrent-state residency.

Existing `mmx_session_v08_*`, `mmx_session_v09_create`,
`mmx_session_v09_create_admitted`, all earlier public structs/signatures and
the Stage 2A disk format are unchanged. All additions are versioned in
`mmx_resource_v10.h`.

## Ownership

Stage 2 adds no allocation owner. The selected backend owns exactly what its
Stage 1/v0.8/v0.9 implementation already owned:

```text
mmx_session_uaim_create_v10 (admission + validation only; owns nothing)
        │ creates exactly ONE backend
        ├── RESIDENT_INT8 ─────────────────────────────────────────────┐
        │                                                             │
        │   SessionImpl (single owner)                                │
        │   ├── mmx_kv_cache cache          ← borrowed by v10 provider│
        │   │     data/meta/scratch under kAttentionKv/kSchedulerMetadata/kCache
        │   ├── recurrent/conv state        ← kRecurrentConvState (20,201,472 B)
        │   ├── session metadata + history  ← kSchedulerMetadata
        │   └── chunk K/V staging           ← kHiddenIo
        │   (no coordinator, no cold store, no cold file, no undo records)
        │
        └── HOT_COLD_INT8 ─────────────────────────────────────────────┐
                                                                       │
            SessionImpl (single owner)                                 │
            ├── hot INT8 mmx_kv_cache cache    ← borrowed by coordinator/provider
            ├── recurrent/conv state + metadata + chunk staging
            └── Stage 2B2 mmx_hot_cold coordinator (borrows hot cache)
                  ├── Stage 2A cold store      ← owns file, fd, lock, metadata
                  ├── cold-attention context   ← owns metadata + scratch
                  └── lazy undo records        ← temporary kCache holds
                                                                       │
            UAIM v10 KV provider (observation only, no allocations) ───┘
            ├── RESIDENT: borrows SessionImpl.cache, reports cold fields = 0
            └── HOT_COLD: returns existing Stage 2B2 provider view
```

Ownership rules:

- `SessionImpl` owns the hot `mmx_kv_cache` in both backends. The v10 provider
  never creates, resizes or releases it.
- For resident sessions, `mmx_uaim_kv_provider_inspect_v10` borrows
  `SessionImpl.cache` and reports `ownership_flags =
  MMX_UAIM_KV_BORROWS_HOT_CACHE`; every cold-store, cold-file, cold-attention
  and undo byte/counter is exactly `0`. No cold file or lock is created even if
  the request carries a `cold_path`; `resident_kv_provider` returns
  `MMX_E_INVALID` for hot/cold sessions.
- For hot/cold sessions the existing coordinator owns the cold store (file,
  fd, lock), cold-attention context and undo records; the provider reports the
  existing Stage 2B2 ownership flags and fields unchanged.
- On successful create the cold file is caller-visible and remains on disk
  after session destroy, matching Stage 2A/v0.9 behavior. A failed admission
  leaves `*out = nullptr` and no hold, file, fd or lock from the call.
- Admission, planning and inspection own no bytes and are side-effect-free.

## Public API

`include/mmx_resource_v10.h` defines `MMX_RESOURCE_V10_ABI_VERSION`,
`MMX_UAIM_PLAN_V10_VERSION`, `MMX_UAIM_SNAPSHOT_V10_VERSION`, backend /
preference / reason enums and these data types and entry points:

### Request and budget view

`mmx_uaim_admission_request_v10`:

```c
uint32_t abi_version;      /* MMX_RESOURCE_V10_ABI_VERSION */
uint32_t backend;          /* RESIDENT_INT8=0, HOT_COLD_INT8=1, AUTO=2 */
uint32_t preference;       /* LATENCY_FIRST=0, MEMORY_FIRST=1, AUTOMATIC=2 */
uint32_t prefill_chunk;    /* 1..16; 0 resolves to 16 */
uint32_t block_tokens;     /* B: 1..256; required for HOT_COLD/AUTO */
uint32_t evict_tokens;     /* E: >= B, E % B == 0 */
uint32_t flags;            /* must be 0 */
uint64_t context_capacity; /* 1..MMX_V06_MAX_CONTEXT_CAPACITY (4096) */
uint64_t model_path_bytes; /* >= 1, strlen(path)+1 */
uint64_t hot_capacity;     /* 0 => planner-selected H; >0 exact H */
uint64_t cold_max_blocks;  /* 0 => 6*ceil(capacity/B) */
uint64_t reserve_bytes;    /* required total headroom after predicted peak */
const char* cold_path;     /* create only; used iff HOT_COLD selected */
int32_t* cancel_flag;      /* create only; NULL or aligned int32 poll */
uint32_t reserved0, reserved1; /* must be 0 */
```

`mmx_uaim_budget_view_v10` carries `total_limit`, `total_current`,
informational `total_peak`/`rejected`, and per-category `category_limit[9]` /
`category_current[9]`. Category order matches Stage 1/v0.6:
`[0]=kStaging, [1]=kReaderWorkspace, [2]=kCache, [3]=kSchedulerMetadata,
[4]=kKernelWorkspace, [5]=kActivations, [6]=kRecurrentConvState,
[7]=kAttentionKv, [8]=kHiddenIo`.

### Planner

- `int mmx_uaim_admission_plan_v10(const void* budget,
  const mmx_uaim_admission_request_v10* request,
  mmx_uaim_admission_decision_v10* out)` — dry-run planner reading one
  consistent mutex-protected `MemoryBudget` snapshot; no mutation.
- `int mmx_uaim_admission_plan_v10_with_budget(const mmx_uaim_budget_view_v10*
  budget_view, const mmx_uaim_admission_request_v10* request,
  mmx_uaim_admission_decision_v10* out)` — pure planner over an explicit view.

`mmx_uaim_backend_feasibility_v10` reports per backend: `evaluated`,
`feasible`, `geometry_valid`, `reason`, `error`, `limited_by_category`,
`candidates_checked`, selected `H/B/E`/resolved `cold_max_blocks`, evaluation
reserve total/per-category, predicted create total/per-category and predicted
peak total/per-category.

`mmx_uaim_admission_decision_v10` reports the full decision: request echoes,
selected backend, preference, explicit `reason`, error, `limited_by_category`,
resolved geometry, required blocks/max blocks, `candidates_checked`, selected
evaluation reserve/create/peak totals and per-category arrays, budget snapshot
fields and remaining total/per-category bytes, plus both `resident` and
`hot_cold` feasibility records. On `MMX_E_BUDGET` rejection the attempted
candidate's footprint/reserve is copied into the top-level fields and
`limited_by_category` identifies the failing category (`0..8`), total
(`MMX_UAIM_V10_TOTAL_LIMIT = 0xFE`) or none (`0xFFFFFFFF`). `resident` and
`hot_cold` `evaluated` flags distinguish evaluated vs skipped candidates.

Validation order: initialize/zero output and mark both candidates
`NOT_EVALUATED`; reject null request/view (`INVALID_REQUEST`); copy request and
budget snapshot; validate ABI/flags/reserved, backend, preference, capacity
range and path bytes; resolve `Pmax`; for HOT_COLD/AUTO validate B/E shape,
required blocks/max blocks/min-H bounds and exact H bounds; evaluate backend
fit; select or reject. Errors: `MMX_E_INVALID` (`INVALID_REQUEST` /
`INVALID_GEOMETRY`), `MMX_E_RANGE` (`ARITHMETIC_OVERFLOW`),
`MMX_E_BUDGET` (budget infeasible), `MMX_OK` when admitted.

Feasibility rule for a candidate:

```
create = predicted create grants of the existing create path
reserve = worst-case evaluation working-memory reserve
peak = create + reserve (per category and total)
fits iff for every category c: peak[c] <= limit[c] - current[c]
     and peak.total <= total_limit - total_current
     and reserve_bytes <= (total_limit - total_current) - peak.total
```

The evaluation reserve covers: recurrence/conv state + one layer state;
hidden K/V staging + logits scratch; small cache + (for hot/cold) worst-case
lazy undo records (`ceil(H/B)+1` alignment-rounded records over 6 layers);
layer activations; 2 workers × 2 buffers × default stream tile staging;
kernel workspace; worker metadata + model path bytes. Thus a create that fits
but leaves no worst-case eval headroom is rejected at admission rather than
failing a later `eval`.

### Admitted create

```c
int mmx_session_uaim_create_v10(mmx_model_v06* model, void* budget,
    const mmx_uaim_admission_request_v10* request,
    const mmx_uaim_admission_decision_v10* plan,
    mmx_session_v06** out, int* err);
```

Steps:

1. Reject null arguments / misaligned cancel flag; require
   `request->context_capacity == model->context_capacity` and
   `request->model_path_bytes == strlen(model->plan.path)+1` — mismatch returns
   `MMX_E_INVALID` with no side effects.
2. Re-plan against the live budget snapshot (`mmx_uaim_admission_plan_v10`).
   A budget rejection (`MMX_E_BUDGET`) is mapped to `MMX_E_STATE` (stale).
3. Require `plan->abi_version`/`plan_version` match, `plan->admitted == 1`,
   `plan->error == MMX_OK`, a selectable backend, and field-wise exact equality
   with the fresh plan (padding ignored). Otherwise return `MMX_E_STATE` for
   stale, forged, rejected or non-admitted plans. No allocation, file, fd or
   lock is created before this check.
4. Select only the planned backend:
   - `RESIDENT_INT8`: calls `create_resident_v10_impl`, a v0.8-equivalent
     INT8 resident session builder (recurrent hold, metadata/history hold,
     `mmx_kv_cache_create`, chunk staging hold). No cold file, fd or lock is
     touched; `cold_path` is ignored.
   - `HOT_COLD_INT8`: requires non-empty `request->cold_path`, builds the
     `mmx_session_v09_config` from the fresh plan (`Pmax`,
     `selected_hot_capacity`, `selected_block_tokens`,
     `selected_evict_tokens`, `selected_cold_max_blocks`, `cold_path`) and
     calls the shared v0.9 create implementation. Existing path checks apply
     (nonexistent parent → `MMX_E_IO`, existing path/state conflict →
     `MMX_E_STATE`); on failure the internal guards release every partial
     allocation/fd/lock/file.
5. On success the session records `uaim_v10 = true`, the selected backend and
   the fresh plan; `*err = MMX_OK`. Existing legacy create paths are unchanged
   and do not mark `uaim_v10`.

### Inspection

- `int mmx_uaim_kv_provider_inspect_v10(const mmx_session_v06* session,
  mmx_uaim_kv_provider_info* out)` — either backend. Resident returns the
  borrowed cache view with all cold/undo counters zero and `hot_capacity ==
  context_capacity`. Hot/cold returns the Stage 2B2 provider view with
  `abi_version = MMX_RESOURCE_V10_ABI_VERSION`.
- `int mmx_uaim_resident_kv_provider_inspect_v10(...)` — resident only;
  `MMX_E_INVALID` for hot/cold.
- `int mmx_session_uaim_resource_inspect_v10(const mmx_session_v06* session,
  mmx_uaim_resource_snapshot_v10* out)` — unified snapshot for sessions created
  through `mmx_session_uaim_create_v10` (returns `MMX_E_INVALID` otherwise).
  Includes: backend/preference/reason, stored plan, selected config, predicted
  resident/hot-cold/selected create and peak footprints per category, current
  managed footprint and session overhead, resident data/metadata/scratch,
  capacity/occupied tokens, cold file/record/marker/block/attention/undo data
  only for hot/cold (zero for resident), temporary/peak working bytes,
  authoritative budget snapshot (limit/current/peak/rejected per category),
  resource descriptor and embedded provider view. It works when poisoned and
  is non-mutating. Null session/out return `MMX_E_INVALID`.

## Selection decision table

Candidate H range is `[E + Pmax, context_capacity]`. `hot_capacity == 0`
allows planner selection; `hot_capacity > 0` is an exact constraint never
silently changed. `MEMORY_FIRST` evaluates hot/cold first and picks the
smallest valid fitting H (minimizing resident KV bytes); resident is only a
fallback. A smaller hot window is not claimed faster. `LATENCY_FIRST` and
`AUTOMATIC` evaluate resident and hot/cold and prefer resident when the full
resident session fits, else hot/cold with the largest fitting H (binary search
on the monotone footprint; minimum H tested first; `candidates_checked`
reported). `LATENCY_FIRST` and `AUTOMATIC` differ only in reason codes and
backends evaluated.

| Request backend | Preference | Chosen backend / reason |
|---|---|---|
| `RESIDENT_INT8` | any | Resident / `REASON_EXPLICIT_RESIDENT (1)`; rejects `RESIDENT_BUDGET_INFEASIBLE (103)` if not fit |
| `HOT_COLD_INT8` | any | Hot/cold / `REASON_EXPLICIT_HOT_COLD (2)` for exact or searched H; rejects `HOT_COLD_BUDGET_INFEASIBLE (104)` if no H fits |
| `AUTO` | `LATENCY_FIRST` | Resident fits → `LATENCY_RESIDENT (3)`; else hot/cold fits → `LATENCY_HOT_COLD_FALLBACK (4)`; else `NO_BACKEND_FITS (105)` |
| `AUTO` | `MEMORY_FIRST` | Hot/cold fits (smallest H) → `MEMORY_HOT_COLD_PREFERRED (5)`; else resident fits → `MEMORY_RESIDENT_FALLBACK (6)`; else `NO_BACKEND_FITS (105)` |
| `AUTO` | `AUTOMATIC` | Resident fits → `AUTOMATIC_RESIDENT (7)`; else hot/cold fits → `AUTOMATIC_HOT_COLD_FALLBACK (8)`; else `NO_BACKEND_FITS (105)` |
| any | any | Candidate reason `CANDIDATE_FITS (10)` / `NOT_EVALUATED (9)`; invalid/overflow `100`/`101`/`102` |

With generous budgets both backends fit. At the default geometry
`P=16, B=16, E=16, path=75` the resident peak is lower up to small contexts
(ctx16–128) and higher from ctx512 onward where KV growth is linear in
`context_capacity`; `MEMORY_FIRST` still selects hot/cold at every context
because its criterion is minimizing resident KV bytes, not peak total or
speed. For example per-context planner outputs (bytes):

| Context | Resident create / peak | Hot/cold H=48 create / peak | Memory-first H=32 create / peak |
|---:|---:|---:|---:|
| 16 | 20,699,499 / 52,131,894 | n/a (min H=32 > 16) | n/a (H=32 > 16) |
| 64 | 20,999,403 / 52,431,798 | 21,340,651 / 53,073,718 | 21,240,747 / 52,873,686 |
| 128 | 21,399,275 / 52,831,670 | 21,343,979 / 53,077,046 | 21,244,075 / 52,877,014 |
| 512 | 23,798,507 / 55,230,902 | 21,363,947 / 53,097,014 | 21,264,043 / 52,896,982 |
| 1024 | 26,997,483 / 58,429,878 | 21,390,571 / 53,123,638 | 21,290,667 / 52,923,606 |
| 2048 | 33,395,435 / 64,827,830 | 21,443,819 / 53,176,886 | 21,343,915 / 52,976,854 |
| 4096 | 46,191,339 / 77,623,734 | 21,550,315 / 53,283,382 | 21,450,411 / 53,083,350 |

At context 64, geometry P16/B16/E16 (6 layers, path=75), explicit/automatic
decisions under an unbounded pure budget:

- Explicit resident (reason 1): create `20,999,403`, eval reserve
  `31,432,395`, peak `52,431,798`.
- Explicit hot/cold H=48 (reason 2): create `21,340,651`, eval reserve
  `31,733,067`, peak `53,073,718`, required/selected cold blocks `24`.
- Automatic (reason 7) / latency-first (reason 3): resident, peak
  `52,431,798`, both candidates evaluated (`candidates_checked=8`: resident + 7
  binary-search H evaluations; `resident.feasible=1`, `hot_cold.feasible=1`).
- Memory-first (reason 5): hot/cold H=32, create `21,240,747`, peak
  `52,873,686`, `candidates_checked=2`.

With a category cap `CAT_KV = 300,000` at context 64:

- Resident KV create is `399,360` → infeasible, `limited_by_category = 7`
  (`CAT_KV`).
- Automatic H=0: binary search drops H until `6240*H` fits; H=48 (`299,520`)
  is the largest fitting H → selected hot/cold, reason 8, 7 candidate
  evaluations. H=40 exact stays 40 (reason 8, 2 evaluations); H=49 exact
  fails (`6240*49=305,760 > 300,000`), reason 105 `NO_BACKEND_FITS`, both
  candidates infeasible and `limited_by_category = 7`.
- Memory-first: H=32 reason 5; latency-first: H=48 reason 4.
- A total limit below both peaks gives reason 105 with `E_BUDGET` and both
  feasibility records populated.

The 4096-context hot/cold H=48 session is admitted with only ~21.5 MB of
resident create footprint versus ~46.2 MB resident KV/session create footprint
(resident create includes 20.2 MB recurrent state common to both). This is a
resident KV/session allocation reduction, **not** a claim of lower total
process RAM (weights and host page cache dominate and are unchanged).

## Exact footprint examples (context 64, P16, path=75)

Category vector order: `[staging, reader, cache, meta, kernel, activations,
rec, kv, hidden]`.

Resident INT8 create (`20,999,403` total):

- create: `[0, 0, 256, 5099, 0, 0, 20201472, 399360, 393216]`
- eval reserve (`31,432,395`): `[4194304, 0, 115328, 8267, 1024, 4534272, 21323776, 0, 1255424]`
- peak (`52,431,798`): `[4194304, 0, 115584, 13366, 1024, 4534272, 41525248, 399360, 1648640]`

Hot/cold H=32 (`21,240,747` create; explicit memory-first example):

- create: `[0, 0, 437056, 9323, 0, 0, 20201472, 199680, 393216]`
- eval reserve (`31,632,939`): `[4194304, 0, 315872, 8267, 1024, 4534272, 21323776, 0, 1255424]`
  (cache `315,872` includes undo reserve `200,544` on top of the `115,328`
  small-cache reserve)
- H=48 eval reserve cache is `416,000` = `115,328` + undo reserve `300,672`.
- peak (`52,873,686`): `[4194304, 0, 752928, 17590, 1024, 4534272, 41525248, 199680, 1648640]`

Hot/cold H=48 (`21,340,651` create; explicit/automatic H=48):

- create: `[0, 0, 437120, 9323, 0, 0, 20201472, 299520, 393216]`
- eval reserve (`31,733,067`): `[4194304, 0, 416000, 8267, 1024, 4534272, 21323776, 0, 1255424]`
- peak (`53,073,718`): `[4194304, 0, 853120, 17590, 1024, 4534272, 41525248, 299520, 1648640]`

Key fixed components: recurrent/conv state `20,201,472` B; resident KV data
`6240 * context_capacity` B (`399,360` at ctx64), metadata `672`, scratch
`align64(4*C)` (`256` at ctx64); hot KV data `6240 * H` (`199,680` at H=32,
`299,520` at H=48); session metadata includes `4096 + path_bytes +
4*capacity`; chunk staging `2*6*P*512*4` (`393,216` at P=16); streaming
staging reserve `4,194,304` B (`2 workers × 2 buffers × 1 MiB`); logits
`993,280` B; eval activations `55,328 floats/pos × P`.

## Accounting and reconciliation

- Every `MemoryBudget` hold has exactly one owner (`SessionImpl` or the
  hot/cold coordinator). The UAIM snapshot and provider read current budget
  state and existing structure inspection; they keep no independent byte
  counters and allocate nothing.
- Provider `kv_budget_current[9]` covers KV-owned allocations
  (`kCache`/`kSchedulerMetadata`/`kAttentionKv`); snapshot
  `session_overhead_by_category[9]` covers `SessionImpl` overhead
  (`kRecurrentConvState`, session metadata portion, `kHiddenIo` chunk
  staging). Their per-category sum equals the plan's
  `predicted_create_by_category` exactly (and the live budget delta after
  create). `session_managed_resident_bytes = kv.kv_resident_bytes +
  session_overhead_bytes`.
- Cold file/record/marker bytes are file-backed and excluded from all resident
  totals, provider `kv_resident/persistent/temporary/peak`, session-managed
  bytes, and every `MemoryBudget` category. For resident sessions every cold
  field is zero.
- Snapshot budget fields equal the live `MemoryBudget` snapshot (`total_limit`,
  `total_current`, `total_peak`, rejected reservations, per-category current/
  peak/limit) at inspection time; `budget_total_current` may include the
  model metadata baseline, while the predicted create footprint is the
  session delta on top of that baseline.
- During real eval, temporary undo/working holds raise category peaks and
  `total_peak`; they release on commit/rollback so `current` returns to the
  create footprint. Planner `peak = create + worst-case eval reserve` bounds
  those observed peaks; `reserve_bytes` remains unallocated total headroom
  after predicted peak.
- A successful destroy releases every session hold once (cold file remains on
  disk by Stage 2A behavior); after model close the budget returns to zero. A
  failed admitted create releases all partial holds and leaves no open fd,
  lock or cold file from the call.

## Limits

- Selection happens only at session create; there is no runtime KV resize,
  backend migration or eviction-policy change.
- The planner models the existing single model/pipeline geometry and known
  worst-case eval reserves; it does not reserve physical pages, control OS
  page cache, or evict other live sessions.
- Cold attention remains synchronous block reread + CRC per pass; no async I/O
  or prefetch is added.
- Real-model long-context benchmarks are bounded by host throughput; synthetic
  all-six-layer KV matrices cover all contexts without making model tok/s
  claims from synthetic attention.
- UAIM Stage 2 reports only KV backend selection and admission; weights and
  recurrent state are not managed as movable resources.

## Validation and benchmark evidence

- Focused Stage 2 suite and full CTest results: `results/v10-uaim-stage2-report.md` §2–§3.
- Benchmark data (E2E + synthetic Tier A): `results/v10-uaim-stage2-bench.json`,
  summarized in `results/v10-uaim-stage2-report.md` §4–§5.
