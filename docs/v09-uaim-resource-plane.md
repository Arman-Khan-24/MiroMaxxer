# MicroMaxxer v0.9/v10 UAIM Stage 1 — KV-first unified resource plane

## Scope

This document specifies the additive UAIM (Unified Attention–Inference Memory)
Stage 1 public contract in `include/mmx_resource_v09.h` and the ownership,
admission and accounting rules implemented in `src/uaim_resource.cpp` and
`src/session_v06.cpp`.

Stage 1 wraps the existing v0.9 Stage 2B2 hot/cold KV session:

```text
UAIM Resource Plane (contract + admission + inspection)
        │ borrows observations only
        ▼
KV Resource Provider (mmx_uaim_kv_provider_info)
        │ borrows coordinator
        ▼
Stage 2B2 mmx_hot_cold coordinator (existing)
        ├── hot INT8 mmx_kv_cache   ← owned by SessionImpl (single owner)
        ├── Stage 2A cold store     ← owned by coordinator (file + fd)
        ├── cold attention context  ← owned by coordinator (batched P<=16)
        └── lazy undo records       ← owned by coordinator (kCache hold)
```

No eviction policy, cold-store format/code, cold-attention kernel, or hot-cache
resizing was added or duplicated. `MemoryBudget` remains the sole authoritative
accountant; every UAIM budget field is a snapshot of `MemoryBudget` or the
planner's exact prediction of the holds the existing create path will reserve.

### Active provider and declared-only types

| Type | Value | Implemented | Status |
|---|---:|---:|---|
| `MMX_RESOURCE_TYPE_KV` | 0 | 1 | Active Stage 1 provider, one composite resource per v0.9 session |
| `MMX_RESOURCE_TYPE_RECURRENT` | 1 | 0 | Declared for forward compatibility only; no migration/compression |
| `MMX_RESOURCE_TYPE_WEIGHTS` | 2 | 0 | Declared only; no weight streaming changes, no `WeightResidencyManager`, no expert cache |

Non-goals explicitly outside UAIM Stage 1: MoE/expert caching, weight
residency/streaming changes, recurrent-state migration or compression,
asynchronous I/O, `io_uring`, `O_DIRECT`, background prefetch, a general
scheduler, Blood integration, new KV compression, Stage 2A format changes, and
Workstream B patches. No dynamic hot-cache resizing is performed.

## Resource contract

`mmx_resource_descriptor` carries type, stable resource/provider/owner
identities, ownership, lifecycle, health, capacity/occupancy (tokens and
bytes), and separated byte classes:

- `persistent_bytes`: fixed-lifetime resident allocations of the KV provider
  (hot cache data/meta/scratch, coordinator meta, cold-store meta/scratch,
  cold-attention meta/scratch).
- `temporary_bytes`: lazy undo resident bytes currently held (`0` when no eval
  transaction is active; `kCache` category).
- `resident_bytes`: `persistent_bytes + temporary_bytes`.
- `reserved_bytes`: current `MemoryBudget` reservation for this resource
  (equals `resident_bytes` for the KV descriptor).
- `occupied_bytes`: live occupied payload (`hot_tokens × 6240` bytes) plus
  `temporary_bytes`.
- `capacity_bytes`: allocated resident capacity (`== persistent_bytes`).
- `peak_bytes`: `persistent_bytes + undo_bytes_peak` (peak resident RAM,
  excluding file-backed bytes).
- `file_backed_bytes`: cold-store file size; **never** included in resident,
  persistent, temporary, reserved, occupied, capacity, peak, or any
  `MemoryBudget` category.
- `budget_bytes_by_category[9]`: resident bytes charged to each
  `MemoryBudget` category, with `budget_categories_mask` marking non-zero
  categories.

`mmx_resource_v09_type_implemented(type)` returns 1 for KV, 0 for declared
unimplemented types, and `MMX_E_INVALID` for an unknown type.

`mmx_resource_v09_validate_descriptor(desc, &reason)` is pure and validates
ABI, type, implemented flag, ownership, lifecycle, health, reserved flags,
identity, arithmetic identities, budget category sums/mask, and the rule that
unimplemented types must be unbound and all-zero outside identity/ABI/type.
`reason` receives `MMX_RESOURCE_CHECK_*` (`OK`, `NULL`, `ABI`, `TYPE`,
`IMPLEMENTED`, `OWNERSHIP`, `LIFECYCLE`, `HEALTH`, `FLAGS`, `IDENTITY`,
`ARITHMETIC`, `BUDGET`, `UNIMPLEMENTED`).

## Ownership and lifetime

- `SessionImpl` is the single owner of the hot `mmx_kv_cache` and of session
  infrastructure (recurrent conv state, session metadata reserve, chunk K/V
  staging).
- The existing Stage 2B2 coordinator owns the cold store, cold-attention
  context, and undo records; it borrows the hot-cache pointer.
- The UAIM KV provider borrows these objects only for observation and
  reporting. It allocates nothing and has no destructor of its own.
- `ownership_flags` on `mmx_uaim_kv_provider_info` exposes
  `MMX_UAIM_KV_BORROWS_HOT_CACHE | MMX_UAIM_KV_OWNS_COLD_STORE |
  MMX_UAIM_KV_OWNS_COLD_ATTENTION | MMX_UAIM_KV_OWNS_COLD_FILE`
  (`MMX_UAIM_KV_OWNS_HOT_CACHE` is defined as `0`, since the hot cache owner is
  `SessionImpl`).
- Destroying the session releases all holds once in the existing order
  (undo → cold attention → cold store → coordinator → hot cache). The cold
  file remains a caller-visible file on disk after a successful destroy, as in
  Stage 2B2; failed admission never creates it.
- A descriptor in the snapshot has `ownership = MMX_RESOURCE_OWNED`,
  `owner_id = session_id`, `provider_id` a distinct non-zero identity,
  `resource_id` stable for the session, `lifecycle = ACTIVE`, and health
  `OK`/`POISONED` mirroring the session.

## Admission planner

`mmx_uaim_admission_request` and `mmx_uaim_admission_decision` are pure data.
Two entry points share one deterministic implementation:

- `mmx_uaim_admission_plan(budget, request, out)` reads a consistent
  mutex-locked `MemoryBudget` snapshot and fills `budget_*` fields from it.
- `mmx_uaim_admission_plan_with_budget(view, request, out)` plans against an
  explicit `mmx_uaim_budget_view` (total and nine category limits/currents;
  `total_peak` and `rejected` are informational).

Both are side-effect-free and deterministic for identical input snapshot and
request. They return:

| Return | Meaning |
|---|---|
| `MMX_OK` | `admitted == 1`, `reason == MMX_UAIM_REASON_OK`, resolved geometry filled |
| `MMX_E_INVALID` | invalid request fields or geometry (`REASON_INVALID_REQUEST` / `REASON_INVALID_GEOMETRY`) |
| `MMX_E_RANGE` | checked arithmetic overflow (`REASON_ARITHMETIC_OVERFLOW`) |
| `MMX_E_BUDGET` | feasible geometry but insufficient total/category budget (`REASON_FIXED_BUDGET_INFEASIBLE` or `REASON_NO_H_FITS_BUDGET`) |

### Geometry validation

- `B` (block tokens): `1 <= B <= 256`.
- `E` (evict tokens): `E >= B` and `E % B == 0`.
- `P` (`prefill_chunk` / `Pmax`): `1..16`; `0` resolves to `16`.
- `H` (hot capacity): `H >= E + Pmax` and `H <= context_capacity`;
  `context_capacity` is `1..MMX_V06_MAX_CONTEXT_CAPACITY`.
- `cold_max_blocks`: `0` resolves to `6 * ceil(context_capacity / B)`;
  otherwise must lie in `[required_blocks, 1,048,576]`.
- `model_path_bytes >= 1`, ABI/fields/reserved values validated; all
  arithmetic (`H*bytes`, block counts, footprint sums, additions against
  current usage) is overflow-checked.

### Policies

- **Fixed (`MMX_UAIM_POLICY_FIXED`)**: `H` must be the exact requested value.
  The planner either admits that `H` or rejects (`FIXED_BUDGET_INFEASIBLE`);
  it never silently reduces `H`. `requested_hot_capacity` records the ask.
- **Automatic (`MMX_UAIM_POLICY_AUTOMATIC`)**: `request.hot_capacity` is
  ignored (`requested_hot_capacity == 0`). The planner chooses the largest
  valid `H` in `[E + Pmax, context_capacity]` whose predicted footprint fits
  the available total budget minus `reserve_bytes` and every category limit
  minus that category's current usage. It uses deterministic binary search
  (monotone footprint in `H`) and reports `candidates_checked`.

### Exact footprint prediction

The planner's per-category footprint matches the existing v0.9 create path's
reservations byte-for-byte (verified in `tests/test_resource_v09.py` T04/T12):

| Category | Components |
|---|---|
| `kRecurrentConvState` (6) | fixed `20,201,472` B |
| `kSchedulerMetadata` (3) | session metadata `4096 + model_path_bytes + capacity*4`; hot cache `sizeof(mmx_kv_cache)`; coordinator `align64(sizeof(mmx_hot_cold)) + align64((ceil(H/B)+1)*sizeof(UndoRecord))`; cold store `align64(sizeof(mmx_cold_store)) + 2*align64(max_blocks*sizeof(ColdDesc))`; cold attention `align64(sizeof(mmx_kv_cold_attention))` |
| `kAttentionKv` (7) | hot INT8 data `2*align64(6*H*512) + 2*align64(6*H*2*4)` (`H*6240` when aligned) |
| `kCache` (2) | hot scratch `align64(H*4)`; cold-store scratch `align64(144+B*1040) + align64(kAuxBytes)`; cold-attention scratch `align64(B*1040) + align64(P*(8*256*8+2*8*8)) + align64(P*2048*4)` |
| `kHiddenIo` (8) | `2*6*P*512*4` chunk K/V staging |
| others | 0 at create |

Lazy undo records are `0` at create; their later temporary reservation is
charged under `kCache` and reflected in `peak_bytes`, `undo_bytes_peak` and
`MemoryBudget` peak counters. The 4096-byte cold-store superblock is
file-backed and excluded from every RAM/budget field.

Budget checks compare the full footprint against both:
`available_total = max(0, total_limit - total_current)` (with `reserve_bytes`
subtracted), and per-category
`limit[c] - current[c]` (saturating at 0 on underflow). `budget_available_bytes`
reports available total before the reserve/footprint check.

`reserve_bytes` is planner-only headroom: `create_admitted` does not spend it,
so callers can keep eval working memory (shadow recurrent state, hidden
staging, logits scratch) available while still making automatic admission pick
the intended `H`. A budget sized to the exact create footprint admits creation
but the first eval can return `MMX_E_BUDGET` when its temporary holds do not
fit; leave `reserve_bytes` or extra budget headroom for evaluation.

## Opt-in create path

`mmx_session_v09_create_admitted(model, budget, request, plan, &session, &err)`
requires:

1. `request.context_capacity` and `request.model_path_bytes` exactly match the
   model passed in;
2. `plan` must be admitted and structurally equal to a fresh plan computed from
   the current budget snapshot (`MMX_E_STATE` on stale, forged, mismatched or
   rejected plans);
3. a valid non-existent `cold_path`.

It then builds an equivalent `mmx_session_v09_config` from the fresh decision
and reuses the shared v0.9 create implementation. The created session is a
normal `mmx_session_v06*` v0.9 session and records the admission decision for
inspection. Existing `mmx_session_v09_create` is unchanged in signature and
behavior and delegates to the same implementation with no admission record;
its inspection snapshot reports `admitted == 0`, `policy == MMX_UAIM_POLICY_NONE`,
and `admission` zeroed. Legacy v0.8 `mmx_session_v08_create` and all v0.6/v0.7
APIs are untouched.

On any failure (planner rejection, stale plan, invalid request, budget
failure, path conflict), `*session = nullptr`, `*err` is set where applicable,
and no budget hold, fd, lock, or cold file from the call is left behind. A
caller-supplied pre-existing path is rejected as in v0.9.

## Inspection surface

- `mmx_uaim_kv_provider_inspect(session, &info)` returns the KV provider view:
  `H`, `hot_tokens`, `C`, `cold_committed_blocks`, `B`, `E`, `Pmax`,
  `logical_length`, hot resident breakdown/data/meta/scratch, cold-store and
  cold-attention metadata/scratch, `cold_file_bytes`/record/marker bytes,
  `bytes_per_token = 6240`, occupied payload, undo current/peak/last-eval,
  fixed-resident/temporary/peak totals, per-category KV budget current,
  health/poison, ownership flags, and Stage 2A/2B2 telemetry (cold read/write
  bytes/calls, CRC ns, I/O ns, decode/cold-attention calls/bytes/ns, hot
  attention calls/ns, demotions, failures, savepoint aborts).
- `mmx_session_v09_resource_inspect(session, &snapshot)` returns a
  zero-initialized, side-effect-free `mmx_uaim_resource_snapshot`:
  contract/resource metadata, config, totals over active resources, session
  overhead bytes by category (`kRecurrentConvState` fixed state,
  `kSchedulerMetadata` session metadata reserve/path/capacity array,
  `kHiddenIo` chunk staging), `session_managed_resident_bytes = resources +
  overhead`, authoritative `MemoryBudget` totals/category current/peak/limits
  and rejected reservations, active descriptor(s), stored admission decision,
  and the KV provider view.
- Both functions return `MMX_OK`, or `MMX_E_INVALID` for NULL arguments or a
  session that is not a v0.9 hot/cold resource session (e.g., a v0.8 resident
  session has no UAIM provider). Both remain valid and non-mutating while a
  session is poisoned, reporting `health = POISONED`, `poisoned = 1`,
  `poison_error = <negative MMX_E_*>`.

Reconciliation invariants (tested): `session_managed_resident_bytes` equals
the session's `MemoryBudget` current delta on top of the model metadata
baseline; `session_overhead_by_category + resource.budget_bytes_by_category`
equals the per-category budget delta; `total_managed_*` sums only active
resource descriptors (no double counting of session overhead or file bytes);
`provider_inspect` bytes equal the embedded `snapshot.kv`; and all Stage 2B2
geometry/telemetry fields equal `mmx_session_v09_inspect`.

## Minimal usage

```c
mmx_uaim_budget_view view = {0};
view.total_limit = budget_total;
view.total_current = budget_current;
for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c) {
    view.category_limit[c] = budget_limit[c];
    view.category_current[c] = budget_current_by_cat[c];
}

mmx_uaim_admission_request req = {0};
req.abi_version = MMX_RESOURCE_V09_ABI_VERSION;
req.policy = MMX_UAIM_POLICY_AUTOMATIC;
req.prefill_chunk = 16;
req.block_tokens = 16;
req.evict_tokens = 16;
req.context_capacity = 64;
req.model_path_bytes = strlen(model_path) + 1;

mmx_uaim_admission_decision plan;
int rc = mmx_uaim_admission_plan_with_budget(&view, &req, &plan);
/* or: mmx_uaim_admission_plan(live_budget, &req, &plan) */

req.cold_path = cold_file_path;
mmx_session_v06* session = NULL;
int err = 0;
if (rc == MMX_OK) {
    rc = mmx_session_v09_create_admitted(model, live_budget, &req, &plan,
                                         &session, &err);
}

mmx_uaim_resource_snapshot snap;
mmx_session_v09_resource_inspect(session, &snap);
```

For fixed admission set `req.policy = MMX_UAIM_POLICY_FIXED` and
`req.hot_capacity` to the required `H`; the planner returns `MMX_E_BUDGET` with
`reason = MMX_UAIM_REASON_FIXED_BUDGET_INFEASIBLE` if that exact `H` does not
fit.

## Limits and current boundaries

- Stage 1 manages KV only; recurrent and weight resources are declared and
  reported unimplemented.
- Admission plans against budget limits and current usage only. It does not
  attempt to evict or resize another session, reserve real memory physically,
  or guarantee OS page-cache availability.
- The cold store remains synchronous on the caller thread; there is no async
  I/O, background prefetch, `O_DIRECT`, `io_uring`, or scheduler.
- Admission does not improve cold-attention speed; it only makes hot/cold
  session geometry explicit, budget-checked, deterministic and inspectable.
- File-backed cold bytes are excluded from RAM accounting; actual process RSS
  and cgroup file cache still reflect OS page-cache behavior and are measured
  separately in the benchmark report.

See `results/v10-uaim-stage1-report.md` for validation, regression, benchmark
and GO/NO-GO evidence.
