# MicroMaxxer v10 — UAIM Stage 1: KV-First Unified Resource Plane Report

**Date:** 2027-01-02
**Repository:** `/home/aakaa/Projects/micromaxxer-v0.1`
**Baseline:** `88e3a6ecee8c3e0a95d4092139f1a8308a16f533` (includes uncommitted v0.9 Stage 2B2 work folded into this delivery)
**Design/architecture:** `docs/v09-uaim-resource-plane.md`, `docs/v08-resource-architecture.md`
**Status:** Implemented, validated, benchmarked. **GO (conditional) for UAIM Stage 2** — see §7.

Evidence labels: `[Measured]` from logs/JSON in this report; `[Repo fact]` read from source; `[Inference]` arithmetic/projection from cited numbers; `[Unverified]` not measured.

---

## 0. Executive summary

UAIM Stage 1 adds the additive KV-first unified resource plane in
`include/mmx_resource_v09.h`, implemented in `src/uaim_resource.cpp` and wired
into the existing v0.9 hot/cold session path in `src/session_v06.cpp`. It does
not add a second eviction policy, cold-store implementation or attention
kernel: the UAIM provider only borrows the Stage 2B2 coordinator and reports
what the existing components and the authoritative nine-category
`MemoryBudget` already own and account.

Delivered surface:

- **Resource contract:** `mmx_resource_descriptor` with type, stable identity,
  ownership, lifecycle, health, capacity/occupancy, separated
  persistent/temporary/resident/reserved/peak/file-backed bytes, and per-category
  budget usage; `mmx_resource_v09_type_implemented` and pure
  `mmx_resource_v09_validate_descriptor`.
- **Deterministic admission planner:** `mmx_uaim_admission_plan` (live
  mutex-locked `MemoryBudget` snapshot) and
  `mmx_uaim_admission_plan_with_budget` (explicit budget view), fixed policy
  preserving the exact requested `H` or rejecting, automatic policy choosing
  the largest valid `H` that fits available total/category budget after
  `reserve_bytes`, checked arithmetic, and exact predicted per-category
  reservations matching the create path byte-for-byte.
- **Opt-in admitted create:** `mmx_session_v09_create_admitted` consumes a
  fresh matching plan, validates model/budget/path semantics, reuses the
  existing v0.9 create implementation, records the decision for inspection and
  rejects stale/forged/rejected plans with `MMX_E_STATE` and no leaked
  allocation, fd, lock or cold file. Existing `mmx_session_v09_create` and all
  v0.8/v0.9 public structs/signatures are unchanged.
- **Unified inspection:** `mmx_uaim_kv_provider_inspect` and
  `mmx_session_v09_resource_inspect` provide side-effect-free provider and
  snapshot views: geometry (`H/B/E/C`), hot/cold bytes, undo current/peak,
  cold-file bytes excluded from resident RAM/budget, per-category budget usage,
  telemetry (cold read/write bytes/calls, CRC ns, I/O ns, attention/decode
  counters), health/poison, admission decision, rejected reservations and
  session overhead reconciliation.
- **Tests:** an 18-test UAIM suite covering all 17 required cases plus invalid
  inspection arguments; green in Release AVX2, forced scalar, ASan+UBSan and
  TSan with zero sanitizer diagnostics; real-model Release run green 18/18.
- **Regression:** full 22-entry CTest suite (original 21 entries including
  Stage 2B2 hot/cold session + new UAIM entry #22) green.
- **Real-model benchmark:** four variants (`v0.8` resident INT8, `v0.9` fixed
  hot/cold, UAIM fixed, UAIM automatic) on identical deterministic token
  sequences with warm and best-effort cold conditions, alternating order, full
  telemetry/snapshots recorded in `results/v10-uaim-stage1-bench.json`.

Measured highlights (details in §2–§4):

| Item | Result |
|---|---|
| UAIM suite Release / scalar / ASan+UBSan / TSan | 18/18 each (3 real-model cases skipped outside real mode), 0 sanitizer diagnostics |
| UAIM real-model Release suite (`MMX_V10_REAL_SESSION=1`) | 18/18 passed in 155.82 s |
| Full CTest suite after UAIM | 22/22 entries passed (see §3) |
| UAIM exact footprint check at ctx64 `B16/E16/H48` | predicted = actual `21,340,651` B total; per-category exact match (see §5) |
| Four-variant real-model benchmark | see §4 |

---

## 1. Implemented surface and ownership `[Repo fact]`

### 1.1 Provider chain and ownership

```text
UAIM Resource Plane (contract + deterministic planner + inspection)
        │ observes / borrows only
        ▼
KV Resource Provider (mmx_uaim_kv_provider_info)
        │ borrows coordinator
        ▼
Stage 2B2 mmx_hot_cold coordinator (existing)
        ├── hot INT8 mmx_kv_cache     ← single owner: SessionImpl
        ├── Stage 2A cold store       ← owner: coordinator (file-backed bytes, fd)
        ├── cold-attention context    ← owner: coordinator (bounded scratch)
        └── lazy undo records         ← owner: coordinator (kCache temporary bytes)
```

- `SessionImpl` is the sole owner of the hot INT8 KV cache, recurrent/conv state
  and session metadata/staging overhead. It records session overhead by
  category (`kRecurrentConvState`, `kSchedulerMetadata`, `kHiddenIo`) so
  inspection reconciles to the full `MemoryBudget` delta.
- The Stage 2B2 coordinator owns the cold store, cold-attention context and
  undo records, and borrows the hot-cache pointer.
- The UAIM KV provider owns no allocation and adds no eviction, cold-store or
  attention logic; its `ownership_flags` declares
  `BORROWS_HOT_CACHE | OWNS_COLD_STORE | OWNS_COLD_ATTENTION | OWNS_COLD_FILE`
  (`OWNS_HOT_CACHE` is `0`/not owner; hot cache belongs to `SessionImpl`).
- Destroy releases all holds once in the existing order (undo → cold attention
  → cold store → coordinator → hot cache); a successful session's cold file
  remains on disk by design as in Stage 2B2, while a failed admission leaves no
  cold file, fd, lock or budget hold.
- Only `MMX_RESOURCE_TYPE_KV` is implemented (`type_implemented == 1`).
  `MMX_RESOURCE_TYPE_RECURRENT` and `MMX_RESOURCE_TYPE_WEIGHTS` are declared
  contract types with `implemented == 0`; no manager implementation is claimed.

Explicit non-goals retained: no MoE/expert cache, no weight streaming changes
or `WeightResidencyManager`, no recurrent-state migration/compression, no
async I/O/`io_uring`/`O_DIRECT`/background prefetch, no general scheduler, no
Blood integration, no new KV compression, no Stage 2A format change, no
dynamic hot-cache resize, and no Workstream B `/tmp/mmx-v09-b/` patches.

### 1.2 Resource byte contract

| Field | Meaning for KV descriptor | Counts as resident RAM / budget? |
|---|---|---|
| `persistent_bytes` | Fixed-lifetime resident allocations of the resource (hot cache data/metadata/scratch, coordinator metadata, cold-store metadata/scratch, cold-attention metadata/scratch) | Yes |
| `temporary_bytes` | Lazy undo resident bytes currently held (`0` outside an active eval transaction) | Yes, `kCache` |
| `resident_bytes` | `persistent_bytes + temporary_bytes` | Yes |
| `reserved_bytes` | Current `MemoryBudget` reservation for the resource | Yes |
| `occupied_bytes` | Live occupied payload: `hot_tokens * 6240 + temporary_bytes` | Yes (occupancy view) |
| `capacity_bytes` | Allocated resident capacity (`== persistent_bytes`) | Yes |
| `peak_bytes` | `persistent_bytes + undo_bytes_peak` (never includes file bytes) | Yes (peak view) |
| `file_backed_bytes` | Cold-store file size | **Never** — excluded from resident/persistent/temporary/reserved/occupied/capacity/peak and every `MemoryBudget` category |
| `budget_bytes_by_category[9]` | Resident bytes charged per `MemoryBudget` category; mask marks non-zero categories | Yes, authoritative in `MemoryBudget` |

### 1.3 Admission planner contract

`mmx_uaim_admission_request` fields: ABI version, policy (`FIXED`/`AUTOMATIC`),
`prefill_chunk` (`P`; `0` resolves to `Pmax = 16`), `block_tokens` (`B`),
`evict_tokens` (`E`), `context_capacity`, `model_path_bytes`, `hot_capacity`
(`H`), `cold_max_blocks` (0 resolves to `6 * ceil(context_capacity / B)`),
`reserve_bytes`, `cold_path`, `cancel_flag`, flags/reserved.

Validation and semantics:

- `1 <= B <= 256`; `E >= B`; `E % B == 0`; `P in 1..16`; `H >= E + Pmax`;
  `H <= context_capacity`; `context_capacity` in `1..MMX_V06_MAX_CONTEXT_CAPACITY`;
  `cold_max_blocks` in `[required_blocks, 1,048,576]`; `model_path_bytes >= 1`.
- All arithmetic (`H*bytes`, block counts, footprint sums, additions against
  current usage) is checked overflow-safe; overflow returns `MMX_E_RANGE` with
  `REASON_ARITHMETIC_OVERFLOW`.
- Invalid request/geometry returns `MMX_E_INVALID` (`REASON_INVALID_REQUEST` or
  `REASON_INVALID_GEOMETRY`).
- Budget infeasible returns `MMX_E_BUDGET` with
  `REASON_FIXED_BUDGET_INFEASIBLE` (fixed policy, exact `H` does not fit) or
  `REASON_NO_H_FITS_BUDGET` (automatic, no valid `H` fits). Fixed policy never
  silently reduces `H`; `requested_hot_capacity` records the ask. Automatic
  reports `requested_hot_capacity = 0` and chooses via deterministic monotone
  binary search over `[E + Pmax, context_capacity]`, reporting
  `candidates_checked`.
- Feasibility compares against authoritative budget limits and current usage:
  available total = `max(0, total_limit - total_current)` minus `reserve_bytes`,
  and per category `max(0, category_limit[c] - category_current[c])`.
- `mmx_session_v09_create_admitted` re-plans from the live budget snapshot,
  requires exact model `context_capacity`/`model_path_bytes` match and plan
  equality, requires a non-existent `cold_path`, and then delegates to the
  shared create implementation. A stale/forged/rejected plan returns
  `MMX_E_STATE` without side effects. The legacy `mmx_session_v09_create`
  delegates with no admission record (`admitted = 0`,
  `policy = MMX_UAIM_POLICY_NONE`).

Exact footprint formulas (match create reservations byte-for-byte; see §5):

| Category | Predicted create footprint |
|---|---|
| `kRecurrentConvState` (6) | fixed `20,201,472` B |
| `kSchedulerMetadata` (3) | session metadata `4096 + model_path_bytes + capacity*4`; hot cache `sizeof(mmx_kv_cache)`; coordinator `align64(sizeof(mmx_hot_cold)) + align64((ceil(H/B)+1) * sizeof(UndoRecord))`; cold store `align64(sizeof(mmx_cold_store)) + 2*align64(max_blocks * sizeof(ColdDesc))`; cold attention `align64(sizeof(mmx_kv_cold_attention))` |
| `kAttentionKv` (7) | hot INT8 data `2*align64(6*H*512) + 2*align64(6*H*2*4)` |
| `kCache` (2) | hot scratch `align64(H*4)`; cold-store scratch `align64(144 + B*1040) + align64(kAuxBytes)`; cold-attention scratch `align64(B*1040) + align64(P*(8*256*8 + 2*8*8)) + align64(P*2048*4)` |
| `kHiddenIo` (8) | `2 * 6 * P * 512 * 4` chunk K/V staging |
| others | `0` at create; lazy undo temporary bytes appear under `kCache` during eval and are reflected in `peak_bytes`, `undo_bytes_peak` and budget peak counters |

### 1.4 Inspection surface

- `mmx_uaim_kv_provider_inspect(session, &info)` returns `H`, `hot_tokens`, `C`,
  cold committed blocks, `B`, `E`, `Pmax`, logical length, hot resident
  breakdown (data/metadata/scratch), cold-store/cold-attention metadata/scratch,
  `cold_file_bytes`/record/marker bytes, `bytes_per_token = 6240`, occupied
  payload, undo current/peak/last-eval, fixed/temporary/peak resident totals,
  per-category KV budget current, health/poison, ownership flags, and telemetry
  (cold read/write bytes/calls, CRC ns, I/O ns, cold-attention/decode counters,
  hot-attention calls/ns, demotions, failures, savepoint aborts).
- `mmx_session_v09_resource_inspect(session, &snapshot)` returns a
  zero-initialized, side-effect-free `mmx_uaim_resource_snapshot`: resource
  contract/descriptor, config, totals, session overhead by category, resources,
  `session_managed_resident_bytes`, authoritative budget totals/current/peak/
  limits/rejected reservations, stored admission decision and KV provider view.
- Both are non-mutating and valid even when the session is poisoned, reporting
  `health = POISONED`, `poisoned = 1`, `poison_error = <negative MMX_E_*>`.
  They return `MMX_E_INVALID` for NULL arguments or non-v0.9 sessions (a v0.8
  resident session has no UAIM provider).

### 1.5 Exact files changed/added in this delivery

UAIM Stage 1:

- `include/mmx_resource_v09.h` — new public UAIM contract, planner/create/inspection APIs.
- `src/uaim_resource.cpp` — validation, checked-arithmetic footprint prediction, fixed/automatic planner.
- `src/uaim_internal.hpp` — internal planner helpers.
- `src/session_v06.cpp` — resource identity, session overhead recording, admitted create path, provider/session inspection.
- `src/budget.cpp` — internal mutex-locked budget snapshot accessor (existing public v0.6 budget APIs unchanged).
- `src/kv_cache_internal.hpp`, `src/kv_cold_store_internal.hpp`, `src/kv_cold_attention_internal.hpp`, `src/kv_hot_cold_internal.hpp` — internal footprint/inspection accessors used by the planner and provider.
- `CMakeLists.txt` — test #22 registration.
- `tests/test_resource_v09.py` — 18-test UAIM suite (17 required + invalid-inspect).
- `tests/v10_uaim_common.py` — ctypes bindings/helpers for UAIM.
- `scripts/bench_uaim_v10.py` — four-variant real-model benchmark driver.
- `docs/v09-uaim-resource-plane.md` — UAIM resource architecture/API document.
- `docs/v08-resource-architecture.md`, `README.md`, `ROADMAP.md` — updated architecture/roadmap/README after gates.
- `results/v10-uaim-stage1-*` — test logs, CTest logs, benchmark JSON/log and this report.

Baseline Stage 2B2 work preserved in the same working tree and committed together:
`include/mmx_session_v09.h`, `include/mmx_engine.hpp`, `include/mmx_fault_v09.h`,
`include/mmx_kv_cold_attention.h`, `src/kv_cache.cpp`, `src/kv_cold_attention.cpp`,
`src/kv_cold_store.cpp`, `src/layer_attention_v08.cpp`, `src/kv_hot_cold.cpp`,
`tests/helper_v09.cpp`, `tests/test_hot_cold_v09.py`, `tests/v09_session_common.py`,
`scripts/bench_hot_cold_v09.py`, `results/v09-stage2b2-*`.

---

## 2. UAIM test matrix `[Measured]`

Command shape (run under `scripts/v06-safe-run.sh` with cgroup limits):

```bash
python3 tests/test_resource_v09.py \
  /tmp/mmx-v09-build/libmmx-tensor.so \
  /tmp/mmx-v09-build/libmmx-oracle-recurrent-v05.so \
  /tmp/mmx-v09-build/libmmx-oracle-attention-v05.so \
  /tmp/mmx-v09-build/libmmx-oracle-v06.so \
  /tmp/mmx-v09-build/libmmx-test-v09.so
```

Modes: Release AVX2 (`MMX_V10_REAL_SESSION` unset), forced scalar
(`MMX_FORCE_SCALAR=1`), ASan+UBSan Release build `/tmp/mmx-v09-asan` with
`LD_PRELOAD=libasan.so`, `ASAN_OPTIONS=detect_leaks=1`,
`UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`; TSan build
`/tmp/mmx-v09-tsan` with `LD_PRELOAD=libtsan.so`,
`TSAN_OPTIONS=halt_on_error=1`; real-model Release with
`MMX_V10_REAL_SESSION=1`.

| # | Required case | Test | Non-real modes | Real model |
|---:|---|---|---|---|
| 1 | Resource contract validation | `test_01_resource_contract_validation` | pass | pass |
| 2 | Single ownership and destruction | `test_02_single_ownership_destruction` | pass | pass |
| 3 | Inspection consistency | `test_03_inspection_consistency` | pass | pass |
| — | Invalid inspection arguments (extra) | `test_03b_invalid_inspect_inputs` | pass | pass |
| 4 | Fixed admission preserves exact H / rejects infeasible | `test_04_fixed_admission` | pass | pass |
| 5 | Automatic admission picks largest valid H | `test_05_automatic_admission` | pass | pass |
| 6 | Insufficient total budget | `test_06_insufficient_total_budget` | pass | pass |
| 7 | Insufficient category budget | `test_07_insufficient_category_budget` | pass | pass |
| 8 | Overflow / checked arithmetic | `test_08_overflow_checked_arithmetic` | pass | pass |
| 9 | Invalid H/B/E/P | `test_09_invalid_geometry` | pass | pass |
| 10 | Undo peak accounting | `test_10_undo_peak_accounting` | skipped (requires real model) | pass |
| 11 | Cold storage excluded from resident RAM | `test_11_cold_storage_excluded_from_resident_ram` | skipped (requires real model) | pass |
| 12 | No double counting | `test_12_no_double_counting` | pass | pass |
| 13 | Repeated create/inspect/destroy | `test_13_repeated_create_inspect_destroy` | pass | pass |
| 14 | Poisoned-session reporting | `test_14_poisoned_session_reporting` | skipped (requires real model) | pass |
| 15 | v0.8/v0.9 API compatibility | `test_15_api_compatibility_v08_v09` | pass | pass |
| 16 | Deterministic automatic config | `test_16_deterministic_automatic_config` | pass | pass |
| 17 | Failed admission leaves no leaked allocation/open file/lock | `test_17_failed_admission_no_leaks` | pass | pass |

| Mode | Tests | Result | Time | Log |
|---|---:|---|---:|---|
| Release AVX2 | 18 (3 skipped) | OK | 0.635 s | `results/v10-uaim-stage1-tests-release.log` |
| Forced scalar (Release build) | 18 (3 skipped) | OK | 0.382 s | `results/v10-uaim-stage1-tests-scalar.log` |
| ASan+UBSan (Release build) | 18 (3 skipped) | OK, zero diagnostics | 2.925 s | `results/v10-uaim-stage1-tests-asan-ubsan.log` |
| TSan (Release build) | 18 (3 skipped) | OK, zero diagnostics | 9.652 s | `results/v10-uaim-stage1-tests-tsan.log` |
| Release AVX2 + real model (`MMX_V10_REAL_SESSION=1`) | 18 | OK | 155.816 s | `results/v10-uaim-stage1-tests-release-real.log` |

Notes:

- T10 exercises real-model eval + demotion undo temporary bytes and checks
  `undo_bytes_peak`, `peak_bytes` and `MemoryBudget` peak reconciliation.
- T11 uses the real cold file after demotion and verifies file bytes are never
  added to resident RAM/budget while `cold_file_bytes` reflects the file.
- T14 poisons a real session and verifies non-mutating inspection reports
  `POISONED` with the negative poison error and consistent budget counters.
- T17 verifies failed admission (invalid request, budget infeasible, stale plan,
  model mismatch, path conflict) leaves `*session = NULL`, zero budget delta,
  no open fd and no created cold file.

Sanitizer logs were scanned for `AddressSanitizer`, `LeakSanitizer`,
`UndefinedBehaviorSanitizer` and `ThreadSanitizer` diagnostics: none.

---

## 3. Regression and CTest results `[Measured]`

Baseline v0.9 Stage 2B2 focused suite was green before UAIM (15/15 Release /
scalar / ASan+UBSan / TSan, real-model Release 15/15; logs in
`results/v09-stage2b2-tests-*.log`) and remains part of CTest entry #21.

After adding UAIM, the full 22-entry Release CTest suite was run serialized
under `scripts/v06-safe-run.sh` (`MMX_TEST_MEMORY_MAX=1280M`, `timeout 1780`):

| CTest range | Entries | Result | Time | Log |
|---|---:|---|---:|---|
| `ctest -I 1,11,1` | 1–11 (v0.2–v0.6) | 11/11 passed | 372.87 s | `results/v10-uaim-stage1-ctest-1-11.log` |
| `ctest -I 12,15,1` | 12–15 (v0.6 session, v0.7 tokenizer/generate/fullgraph) | 4/4 passed | 1,287.18 s | `results/v10-uaim-stage1-ctest-12-15.log` |
| `ctest -I 16,22,1` | 16–22 (v0.8, v0.9 cold store/attention, Stage 2B2, UAIM) | 7/7 passed | 399.79 s | `results/v10-uaim-stage1-ctest-16-22.log` |

Per-entry results for range 16–22: `v08-kv-backend` 3.57 s,
`v08-session` 229.69 s, `v08-shared-codec` 152.41 s,
`v09-cold-store` 2.00 s, `v09-cold-attention` 2.71 s,
`v09-hot-cold-session` 8.08 s, `v10-uaim-resource` 1.04 s.

Operational note: the first combined wrapper over ranges 1–11, 12–15, 16–22
ran under a 1,780 s caller timeout and host load (test 14 took 399.94 s and
test 15 took 660.82 s); ranges 1–11 and 12–15 completed green, then the
wrapper expired during range 16–22 (CTest entry 16 had passed, entry 17 was
in progress). Range 16–22 was rerun in a fresh serialized invocation and
passed 7/7 in 399.79 s. No test failed or was modified.

No tolerances were weakened. The v0.8 resident path, v0.9 legacy session API
and all existing public structs/signatures are unchanged; the only public
additions are the new UAIM header and new fields appended to new UAIM structs
(plus existing Stage 2B2 structs untouched). `git diff --check` is clean.

---

## 4. Real-model benchmark `[Measured]`

### 4.1 Setup and methodology `[Repo fact]` / `[Measured]`

Driver: `scripts/bench_uaim_v10.py`. Run serialized under
`scripts/v06-safe-run.sh` with `MMX_TEST_MEMORY_MAX=1280M` and
`timeout 1750`; host: 4 GiB RAM, 4 CPUs, model streamed read-only from the
1.2 GB Qwen3.5 2B Q4_0 GGUF. Work directory `/home/aakaa` on `/dev/sda2`
(ext4, rotational=1, HDD); cold files were created in a unique disposable
temp directory there and removed after each run (`tmp_root_removed = true`).
Log: `results/v10-uaim-stage1-bench.log`; full JSON with all snapshots and
telemetry: `results/v10-uaim-stage1-bench.json`.

Configuration:

- Context `64`, deterministic token sequence `tokens[i] = (100 + i*37) % 20000`
  for all four variants; identical prompts/sequences.
- Geometry requested for hot/cold variants: `B = 16`, `E = 16`, `H = 48`,
  `P = 16` (`Pmax`), `cold_max_blocks = 24` (resolved required blocks for
  `capacity 64 / B 16`: `6 * ceil(64/16)=24`).
- Two eval calls per run: phase 1 prefill `56` tokens, phase 2 continuation
  `8` tokens with final logits. With `H=48`, phase 1 demotes one 16-token
  block (cold file `105,248` B) and leaves 40 hot tokens; phase 2 brings hot
  to 48 without a second demotion. Undo peak is therefore 0 in this geometry
  (`tx_l0 = 0` at phase 1 start); undo peak accounting is exercised separately
  by real-model test T10.
- Budget for hot/cold and UAIM: nine category limits `64 MiB` each, total
  limit `54,960,619` B = model metadata baseline `65,536` + fixed-`H=48`
  footprint `21,340,651` + `reserve_bytes` `33,554,432` (eval headroom for
  shadow recurrent state, hidden staging and logits scratch). Planner requests
  pass the same `reserve_bytes`, so automatic admission sees available total
  above reserve exactly equal to the `H=48` footprint and deterministically
  chooses `H=48` (`candidates_checked = 6`, pure-view and live-plan both
  verified). Resident v0.8 uses a generous 1 GiB total budget / 256 MiB
  per-category limit.
- Conditions: **warm** (`2` passes; phase 2 runs directly after phase 1 with
  OS page cache as left), and **best_effort_cold** (`1` pass; `fsync` +
  `posix_fadvise(POSIX_FADV_DONTNEED)` on the cold file before phase 2; best
  effort only, shared host/HDD state is not isolated; resident v0.8 has no
  cold file but runs the same sequence split for parity).
- Order alternates per pass (`pass 0`: resident → v0.9 fixed → UAIM fixed →
  UAIM automatic; `pass 1`: reversed; cold pass: forward again). Warm-pass
  results retain order/cache confounds and are reported as observed, not as a
  speedup claim.
- Admission outcomes: v0.8 legacy resident (`admitted=0`, policy `NONE`,
  `H=64` resident); v0.9 legacy fixed (`admitted=0`, policy `NONE`, `H=48`);
  UAIM fixed (`plan/create rc=0`, `admitted=1`, `policy=FIXED`, requested=`48`,
  chosen=`48`, `candidates_checked=1`); UAIM automatic (`admitted=1`,
  `policy=AUTOMATIC`, requested=`0`, chosen=`48`, `candidates_checked=6`).
  All UAIM plans matched the live budget and create returned `0`.

All 12 runs completed with `error` absent; `budget_rejected_reservations = 0`
throughout, `total_current` returned to the `65,536` B model baseline after
every session destroy and to `0` after model close, and cold files were
removed.

### 4.2 Per-run measured results `[Measured]`

Phase 1 / phase 2 are the two eval calls. `P2 attn` for resident v0.8 is the
v0.8 inspect `attention_ns` delta over phase 2 (no cold tier); for cold/UAIM
it is `cold_attention_ns` over phase 2. `Cold I/O` and `CRC` are the phase 2
cold-store `cold_io_ns` / `cold_checksum_ns` deltas; `Cold read` is phase 2
cold bytes read / read calls. All 64-token sequences used the same tokens.

| Variant | Cond | Pass | Order | Eval ms | tok/s | P1 ms | P2 ms | P2 attn ms | Cold I/O ms | CRC ms | Cold read B / calls | Undo peak B | Cold file B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v0.8 resident | warm | 0 | 0 | 89,690.2 | 0.714 | 56,084.5 | 33,605.7 | 7.165 | — | — | — | — | 0 |
| v0.9 fixed | warm | 0 | 1 | 113,707.4 | 0.563 | 58,896.9 | 54,810.5 | 141.293 | 133.747 | 0.117 | 100,704 / 6 | 0 | 105,248 |
| UAIM fixed | warm | 0 | 2 | 132,495.2 | 0.483 | 114,461.5 | 18,033.7 | 7.050 | 0.077 | 0.122 | 100,704 / 6 | 0 | 105,248 |
| UAIM auto | warm | 0 | 3 | 111,333.1 | 0.575 | 90,713.6 | 20,619.5 | 6.076 | 0.071 | 0.105 | 100,704 / 6 | 0 | 105,248 |
| v0.8 resident | warm | 1 | 4 | 78,255.6 | 0.818 | 58,330.9 | 19,924.7 | 7.302 | — | — | — | — | 0 |
| v0.9 fixed | warm | 1 | 5 | 75,870.6 | 0.844 | 61,946.3 | 13,924.3 | 7.051 | 0.106 | 0.215 | 100,704 / 6 | 0 | 105,248 |
| UAIM fixed | warm | 1 | 6 | 72,036.0 | 0.888 | 55,740.4 | 16,295.6 | 6.662 | 0.084 | 0.160 | 100,704 / 6 | 0 | 105,248 |
| UAIM auto | warm | 1 | 7 | 75,689.1 | 0.846 | 57,763.3 | 17,925.8 | 6.663 | 0.106 | 0.141 | 100,704 / 6 | 0 | 105,248 |
| v0.8 resident | cold | 0 | 8 | 73,790.1 | 0.867 | 55,244.3 | 18,545.8 | 5.163 | — | — | — | — | 0 |
| v0.9 fixed | cold | 0 | 9 | 73,358.9 | 0.872 | 54,803.3 | 18,555.6 | 142.649 | 133.021 | 1.299 | 100,704 / 6 | 0 | 105,248 |
| UAIM fixed | cold | 0 | 10 | 73,895.8 | 0.866 | 56,688.6 | 17,207.2 | 156.269 | 145.899 | 0.487 | 100,704 / 6 | 0 | 105,248 |
| UAIM auto | cold | 0 | 11 | 77,652.2 | 0.824 | 57,598.8 | 20,053.3 | 357.692 | 348.790 | 0.190 | 100,704 / 6 | 0 | 105,248 |

Summary by variant and condition (range across the recorded passes; no
variance claim intended from 1–2 runs):

| Variant | Warm eval ms (2 passes) | Warm tok/s | Warm P2 attn ms | Best-effort cold eval ms (1) | Cold tok/s | Cold P2 attn ms |
|---|---|---:|---:|---:|---:|---:|
| v0.8 resident INT8 | 78,255.6–89,690.2 | 0.714–0.818 | 7.165–7.302 | 73,790.1 | 0.867 | 5.163 |
| v0.9 fixed hot/cold | 75,870.6–113,707.4 | 0.563–0.844 | 7.051–141.293 | 73,358.9 | 0.872 | 142.649 |
| UAIM fixed | 72,036.0–132,495.2 | 0.483–0.888 | 6.662–7.050 | 73,895.8 | 0.866 | 156.269 |
| UAIM automatic | 75,689.1–111,333.1 | 0.575–0.846 | 6.076–6.663 | 77,652.2 | 0.824 | 357.692 |

### 4.3 Working set, budget and memory observations `[Measured]`

| Metric (after eval, per run) | v0.8 resident INT8 | v0.9 fixed / UAIM fixed / UAIM auto |
|---|---:|---:|
| KV hot data bytes | 399,360 | 299,520 (`H=48` hot rows, `48*6240`) |
| KV hot metadata / scratch bytes | 672 / 256 | 672 / 192 (provider hot resident = 300,384) |
| KV persistent bytes (inspect / provider) | 400,032 (`persistent_bytes`) | 741,536 (provider `kv_persistent_bytes`, includes cold metadata/scratch) |
| Cold file bytes (excluded from RAM/budget) | 0 | 105,248 (6 committed block records; 100,704 B payload read) |
| Session-managed resident bytes (budget current after eval) | 21,064,939 | 21,340,651 (`session_managed_resident_bytes`); snapshot `total_managed_resident_bytes=741,536`, overhead `20,599,115` |
| Budget total current after eval | 21,064,939 | 21,406,187 (includes 65,536 B model metadata) |
| Budget total peak | 50,510,774 | 50,852,022 |
| Rejected reservations | 0 | 0 |
| Undo peak | — | 0 (see geometry note §4.1) |
| Phase 2 cold read / calls | — | 100,704 B / 6 calls (all observed cold runs) |
| Phase 2 cold CRC / I/O ns (warm cached) | — | ~0.10–0.22 ms CRC / ~0.07–0.11 ms I/O in cached warm passes; 133–349 ms I/O and 1.3–0.49 ms CRC in HDD-stalled runs |
| Resource inspection consistency | n/a | `session_managed_resident_bytes=21,340,651`; `total_managed_file_backed_bytes=105,248`; `budget_total_current=21,406,187`; `budget_total_peak=50,852,022`; `budget_rejected_reservations=0` in every UAIM run |

Per-category `MemoryBudget` after create for UAIM/v0.9 at `ctx64/B16/E16/H48`
current: `[0, 0, 437,120, 74,859, 0, 0, 20,201,472, 299,520, 393,216]` B
(including 65,536 B model metadata in category 3); predicted create delta
categories `[0, 0, 437,120, 9,323, 0, 0, 20,201,472, 299,520, 393,216]` B sum
to `21,340,651` B. Recorded peak-by-category after eval (per-category maxima
over the eval, not a simultaneous snapshot):
`[4,194,304, 0, 552,448, 83,126, 1,024, 3,540,992, 41,525,248, 299,520, 1,517,568]`
B; total peak `50,852,022` B. Full arrays are in the JSON under
`budget_after_create`, `budget_after_eval`, `budget_after_destroy` and
`resource_snapshot_after_eval`.

Process/cgroup measurements (recorded per run in the JSON; process-wide, not
per-session claims): Python process `VmRSS` after create ranged
47,396–101,884 KB and `VmHWM` 47,396–106,756 KB (peak 107,720 KB across all
snapshots); cgroup `memory.current`/`memory.peak` and `anon`/`file` are recorded at
before-create, after-create, before-phase-2, phase-2-after and after-destroy
snapshots. They varied strongly with host page cache and background load
(e.g. phase-2 cgroup `current` 242,114,560–693,112,832 B and `file`
161,439,744–598,675,456 B across runs), so no whole-process RAM reduction is
claimed from this small-context run. The authoritative resident KV/session
saving is the budgeted hot KV data difference (`399,360` → `299,520` B) and
the exclusion of the `105,248` B cold file from resident RAM/budget.

Correctness: all cold/UAIM runs produced identical logits to the v0.8
resident reference (`max_abs = 2.86102294921875e-06`, `rms = 3.924220439975889e-07`,
`rel_rms = 3.796886669660787e-10`) with the unchanged tolerance; the first
resident run is the reference. No tolerance was revised.

Interpretation and confounds:

- Warm pass 0 shows large order/cache effects (first resident and following
  variants paid HDD/page-cache costs; UAIM fixed pass 0 phase 1 took 114 s with
  cached-like phase 2; pass 1 all variants were 72–78 s). Cold attention
  similarly shows the HDD stall in some passes (`141–358 ms` phase 2 cold
  attention and `133–349 ms` cold I/O) versus cached `6–7 ms` / `0.07–0.11 ms`
  I/O. These single/double-pass numbers are evidence of the cold-tier cost
  and order confounds, not a controlled HDD performance distribution.
- UAIM fixed vs UAIM automatic produced the same `H=48` session geometry and
  nearly identical working-set/budget snapshots; automatic admission
  deterministically selected the same `H` the fixed plan requested, confirming
  planner parity and exact budget consumption.
- The benchmark used `reserve_bytes = 33,554,432` so the fixed/automatic plan
  is constrained to `H=48` while eval scratch fits; without that headroom the
  initial attempt showed create succeeded and eval failed with `MMX_E_BUDGET`
  (documented in §5). The benchmark therefore demonstrates correct budget
  strictness and explicit reserve semantics, not a change to planner policies.

Raw telemetry includes CRC/I/O ns, cold-attention ns, decode calls, demotions,
evictions, hot attention ns, provider budget arrays, resource snapshots and
memory snapshots for every run in `results/v10-uaim-stage1-bench.json`.

---

## 5. Budget accounting and reconciliation `[Measured]`

Authoritative accounting remains the existing nine-category `MemoryBudget`.
UAIM does not allocate or track an independent byte counter: the planner
predicts the exact reservations the existing create path will make, and the
snapshot/provider views read the same budget snapshot and session structures.

Exact probe at `context_capacity = 64`, `B = 16`, `E = 16`, `H = 48`,
`Pmax = 16`, model path bytes `75`, `cold_max_blocks = required` (24 blocks):

- Planner prediction: `footprint_total = 21,340,651` B;
  `footprint_by_category = [0, 0, 437,120, 9,323, 0, 0, 20,201,472, 299,520, 393,216]`.
- Actual budget delta after `mmx_session_v09_create_admitted`:
  `21,340,651` B; per-category absolute current includes the 65,536 B model
  metadata baseline in `kSchedulerMetadata`: `[0, 0, 437,120, 74,859, 0, 0,
  20,201,472, 299,520, 393,216]` (delta category 3 = `74,859 - 65,536 = 9,323`).
- Budget `total_limit = 65,536 + 21,340,651 = 21,406,187` B exactly admits the
  plan; after session destroy `total_current` returns to `65,536` B; after model
  close it returns to `0` B; `rejected_reservations = 0`.
- Legacy `mmx_session_v09_create` at the same geometry produces the exact same
  `21,340,651` B delta.
- Automatic planner on a fresh view sized to the fixed-`H=48` footprint plus
  `reserve_bytes = 33,554,432` selects `H = 48` with `candidates_checked = 6`;
  on the live budget after `open_model` with total limit
  `65,536 + 21,340,651 + 33,554,432 = 54,960,619` B and the same
  `reserve_bytes`, it also selects `H = 48`. The reserve is not spent at
  create; it is budget headroom for eval working memory (shadow recurrent
  state `20,201,472` B, hidden staging `262,144` B at `P=16`, logits scratch
  `993,280` B) that the existing v0.6 eval path reserves on top of the session.
  Without the reserve the create succeeds but the first eval returns
  `MMX_E_BUDGET` (observed during the initial benchmark attempt), confirming
  the planner is correctly strict about create-time budget only.
- Cold file bytes are reported separately in `file_backed_bytes` /
  `cold_file_bytes` and are excluded from `resident_bytes`, `peak_bytes`,
  budget category sums and `session_managed_resident_bytes`.
- Session overhead (`kRecurrentConvState` 20,201,472 B + session metadata +
  staging) plus resource `budget_bytes_by_category` equals the full
  `MemoryBudget` per-category and total deltas; `provider_inspect` bytes equal
  the snapshot's embedded `kv` view.

---

## 6. Limits and current boundaries

- **KV only:** Stage 1 implements the KV provider. Recurrent and weight
  resource types are contract-declared with `implemented == 0`; there is no
  recurrent migration/compression, `WeightResidencyManager`, MoE/expert cache,
  weight streaming change, or Blood integration.
- **Admission scope:** the planner checks budget limits and current usage for
  the requested geometry. It does not evict or resize other live sessions,
  reserve physical pages, or guarantee OS page-cache residency.
- **Cold I/O remains synchronous:** no async I/O, `io_uring`, `O_DIRECT`,
  background prefetch, or cross-session scheduler. Cold attention still rereads
  and re-CRCs every committed block per attention pass; UAIM admission does not
  speed this up.
- **File cache vs resident accounting:** cold file bytes are excluded from
  resident RAM and `MemoryBudget`, but OS page cache and cgroup file counters
  still reflect file activity; real-model benchmark records both separately.
- **Small-context benchmark:** the real-model benchmark runs a controlled small
  context to keep repeated four-variant runs feasible on the 4 GB host. Larger
  contexts and long-context HDD cold behavior remain open per the Stage 2B2
  report.
- **No synthetic-to-e2e extrapolation:** benchmark reports only measured
  full-model runs; cold-conditioned numbers are advisory `fsync` +
  `POSIX_FADV_DONTNEED` on the cold file, not quiesced-disk guarantees.

---

## 7. Explicit GO / NO-GO for UAIM Stage 2

**GO (conditional) for UAIM Stage 2.**

Conditions:

1. Stage 2 must preserve `MemoryBudget` as the sole accounting authority and
   keep file-backed bytes excluded from resident RAM/budget.
2. Stage 2 must not duplicate Stage 2B2 eviction/cold-store/attention logic;
   provider extensions wrap existing owners and keep single-ownership
   destruction.
3. Before any Stage 2 performance claim, run controlled cold-conditioned
   measurements on the target context/HDD regime; current benchmark is a
   controlled small-context four-variant comparison and Stage 2B2 long-context
   HDD cold cost remains the dominant open cost.
4. Keep the explicit non-goals: no speculative weight/`WeightResidencyManager`,
   recurrent migration/compression or MoE/expert cache without a measured need;
   no async/`io_uring`/`O_DIRECT` unless Stage 2 explicitly scopes and tests it;
   no Blood integration in this step.
5. Append-only ABI growth: do not resize or re-sign existing v0.6–v0.9 public
   structs/signatures; new contracts remain additive/versioned.

No Stage 1 gate failed; NO-GO applies only to out-of-scope speculative
expansion (weights/recurrent/MoE or general scheduler) without a new measured
case.

---

## 8. Reproduction commands and artifacts

```bash
# Configure/build Release AVX2
cmake -S . -B /tmp/mmx-v09-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mmx-v09-build -j2

# UAIM focused suite (add env values as in §2 for scalar/real modes)
MMX_TEST_MEMORY_MAX=1280M ./scripts/v06-safe-run.sh \
  python3 tests/test_resource_v09.py \
  /tmp/mmx-v09-build/libmmx-tensor.so \
  /tmp/mmx-v09-build/libmmx-oracle-recurrent-v05.so \
  /tmp/mmx-v09-build/libmmx-oracle-attention-v05.so \
  /tmp/mmx-v09-build/libmmx-oracle-v06.so \
  /tmp/mmx-v09-build/libmmx-test-v09.so

MMX_TEST_MEMORY_MAX=1536M ./scripts/v06-safe-run.sh \
  env MMX_V10_REAL_SESSION=1 python3 tests/test_resource_v09.py \
  /tmp/mmx-v09-build/libmmx-tensor.so \
  /tmp/mmx-v09-build/libmmx-oracle-recurrent-v05.so \
  /tmp/mmx-v09-build/libmmx-oracle-attention-v05.so \
  /tmp/mmx-v09-build/libmmx-oracle-v06.so \
  /tmp/mmx-v09-build/libmmx-test-v09.so

# Full 22-entry CTest suite (serialized)
MMX_TEST_MEMORY_MAX=1280M timeout 1780 ./scripts/v06-safe-run.sh bash -c '
  set -e
  MMX_V07_TASK1_JSON=/tmp/opencode/v10-ctest-v07-task1.json ctest --test-dir /tmp/mmx-v09-build -I 1,11,1 --output-on-failure > results/v10-uaim-stage1-ctest-1-11.log 2>&1
  MMX_V07_TASK1_JSON=/tmp/opencode/v10-ctest-v07-task1.json ctest --test-dir /tmp/mmx-v09-build -I 12,15,1 --output-on-failure > results/v10-uaim-stage1-ctest-12-15.log 2>&1
  MMX_V07_TASK1_JSON=/tmp/opencode/v10-ctest-v07-task1.json ctest --test-dir /tmp/mmx-v09-build -I 16,22,1 --output-on-failure > results/v10-uaim-stage1-ctest-16-22.log 2>&1
'

# UAIM real-model four-variant benchmark (cold files on real HDD work dir)
MMX_TEST_MEMORY_MAX=1536M timeout 1750 ./scripts/v06-safe-run.sh \
  python3 scripts/bench_uaim_v10.py \
  --lib /tmp/mmx-v09-build/libmmx-tensor.so \
  --helper /tmp/mmx-v09-build/libmmx-test-v09.so \
  --model /home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf \
  --work-dir /home/aakaa \
  --out results/v10-uaim-stage1-bench.json \
  --contexts 64 --B 16 --E 16 --H 48 \
  --reserve-bytes 33554432 --warm-runs 2 --cold-runs 1
```

Artifacts:

- `results/v10-uaim-stage1-tests-release.log`
- `results/v10-uaim-stage1-tests-scalar.log`
- `results/v10-uaim-stage1-tests-asan-ubsan.log`
- `results/v10-uaim-stage1-tests-tsan.log`
- `results/v10-uaim-stage1-tests-release-real.log`
- `results/v10-uaim-stage1-ctest-1-11.log`
- `results/v10-uaim-stage1-ctest-12-15.log`
- `results/v10-uaim-stage1-ctest-16-22.log`
- `results/v10-uaim-stage1-bench.json`
- `results/v10-uaim-stage1-bench.log`
- `results/v10-uaim-stage1-report.md` (this report)
