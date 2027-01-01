# MicroMaxxer v0.9 — Consolidated Report (Parts A–H)

**Date:** 2027-01-01
**Repository:** `/home/aakaa/Projects/micromaxxer-v0.1`
**Baseline commit:** `15558117aa7467ecd9c929ddf9829ce4f1175dd0` (HEAD unchanged; no commits/resets/discards)
**Program:** Workstream A — Stage 2B1 streaming cold-block INT8 attention (main repo); Workstream B — CPU optimization prototypes (`/tmp/mmx-v09-b/`, not applied); Workstream C — UAIM/MoE architecture research (`/tmp/mmx-v09-c/`, read-only repo inspection).
**Detailed sources:** `results/v09-stage2b1-report.md`, `results/v09-stage2a-report.md`, `/tmp/mmx-v09-b/report.md`, `/tmp/mmx-v09-c/report.md`, `/tmp/mmx-v09-c/moe-readiness.md`.
**Labels:** `[Measured]` from logs/JSON; `[Repo fact]` read from source; `[Inference]` arithmetic from cited numbers; `[Unverified]` not measured; `[Proposal]` design assumption not implemented.

---

## Part A — Workstream status

| Workstream | Scope | Status | Artifacts |
|---|---|---|---|
| **A** | Stage 2B1 cold-block enumeration + streaming cold-block INT8 attention | **Complete.** Implemented in main repo, tested in Release/scalar/ASan+UBSan/TSan, benchmarked on tmpfs and real HDD, Stage 2B2 go/no-go issued. | `results/v09-stage2b1-report.md`; tests/logs/JSON in `results/v09-stage2b1-*`; source files listed in Part B. |
| **B** | CPU optimization prototypes (isolated `/tmp`) | **Complete.** Four candidates benchmarked and correctness-checked; three unified-diff patches staged **unapplied**. | `/tmp/mmx-v09-b/report.md`, `results.json`, `raw/`, `patches/0001..0003`, `bench/`, `build-verify/`. |
| **C** | UAIM/MoE architecture research (read-only repo) | **Complete.** UAIM working definition + API proposal, dependency ordering, MoE readiness verdict, HDD/RAM arithmetic. | `/tmp/mmx-v09-c/report.md`, `moe-readiness.md`, `uaim_api_proposal.h`, `outline.json`. |

Constraints honored `[Measured]`:
- No commits, resets, checkouts, stashes, cleans, rebases, sudo, system config changes, model edits/downloads, or dependency downloads.
- No existing logs/artifacts/reports overwritten; all Stage 2B1 outputs use new `results/v09-stage2b1-*` names. `results/v07-task1-verification.json` timestamp unchanged (17:56).
- Heavy tests/benchmarks ran serially under `scripts/v06-safe-run.sh` with cgroup `MemoryMax` 640–1024 MiB, swap disabled, MemAvailable gate; system memory recorded.
- Only Workstream A modified the main working tree; Workstream B/C wrote only under `/tmp`.
- No Stage 2B2 or giant UAIM implementation started.

---

## Part B — Stage 2B1 implementation evidence

Full detail: `results/v09-stage2b1-report.md` §2–§3.

### Implemented surface `[Repo fact]`

- **Enumeration** (`include/mmx_kv_cold_store.h`, `src/kv_cold_store.cpp`):
  - `MMX_COLD_STORE_LAYER_ALL`, `mmx_cold_block_desc`, `mmx_cold_store_count_blocks`, `mmx_cold_store_enumerate_blocks`.
  - Metadata-only; sorted by `(layer, start_token)`; excludes pending blocks; count-only `out == NULL` returns `MMX_OK`; capacity shortfall returns `MMX_E_RANGE` with required count and does not touch `out`; checks descriptor validity and overlap/duplicate starts; polls cancel before, every 256 entries, and at end.
  - Internal helpers in `src/kv_cold_store_internal.hpp` / `src/kv_cold_store.cpp`: `cold_store_validate_prefix` (exact contiguous prefix coverage; gap/straddle `MMX_E_RANGE`, overlap `MMX_E_INVALID`, cancel `MMX_E_CANCELLED`), `cold_store_next_block` sequential cursor, committed-end and telemetry accessors.
  - Validation is allocation-free (no heap vector); pairwise overlap check is O(n²) per layer, with counts in the hundreds at tested contexts; public sort is O(n log n) on the caller buffer.
- **Attention** (`include/mmx_kv_cold_attention.h`, `src/kv_cold_attention.cpp`, `src/kv_cache_internal.hpp`, `src/kv_cache.cpp`):
  - `mmx_cold_attention_create / inspect / destroy / decode`.
  - Single-token autoregressive decode over committed cold prefix `[0, cold_tokens)`, resident hot INT8 tail (`hot_tokens` must equal INT8 cache length), and one local K/V row.
  - One cold block materialized at a time in a fixed block buffer; all 8 query heads processed per block; GQA slices and INT8 layouts/scales/masking/dot scaling reuse v0.8 exactly via declared `int8_use_avx2` / `int8_key_dot_scalar` / `int8_key_dot_avx2` wrappers around existing `dot_q_i8_*`.
  - Blockwise online softmax with double-precision max/denominator/accumulator; float score values match v0.8; hot tail and local row folded in double; output copied only after all reads/math succeed and final cancel poll.
  - Scratch fixed by `block_tokens` (codes 1024 B/token + scales 16 B/token aligned 64, state 16,512 B, output 8,192 B) under `kCache`; 320 B context metadata under `kSchedulerMetadata`.
  - Failures/cancel leave output sentinel unchanged, do not modify store/hot cache/budget, and allow clean recovery; telemetry tracks decode calls, blocks read, read calls, bytes, CRC time, IO time, total latency, last blocks fully processed.
- **Build/tests**: `CMakeLists.txt` adds `src/kv_cold_attention.cpp` and CTest `v09-cold-attention-correctness` (test #20); `tests/test_cold_attention_v09.py` 12 tests; `scripts/bench_cold_attention_v09.py` benchmark driver.

### Test matrix `[Measured]`

| Suite | Release AVX2 | Forced scalar | ASan+UBSan | TSan |
|---|---|---|---|---|
| Stage 2B1 cold attention (12 tests) | 12/12 | 12/12 | 12/12, no leaks | 12/12, no races |
| v0.8 KV/attention `test_kv_cache_v08.py` (10 tests) | 10/10 | 10/10 | 10/10 | 10/10 |
| Stage 2A cold store `test_cold_store_v09.py` (6 tests) | 6/6 | 6/6 | 6/6 | 6/6 |
| CTest `v09-cold-attention-correctness` (#20) | Passed | — | — | — |

Logs: `results/v09-stage2b1-tests-release-scalar.log`, `results/v09-stage2b1-tests-asan-tsan.log`, `results/v09-stage2b1-regression-all-modes.log`.
Not repeated: full 20-test CTest sweep (only #20 re-run after final cold-store edit; Stage 2A reported 19/19 previously).

### Correctness/tolerance `[Measured]`

- Declared tolerances against resident v0.8 INT8 oracle: `max_abs <= 1.5e-5`, `rms <= 3e-6`, `cosine >= 0.9999999`; never relaxed (v0.8 baseline max-abs 2e-4).
- Observed 64–4096 context probe: `max_abs` 1.04e-7–1.64e-7, `rms` 1.85e-8–2.17e-8; adversarial query magnitude case `max_abs` 9.54e-7. Log: `results/v09-stage2b1-tolerance-probe.log`.
- Coverage includes single/multiple blocks, partial final blocks, hot tail sizes, empty cold history/minimal tail, all 6 layers and 8 heads, boundary positions, non-contiguous layers, block sizes 1/16/64/128/256, scalar vs AVX2 agreement, missing/overlap/straddling/gap descriptors, malformed markers, short/EINTR reads, read failure before/after first block, payload CRC corruption, pre-set and mid-read cancellation, budget accounting and failure leak checks.

### Workstream B candidate results `[Measured]` (from `/tmp/mmx-v09-b/report.md`; patches NOT applied)

| Candidate | Result | Patch |
|---|---|---|
| A) `dot_q_i8` rework | **Null/neutral** (~1.01×, range 0.96–1.04×) | none |
| B) INT8 attention: dispatch hoist + 4× unrolled axpy + fused 4-head shared K/V decode | **3.71–4.36×** at past 512–1024; **4.42×** at past=256 P=4; **2.27×** at past=32 P=16 (prefill-like); 1.38–1.57× over B1 | `0002-int8-attention-fused.patch` (apply after 0001) |
| C) INT8/INT4 quantization AVX2 | **6.88×** INT8, **5.17×** INT4 g32, **6.51×** INT4 per-head; bit-exact on 300+ rows | `0001-quantize-avx2.patch` |
| D) Q6_K 16-bit-lane decode + fused single-pos dot | **1.18×** decode-only, **1.23×** batch P=1 / row_dot, **1.05×** P=4, **1.02×** P=16; bitwise identical | `0003-q6k-decode-fused.patch` |

Workstream B verification on its own patched build: `test_kv_cache_v08.py` 10/10, `test_q6k_v06.py` 23 passed/1 skipped, Q6_K fixture outputs byte-identical; INT8 attention fixture max abs 4.84e-8 vs baseline. Main risk: patch 0002 raises INT8 score scratch from 1× to 4× capacity (~`+12·C` bytes) and slightly changes score-dot reduction order; not integrated or full-suite tested in the main repo.

---

## Part C — Performance (Stage 2B1)

Full tables: `results/v09-stage2b1-report.md` §4. Raw: `results/v09-stage2b1-bench-tmpfs-final.json/.log`, `results/v09-stage2b1-bench-hdd-final.json/.log`.

### Conditions `[Measured]`

- Single-layer single-token attention, synthetic committed INT8 blocks, contexts 128/512/1024/2048/4096 × `block_tokens` 16/64/256, 9 measured passes each for warm and best-effort cold after one warmup; `v06-safe-run.sh`, cgroup 900 MiB, host MemAvailable ~1.3 GiB, HD audio/desktop/editor background load on 4-thread i5-5200U (no pinning for this benchmark).
- Backing explicitly measured:
  - `/tmp`: tmpfs (memory-backed).
  - `/home/aakaa` unique temp subdir (removed after): `/dev/sda2`, ext4, rotational=1.
- **Best-effort cold**: `fsync` + per-file `posix_fadvise(POSIX_FADV_DONTNEED)` on a separate fd. No global cache drop, no `O_DIRECT`, no `io_uring`. Advisory only; not a quiesced cold disk.
- No tok/s claims: attention layer only, synthetic blocks, not full model pass.

### Headline metrics `[Measured]`

| Backing | Config (bt, ctx) | Cold blocks | Bytes read/decode | Warm median ms | Cold median ms (min–max) | Cold store I/O ms | Cold wrapper read ms | Cold CRC ms | Cold arithmetic ms | Scratch B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tmpfs | 16, 4096 | 256 | 4,296,704 | 22.75 | 22.94 (21.14–25.82) | 1.51 | 15.52 | 13.63 | 7.40 | 41,344 |
| tmpfs | 64, 4096 | 64 | 4,269,056 | 23.11 | 22.75 (20.75–23.30) | 1.19 | 15.17 | 13.46 | 7.44 | 91,264 |
| tmpfs | 256, 4096 | 16 | 4,262,144 | 23.26 | 23.46 (20.74–24.24) | 0.86 | 15.15 | 13.69 | 8.20 | 290,944 |
| HDD | 16, 4096 | 256 | 4,296,704 | 22.72 | 55.12 (51.94–153.70) | 26.82 | 44.98 | 18.95 | 9.99 | 41,344 |
| HDD | 64, 4096 | 64 | 4,269,056 | 22.05 | 65.15 (59.41–181.94) | 38.07 | 57.28 | 16.38 | 9.42 | 91,264 |
| HDD | 256, 4096 | 16 | 4,262,144 | 22.84 | 64.73 (60.73–81.17) | 40.76 | 56.73 | 14.30 | 8.42 | 290,944 |

Intermediate contexts scale approximately linearly with bytes: e.g. HDD cold medians at ctx 512: 3.63 / 4.44 / 4.48 ms (bt16/64/256); ctx 1024: 6.26 / 7.41 / 8.27 ms; ctx 2048: 12.29 / 14.62 / 15.56 ms; ctx 128: 1.12 / 1.27 / 1.17 ms. tmpfs cold/warm are indistinguishable (advisory fadvise no-op on tmpfs).

### Findings `[Measured]` / `[Inference]`

- On tmpfs, per-decode cost is dominated by per-block read wrapper + CRC (~66% at 4096) and scales with total cold bytes; attention arithmetic is ~7–8 ms (~33%) and independent of block size.
- On the real HDD, cold passes at 4096 cost ~2.4–2.9× warm median (with high variance up to 182 ms), extra cost mostly `pread` (27–41 ms) and CRC (14–19 ms). This is the first real-HDD measurement of cold attention; warm passes sit in page cache.
- Every decode rereads and re-CRCs every cold block. For a full 6-layer INT8 cache at 4096 tokens (~25.6 MB total KV across layers), cold reread per token on HDD would add a large multiple of the single-layer cost (`[Inference]`). This is a direct input to Stage 2B2 policy design: eviction is a memory trade, not a free speedup.
- Variance/conditioning limits: high within-run variance under desktop/background load; HDD cold max outliers (e.g. 153.70 / 181.94 ms) show interference; best-effort fadvise may leave pages cached; true quiesced-disk latencies are `[Unverified]`. Benchmark numbers are indications from repeated runs, not cycle-exact guarantees.

---

## Part D — Memory and bounded accounting

### Stage 2B1 engine budget `[Measured]`

- Fixed per-context scratch (context-independent; depends only on `block_tokens`):
  - `block_tokens=16`: 41,344 B scratch (block buffer 16,640 B + state 16,512 B + output 8,192 B) + 320 B metadata.
  - `block_tokens=64`: 91,264 B scratch + 320 B metadata.
  - `block_tokens=256`: 290,944 B scratch + 320 B metadata.
- `block_tokens=1` and `256` bounds tested for exact budget accounting and zero leaks.
- Benchmarks: `MemoryBudget` `total_current = 0` at end; peak 569,216 B total (category peak: `kCache` 565,568 B, `kSchedulerMetadata` 34,368 B including setup staging plus scratch); `rejected_reservations = 0`.
- Process RSS ~19–21 MB; cgroup peak ~15 MB in benchmark process; swap 0 B; host `MemAvailable` ~1.32–1.33 GiB start/end.

### What this is and is not

- Stage 2B1 does **not** reduce resident KV memory: no eviction, no demotion, no ownership/session changes, no RAM-savings claim. Stage 2A cold-store disk bytes (e.g. 138,944 B for 128 tokens at bt16; 133,408 B at bt64; 133,264 B at bt256 including per-block headers and marker) are storage overhead relative to resident INT8, not a measured RAM saving.
- Stage 2A reference context `[Measured from Stage 2A report]`: resident INT8 KV is 6,240 B/token all 6 layers (25.56 MB at 4096); Stage 2A cold read latency was measured on tmpfs only; Stage 2B1 now adds real-HDD cold attention timing above.
- Real RAM-savings numbers require Stage 2B2 eviction plus system-level RSS/cgroup/available-memory measurement over a full decode; none are claimed here.

---

## Part E — UAIM (Workstream C)

Source: `/tmp/mmx-v09-c/report.md`, `/tmp/mmx-v09-c/uaim_api_proposal.h`.

- **Acronym status `[Repo fact]`:** "UAIM" is undefined in the repository; it appears only once, in `results/v09-stage2a-report.md:566` ("No eviction, prefetch, scheduler, weight residency, or UAIM work"), in the not-started list. No header, type, or roadmap line expands it.
- **Working definition `[Proposal]`:** **Unified Attention–Inference Memory plane** — a thin resource-plane coordinator/ABI beneath session evaluation unifying (a) attention hot/cold state, (b) recurrent-state lifetimes, (c) weight/expert residency and prefetch requests, (d) hard budget admission, transaction envelope, rollback and telemetry. Owns no model math or kernels; does not replace the 24-block dense graph; opt-in with existing v0.6–v0.8 behavior unchanged when unattached.
- **Proposed ABI `[Proposal]`:** C ABI `mmx_uaim_*`, `MMX_UAIM_ABI_VERSION 1`, in `/tmp/mmx-v09-c/uaim_api_proposal.h` (not added to repo). Types: `mmx_uaim_plane` (opaque), `mmx_uaim_config`, `mmx_uaim_binding`, `mmx_uaim_block_record`, `mmx_uaim_info`. Functions: plane create/destroy, attach/detach session, set cancel, begin/commit/rollback transaction, reserve/release `mmx_resource_class` bytes through `MemoryBudget`, advisory budgeted prefetch, `kv_demote`/`kv_promote`/`kv_read_block`/`kv_list_blocks`/`kv_invalidate_from`, inspect telemetry. Error codes reuse existing `MMX_E_*`; failure paths release reservations and leave committed state unchanged; one plane/session and one writer per cold store.
- **Budget/telemetry:** map existing 9 categories unchanged; future MoE needs explicit expert-cache/prefetch categories while keeping v0.4 9-category ABI valid. Telemetry reports engine budget, tier bytes/calls/ns, prefetch stats separately from OS RSS/cgroup memory; no unmeasured claims.
- **Session integration points `[Repo fact]`:** optional `plane` pointer at create; transaction ordering around `eval_impl` / `mmx_kv_cache_begin/commit/rollback_tx`; rollback/reset must bump epoch/invalidate cold mappings so stale blocks are never served; fixed workspace/table sizing at create (allocation-free hot path).
- **Dependency order `[Proposal]`:**
  1. Stage 2B1 cold-block read path (complete)
  2. Freeze UAIM ABI + skeleton unit tests (plane=NULL behavior unchanged)
  3. Stage 2B1b cold-tier adapter + UAIM transaction envelope (INT8 cold read only; no eviction)
  4. Stage 2B2 eviction with measured RSS/cgroup and real-HDD I/O
  5. ResourceScheduler seed + recurrent-state contract
  6. MoE prerequisite spikes (generic GGUF plan, expert pack/index, router/grouped-GEMM oracles, cache simulator)
  7. MoE integration with WeightResidencyManager in UAIM
  8. Blood control-plane surface
- **Cross-cutting risks flagged:** definition/ownership ambiguity; fake durability claims; budget/ABI creep; O(n) descriptor marker write amplification; cold KV reread cost on HDD; session transaction coupling.

---

## Part F — MoE readiness

Source: `/tmp/mmx-v09-c/moe-readiness.md`, `report.md` §6.

- **Verdict `[Repo fact]` / `[Proposal]`: Not MoE-ready.** Engine is a verified dense-only runtime for one fixed Qwen3.5 2B hybrid layout; no MoE model present locally; no router/top-k/grouped GEMM/expert cache/index/pack code exists.
- **Non-generalizing assumptions `[Repo fact]`:** fixed 24 blocks / 320 tensors / 14+11 tensor schemas; sequential single-stream `TileStream` with fixed read volume; hot weight reuse only via OS page cache; no weight/expert budget category; fixed KV geometry 6 layers / 2 heads / 256 dim / width 512 hard-coded in `mmx_kv_cache.h` and cold-store superblock; fixed vocab/workspace/session assumptions; resource contracts in `mmx_resource_v08.h` are declarations only.
- **Required work (summary `[Proposal]`):** per-architecture fail-closed GGUF schema incl. `expert_count`, `expert_used_count`, `expert_feed_forward_length`, shared experts; offline expert pack builder (per-layer/expert contiguous records with header/dims/quant/CRC/alignment, explicit user path, model read-only) + budgeted in-memory index under `kSchedulerMetadata`; hot-expert cache with fixed budget/slot table/eviction policy (LRU baseline, never evict in-use); router-aware advisory bounded prefetch; new explicit budget categories preserving legacy ABI; router/top-k/grouped-expert kernels with synthetic oracles; correctness and benchmark gates (real HDD path, cache-fraction sensitivity, separate memory vs speed).
- **Dense baseline measurements `[Measured-MMX]`:** v0.6 full pass 23.007 s / 1.193 GB logical; v0.7 cold 20.02–27.82 s (1,198.9–1,276 MB physical), warm 10.76–11.54 s; v0.8 warm-conditioned decode 2.07–2.14 s/token (~0.468–0.483 tok/s) at context 128; engine budget peak ~50.5 MB, RSS ~70.6 MiB. Dense sequential HDD rate derived ~43–64 MB/s; audit cites ~31 MiB/s sustained.
- **MoE arithmetic `[Inference]`, no MoE run:** external reference ~19.1 GiB file, 256 experts/top-8, ~4.8 GB read/pass. If all 4.8 GB miss to HDD each token: ~80 s/token at 60 MB/s, ~148 s/token at 31 MiB/s (0.007–0.013 tok/s). Even ~1B active (~0.5–0.6 GB) gives 17–19 s/token at 31 MiB/s (8–10 s at 60 MB/s). To sustain 5 tok/s HDD reads must be <=6.2–12 MB/token; 10 tok/s <=3.1–6 MB/token, implying >98–99% hot-cache hit for >=0.5 GB active weights. A 4 GiB laptop with tens-to-hundreds MB cache cannot hold a meaningful share of a 19 GiB model; router locality is untested.
- **Conclusion:** 5–10 tok/s on this 4 GB / 5400 RPM HDD laptop is unsupported and implausible for disk-resident MoE; the honest target is bounded-memory correctness and measured small/high-hit-rate configurations. No 5–10 tok/s feasibility claim is made.

---

## Part G — Integration plan and merge order

Current tree state: Stage 1/2A uncommitted changes preserved; Stage 2B1 changes uncommitted in main tree; Workstream B patches staged under `/tmp/mmx-v09-b/patches/` and **not applied**; Workstream C deliverables under `/tmp/mmx-v09-c/` and **not in repo**.

Recommended order (each step validated before the next; no irreversible op without explicit confirm):

1. **Preserve/checkpoint current working tree state** (Stage 1 + 2A + 2B1). Since HEAD must stay untouched, treat the existing tree as the integrated Stage 2B1 baseline for review/commit when authorized.
2. **Review and integrate Workstream B patches in order** `0001-quantize-avx2.patch` → `0002-int8-attention-fused.patch` → `0003-q6k-decode-fused.patch` (each is unified diff relative to repo root; 0002 expects 0001 context). Before/with this:
   - review INT8 score-scratch growth (~`+12·C` bytes and earlier `MMX_E_BUDGET` under tight `kCache` budgets) and the small score-dot reduction-order change (~5e-8 absolute fixture diff);
   - rerun the full 20-test CTest suite plus Release/scalar/ASan+UBSan/TSan for `test_kv_cache_v08.py`, `test_cold_store_v09.py`, `test_cold_attention_v09.py`, Q6_K tests, and real-model Stage 1/2A regression tests under `v06-safe-run.sh` with unique output paths;
   - re-benchmark Workstream B candidates on the integrated build; keep patches isolated until all suites pass. Candidate A alone is not adopted (null).
3. **Freeze UAIM ABI** (`include/mmx_uaim_v09.h` or v10) from `/tmp/mmx-v09-c/uaim_api_proposal.h`, with skeleton state/error/budget unit tests; no runtime behavior change when plane=NULL. This unlocks Stage 2B1b.
4. **Stage 2B1b:** implement cold-tier adapter over `mmx_cold_store` (`mmx_kv_tier_ops`) + UAIM transaction envelope around eval for INT8 cold reads only; no eviction. Add transaction/cancel/IO-fault/budget tests and resident fallback verification.
5. **Stage 2B2 eviction** (only after above gates): design demote/promote policy, committed-block directory/epoch handling, and cost controls for Stage 2A full-marker write amplification and Stage 2B1 per-decode reread/CRC; then measure correctness after eviction/rollback/reset and report engine budget, process RSS, cgroup/system memory, and real-HDD I/O separately. Do not claim RAM savings until measured.
6. **ResourceScheduler seed + recurrent-state contract**; then MoE prerequisite spikes (generic GGUF plan, expert pack/index, router/grouped kernels, cache simulator) before any MoE integration; Blood surface last.

---

## Part H — Top 3 next actions

1. **Review and validate Workstream B patches on a clean integrated build**: apply 0001→0002→0003, resolve the INT8 scratch/budget trade-off, run the full test/sanitizer matrix and real-model regression under `v06-safe-run.sh`, and re-benchmark to confirm reproducible speedups.
2. **Freeze the UAIM ABI and build Stage 2B1b** (cold-tier adapter + transaction envelope over `mmx_cold_store`, read-only/no-eviction), with skeleton plane=NULL tests and transaction/cancel/IO-fault coverage, using the Workstream C proposal as the starting point.
3. **Scope Stage 2B2 eviction with a cost-aware design before coding**: commit-marker/delta strategy and per-block verification/residency policy (to avoid full reread+CRC each decode), rollback/epoch rules, explicit budget categories, and a full real-HDD + RSS/cgroup measurement plan; do not start eviction implementation or claim RAM savings until that design and Stage 2B1b are accepted.

---

## Explicit Stage 2B2 answer

**GO for Stage 2B2, conditional** on the conditions in `results/v09-stage2b1-report.md` §8 (no RAM-savings claim before measurement; address per-decode CRC/pread reread cost and Stage 2A commit-marker write amplification; preserve transactional/rollback invariants; explicit bounded scratch/budget; honest repeated real-HDD benchmarks). Stage 2B1 itself is accepted as functionally complete and validated.
