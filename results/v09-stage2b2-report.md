# MicroMaxxer v0.9 Stage 2B2 — Hot/Cold KV Eviction Report

**Date:** 2027-01-02
**Repository:** `/home/aakaa/Projects/micromaxxer-v0.1`
**Baseline:** `88e3a6ecee8c3e0a95d4092139f1a8308a16f533` (worktree modified, no commits/pushes)
**Design:** `results/v09-stage2b2-design.md`
**Status:** Implemented, tested, benchmarked. **GO (conditional) for next UAIM stage** — see §7.

Evidence labels: `[Measured]` from logs/JSON in this report; `[Repo fact]` read from source; `[Inference]` arithmetic/projection from cited numbers; `[Unverified]` not measured.

---

## 0. Executive summary

Stage 2B2 adds an opt-in session-level hot/cold INT8 KV tier: `mmx_session_v09_create` returns the existing opaque `mmx_session_v06*`, keeps at most `H` tokens in a bounded resident INT8 hot cache, demotes complete `B`-token blocks synchronously into a session-owned Stage 2A cold store in `E`-token batches, and serves attention over cold blocks + hot rows + the local chunk through the batched cold attention path. The v0.8 resident path is unchanged and remains the reference/fallback. No durability claim is made (no fsync added, no power-loss guarantee).

Measured results:

- **Focused tests:** 15-test suite passes in Release AVX2 (14 pass + 1 real-session skip), forced scalar (same), ASan+UBSan (14 pass + skip, zero diagnostics), TSan (14 pass + skip, zero races), and with `MMX_V09_REAL_SESSION=1` in Release (15/15 pass including real 2B model logits vs v0.8 and reset/rollback fault poisoning).
- **Regression:** existing `test_kv_cache_v08.py` (10), `test_cold_store_v09.py` (6), and `test_cold_attention_v09.py` (12) pass in all four modes; full CTest suite passes 21/21 Release (final batch 16–21: 6/6 in 179.16 s, including new CTest #21 `v09-hot-cold-session-correctness`). No thresholds changed.
- **Real-model e2e (2B Qwen3.5, `/dev/sda2` HDD, warm cache, one pass):** at ctx 128, 512, and 1024, hot/cold logits match the resident v0.8 INT8 session (`max_abs` 5.7e-4, 9.7e-4, 7.7e-4; `rel_rms` ~7–9e-8), with `C=96/K=3`, `C=256/K=2`, and `C=768/K=6` demotions; hot KV data is smaller than the resident INT8 KV it replaces (`299,520` vs `898,560 B` at ctx128; `1,597,440` vs `3,294,720 B` at ctx512; `1,597,440` vs `6,489,600 B` at ctx1024). End-to-end wall time is dominated by 2B weight streaming; the Tier B pass carries a page-cache/order confound and is not a speed claim.
- **HDD microbenchmark (Tier A, all 7 valid configs × contexts 128/512/1024/2048/4096, warm + best-effort cold):** default `B64/E256/H512` at ctx4096 uses `C=3584`, `K=14`, marker `162,176 B`, records `22,412,544 B` (marker 0.724% of records); P1 attention median 65.2 ms warm / 319.0 ms cold per token over all 6 layers; chunked P16 amortized 45.0 ms/token warm / 53.6 ms/token cold, versus resident v0.8 INT8 47.5 ms/token P1 and 46.5 ms/token P16. Cold HDD read is the dominant cost at long context; chunked prefill amortizes each cold block read across 16 queries.
- **Marker threshold condition:** default config is 0.724% at L=4096, well under 5%; small-block stress `B16/E64/H256` reaches 11.646% at L=4096 (5.545% at 2048) and is reported as a format-threshold condition (delta-marker follow-up is not required for the default config).

**Verdict:** **GO (conditional)** for the next UAIM stage; conditions in §7. No MoE/weight streaming/async IO/scheduler/Blood/unverified compression was introduced.

---

## 1. Implemented surface `[Repo fact]`

| Area | Files | What changed |
|---|---|---|
| Public opt-in API | `include/mmx_session_v09.h` | `mmx_session_v09_config`, `mmx_session_v09_create`, `mmx_session_v09_inspect`; contract documented (position domains, path ownership, reset/rollback failure/poison semantics, no durability). Existing v0.8 structs/ABI unchanged. |
| Session integration / single ownership | `src/session_v06.cpp` | `SessionImpl` solely owns the hot `mmx_kv_cache`; coordinator borrows pointer and owns cold store/cold attention context/undo. Destruction order: undo → cold attention ctx → cold store → coordinator → hot cache once → arrays/holds. Eval wrapper savepoint/poison handling, reset cold-first, rollback replay/cleanup poisoning, `mmx_session_v09_create/inspect`, test hook. |
| Hot/cold coordinator | `src/kv_hot_cold.cpp`, `src/kv_hot_cold_internal.hpp` | Bounded hot-window demotion (`need = hot_len + P - H`, `D = min(round_up(max(E,need),B), floor(hot_len/B)*B)`), layer-major commit records, lazy budgeted undo (`max_undo_records=ceil(H/B)+1`, `6*align64(p*1040)` per batch under `kCache`), eval savepoint abort/poison, separate global/hot-local position domains, batched cold decode dispatch with `C==0` boundary handled by `decode_chunk`, counters/inspect. |
| Attention dispatch | `src/attention_v09_internal.hpp`, `src/layer_attention_v08.cpp` | Shared `attention_run_impl`; v0.8 entry unchanged with null hot/cold; v0.9 `mmx_qwen35_attention_v09_run` uses global RoPE positions. Resident exact path only when `C==0 && hot_len+n_positions<=H`; otherwise batched cold decode (folding hot rows + local causal rows via online softmax). |
| Cold store internal extensions | `src/kv_cold_store.cpp`, `src/kv_cold_store_internal.hpp`, `include/mmx_fault_v09.h` | Savepoint begin/commit/abort (`ftruncate` to pre-eval size), `reset_empty` (truncate to 4096-byte superblock, reset scalars), slicing-by-8 CRC-64/XZ (same polynomial, bit-identical), reset/truncate fault hooks, internal ext stats. Public Stage 2A format version 1 and inspect struct unchanged. |
| Batched cold attention | `include/mmx_kv_cold_attention.h`, `src/kv_cold_attention.cpp` | `create_ex`, `decode_chunk` (`P<=16`, bounded scratch), `inspect_v2`; old struct/API unchanged; single decode wraps P=1/oracle. Per-query online softmax, local causal rows, blocks/tail read once per chunk, output copy only after full success + final cancel, telemetry counters. |
| Build/tests/bench | `CMakeLists.txt`, `tests/helper_v09.cpp`, `tests/v09_session_common.py`, `tests/test_hot_cold_v09.py`, `scripts/bench_hot_cold_v09.py` | New test helper library `mmx-test-v09`; CTest `v09-hot-cold-session-correctness` (#21); 15-test T1–T7 + supporting suite; Tier A/B benchmark driver. |

Ownership/destruction invariants verified by tests (T1): repeated create/eval/demote/reset/destroy loops return budget to zero; failed create leaves no file/fd/budget; pre-existing cold path is not unlinked; `PathCleanup` RAII guard is armed only after cold store creation succeeds.

---

## 2. Phase 3 test matrix `[Measured]`

All commands run through `scripts/v06-safe-run.sh` (flock serial gate, cgroup memory cap checked, swap disabled) from the repo root. Logs include gates and systemd unit result lines.

### 2.1 Focused Stage 2B2 suite (`tests/test_hot_cold_v09.py`, 15 tests)

| Mode | Library | Result | Test time | Service runtime / cgroup peak | Log |
|---|---|---|---|---|---|
| Release AVX2 | `/tmp/mmx-v09-build` | 14 passed, 1 skipped (gated real session) | 8.234 s | 10.056 s / 112.9 M | `results/v09-stage2b2-tests-release.log` |
| Forced scalar (`MMX_FORCE_SCALAR=1`) | `/tmp/mmx-v09-build` | 14 passed, 1 skipped | 8.229 s | 8.435 s / 77.9 M | `results/v09-stage2b2-tests-scalar.log` |
| ASan+UBSan | `/tmp/mmx-v09-asan` | 14 passed, 1 skipped, zero diagnostics | 15.428 s | 15.888 s / 480.1 M | `results/v09-stage2b2-tests-asan-ubsan.log` |
| TSan | `/tmp/mmx-v09-tsan` | 14 passed, 1 skipped, zero diagnostics | 23.106 s | 24.785 s / 283 M | `results/v09-stage2b2-tests-tsan.log` |
| Release + real session (`MMX_V09_REAL_SESSION=1`) | `/tmp/mmx-v09-build` | **15/15 passed** | 279.860 s | 4m42.1 s / 417.7 M | `results/v09-stage2b2-tests-real-session-release.log` |

Exact commands are recorded in §8. The skipped test in non-real-session modes is `T3GlobalPositionTests.test_T3_session_logits_vs_v08_real_model`, gated on `MMX_V09_REAL_SESSION=1` to keep synthetic matrix fast; it passes when enabled.

### 2.2 Required targeted tests T1–T7 coverage `[Measured]`

| Test | Cases covered |
|---|---|
| **T1** ownership/destruction | `test_T1_single_ownership_destruction_loop_and_failed_create`: 8-iteration create/eval/demotion/reset/destroy loop with budget zero each iteration; budget failure leaves no file/budget; existing cold path unchanged. `test_T1_session_create_destroy_loop_real_model_metadata`: 6 real-model create/inspect/destroy/open-open loops. |
| **T2** first demotion boundary | `test_T2_first_demotion_boundary`: first eviction at full `H` across 7 boundary geometries (including `H == E+Pmax`, `H` not multiple of `B`, `B=1`, `P=4/8/16`); attention before/after boundary matches resident oracle; no eviction at exactly `H`; exact `C/K/D`. |
| **T3** global RoPE across demotions | `test_T3_global_rope_positions_across_demotions`: 3 demotions, synthetic multi-layer attention matches oracle; deliberately wrong-position oracle is distinguishable (tests fail if local positions used). `test_T3_session_logits_vs_v08_real_model`: 9-token real 2B model eval with demotions vs v0.8 INT8 resident logits within threshold. |
| **T4** hot-local append offsets | `test_T4_hot_local_append_offsets`: mixed `P=1/2/4/16` chunks across demotions; hot append uses `hot_len`, global descriptor uses `C+hot_len`; matches simulated eviction and oracle. |
| **T5** rollback after multiple demotions | `test_T5_rollback_after_multiple_demotions`: rollback across 3 demotions matches fresh replay oracle and cold store prefix. `test_T5_transaction_abort_undo_across_multiple_demotions`: failed/cancelled eval aborts savepoint and restores hot/cold/undo/budget state. |
| **T6** reset failure / poisoning | `test_T6_reset_failure_synthetic_and_poison_contract`: explicit reset `ftruncate` fault leaves state unchanged; eval abort `ftruncate` fault poisons coordinator/session; repeated abort returns error; store savepoint remains active until destroy. Real-session part (gated, passed): reset failure byte-identical file/hot rows; rollback initial reset failure unchanged; rollback success then replay; replay failure + cleanup success returns length 0; replay failure + cleanup reset failure poisons (`poisoned=1`, `poison_error=MMX_E_IO`), subsequent eval/reset/rollback return poison error, destroy still cleans up. |
| **T7** invalid config rejection | `test_T7_invalid_configuration_rejection`: all excluded matrix combinations (`H<E+Pmax`, `E%B!=0`, `E<B`, `B>256`, `H>capacity`), non-INT8/wrong flags, bad chunk sizes, existing path/state, budget failures; valid boundary configs create and clean up. |

Supporting tests: `test_cold_store_corruption_and_recovery`, `test_cold_store_savepoint_reset_crc_internal`, `test_batched_cold_attention_v09`, `test_budget_accounting_and_lazy_undo`, `test_transaction_fault_cancel_isolation` (error/EINTR/short-then-error/short-set-cancel during append; no partial layer commit).

### 2.3 Existing regression `[Measured]`

Existing Stage 2A/2B1 and v0.8 KV suites were re-run after the Stage 2B2 changes in all four modes (logs `results/v09-stage2b2-regression-{release,scalar,asan,tsan}.log`):

| Suite | Release | Scalar | ASan+UBSan | TSan |
|---|---|---|---|---|
| `tests/test_kv_cache_v08.py` (10 tests) | 10/10 (3.129 s) | 10/10 (3.118 s) | 10/10 (6.416 s) | 10/10 (18.516 s) |
| `tests/test_cold_store_v09.py` (6 tests) | 6/6 (0.931 s) | 6/6 (0.926 s) | 6/6 (1.323 s) | 6/6 (1.457 s) |
| `tests/test_cold_attention_v09.py` (12 tests) | 12/12 (2.549 s) | 12/12 (2.563 s) | 12/12 (4.338 s) | 12/12 (5.105 s) |

All exited 0 with no sanitizer diagnostics (ASan service 13.801 s/400.6 M peak; TSan 26.251 s/164.9 M peak).

Full CTest suite `/tmp/mmx-v09-build` (21 tests, Release AVX2, serialized under `scripts/v06-safe-run.sh`, `MMX_TEST_MEMORY_MAX=1280M`, `MMX_V07_TASK1_JSON` redirected to `/tmp` so historical `results/v07-task1-verification.json` was not overwritten):

| Batch | Tests | Result | CTest time | Service runtime / cgroup peak | Log |
|---|---|---|---:|---:|---|
| 1–11 | v02 through v06 attention-full | 11/11 passed | 136.21 s | 2m17.8s / 324.6 M | `results/v09-stage2b2-ctest-1-11.log` |
| 12–15 | v06-session, v07-tokenizer, v07-generate, v07-fullgraph | 4/4 passed | 659.31 s | 10m59.8s / 1.2 G | `results/v09-stage2b2-ctest-12-15.log` |
| 16–21 | v08-kv, v08-session, v08-shared-codec, v09-cold-store, v09-cold-attention, **v09-hot-cold-session** | 6/6 passed | 179.16 s | 3m0.5s / 1.2 G | `results/v09-stage2b2-ctest-16-21.log` |

No existing test thresholds were changed.

---

## 3. Marker overhead and configurations

### 3.1 Valid benchmark matrix

Hard rules enforced by `mmx_session_v09_create` and `validate_matrix()`:
`H >= E + Pmax` with `Pmax=16`, `E >= B`, `E % B == 0`, `B in [1,256]`, `H <= context_capacity`.
Valid configs used in benchmarks:

`B16/E64/H256`, `B64/E128/H256`, `B64/E256/H512` (default), `B64/E256/H1024`, `B64/E512/H1024`, `B256/E256/H512`, `B256/E512/H1024`.

Documented excluded combinations (all rejected with `MMX_E_INVALID`, tested by T7): `B64/E256/H256`, `B256/E256/H256`, `B16/E256/H256`, `B64/E512/H256`, `B64/E512/H512`, `B256/E1024/H1024` (all `H < E+16`); `B64/E96/H256` (`E%B!=0`); `B64/E32/H256` (`E<B`); `B300/E300/H1024` (`B>256`); `H=5000 > capacity 4096`.

### 3.2 Corrected marker math `[Measured]`

Marker bytes are `K*64 + 64 * 6 * (E/B) * (K*(K+1)/2)` for `K` demotions with `D=E` (all matrix configs have `H` and `E` multiples of `B`), 64-byte descriptor/header, 6 layers. `geometry_from_info` asserts exact equality with `mmx_session_v09_inspect.cold_marker_bytes`; all 35 measured matrix/context combinations matched (`0` mismatches). Stage 2A on-disk format was not changed.

Default config `B64/E256/H512` across contexts:

| Context | C | K | Marker B | Record B | Marker % of records |
|---:|---:|---:|---:|---:|---:|
| 128 | 0 | 0 | 0 | 0 | 0% |
| 512 | 0 | 0 | 0 | 0 | 0% |
| 1024 | 512 | 2 | 4,736 | 3,201,792 | 0.148% |
| 2048 | 1536 | 6 | 32,640 | 9,605,376 | 0.340% |
| 4096 | 3584 | 14 | **162,176** | **22,412,544** | **0.724%** |

This matches the revised design figure (`158.4 KiB`, 0.72%) and is well under the 5% format-threshold condition. Small-block stress `B16/E64/H256` at L=4096: `C=3840`, `K=60`, marker `2,814,720 B`, records `24,168,960 B` = **11.646%** (5.545% at 2048) — exceeds 5%, reported as a format-threshold condition; delta-marker follow-up is only needed if such a config is chosen as default. No format change was made in Stage 2B2.

---

## 4. Phase 4 benchmarks

### 4.1 Method and conditioning

- Driver: `scripts/bench_hot_cold_v09.py`, run under `scripts/v06-safe-run.sh` with cgroup limits (Tier A `900M`, Tier B `1280M`), swap disabled, MemAvailable gate. Work directory `/home/aakaa` on `/dev/sda2` (ext4, `rotational=1`), unique temp subdirectories removed at exit; never in the model directory. Model path read-only.
- Host: 4 GiB RAM class host (3.9 GB total), 4 logical CPUs, desktop/editor load. Host `MemAvailable` ~1.4 GiB at runs; cgroup swap 0. Cold passes are best-effort: `fsync` + `posix_fadvise(POSIX_FADV_DONTNEED)` on a separate fd for the cold store file only; no global cache drop, no `O_DIRECT`, no `io_uring`. Advisory only; not a quiesced cold disk.
- Tier A: synthetic committed INT8 cold blocks + bounded hot INT8 cache; all 6 layers × 8 heads, block sizes and valid matrix configs; contexts 128/512/1024/2048/4096; 1 warmup + 5 measured passes per P (P=1 decode, P=16 chunk), warm and best-effort cold separated. Resident baseline is a v0.8 INT8 cache at the same context. No full-model tok/s claim from Tier A.
- Tier B: actual 2B model (`/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf`), `prefill_chunk=16`, resident v0.8 INT8 session vs v0.9 hot/cold session, eval wall/tok/s/logits/telemetry/RSS/cgroup/budget/IO. Only completed contexts reported; no extrapolation. Tier B runs warm page cache only and executes resident first then hot/cold; this order/cache conditioning is a confound (e.g. at ctx512 resident incurred ~10.2 GB physical reads vs ~0.45 GB for the second hot/cold pass), so no speed advantage is claimed from Tier B wall times.
- Metrics recorded per run/pass in JSON: VmRSS/VmHWM, cgroup current/peak/stat/swap, host MemAvailable/SwapFree/MemFree, MemoryBudget total/per-category current/peak/rejected, hot KV data/meta/scratch, cold file/record/marker/committed blocks/generation, HDD store read/write bytes/calls + `/proc/self/io` deltas, CRC ns, pread/store IO ns, attention arithmetic ns, total wall/per-token, demotions, undo peak, cold blocks per decode. Full raw pass arrays are in the JSON files.

### 4.2 Tier A — HDD microbenchmark, default config across contexts `[Measured]`

`results/v09-stage2b2-bench-tierA-hdd.json` / `.log` (5 measured passes, medians; all 6 layers total; ms unless noted). `R1/R16` = resident v0.8 INT8 baseline at same context.

| Context | C | K | P1 warm | P1 cold | P16 warm/tok | P16 cold/tok | R1 | R16/tok |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0 | 0 | 1.70 | 1.20 | 1.35 | 1.38 | 1.15 | 1.41 |
| 512 | 0 | 0 | 5.17 | 5.60 | 5.73 | 5.57 | 4.63 | 5.16 |
| 1024 | 512 | 2 | 13.07 | 19.70 | 11.28 | 12.73 | 9.36 | 10.18 |
| 2048 | 1536 | 6 | 31.18 | 173.90 | 22.16 | 28.00 | 22.46 | 21.31 |
| 4096 | 3584 | 14 | 65.19 | 319.02 | 45.01 | 53.63 | 47.52 | 46.50 |

### 4.3 Tier A — all valid matrix configs at context 4096 `[Measured]`

P1/P16 medians of 5 passes (ms); cold = best-effort cold pass. Cold read = wall around cold store read call (includes CRC); CRC = store checksum time; arith = cold decode total minus cold read wrapper (includes online softmax/folding).

| Config | C | K | Marker B | Record B | Marker % | P1 warm | P1 cold | P16 warm/tok | P16 cold/tok | R1 | R16/tok | Cold read | CRC | Arith |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B16/E64/H256 | 3840 | 60 | 2,814,720 | 24,168,960 | 11.646% | 74.87 | 676.61 | 45.74 | 69.86 | 47.52 | 46.50 | 618.56 | 28.29 | 57.76 |
| B64/E128/H256 | 3840 | 30 | 359,040 | 24,013,440 | 1.495% | 67.62 | 638.91 | 45.18 | 67.82 | 47.52 | 46.50 | 554.23 | 35.44 | 84.26 |
| B64/E256/H512 | 3584 | 14 | 162,176 | 22,412,544 | 0.724% | 65.19 | 319.02 | 45.01 | 53.63 | 47.52 | 46.50 | 254.48 | 27.01 | 64.12 |
| B64/E256/H1024 | 3072 | 12 | 120,576 | 19,210,752 | 0.628% | 62.97 | 289.42 | 45.09 | 53.12 | 47.52 | 46.50 | 234.97 | 26.07 | 54.19 |
| B64/E512/H1024 | 3072 | 6 | 64,896 | 19,210,752 | 0.338% | 61.75 | 282.32 | 44.85 | 54.25 | 47.52 | 46.50 | 224.07 | 18.00 | 57.95 |
| B256/E256/H512 | 3584 | 14 | 41,216 | 22,376,256 | 0.184% | 67.38 | 763.89 | 44.39 | 73.88 | 47.52 | 46.50 | 680.54 | 38.11 | 82.91 |
| B256/E512/H1024 | 3072 | 6 | 16,512 | 19,179,648 | 0.086% | 62.62 | 332.62 | 44.95 | 51.40 | 47.52 | 46.50 | 265.96 | 22.80 | 66.07 |

Observations `[Measured]`/`[Inference]`:
- At ctx4096 every P1 cold pass reads the same bytes once per decode (e.g. default 22,412,544 B across 6 layers, 336 blocks; cold `pread` ≈229 ms, CRC ≈27 ms, read wrapper ≈254 ms, arithmetic ≈64 ms). The chunked P16 path reads each block once per 16-query chunk and amortizes to ~53.6 ms/token cold vs ~319 ms/token P1 cold; total chunk wall ≈858 ms.
- Cold HDD read dominates long-context P1 latency; arithmetic is smaller than cold I/O at 4096. Small blocks with many demotions (`B16/E64/H256`, `B64/E128/H256`) are slower cold (639–677 ms P1) because more block reads/CRC markers; large blocks reduce read-call count but increase scratch (`B256` cold attention scratch 661,504 B vs 461,824 B for `B64`).
- Warm passes (page cache) are close to resident baseline at 4096 for P16/tok (`45.0` vs `46.5` ms), showing the hot/cold bookkeeping/decode overhead is modest when storage is cached. No claim is made for a quiesced cold disk beyond this best-effort measurement.

### 4.4 Tier A memory, budget, hot/cold bytes `[Measured]`

- Process RSS in Tier A stayed ~26.8–39.5 MB (`VmHWM` max 63.8 MB; JSON has per-entry before/after), cgroup peak 58.6 MB (55.9 MiB), swap 0. While a hot/cold session is open, budget `total_current` equals its live working set (2,186,272–7,344,160 B across configs at ctx4096, e.g. default `B64/E256/H512`: 3,784,928 B); after all sessions are destroyed `budget_end.total_current = 0`. Shared lifetime budget peak `25,676,000 B` came from the resident ctx4096 baseline built first on the same budget (category peak arrays in JSON: `kCache` 4,135,104, `kSchedulerMetadata` 199,072, `kAttentionKv` 25,658,880). All working-set allocations are accounted; `rejected_reservations = 0`.
- Hot/cold working set at ctx4096: hot data = `H * 6,240 B` (e.g. default `512 * 6240 = 3,194,880 B`, vs resident INT8 `4112*6240 = 25,658,880 B` including slack); coordinator metadata ≤1,088 B; cold attention scratch 411,904–661,504 B; cold store metadata ≤196,992 B (small-block stress), scratch ≤274,624 B; undo peak 399,360–3,194,880 B depending on batch `E`. All bounded by `H/B/E/Pmax`, not context length.
- Temperature separation and cold file growth are reported per pass in JSON (store ext stats: bytes read/written/calls, CRC ns, IO ns; `/proc/self/io` read/write bytes).

### 4.5 Tier B — real-model session e2e `[Measured]`

| Context | Config (B/E/H) | Session | Eval wall | tok/s | Logits vs resident | C | K | Cold file B | Hot KV data B | Resident KV data B | Process RSS before/after KB | cgroup peak MiB |
|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|
| 128 | 16/32/48 (valid rule-satisfying small config to force demotions at 128) | v0.9 hot/cold | 111.202 s | 1.151 | `max_abs=5.70e-4`, `rel_rms=7.0e-8` | 96 | 3 | 613,120 | 299,520 | 898,560 | 46,672 / 91,124 | 622.9 |
| 128 | same | v0.8 resident | 114.330 s | 1.120 | reference | 0 | 0 | 0 | — | 898,560 | 45,012 / 59,496 | 622.9 |
| 512 | 64/128/256 (valid matrix) | v0.9 hot/cold | 195.485 s | 2.619 | `max_abs=9.66e-4`, `rel_rms=7.8e-8` | 256 | 2 | 1,607,424 | 1,597,440 | 3,294,720 | 45,600 / 91,076 | 1070.6 |
| 512 | same | v0.8 resident | 304.157 s | 1.683 | reference | 0 | 0 | 0 | — | 3,294,720 | 47,320 / 60,740 | 1070.6 |
| 1024 | 64/128/256 (valid matrix) | v0.9 hot/cold | 388.148 s | 2.638 | `max_abs=7.68e-4`, `rel_rms=8.8e-8` | 768 | 6 | 4,823,296 | 1,597,440 | 6,489,600 | 44,992 / 88,472 | 974.3 |
| 1024 | same | v0.8 resident | 523.966 s | 1.954 | reference | 0 | 0 | 0 | — | 6,489,600 | 50,408 / 63,252 | 923.8 |

Tier B details `[Measured]`:
- ctx128 hot/cold: cold read calls 72 (1,208,448 B), cold attention total 254.97 ms, read wrapper 160.19 ms, CRC 1.56 ms, hot attention 16.18 ms, chunk decode calls 30, evals_committed=1, budget current returned to 0, undo peak 0 (single eval, undo released at eval end). Logits match resident within tolerance; argmax matches.
- ctx512 hot/cold: cold read calls 264 (17,609,856 B), cold attention total 1.151 s, read wrapper 38.36 ms (pread 20.27 ms + CRC 16.27 ms + read-path overhead), CRC 16.27 ms, hot attention 0.353 s, chunk decode calls 96; cold store file 1,607,424 B; `C=256`, `K=2`; logits vs resident `max_abs=9.66e-4`, `rel_rms=7.8e-8`; session destroy returns budget current to 0.
- ctx1024 hot/cold: 64 chunks, `C=768`, `K=6`, cold file 4,823,296 B; cold read calls 1,944 (129,672,576 B), cold attention total 5.660 s, read wrapper 354.35 ms, CRC 115.80 ms, hot attention 0.347 s, chunk decode calls 288, hot attention calls 96; logits vs resident `max_abs=7.68e-4`, `rel_rms=8.8e-8`; budget returned to 0; eval wall 388.148 s vs resident 523.966 s (again order/page-cache confound: hot/cold physical read 0.58 GB vs resident 5.70 GB).
- Memory: Tier B process RSS is only tens of MB because model weights are file-backed/mapped and page cache dominates cgroup peak (622.9 MiB at ctx128, 1070.6 MiB at ctx512, 974.3 MiB at ctx1024); cgroup `stat_file` dominated, not anon. Hot/cold reduces the engine KV data bytes (299,520 vs 898,560; 1,597,440 vs 3,294,720; 1,597,440 vs 6,489,600) but process RSS/cgroup total difference is small at these contexts because model weights/page cache dominate. Full-model e2e at ctx 2048/4096 was not run: each extra doubling costs roughly another full weight streaming pass over 32 chunks (ctx1024 took 15m15s for both sessions under the safe-run gate); Tier A covers contexts 128–4096 for the hot/cold subsystem, and no e2e 2048/4096 tok/s is claimed (`[Unverified]`).
- No MoE/weight streaming/async IO/scheduler was added; 2B model weights still stream from HDD in Q4_0, and hot/cold cold-file I/O adds 0.6–1.6 MB at these contexts.

---

## 5. Acceptance gate checklist (design §12.2)

| # | Criterion | Evidence | Status |
|---:|---|---|---|
| 1 | Resident memory reduced: hot/cold smaller resident KV than resident-only at same context, with process/cgroup numbers | Tier A budget/hot data vs resident data (3.19 MB vs 25.66 MB at ctx4096; 1.60 vs 3.29 MB e2e ctx512); Tier B RSS/cgroup recorded and confound disclosed | **Met for KV working set; total process/cgroup savings modest at small ctx (weights/page cache dominate)** |
| 2 | Transaction invariants: failed/cancelled eval unchanged; multi-layer demotion atomic; rollback/replay no stale KV; reset/destroy cleanup/leaks zero | T1–T6 + fault tests; stderr/ASan/TSan clean; budget zero loops; poison contract tested | **Met** |
| 3 | Resident inference intact: v0.8 path/logits unchanged; hot/cold correctness within unchanged thresholds | All v0.8 tests/regression; T3 synthetic + real model logits; Tier A/B comparisons | **Met** |
| 4 | No unbounded/hidden allocation: budgeted, bounded by H/B/Pmax, peak reported; rejection clean | Coordinator/cold attention/cold store/undo sizes bounded; budget checks and rejection tests; Tier A/B peak/current recorded, rejected=0, current=0 after destroy | **Met** |
| 5 | Honest HDD reporting: real host/device, warm vs best-effort cold separated, marker/record overhead, latency/tok/s with confounds, infeasible long-context e2e stated | Tables §4.2–4.5, JSON raw passes, confounds stated, e2e gap stated | **Met** |

---

## 6. Known limitations and conditions

1. **No durability:** savepoint/reset use `ftruncate`/truncate and existing writes; no fsync or crash/power-loss guarantee. Cold path file is caller-owned after destroy; reset truncates to superblock.
2. **Cold P1 HDD latency is high:** default config at ctx4096 cold P1 attention is ~319 ms/token over 6 layers (best-effort cold), ~319 ms vs ~65 ms warm. Chunked P16 amortizes to ~54 ms/token cold. This is a memory-policy trade-off, not a speedup; long-context decode on HDD remains I/O-bound.
3. **Full-model e2e contexts:** ctx 128, 512, and 1024 completed (1024: 388.1 s hot/cold + 524.0 s resident, 15m15s total service time). 2048/4096 full-model e2e not run (projected >30 min per session gate due to 2B weight streaming per 16-token chunk). Tier A covers all 5 contexts. No extrapolation of toy/micro numbers as e2e tok/s.
4. **Order/page-cache confound in Tier B:** resident ran before hot/cold; no cold conditioning in Tier B. Wall-time comparison is not a controlled performance comparison.
5. **Small-block marker overhead:** `B16/E64/H256` exceeds 5% marker overhead at 2048/4096 (5.545%/11.646%); default is 0.724% at 4096. If small blocks are adopted, delta-marker format work is a separate follow-up.
6. **Scope limits honored:** no MoE, weight streaming, async IO/io_uring/O_DIRECT, scheduler/Blood, unverified compression, model edits, historical result overwrites, or Workstream B patch application (`/tmp/mmx-v09-b/` remains separate/unapplied).

---

## 7. Explicit GO / NO-GO for next UAIM stage

**GO (conditional) for the next UAIM stage** using the opt-in v0.9 hot/cold session surface with default `B64/E256/H512`, `prefill_chunk <= 16`, INT8 hot KV, and the existing Stage 2A cold file format.

Conditions:
1. Keep the v0.8 resident path as default/fallback; enable hot/cold only when the caller explicitly opts in and can tolerate HDD cold-read latency at long context.
2. Do not claim crash/power-loss durability; keep reset/rollback/eval failure/poison semantics as documented in `include/mmx_session_v09.h`.
3. Treat `B16/E64/H256`-class small-block configurations as marker-threshold conditions; if selected, implement/review delta markers before claiming format overhead compliance.
4. Before any UAIM performance claim, run controlled cold-conditioned real-model benchmarks at the target context with fixed cache state and repeated runs; current Tier B numbers are correctness/working-set evidence only and carry order/cache confounds.
5. Preserve all existing v0.8 thresholds; the full CTest suite is green for this worktree and must stay green after any UAIM merge. No unverified compression/async/scheduler changes in the same step.

No blockers were found in implementation, focused tests, sanitizer runs, or measured invariants.

---

## 8. Exact commands and artifacts

All commands from `/home/aakaa/Projects/micromaxxer-v0.1`, each via `scripts/v06-safe-run.sh` (serial gate; cgroup limit; swap disabled). Logs include `Safety gate`, systemd unit result, and exit status.

```text
# Phase 3 focused matrix
MMX_TEST_MEMORY_MAX=768M timeout 900 ./scripts/v06-safe-run.sh python3 tests/test_hot_cold_v09.py /tmp/mmx-v09-build/libmmx-tensor.so /tmp/mmx-v09-build/libmmx-oracle-recurrent-v05.so /tmp/mmx-v09-build/libmmx-oracle-attention-v05.so /tmp/mmx-v09-build/libmmx-oracle-v06.so /tmp/mmx-v09-build/libmmx-test-v09.so
MMX_TEST_MEMORY_MAX=1024M timeout 900 ./scripts/v06-safe-run.sh bash -c 'MMX_FORCE_SCALAR=1 python3 tests/test_hot_cold_v09.py ...'
MMX_TEST_MEMORY_MAX=1024M timeout 1200 ./scripts/v06-safe-run.sh bash -c 'LD_PRELOAD=$(gcc -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 python3 tests/test_hot_cold_v09.py ... /tmp/mmx-v09-asan/...'
MMX_TEST_MEMORY_MAX=1024M timeout 1200 ./scripts/v06-safe-run.sh bash -c 'LD_PRELOAD=$(gcc -print-file-name=libtsan.so) TSAN_OPTIONS=halt_on_error=1 python3 tests/test_hot_cold_v09.py ... /tmp/mmx-v09-tsan/...'
MMX_TEST_MEMORY_MAX=1536M timeout 1700 ./scripts/v06-safe-run.sh env MMX_V09_REAL_SESSION=1 python3 tests/test_hot_cold_v09.py ... /tmp/mmx-v09-build/...

# Phase 4 Tier A (HDD) and Tier B real-model e2e
MMX_TEST_MEMORY_MAX=900M timeout 1700 ./scripts/v06-safe-run.sh python3 scripts/bench_hot_cold_v09.py --tier a --runs 5 --work-dir /home/aakaa --out results/v09-stage2b2-bench-tierA-hdd.json --helper /tmp/mmx-v09-build/libmmx-test-v09.so --lib /tmp/mmx-v09-build/libmmx-tensor.so
MMX_TEST_MEMORY_MAX=1280M timeout 1700 ./scripts/v06-safe-run.sh python3 scripts/bench_hot_cold_v09.py --tier b --e2e-contexts 128 --e2e-B 16 --e2e-E 32 --e2e-H 48 --e2e-runs 1 --work-dir /home/aakaa --out results/v09-stage2b2-bench-tierB-hdd.json --helper /tmp/mmx-v09-build/libmmx-test-v09.so --lib /tmp/mmx-v09-build/libmmx-tensor.so
MMX_TEST_MEMORY_MAX=1280M timeout 1690 ./scripts/v06-safe-run.sh python3 scripts/bench_hot_cold_v09.py --tier b --e2e-contexts 512 --e2e-B 64 --e2e-E 128 --e2e-H 256 --e2e-runs 1 --work-dir /home/aakaa --out results/v09-stage2b2-bench-tierB-hdd-ctx512.json --helper /tmp/mmx-v09-build/libmmx-test-v09.so --lib /tmp/mmx-v09-build/libmmx-tensor.so
MMX_TEST_MEMORY_MAX=1280M timeout 1750 ./scripts/v06-safe-run.sh python3 scripts/bench_hot_cold_v09.py --tier b --e2e-contexts 1024 --e2e-B 64 --e2e-E 128 --e2e-H 256 --e2e-runs 1 --work-dir /home/aakaa --out results/v09-stage2b2-bench-tierB-hdd-ctx1024.json --helper /tmp/mmx-v09-build/libmmx-test-v09.so --lib /tmp/mmx-v09-build/libmmx-tensor.so
# Regression CTest batches (Release AVX2, serialized)
MMX_TEST_MEMORY_MAX=1280M timeout 1750 ./scripts/v06-safe-run.sh bash -c 'MMX_V07_TASK1_JSON=/tmp/mmx-v09-stage2b2-v07-task1.json ctest --test-dir /tmp/mmx-v09-build -I 1,11,1 --output-on-failure' > results/v09-stage2b2-ctest-1-11.log 2>&1
MMX_TEST_MEMORY_MAX=1280M timeout 1750 ./scripts/v06-safe-run.sh bash -c 'MMX_V07_TASK1_JSON=/tmp/mmx-v09-stage2b2-v07-task1.json ctest --test-dir /tmp/mmx-v09-build -I 12,15,1 --output-on-failure' > results/v09-stage2b2-ctest-12-15.log 2>&1
MMX_TEST_MEMORY_MAX=1280M timeout 1750 ./scripts/v06-safe-run.sh bash -c 'MMX_V07_TASK1_JSON=/tmp/mmx-v09-stage2b2-v07-task1.json ctest --test-dir /tmp/mmx-v09-build -I 16,21,1 --output-on-failure' > results/v09-stage2b2-ctest-16-21.log 2>&1
```

Artifacts added (all new files; no historical results overwritten):
- Source/header/build: `include/mmx_session_v09.h`, `src/kv_hot_cold.cpp`, `src/kv_hot_cold_internal.hpp`, `src/attention_v09_internal.hpp`, modifications listed in §1, `CMakeLists.txt`.
- Tests/harness: `tests/test_hot_cold_v09.py`, `tests/v09_session_common.py`, `tests/helper_v09.cpp`; `tests/test_hot_cold_v09.py` registered as CTest #21 `v09-hot-cold-session-correctness`.
- Benchmark: `scripts/bench_hot_cold_v09.py`.
- Results/logs:
  - `results/v09-stage2b2-tests-release.log`
  - `results/v09-stage2b2-tests-scalar.log`
  - `results/v09-stage2b2-tests-asan-ubsan.log`
  - `results/v09-stage2b2-tests-tsan.log`
  - `results/v09-stage2b2-tests-real-session-release.log`
  - `results/v09-stage2b2-bench-tierA-hdd.json` / `.log`
  - `results/v09-stage2b2-bench-tierB-hdd.json` / `.log` (ctx128)
  - `results/v09-stage2b2-bench-tierB-hdd-ctx512.json` / `.log`
  - `results/v09-stage2b2-bench-tierB-hdd-ctx1024.json` / `.log` (if completed)
  - `results/v09-stage2b2-ctest-*.log`
  - `results/v09-stage2b2-design.md` (input design, unchanged)
- Workstream B `/tmp/mmx-v09-b/` untouched/unapplied; model files and Stage 2A format untouched.
