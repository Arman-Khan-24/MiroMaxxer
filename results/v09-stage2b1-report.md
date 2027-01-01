# MicroMaxxer v0.9 Stage 2B1 — Streaming Cold-Block INT8 Attention

**Date:** 2027-01-01
**Repository:** `/home/aakaa/Projects/micromaxxer-v0.1`
**Baseline commit:** `15558117aa7467ecd9c929ddf9829ce4f1175dd0` (HEAD untouched; all v0.9 work remains uncommitted)
**Status:** Stage 2B1 implemented, tested in Release/scalar/ASan+UBSan/TSan, benchmarked on tmpfs and a real rotational HDD.
**Scope:** committed cold-block enumeration, single-token autoregressive streaming INT8 attention over committed cold blocks plus a resident hot INT8 tail, blockwise online softmax, bounded scratch, deterministic failure/cancel isolation, correctness against the resident v0.8 INT8 oracle, and latency/IO measurement.
**Not in scope (not implemented):** eviction, hot/cold migration, session ownership changes, background prefetch, asynchronous I/O, `io_uring`, `O_DIRECT`, weight streaming, scheduler, MoE, model/recurrent changes. The resident v0.8 attention path remains the reference and fallback.

Evidence labels: `[Measured]` taken from a log/JSON in `results/`; `[Repo fact]` read from source; `[Inference]` arithmetic from measured numbers; `[Unverified]` not measured here.

---

## 1. Result summary

- Committed cold-block enumeration is implemented and validated. `mmx_cold_store_enumerate_blocks` is metadata-only, sorted by `(layer, start_token)`, excludes pending blocks, supports `MMX_COLD_STORE_LAYER_ALL`, count-only (`out == NULL`), capacity shortfall (`MMX_E_RANGE` with required count), cancellation, and rejects malformed/overlapping descriptors.
- Streaming cold-block INT8 attention is implemented (`mmx_cold_attention_create/inspect/destroy/decode`). It reads committed cold blocks one at a time (single block buffer) across all 8 query heads, then folds the resident hot INT8 tail and the local K/V row, using a double-precision online-softmax state. It reuses the exact v0.8 INT8 code/scale layout, masking, per-query-head GQA key/value slices and dot kernels.
- Correctness against the resident v0.8 INT8 oracle: worst observed `max_abs` in the test suite and tolerance probe is ~1.0e-7–1.6e-7 (adversarial 9.54e-7) over contexts 64–4096. Declared and enforced tolerances in `tests/test_cold_attention_v09.py`: `max_abs <= 1.5e-5`, `rms <= 3e-6`, `cosine >= 0.9999999`; these are far tighter than the v0.8 baseline `2e-4` max-abs tolerance and were not weakened.
- Failure isolation: missing/overlapping/straddling/gapped cold prefixes, block-size mismatch, non-INT8 or mismatched hot cache, malformed markers, short reads (`EINTR` retry), read errors before/after the first block, corrupt payload CRC, pre-set and mid-read cancellation all return the expected error, leave the output sentinel untouched, leave the stored hot KV and `MemoryBudget` unchanged, and allow clean subsequent decoding.
- Scratch is fixed at context-independent sizes set by `block_tokens`: 41,344 B at 16 tokens/block, 91,264 B at 64, and 290,944 B at 256 (all under `kCache`; 320 B context metadata under `kSchedulerMetadata`). `MemoryBudget` returns to zero current after teardown.
- Benchmarks (single-token decode of one layer's attention over an all-cold history, contexts 128–4096, 9 measured passes per condition): on `/tmp` (tmpfs) context 4096 takes ~22.8–23.5 ms warm and ~22.9–23.5 ms best-effort cold regardless of block size, dominated by per-block CRC and block-read wrapper overhead. On the real HDD (`/dev/sda2`, ext4, rotational=1) context 4096 takes ~22.1–22.8 ms warm but ~55.1–65.2 ms best-effort cold (median; max 81–182 ms), with 26.8–40.8 ms of cold `pread` time. These are single-layer attention timings; **no tokens/sec claim is made** and none is supported.
- **Stage 2B2 readiness: GO, with conditions** (§8).

---

## 2. Implementation evidence

All changes are in the working tree on top of Stage 2A, uncommitted. No existing log/artifact/report was overwritten.

### 2.1 Files changed or added for Stage 2B1

| File | Change |
|---|---|
| `include/mmx_kv_cold_store.h` | Added `MMX_COLD_STORE_LAYER_ALL`, `mmx_cold_block_desc`, `mmx_cold_store_count_blocks`, `mmx_cold_store_enumerate_blocks`. |
| `src/kv_cold_store_internal.hpp` | Added internal `ColdBlockRef`, `cold_store_block_tokens`, `cold_store_committed_token_end`, `cold_store_telemetry`, `cold_store_validate_prefix`, `cold_store_next_block`. |
| `src/kv_cold_store.cpp` | Implemented enumeration (caller-buffer sort, post-sort adjacency check), allocation-free metadata validation (in-place geometry + pairwise overlap check for the selected layer), exact prefix validation (no gap/overlap/straddle; gap → `MMX_E_RANGE`, overlap → `MMX_E_INVALID`, cancel → `MMX_E_CANCELLED`), sequential committed-block cursor, and telemetry accessor. Removed the temporary `std::vector`-based validation path. |
| `src/kv_cache_internal.hpp` | Declared `int8_use_avx2`, `int8_key_dot_scalar`, `int8_key_dot_avx2` so cold attention reuses the exact v0.8 dot kernels/dispatch. |
| `src/kv_cache.cpp` | Defined the dot-kernel wrappers around existing `dot_q_i8_*`. Existing v0.8 attention behavior unchanged. |
| `include/mmx_kv_cold_attention.h` | New C ABI: `mmx_cold_attention_config`, `mmx_cold_attention_info`, `mmx_cold_attention_create/destroy/inspect/decode`. |
| `src/kv_cold_attention.cpp` | New streaming online-softmax implementation (see §2.3). |
| `tests/test_cold_attention_v09.py` | New 12-test suite (see §3). Also extended to snapshot hot-cache INT8 bytes pre/post decode and confirm no mutation. |
| `scripts/bench_cold_attention_v09.py` | New benchmark driver (see §4). |
| `CMakeLists.txt` | Added `src/kv_cold_attention.cpp` and CTest `v09-cold-attention-correctness` (test #20 of 20). |

### 2.2 Committed-block enumeration contract `[Repo fact]`

- `mmx_cold_store_count_blocks(store, layer, &count, cancel)` returns the number of committed blocks for `layer` or `MMX_COLD_STORE_LAYER_ALL` in metadata only; no file reads, no whole-file load.
- `mmx_cold_store_enumerate_blocks(store, layer, out, capacity, &out_count, cancel)`:
  - validates `layer` (`ALL` or `< 6`), validates all committed descriptors and rejects overlaps or duplicate starts within the selected layer (`MMX_E_INVALID`), and rejects invalid descriptors;
  - when `out == NULL`: writes the count and returns `MMX_OK` (metadata-only);
  - when `capacity < required`: writes the required count and returns `MMX_E_RANGE` without writing `out`;
  - otherwise copies committed (never pending) descriptors into `out`, sorts by `(layer, start_token)`, re-checks adjacency, and sets `out_count`;
  - polls the optional aligned `int32_t` cancel flag before start, every 256 descriptors during validation/copy, and at the end; returns `MMX_E_CANCELLED` on cancel.
- Internal `cold_store_validate_prefix(store, layer, cold_tokens, &blocks, &record_bytes, cancel)` checks that committed blocks of that layer exactly cover `[0, cold_tokens)`:
  - every descriptor validated;
  - blocks starting at/after `cold_tokens` are ignored; a block extending past `cold_tokens` returns `MMX_E_RANGE` (straddle);
  - pairwise overlap or duplicate start returns `MMX_E_INVALID`;
  - with non-overlapping ranges inside `[0, cold_tokens)`, `sum(token_count) == cold_tokens` iff the prefix is contiguously covered with no gaps; otherwise `MMX_E_RANGE`;
  - **complexity note:** metadata validation is allocation-free but O(n²) in committed descriptors (pairwise overlap) for a selected layer; public enumeration sorting is O(n log n) in the filtered count on the caller's buffer. n is bounded by committed block count (e.g. 384 blocks at context 4096 across 6 layers), so this is small in practice; a sorted index is the natural follow-up if descriptor counts grow.
- `cold_store_next_block` walks committed descriptors sequentially by cursor and returns one `ColdBlockRef` at a time; cold attention uses it to process blocks in file order as committed. No block data is read during enumeration.

### 2.3 Streaming cold-attention contract `[Repo fact]`

`include/mmx_kv_cold_attention.h`:

- Context creation takes `block_tokens` (1–256, validated against internal max), a `MemoryBudget*`, and a config; it reserves context metadata under `kSchedulerMetadata` and scratch under `kCache`. Scratch layout is computed from `block_tokens` only:
  - block buffer: `block_tokens * (1024 codes + 16 scales)`, 64-byte aligned, single block;
  - online softmax state: `align64(8 heads * 256 dim * 8 B double acc + 16 * 8 B max/denominator)` = 16,512 B;
  - staged output: `align64(2048 * 4 B)` = 8,192 B;
  - total `scratch_bytes` = block buffer + state + output, constant with context length.
- `mmx_cold_attention_decode(ctx, store, layer, cold_tokens, q, n_positions=1, local_k, local_v, out, cancel)`:
  - validates layer, context, store, and that `cold_tokens > 0` implies a cold store; requires `block_tokens` of every covering cold block to equal the context's `block_tokens` configuration;
  - requires the resident hot cache to be INT8 kind with `length == hot_tokens` (`cold_tokens = hot_tokens + hot_len` relation: the caller supplies `cold_tokens` and the hot cache holds the remaining tail `[cold_tokens, ...)`); hot cache length passed must equal the tail count; non-INT8 or mismatched hot cache rejected;
  - validates the committed cold prefix geometry via `cold_store_validate_prefix` (no reads, no allocation);
  - processes each committed cold block in order:
    - reads the record into the single block buffer via `mmx_cold_store_read_block` (one `pread` + CRC validation per block; short-read retry; `MMX_E_IO`, `MMX_E_INVALID` on corrupt CRC, `MMX_E_CANCELLED` propagated);
    - computes per-query-head INT8 key dots with the same kernels and scaling as v0.8, tracks the running block max, updates double-precision online softmax `(max, denominator, acc[8][256])`, and accumulates scaled V rows into the double accumulator;
    - one block resident at a time; scratch reused per block;
  - then folds the resident hot INT8 tail using the same kernels and double online-softmax update, and finally folds the local token K/V row (float) in double precision and writes output only after the final cancel poll;
  - updates `inspect` telemetry: `decode_calls`, `blocks_read`, `block_read_calls`, `bytes_read`, `read_io_ns`, `checksum_ns`, `store_io_ns`, `last_decode_ns`, `last_blocks` (blocks fully processed before success/cancel/failure), and scratch/metadata sizes;
  - on any failure: returns the negative `MMX_E_*` code, leaves the caller's output buffer untouched (sentinel preserved in tests), does not modify the cold store file/descriptors or the hot INT8 cache, releases no persistent budget reservation (context retains its fixed scratch), and leaves the context usable for a subsequent clean decode;
  - cancellation is polled before start, between blocks, and before the final output copy.
- Budget discipline: only create/destroy change budget reservation; `decode` allocates nothing on the heap. Test `test_block_tokens_bounds_and_budget_accounting` checks exact category deltas (`kCache == scratch_bytes`, `kSchedulerMetadata == metadata_bytes`) and zero leak on failure/destroy.

---

## 3. Correctness and test matrix

### 3.1 Stage 2B1 test suite `[Measured]`

`tests/test_cold_attention_v09.py` has 12 tests; oracle is the resident v0.8 INT8 cache over the full history with identical source codes/scales. The cold store is populated with `mmx_test_int8_dump_block` for identical bytes; the hot tail is an INT8 `mmx_kv_cache`.

| Test | Coverage |
|---|---|
| `test_enumeration_sorted_filters_pending_capacity_cancel` | Sort order `(layer, start_token)`, per-layer and `ALL` filters, pending blocks excluded, count-only `out=NULL`, capacity shortfall `MMX_E_RANGE` with required count, item-prefix cancel. |
| `test_cold_attention_matches_oracle_varied_configs` | Varied cold lengths, hot tails, `block_tokens` 16/64/256, partial final blocks, boundary positions, block-size mismatch rejection; hot-cache byte snapshot confirms no mutation. |
| `test_all_layers_and_query_heads` | All 6 layers and all 8 query heads / GQA slices. |
| `test_local_only_and_minimal_history` | Empty cold history, minimal hot tail, local-only decode matches v0.8 semantics. |
| `test_adversarial_score_magnitudes_stable` | Large-magnitude queries/keys and near-tie softmax regimes remain within tolerance. |
| `test_missing_overlapping_and_straddling_prefix_rejected` | Missing block (`MMX_E_RANGE`), overlap (`MMX_E_INVALID`), straddling block (`MMX_E_RANGE`); output sentinel intact, context reusable afterward. |
| `test_block_size_mismatch_and_hot_cache_validation` | Wrong block size, non-INT8 hot cache, hot length mismatch rejected; sentinel intact. |
| `test_io_faults_corruption_and_recovery_preserve_output` | Short read/`EINTR` retry, read error before and after the first block, corrupt payload CRC (`MMX_E_INVALID`), recovery decode; store/hot cache/budget unchanged. |
| `test_malformed_descriptors_open_rejection_and_attention_gap` | Marker-level overlap/inconsistent geometry/bad layer/duplicate id rejected at store open with recomputed CRC; valid store open then descriptor removal yields attention `MMX_E_RANGE` gap. Truncated-block valid prefix accepted. |
| `test_cancellation_before_and_during_reads` | Pre-set cancel (`last_blocks=0`), cancel after block 1 (`skip=1`, `last_blocks=1`, `skip=0`, `last_blocks=0`), sentinel output intact, clean recovery. |
| `test_block_tokens_bounds_and_budget_accounting` | `block_tokens=1` and `256`, exact scratch/metadata budget deltas, failure leak checks, destroy returns budget to zero. |
| `test_scalar_and_avx2_agreement` | `MMX_FORCE_SCALAR=1` vs AVX2 paths agree within tolerance. |

Test runs `[Measured]`:

| Mode | Library | Result | Log |
|---|---|---|---|
| Release, AVX2 | `/tmp/mmx-v09-build` | 12/12 passed (2.6 s) | `results/v09-stage2b1-tests-release-scalar.log` |
| Release, forced scalar | `/tmp/mmx-v09-build` | 12/12 passed (2.7 s) | same |
| ASan+UBSan, Release | `/tmp/mmx-v09-asan` | 12/12 passed (4.5 s), no leak/sanitizer reports | `results/v09-stage2b1-tests-asan-tsan.log` |
| TSan, Debug | `/tmp/mmx-v09-tsan` | 12/12 passed (5.2 s), no race reports | same |
| CTest | `/tmp/mmx-v09-build` | Test #20 `v09-cold-attention-correctness` passed (2.6 s) | `results/v09-stage2b1-regression-all-modes.log` |

### 3.2 Regression matrix (existing suites) `[Measured]`

After the final cold-store validation change (allocation-free pairwise check):

| Suite | Release | Scalar | ASan+UBSan | TSan |
|---|---|---|---|---|
| `tests/test_kv_cache_v08.py` (v0.8 KV/INT8/INT4/SHARED, 10 tests) | 10/10 | 10/10 | 10/10 | 10/10 |
| `tests/test_cold_store_v09.py` (Stage 2A, 6 tests) | 6/6 | 6/6 | 6/6 | 6/6 |
| `tests/test_cold_attention_v09.py` (Stage 2B1, 12 tests) | 12/12 | 12/12 | 12/12 | 12/12 |

Logs: `results/v09-stage2b1-tests-release-scalar.log` (Release+scalar cold attention, v0.8, Stage 2A), `results/v09-stage2b1-tests-asan-tsan.log` (ASan+UBSan and TSan cold attention), `results/v09-stage2b1-regression-all-modes.log` (scalar/ASan/TSan v0.8 + Stage 2A re-run plus CTest #20). The Stage 2A report's 19/19 CTest run predates the 20th test; only test #20 was re-run here; the full 20-test CTest sweep was not repeated in this stage.

### 3.3 Tolerance evidence `[Measured]`

Declared test tolerances (enforced in `assert_close`): `max_abs <= 1.5e-5`, `rms <= 3e-6`, `cosine >= 0.9999999` against the resident v0.8 INT8 oracle. These are conservative relative to observed error and tighter than the v0.8 dense tolerance (2e-4 max abs); no tolerance was relaxed.

Ad-hoc probe `/tmp/probe_cold_tol.py` (results in `results/v09-stage2b1-tolerance-probe.log`):

| Case | n | cold/hot | block_tokens | max_abs | rms | rel_rms |
|---|---:|---|---:|---:|---:|---:|
| basic | 64 | 48 / 16 | 16 | 1.19e-7 | 2.17e-8 | 3.43e-9 |
| adversarial_q | 96 | 64 / 32 | 16 | 9.54e-7 | 1.74e-7 | 1.36e-9 |
| all_cold | 256 | 256 / 0 | 64 | 1.04e-7 | 2.11e-8 | 6.58e-9 |
| long512 | 512 | 512 / 0 | 64 | 1.19e-7 | 2.11e-8 | 9.36e-9 |
| long1024 | 1024 | 768 / 256 | 64 | 1.19e-7 | 2.03e-8 | 1.28e-8 |
| long2048 | 2048 | 2048 / 0 | 128 | 1.64e-7 | 2.04e-8 | 1.79e-8 |
| long4096 | 4096 | 4096 / 0 | 256 | 1.08e-7 | 1.85e-8 | 2.42e-8 |
| long4096 bt16 | 4096 | 4096 / 0 | 16 | 1.04e-7 | 2.01e-8 | 2.54e-8 |

Observed error is dominated by double-vs-float accumulation order differences between the online softmax over blocks and the resident single-pass softmax; it is well below the declared tolerances at all tested lengths. The test suite additionally asserts near-tie and adversarial-magnitude stability within the same tolerances.

---

## 4. Performance benchmarks

### 4.1 Method `[Measured]` / conditioning limits

- Driver: `scripts/bench_cold_attention_v09.py`, run under `scripts/v06-safe-run.sh` with inner `MMX_TEST_MEMORY_MAX=900M` (cgroup MemoryMax 900 MiB, swap disabled, MemAvailable gate checked before start).
- Dataset: synthetic deterministic INT8 blocks (single layer 0, blocks of `block_tokens` 16/64/256, all-cold appended history, committed), one store file per `(block_tokens, context)`, `append`+`commit`, then `fsync` once before timing; unique temp files removed at end. Attention inputs are deterministic small float vectors; class-of-values timing only.
- Contexts: 128, 512, 1024, 2048, 4096 for each block size (15 conditions/site).
- 9 measured decode passes per condition for warm and best-effort cold, after one unrecorded warmup. Reported values are medians; cold also shows min–max.
- **Warm**: repeated `mmx_cold_attention_decode` on the same committed file without cache hints. This is warm page cache (and on HDD, likely in page cache after the first passes).
- **Best-effort cold**: before each cold pass, `fsync` + `os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` on a separate fd for that store file only. No global page-cache drop, no `O_DIRECT`, no `io_uring`, no root/sysctl changes. Advisory and file-local: dirty-page writeback or kernel readahead/other processes can leave pages cached; this is *not* equivalent to a quiesced cold disk.
- **Backing filesystems measured** from `/proc/mounts`, `findmnt`, and `/sys/block/sda/queue/rotational`:
  - `/tmp` → tmpfs (ram-backed; `findmnt: /tmp tmpfs tmpfs rw,...`). Not a disk measurement; includes memory copy costs only.
  - `/home/aakaa` (temp subdir created by the benchmark, not the model directory) → `/dev/sda2`, ext4, rotational=1, ~55 GiB free at run time. The benchmark work directory was `/home/aakaa`; temp dir `mmx-v09-coldattn-bench-*` removed at exit.
- Per-pass metrics: decode wall time and telemetry `last_decode_ns`; cold blocks (= cold store read calls = blocks read per decode); store bytes read per decode (expected `blocks * 80 B header + payload`); CRC time (`checksum_ns`); read wrapper time (`read_io_ns`, includes pread + CRC); store `io_ns` (pread only); attention arithmetic = total − `read_io_ns`; scratch/metadata bytes from `inspect`; RSS/cgroup/host memory snapshots at start/end.
- **No tok/s claim**: one layer's attention over synthetic blocks is timed. The dense pass has 24 blocks (6 attention layers; other blocks recurrent), plus weight streaming, logits, tokenizer/sampler. Nothing here measures end-to-end token latency.
- Host pressure: 4 GiB RAM, i5-5200U 2C/4T, desktop/X/editor load; MemAvailable ~1.3 GiB at run; cgroup memory peak 15 MiB for the process; budget peak 569,216 B total (`kCache` 565,568 B, `kSchedulerMetadata` 34,368 B). Cold-pass variance is large for HDD 4096 (see min–max); treat medians and ranges as conditioned indications under load, not cycle-exact numbers.

### 4.2 Scratch and bounded accounting `[Measured]`

Per-context fixed scratch (`inspect`, identical across all context lengths for a given `block_tokens`):

| block_tokens | block buffer B | state B | output B | total scratch B | metadata B |
|---:|---:|---:|---:|---:|---:|
| 16 | 16,640 | 16,512 | 8,192 | 41,344 | 320 |
| 64 | 66,560 | 16,512 | 8,192 | 91,264 | 320 |
| 256 | 266,240 | 16,512 | 8,192 | 290,944 | 320 |

Store record size per block = 80 B header + `token_count * 1040 B` payload (`block_tokens * 1040 + 80` for full blocks; partial final block smaller). Bytes read per decode = number of committed blocks under context × record sizes (e.g. ~4.27 MB for context 4096 across all block sizes; exact values in tables). Scratch does not grow with context length; only `blocks_read` and total cold bytes scale linearly with context.

### 4.3 tmpfs results (median of 9 passes, ms unless noted) `[Measured]`

Backing: `/tmp`, tmpfs. JSON: `results/v09-stage2b1-bench-tmpfs-final.json`, log: `results/v09-stage2b1-bench-tmpfs-final.log`. Memory available start/end: 1,317,400 / 1,318,564 KiB.

| bt | ctx | cold blocks | bytes read/decode | warm total | warm arith | warm CRC | cold total | cold min–max | cold store I/O | cold read wrapper | cold CRC | cold arith |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 128 | 8 | 134,272 | 0.68 | 0.22 | 0.42 | 0.64 | 0.64–0.68 | 0.02 | 0.43 | 0.41 | 0.21 |
| 16 | 512 | 32 | 537,088 | 2.61 | 0.86 | 1.65 | 2.89 | 2.59–4.30 | 0.12 | 1.95 | 1.77 | 0.93 |
| 16 | 1024 | 64 | 1,074,176 | 5.20 | 1.71 | 3.30 | 5.25 | 5.18–7.12 | 0.21 | 3.56 | 3.31 | 1.69 |
| 16 | 2048 | 128 | 2,148,352 | 10.61 | 3.41 | 6.68 | 10.74 | 10.43–12.13 | 0.43 | 7.33 | 6.77 | 3.48 |
| 16 | 4096 | 256 | 4,296,704 | 22.75 | 7.49 | 13.59 | 22.94 | 21.14–25.82 | 1.51 | 15.52 | 13.63 | 7.40 |
| 64 | 128 | 2 | 133,408 | 0.71 | 0.23 | 0.45 | 0.69 | 0.64–0.83 | 0.02 | 0.46 | 0.43 | 0.23 |
| 64 | 512 | 8 | 533,632 | 2.80 | 0.93 | 1.74 | 2.95 | 2.59–4.13 | 0.08 | 1.88 | 1.76 | 1.12 |
| 64 | 1024 | 16 | 1,067,264 | 5.23 | 1.74 | 3.30 | 5.58 | 5.11–8.69 | 0.17 | 3.74 | 3.51 | 1.84 |
| 64 | 2048 | 32 | 2,134,528 | 10.83 | 3.60 | 6.67 | 11.08 | 10.27–12.20 | 0.45 | 7.38 | 6.69 | 3.70 |
| 64 | 4096 | 64 | 4,269,056 | 23.11 | 7.65 | 13.55 | 22.75 | 20.75–23.30 | 1.19 | 15.17 | 13.46 | 7.44 |
| 256 | 128 | 1 | 133,264 | 0.69 | 0.22 | 0.43 | 0.65 | 0.64–0.68 | 0.02 | 0.44 | 0.40 | 0.22 |
| 256 | 512 | 2 | 532,768 | 2.59 | 0.87 | 1.64 | 2.58 | 2.55–4.47 | 0.07 | 1.73 | 1.63 | 0.87 |
| 256 | 1024 | 4 | 1,065,536 | 5.24 | 1.72 | 3.29 | 5.20 | 5.16–8.71 | 0.15 | 3.51 | 3.30 | 1.71 |
| 256 | 2048 | 8 | 2,131,072 | 10.50 | 3.48 | 6.58 | 11.47 | 10.40–13.47 | 0.35 | 7.34 | 6.73 | 3.79 |
| 256 | 4096 | 16 | 4,262,144 | 23.26 | 8.05 | 13.73 | 23.46 | 20.74–24.24 | 0.86 | 15.15 | 13.69 | 8.20 |

Observations:
- On tmpfs, best-effort cold and warm are statistically indistinguishable (fadvise has no page-cache effect on tmpfs), as expected.
- Total time scales linearly with bytes read. At context 4096, CRC verification is ~13.5–13.7 ms (~59–61% of total), block-read wrapper (pread + CRC + framing) is ~15.2–15.5 ms (~66%), while attention arithmetic is ~7.4–8.3 ms (~33–35%). The arithmetic cost is essentially independent of block size; total block-read/CRC overhead dominates because every decode recomputes CRC over every cold block.
- More, smaller blocks increase per-block call overhead slightly in `store_io` (1.51 ms at bt16 vs 0.86 ms at bt256 for 4096) but total remains within noise; CRC dominates and scales with bytes.

### 4.4 Real HDD results (median of 9 passes, ms unless noted) `[Measured]`

Backing: `/dev/sda2`, ext4, rotational=1. JSON: `results/v09-stage2b1-bench-hdd-final.json`, log: `results/v09-stage2b1-bench-hdd-final.log`. Memory available start/end: 1,346,220 / 1,332,572 KiB.

| bt | ctx | cold blocks | bytes read/decode | warm total | warm arith | warm CRC | cold total | cold min–max | cold store I/O | cold read wrapper | cold CRC | cold arith |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 128 | 8 | 134,272 | 0.91 | 0.30 | 0.58 | 1.12 | 1.06–2.68 | 0.33 | 0.85 | 0.51 | 0.27 |
| 16 | 512 | 32 | 537,088 | 5.00 | 1.63 | 3.15 | 3.63 | 3.45–5.39 | 0.75 | 2.68 | 1.88 | 0.97 |
| 16 | 1024 | 64 | 1,074,176 | 5.15 | 1.67 | 3.28 | 6.26 | 6.22–7.77 | 0.96 | 4.48 | 3.49 | 1.80 |
| 16 | 2048 | 128 | 2,148,352 | 11.88 | 3.75 | 6.96 | 12.29 | 11.83–41.34 | 1.51 | 8.63 | 7.14 | 3.66 |
| 16 | 4096 | 256 | 4,296,704 | 22.72 | 7.37 | 13.66 | 55.12 | 51.94–153.70 | 26.82 | 44.98 | 18.95 | 9.99 |
| 64 | 128 | 2 | 133,408 | 0.64 | 0.21 | 0.40 | 1.27 | 1.20–1.88 | 0.50 | 1.00 | 0.49 | 0.27 |
| 64 | 512 | 8 | 533,632 | 2.54 | 0.83 | 1.64 | 4.44 | 3.73–5.57 | 1.08 | 2.92 | 1.85 | 1.05 |
| 64 | 1024 | 16 | 1,067,264 | 5.80 | 1.91 | 3.42 | 7.41 | 7.22–9.01 | 1.88 | 5.54 | 3.64 | 1.86 |
| 64 | 2048 | 32 | 2,134,528 | 10.81 | 3.60 | 6.90 | 14.62 | 12.93–36.33 | 2.77 | 10.14 | 7.06 | 3.73 |
| 64 | 4096 | 64 | 4,269,056 | 22.05 | 7.18 | 13.50 | 65.15 | 59.41–181.94 | 38.07 | 57.28 | 16.38 | 9.42 |
| 256 | 128 | 1 | 133,264 | 0.68 | 0.22 | 0.42 | 1.17 | 1.06–2.42 | 0.41 | 0.89 | 0.49 | 0.28 |
| 256 | 512 | 2 | 532,768 | 4.07 | 1.36 | 2.57 | 4.48 | 4.30–5.90 | 1.43 | 3.43 | 1.93 | 1.02 |
| 256 | 1024 | 4 | 1,065,536 | 5.33 | 1.77 | 3.34 | 8.27 | 7.96–10.46 | 2.62 | 6.34 | 3.62 | 1.95 |
| 256 | 2048 | 8 | 2,131,072 | 10.31 | 3.38 | 6.57 | 15.56 | 13.79–35.31 | 3.79 | 11.68 | 6.99 | 3.55 |
| 256 | 4096 | 16 | 4,262,144 | 22.84 | 7.76 | 13.40 | 64.73 | 60.73–81.17 | 40.76 | 56.73 | 14.30 | 8.42 |

Observations (HDD):
- Warm passes are close to tmpfs numbers (page cache is serving the file): context 4096 ~22.1–22.8 ms. The first warmup pass after writing/fsync may incur disk reads; medians of subsequent warm passes are cache-served.
- Best-effort cold at context 4096: ~55–65 ms median (max 81–182 ms; outliers reflect background disk/CPU contention and partial cache retention). Added cost over warm is ~32–42 ms in the median, driven by cold `pread` (`store_io` 26.8–40.8 ms; read wrapper 45.0–57.3 ms including CRC 14.3–19.0 ms).
- The cold IO cost is roughly linear in bytes for smaller contexts; at 4096 the cold median is ~9–12 ms per MB of KV read (4.27 MB), with startup/seek/rotation variability. This is a conditioned indication: `fadvise` is advisory, only ~1.3 GiB RAM is free, other desktop processes and previous passes can leave pages warm; true cold-disk latency could be higher.
- Block-size effect on HDD is dominated by per-block reads and total bytes; at same total bytes, fewer larger blocks (bt256, 16 reads) vs many small (bt16, 256 reads) showed similar medians at 4096 (64.7 vs 55.1 ms; within noise/ranges). At 2048, bt16 was 12.3 ms cold and bt256 was 15.6 ms; no clear block-size winner under noise. Choosing block size for Stage 2B2 should weigh scratch (bt16 41 KB vs bt256 291 KB) and record granularity, not these noisy timings alone.
- Cold-KV reread on every decode token is the dominant issue for any long-context cold tier: at ~4.27 MB/decode/layer-0 only (all 6 layers at context 4096 would be ~25.6 MB; v0.8 INT8 KV is 6,240 B/token across 6 layers), HDD cost alone approaches tens to hundreds of ms per token, before the rest of the model pass. This is why Stage 2B2 must treat eviction as a memory-policy trade-off, not a free speedup.

### 4.5 Budget / memory snapshot `[Measured]`

- `MemoryBudget` at end of both benchmark runs: `total_current = 0`, `total_peak = 569,216 B`, `rejected_reservations = 0`; category peak: `kCache` 565,568 B, `kSchedulerMetadata` 34,368 B (includes temporary append buffers during setup plus fixed 290,944 B max scratch).
- Process RSS start/end ~19–21 MB; cgroup peak 15 MB (tmpfs) / similar (HDD); swap 0; host `MemAvailable` ~1.32 GiB before and after. No leak.
- These are engine-budget numbers; they are **not** RAM savings. Stage 2B1 stores no evicted data and does not reduce resident KV; any RAM reduction claim requires Stage 2B2 eviction plus process/cgroup/system memory measurement.

---

## 5. What was explicitly not changed

- No commits, resets, discards, or overwrites of existing logs/artifacts; HEAD remains `15558117aa7467ecd9c929ddf9829ce4f1175dd0`.
- No eviction, hot/cold migration, demotion, prefetch, async IO, `io_uring`, `O_DIRECT`, scheduler, MoE, weight streaming, model/recurrent changes.
- No model directory writes; benchmark data under `/tmp` and a unique temp subdirectory under `/home/aakaa`, removed afterward.
- v0.8 resident attention remains intact and is the numerical oracle/fallback; no existing test threshold was altered.
- Workstream B patch proposals were **not applied** to the main repo; Workstream B's test results are from its own `/tmp/mmx-v09-b/build-verify` build.

---

## 6. Known limitations and follow-ups

1. CRC is recomputed over every cold block on every decode. On tmpfs it is ~60% of decode time; on HDD it is smaller than pread but nontrivial (~14–19 ms at 4096 across all blocks). If cold blocks are reread many times, a validated hot cache or per-block verified-state metadata could avoid re-CRC on unchanged blocks; this needs explicit safety/correctness rules (file mutation detection) and is out of Stage 2B1 scope.
2. Metadata validation is O(n²) pairwise for a layer; fine for hundreds of blocks, revisit if block counts become large.
3. Cold attention currently materializes one block buffer per decode; it has no pin/evict policy and no interleaving with weight streaming. Only one decode at a time is assumed.
4. Benchmarks are single-layer attention with synthetic blocks, under a loaded 4 GiB host; `fadvise` cold is best-effort. True quiesced-HDD latency remains `[Unverified]`; there is no `O_DIRECT` or root cache-drop.
5. Real-model end-to-end throughput with cold attention was not benchmarked here; no tok/s claims should be made from these numbers.
6. Tolerance was validated across contexts up to 4096 in probe and tests; out-of-range contexts (>4096) were rejected by caller configuration (v0.8 context cap 4096) and are not exercised.

---

## 7. Artifacts

- Implementation: `include/mmx_kv_cold_store.h`, `include/mmx_kv_cold_attention.h`, `src/kv_cold_store.cpp`, `src/kv_cold_store_internal.hpp`, `src/kv_cache_internal.hpp`, `src/kv_cache.cpp`, `src/kv_cold_attention.cpp`, `CMakeLists.txt`.
- Tests: `tests/test_cold_attention_v09.py`, `tests/v09_common.py`, `tests/helper_int8_v09.cpp` (existing harness support).
- Benchmark driver: `scripts/bench_cold_attention_v09.py`.
- Reports/logs/JSON in `results/`:
  - `v09-stage2b1-tests-release-scalar.log`
  - `v09-stage2b1-tests-asan-tsan.log`
  - `v09-stage2b1-regression-all-modes.log`
  - `v09-stage2b1-tolerance-probe.log`
  - `v09-stage2b1-bench-tmpfs-final.json` / `.log`
  - `v09-stage2b1-bench-hdd-final.json` / `.log`
  - (earlier exploratory runs also remain: `v09-stage2b1-bench-tmpfs*.json/.log`, `v09-stage2b1-bench-hdd*.json/.log`)
- Tolerance probe script: `/tmp/probe_cold_tol.py` (not added to repo).

---

## 8. Explicit answer: readiness for Stage 2B2

**GO for Stage 2B2 (hot/cold eviction), with stated conditions.**

Stage 2B1 exit criteria are satisfied `[Measured]`:
- committed cold-block enumeration validated (ordering, pending exclusion, capacity, cancel, malformed rejection, metadata-only);
- cold attention matches the resident v0.8 INT8 oracle within declared tolerances at contexts 128–4096, across block sizes, hot tails, partial blocks, all layers/heads, and adversarial magnitudes;
- online softmax across cold blocks + hot tail + local row is numerically stable and within tolerance;
- corruption, read error, cancellation, missing/overlapping/straddling blocks, and malformed markers are handled safely with output preserved and no store/hot-cache/budget corruption;
- scratch is bounded and constant per `block_tokens`; budget returns to zero;
- v0.8 and Stage 2A suites pass in Release/scalar/ASan+UBSan/TSan; CTest #20 passes;
- no eviction, session ownership, prefetch, async, scheduler, or model change was introduced.

Conditions for Stage 2B2:
1. **Do not treat cold KV as free or claim RAM savings until measured.** Stage 2B1 shows HDD cold reread costs tens of ms per layer at 4096; eviction policy must be evaluated with measured process RSS/cgroup/system memory and real-HDD I/O over a full model decode, not from tmpfs numbers.
2. **Address record/commit overhead and reread cost deliberately.** Stage 2A's full-marker commit write amplification and Stage 2B1's per-decode CRC/pread over all cold blocks will dominate if eviction happens often; Stage 2B2 design must include a plan for commit batching/delta markers and either block verification caching or a residency policy that avoids rereading every block each token.
3. **Preserve transactional invariants.** Eviction/rollback/reset must keep the same guarantees: failed/cancelled eval leaves committed cold bytes, hot KV, budget, and session length unchanged; rollback must not serve stale cold blocks for replayed positions; v0.8 resident path remains fallback.
4. **Keep scratch/budget explicit.** `block_tokens` sets scratch; INT8 hot cache changes for eviction must account under existing categories or a declared extension, with no silent eviction on `MMX_E_BUDGET`.
5. **Condition benchmarks honestly.** Use repeated runs, serialized heavy jobs, explicit real-HDD test directory (not model dir), best-effort cold labelling, and no tok/s extrapolation.

Workstream B's CPU patch proposals are independent of Stage 2B2 readiness and remain unapplied; if adopted, they must be re-validated against both resident and cold attention paths and reviewed for the INT8 scratch growth noted in their report.
