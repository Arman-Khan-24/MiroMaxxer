# MicroMaxxer v0.6 Stage 1 — Native Q6_K Decode and Tensor Operations

**Date:** 2026-12-31 (local)
**Host:** Intel Core i5-5200U (2 cores / 4 threads, AVX2/FMA/F16C/BMI1/BMI2), 4 GB DDR3, Arch Linux x86_64
**Model (read-only):** `/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf`
**Tensor:** `token_embd.weight`, GGUF type 14 (Q6_K), 2048 × 248,320, packed offset 10,970,592, 417,177,600 bytes
**Evidence:** `results/v06-q6k-benchmarks.json`, `results/v06-q6k-tests.log`

## 1. Scope and result

Stage 1 delivers native Q6_K block decoding, row decode, row dot product, embedding-row lookup, bounded streamed matvec, and tied LM-head projection. No full 24-block inference, tokenizer, generation, MoE, BitNet, KV compression, or GPU work was added.

All Stage 1 exit criteria pass:

- Scalar and AVX2 Q6_K decoders agree with an independent double-precision byte-level oracle on synthetic edge blocks and real selected rows.
- Scalar/AVX2 row dot products agree with the oracle with double accumulation and one final float rounding.
- Real `token_embd.weight` rows decode and dot correctly (first, middle, last, and token IDs).
- Embedding-row lookup reads exactly one encoded row (1,680 B) through `TileStream`; it never reads the full tensor.
- Streamed matvec and tied-head are validated against the oracle on reduced-vocabulary synthetic Q6_K matrices for every output row, multiple tile sizes, 1/2 workers, 1/2 buffers, scalar/AVX2 parity, and cancellation/rollback.
- Optional single full 248,320-row tied-head smoke run completed once (`--full-head`, 384 MiB cgroup cap). It is not an inference or tokens/second result.
- Bounded memory accounting is exposed per operation; all budget holds release to zero after success and failure.
- Release CTest 8/8 entries (82 cases), forced-scalar v0.6 suite 23/23, synthetic-only 128 MiB suite 19/19, and Debug ASan+UBSan CTest 8/8 entries (0 sanitizer findings) pass.
- Pre-existing v0.5 ABI, tests, reports, and the GGUF file remain untouched.

## 2. Real GGUF invariants verified

| Invariant | Verified value |
|---|---|
| GGUF type | 14 (Q6_K) |
| Columns × rows | 2048 × 248,320 |
| Elements per block / blocks per row | 256 / 8 |
| Encoded bytes per block / row | 210 / 1,680 |
| Total blocks | 1,986,560 |
| Tensor bytes | 417,177,600 (= 248,320 × 1,680) |
| Tensor payload region | Fits inside 1,204,847,328-byte file |
| File access | `O_RDONLY` only; size unchanged |

## 3. Implementation

### Added files

- `include/mmx_q6k_v06.h` — public C ABI for Q6_K v0.6.
- `include/mmx_q6k_internal_v06.hpp` — internal helper shared by kernels and stream executors.
- `src/kernels_q6k_v06.cpp` — scalar + AVX2 block decode, row decode, row dot, dispatch, layout validation, streamed batch kernel.
- `src/q6k_tensor_v06.cpp` — streamed matvec, tied head, embedding lookup, budget/thread/IO/cancel handling.
- `tests/oracle_q6k_v06.cpp` — independent test-only double-precision oracle reading packed bytes directly (no production headers, no ggml).
- `tests/bench_q6k_v06.cpp` — test-only kernel timing helper calling public ABI symbols.
- `tests/test_q6k_v06.py` — 23-test validation suite.
- `scripts/v06-safe-run.sh` — serialized cgroup v2 runner (lock, ≥1 GiB `MemAvailable`, `MemorySwapMax=0`, `MemoryMax`, no active model backend).
- `scripts/run_v06_bench.py` — benchmark and memory-report harness.
- `CMakeLists.txt` — only added v0.6 sources/targets/test registration.

### Kernel details

- Q6_K decoded per the GGUF/Q6_K layout (`ql[128]`, `qh[64]`, `int8 scales[16]`, IEEE binary16 `d` at offset 208); two 128-element halves per 256-element block.
- Software FP16 decode mirrors the v0.4/v0.5 parity convention; no hardware F16C dependency.
- AVX2 functions are compiled with `__attribute__((target("avx2,no-fma")))`; accumulation is double precision with one final float conversion. No FMA contraction.
- Runtime selection: dispatch calls AVX2 when available and selected; `MMX_FORCE_SCALAR=1` selects scalar. Explicit `*_avx2` calls return `MMX_E_UNSUPPORTED` when AVX2 is unavailable.
- No global registry mutation: legacy `mmx_kernel_supported(14)` / `mmx_kernel_supported_v04(14)` remain 0, preserving v0.4/v0.5 behavior.
- Scalar and AVX2 kernels use only stack/workspace storage; `static_assert` enforces the streamed kernel object fits within `kKernelWorkspaceReserve` (512 B per worker).

### Streamed tensor operations

- All matrix/row IO goes through the existing `TileStream` bounded `pread` path; no `mmap`, no resident anonymous weight copy, no full F32 expansion.
- `mmx_q6k_stream_matvec`: rows × cols Q6_K payload, 1–16 input positions, optional row-aligned byte range, transactional output (results staged in `MMX_BUDGET_HIDDEN_IO`, copied to `y` only after all workers finish successfully).
- `mmx_q6k_embed_row`: validates token ID, reads exactly one encoded row via `TileStream`, stages decode in `MMX_BUDGET_ACTIVATIONS`, commits `out` only on success.
- `mmx_q6k_tied_head`: projects one hidden vector through the complete tied Q6_K matrix with the same streamed kernel; logits staged and committed only on success. Reuses the tensor without copying it.
- Worker count is capped at 2; buffer count is 1 or 2; `tile_size` is explicit. Cancellation uses an aligned `int32` flag polled atomically and is also honored by `TileStream` during `pread` retry/delay paths.
- Short reads and `EINTR` are retried by `TileStream`; `EIO`/`EOF`, thread-start failure, budget rejection, invalid parameters, and cancellation leave caller outputs untouched.
- Budget categories account for staging (`tile_size × buffer_count` per worker), scheduler metadata (4 KiB per stream), kernel workspace (512 B per worker), activations (embedding row output), hidden I/O (temporary logits/embedding staging), with reader workspace and cache remaining 0. Caller-owned input/output sizes are reported separately.

## 4. Test coverage

Full logs: `results/v06-q6k-tests.log`.

| Suite | Result | Notes |
|---|---|---|
| Release CTest (`build-v06`) | 8/8 entries, 82 cases | v0.2/v0.3/v0.4 + v0.5 kernels/recurrent/attention/pipeline + v0.6 Q6_K; 768 MiB cap, peak 368.8 MiB, swap 0 |
| v0.6 synthetic-only | 19/19 | 128 MiB cap, peak 22.4 MiB |
| v0.6 full (synthetic + real) | 23 tests, OK (1 optional skip) | 256 MiB cap, peak 37.5 MiB |
| v0.6 forced scalar (`MMX_FORCE_SCALAR=1`) | 23 tests, OK (1 optional skip) | 256 MiB cap, peak 37.7 MiB |
| Debug ASan+UBSan CTest (`build-v06-asan`) | 8/8 entries, 417.80 s | 0 sanitizer lines; leak detection disabled as in v0.4/v0.5; UBSan `halt_on_error=1` |

Lockout note: the first ASan CTest invocation placed `LD_PRELOAD` only in the caller, so the systemd user unit's child processes did not see libasan and failed immediately with "ASan runtime does not come first". The recorded green run passes `LD_PRELOAD`, `ASAN_OPTIONS`, and `UBSAN_OPTIONS` explicitly inside the unit.

Covered cases:

- **Layout/invariants:** type 14 support, cols multiple of 256, 2048 columns → 8 blocks / 1,680 B, null outputs allowed, legacy registry still rejects Q6_K, real tensor dimensions/bytes/blocks.
- **Decode:** zero block, zero/negative-zero `d`, ±scale extremes, minimum positive half subnormal `d`, mixed scale groups, random blocks, unaligned source (offsets 1–3), rows of 256/512/2048 elements, invalid nulls/lengths/capacities/overflow.
- **Dot:** synthetic 256–2048 cols × unit/random/signed/sparse activations; real selected rows; oracle vs Python reference both checked.
- **Embedding:** unaligned file payload offset; tile sizes 1, 7, 209, 210, 1,000, row size; out-of-range tokens; missing/short file; `EINTR`/short-read retry; `EIO`/`EOF` rollback; producer thread failure; cancel during in-flight read; budget rejection.
- **Streamed matvec:** 2 positions, 1/2 workers, 1/2 buffers, tile sizes 1 through 1 MiB; ranged row subset with untouched sentinels; invalid parameter table; tensor size/offset overflow; injectable I/O and thread faults; pre-set and in-flight cancellation; staging and hidden-I/O budget rejection.
- **Tied head:** reduced 41 × 512 synthetic vocabulary, every output row checked against the oracle for scalar/AVX2 × 1/2 workers × 1/2 buffers × 8 tile sizes; cancellation, I/O faults, thread failure, budget rejection rollback.
- **Real rows:** first/middle/last plus token IDs 0, 1, 12345, 248046, 248319; decode/dot in scalar and AVX2; real embedding lookups; ranged matvec over first/middle/last regions; optional full-head smoke test gated by `MMX_Q6K_FULL_HEAD=1` and ≥1 GiB `MemAvailable`.

## 5. Benchmarks

Machine-readable data: `results/v06-q6k-benchmarks.json`.
Run: `MMX_TEST_MEMORY_MAX=384M ./scripts/v06-safe-run.sh python3 scripts/run_v06_bench.py --full-head`
Process VmHWM: 54,164 KiB; cgroup memory peak 356,474,880 B (339.9 MiB, includes page cache) against 384 MiB cap; swap peak 0 B.
Host caveat: 4 GB shared machine; HDD read latency dominates cold small-range measurements. Numbers are single-host measurements, not universal guarantees.

### 5.1 Kernel-only (in-memory packed bytes, scalar vs AVX2)

| Benchmark | Scalar | AVX2 | AVX2 / scalar |
|---|---|---|---|
| Block decode, 64 synthetic blocks | 604.5 ns/block; 4.23e8 elem/s; 3.47e8 packed B/s | 114.9 ns/block; 2.23e9 elem/s; 1.83e9 packed B/s | 5.26× |
| Block decode, 8 real rows (64 blocks) | 634.2 ns/block; 197,084 rows/s | 101.0 ns/block; 1,238,012 rows/s | 6.28× |
| Row dot 2048 synthetic | 7,108.5 ns/row; 140,676 rows/s; 0.58 GFLOP/s | 1,596.6 ns/row; 626,345 rows/s; 2.57 GFLOP/s | 4.45× |
| Row dot 2048 real rows | 7,087.8 ns/row; 141,088 rows/s; 2.37e8 packed B/s; 0.58 GFLOP/s | 1,707.8 ns/row; 585,566 rows/s; 9.84e8 packed B/s; 2.40 GFLOP/s | 4.15× |

Medians of 3 timing rounds; ranges are in the JSON. Scalar/AVX2 real-row checksum difference is recorded in the JSON. GFLOP/s counts 2 operations per element for row dot.

### 5.2 Streamed operations on synthetic page-cache-resident matrices

Matrix: 512 × 2048 Q6_K (860,160 B), 1 position unless noted. Medians of 3 runs.

| Config (tile, buffers, workers, mode) | Wall | Rows/s (wall) | Packed MB/s | Notes |
|---|---|---|---|---|
| 64 KiB, 2, 1, scalar | 5.026 ms | 101,879 | 171.2 | baseline |
| 64 KiB, 2, 2, scalar | 2.261 ms | 226,425 | 380.4 | 1.98× worker scaling (wall) |
| 64 KiB, 2, 1, AVX2 | 1.188 ms | 431,032 | 724.1 | |
| 64 KiB, 2, 2, AVX2 | 0.777 ms | 659,336 | 1,107.7 | compute sum 541,898 rows/s |
| 64 KiB, 1, 2, AVX2 | 0.771 ms | 664,108 | 1,115.7 | 1-buffer parity |
| 4 KiB, 2, 2, AVX2 | 2.100 ms | 243,841 | 409.7 | 210 tiles |
| 256 KiB, 2, 2, AVX2 | 0.785 ms | 652,071 | 1,095.5 | 4 tiles |
| 64 KiB, 2, 2, AVX2, 4 positions | 1.346 ms | 1,521,519 dot-slots/s | 639.0 | bytes read once; staging/hidden I/O held bounded |

Reduced tied-head API on 256 × 2048 Q6_K (430,080 B), tile 64 KiB, 2 buffers:

| Mode | Workers | Wall | Rows/s |
|---|---|---|---|
| scalar | 1 | 2.731 ms | 93,740 |
| scalar | 2 | 1.168 ms | 219,160 |
| AVX2 | 1 | 0.769 ms | 332,940 |
| AVX2 | 2 | 0.791 ms | 323,593 |

The 256-row head is small enough that thread coordination and cache effects erase the 2-worker gain; larger real work scales.

### 5.3 Real selected-row streaming

Range: 64 contiguous real `token_embd.weight` rows `[124128, 124191]` (107,520 B) read through `TileStream` (tile 4096 B, 2 buffers). Only the range is read. Medians of 3 runs.

| Cache mode | Mode | Workers | Wall | Rows/s | Compute (sum) | I/O wait (sum) |
|---|---|---|---|---|---|---|
| warm | scalar | 1 | 1.023 ms | 62,531 | 0.522 ms | 0.056 ms |
| warm | scalar | 2 | 0.590 ms | 108,500 | 0.594 ms | 0.058 ms |
| warm | AVX2 | 1 | 1.179 ms | 54,262 | 0.189 ms | 0.664 ms |
| warm | AVX2 | 2 | 0.565 ms | 113,196 | 0.191 ms | 0.464 ms |
| cold-ish | scalar | 1 | 1.466 ms | 43,658 | 0.614 ms | 0.453 ms |
| cold-ish | scalar | 2 | 10.808 ms | 5,922 | 0.659 ms | 18.252 ms |
| cold-ish | AVX2 | 1 | 1.547 ms | 41,367 | 0.146 ms | 1.089 ms |
| cold-ish | AVX2 | 2 | 10.875 ms | 5,885 | 0.258 ms | 31.941 ms |

Observation: for cold small ranges on the HDD with 4 KiB tiles, two workers issuing interleaved small reads degrade wall time by ~7–18× compared with one worker. AVX2 reduces compute time, but cold latency dominates. For cold HDD use on small ranges, one worker or larger contiguous tiles avoids the read amplification. Warm timings are sub-millisecond and noisy; synthetic tests show the AVX2 compute advantage clearly.

Real embedding-row lookup (one 1,680 B row read, 1 tile, `bytes_read=1680` in every case; tile 4096, 2 buffers):

| Token | warm scalar | warm AVX2 | cold-ish scalar | cold-ish AVX2 |
|---|---|---|---|---|
| 0 | 214.4 µs | 515.1 µs | 111.2 µs | 1,273.9 µs |
| 124160 | 177.6 µs | 192.3 µs | 615.9 µs | 152.4 µs |
| 248319 | 453.8 µs | 348.1 µs | 126.8 µs | 129.4 µs |

Single-row wall times are dominated by `TileStream` thread startup and HDD/cache noise; the invariant that matters is exact single-row bounded read (`bytes_read == 1,680`, one tile).

### 5.4 Optional full tied-head smoke (one run)

Explicitly enabled with `--full-head`; raw tensor 2048 × 248,320 Q6_K, 417,177,600 B, tile 4 MiB, 2 buffers, 2 workers, AVX2 selected.

| Metric | Value |
|---|---|
| Return code | 0 |
| Wall time | 6.6287 s |
| Wall rows/s | 37,462 |
| Wall packed throughput | 62.9 MB/s |
| Rows processed | 248,320 |
| Tiles | 100 |
| Bytes read | 417,177,600 |
| Finiteness check | all logits finite |
| Sampled logits | row 0 = 0.24385, row 1 = -0.10966, row 12345 = 0.65937, row 124160 = -0.36638, row 248046 = -0.45934, row 248319 = -0.09119 |

This is a single tied-projection operation, not full-model inference and not tokens/second. Compute time summed over 2 workers is 0.768 s versus 6.63 s wall; the run is I/O-bound on the HDD at ~63 MB/s packed. No repeated full-head benchmark was run.

### 5.5 Memory accounting peaks

- Full head: budget total peak 17,779,712 B (staging 16,777,216 B; scheduler metadata 8,192 B; kernel workspace 1,024 B; hidden I/O 993,280 B; reader workspace 0; cache 0). Total budget limit 64 MiB was not reached; rejected reservations 0; all holds released to 0.
- Synthetic matvec AVX2 2 workers / 2 buffers / 64 KiB tile: staging peak 262,144 B (128 KiB per worker), scheduler metadata 8,192 B, kernel workspace 1,024 B, hidden I/O 2,048 B (2 output positions).
- Embedding lookup: activations peak = row floats (8,192 B for 2048 cols), kernel workspace 512 B max, staging bounded by tile/buffers, reader workspace/cache 0.
- Kernel-only paths allocate no heap buffers; streamed kernel workspace is `static_assert`-checked against the existing 512 B reserve.
- Process VmHWM over the complete benchmark run: 54,164 KiB. Cgroup peak includes page cache; swap peak 0 B.

## 6. Limitations and notes

- Stage 1 stops at Q6_K decode and tensor operations. There is no full 24-block graph execution, tokenizer, sampling, or text generation; no throughput or tokens/second claim is made.
- `token_embd.weight` is the model's only Q6_K tensor; the tied head reuses it without a separate output matrix. Other tensors remain out of scope for v0.6 Stage 1.
- `TileStream` staging requires `tile_size × buffer_count` per worker, and `tile_size=0` for embedding uses the encoded row size. Very large tiles with two workers can exceed a caller's staging limit; the API rejects the operation transactionally with `MMX_E_BUDGET`.
- Cold-ish measurements use advisory `posix_fadvise(DONTNEED)` and are not proof of cache eviction; warm numbers depend on OS page cache.
- ASan+UBSan uses `detect_leaks=0` because Python/ctypes retains process-lifetime allocations; UBSan `halt_on_error=1` was enabled and reported zero findings.
- The optional full-head benchmark is guarded by explicit flag and a ≥1 GiB `MemAvailable` check; in the recorded final run `MemAvailable` started at 1,463,008 KiB and cgroup peak was 339.9 MiB under a 384 MiB cap.

## 7. Artifacts

| Artifact | Description |
|---|---|
| `include/mmx_q6k_v06.h` | Public v0.6 Q6_K C ABI |
| `include/mmx_q6k_internal_v06.hpp` | Internal shared declarations |
| `src/kernels_q6k_v06.cpp` | Scalar/AVX2 decode, row dot, layout, streamed kernel |
| `src/q6k_tensor_v06.cpp` | Streamed matvec, tied head, embedding lookup |
| `tests/oracle_q6k_v06.cpp` | Independent double-precision oracle |
| `tests/bench_q6k_v06.cpp` | Kernel timing helper |
| `tests/test_q6k_v06.py` | 23-test validation suite |
| `scripts/v06-safe-run.sh` | Serialized cgroup runner |
| `scripts/run_v06_bench.py` | Benchmark harness |
| `results/v06-q6k-benchmarks.json` | Machine-readable benchmark/memory evidence |
| `results/v06-q6k-tests.log` | Full Release/forced-scalar/synthetic/ASan test logs |
| `results/v06-q6k-report.md` | This report |
