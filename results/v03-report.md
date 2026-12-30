# MicroMaxxer v0.3 report — unified adaptive tensor streaming

Date: 2026-12-30
Scope: engineering milestone that connects bounded disk streaming, GGUF tensor metadata and native F32/Q4_0 row kernels. It is not a full inference runtime and does not run the 9B model.

## Outcome

- Implemented native `TileStream` with a dedicated POSIX `pread` producer, 1–2 staging slots, asynchronous prefetch, deterministic tile order, leases/ownership tokens, backpressure, cancellation and clean shutdown.
- Implemented `MemoryBudget` with explicit staging/reader-workspace/cache/scheduler-metadata/kernel-workspace accounting and rejection telemetry.
- Implemented MicroMaxxer-owned incremental F32 and Q4_0 row kernels that consume tile bytes directly and carry partial blocks across tile boundaries.
- Implemented `mmx_stream_matvec` / `run_stream_matvec` with 1–2 workers, per-worker streams, deterministic row splitting, shared budget and failure-triggered cancellation.
- Added v0.3 C ABI and C++ interfaces, test-only fault hooks, owned/reference-separated tests, benchmark harness, and reports.
- Preserved v0.1 `mmx-streambench`, v0.2 TensorReader/decode/matvec APIs and their tests.
- Release: 2/2 CTest suites pass (`tests/test_v02.py`, `tests/test_v03.py`; 17 v0.3 tests).
- ASan/UBSan: 17/17 v0.3 tests pass, zero sanitizer errors.
- Benchmark: 24 configurations × 5 repeats = 120 successful fresh-subprocess runs on the real 2B GGUF Q4_0 tensor; no failures.

## Ownership split

### MicroMaxxer-owned
- `src/stream.cpp`: TileStream state machine, `pread` loop, short-read/EINTR/EOF/EIO handling, slots, leases, cancellation, fd cleanup, stats and test fault hooks.
- `src/budget.cpp`: `MemoryBudget` atomic reservation/accounting and C ABI.
- `src/kernels.cpp`: F32/Q4_0 incremental row kernels and kernel registry/capability queries.
- `src/matvec.cpp`: streamed matvec executor, worker split/join, failure aggregation and cancellation registry.
- `src/c_api_v03.cpp`: exception-safe C ABI wrappers.
- `include/mmx_engine.hpp`, `include/mmx_tensor.h`: v0.3 interfaces alongside preserved v0.2 declarations.
- `python/mmx_gguf.py`: bounded GGUF parser (existing v0.2 owned code).
- `tests/test_v03.py`: owned behavior tests and separate reference comparisons.
- `scripts/run_v03_bench.py`: benchmark and process/cgroup telemetry harness.

### Third-party / outside MicroMaxxer-owned execution
- Local `libggml-base.so.1.3.0` (`dequantize_row_q4_0`) is used **only in tests as a numerical oracle**. Every reference test prints a `[THIRD-PARTY REFERENCE]` marker. It is not linked into `libmmx-tensor.so`, not called by kernels/executor, and not used by the benchmark.
- llama.cpp inference appears only in prior v0.2 work. No llama.cpp inference was run in v0.3, and no llama.cpp execution path is exposed by v0.3.
- Model files were opened read-only for metadata/tests/benchmarks and were not modified. No models were downloaded. The 9B model was not run.

## Implementation notes

### TileStream
- Opens the file with `O_RDONLY | O_CLOEXEC`; validates regular file, tensor bounds, requested byte range, tile size and buffer count before touching the budget or allocating staging memory.
- Producer thread preads tiles in deterministic index order into free slots. Consumer receives a tile view lease; `next()` while a lease is held returns `MMX_E_BUSY`; stale/double/wrong release tokens return `MMX_E_BAD_LEASE`; `close()` with an active lease returns `MMX_E_BUSY` without freeing state.
- Short reads and EINTR are retried. EOF/EIO and cancellation surface exact negative error codes and wake waiters. `close()` cancels/joins, closes the fd and releases all budget reservations.
- Cancellation is cooperative in the pread loop and injected-delay path. A kernel-blocked `pread` on a stalled device cannot be force-interrupted by the flag alone; the syscall must return first.

### Memory accounting
- Formula per stream/worker: staging = `buffer_count * tile_size`; scheduler metadata = 4096 B fixed reserve; kernel workspace = 512 B carry/state reserve; reader workspace = 0 (pread writes directly into staging); cache = 0 (no weight cache).
- Category and total limits are checked atomically; failures return `MMX_E_BUDGET` and increment `rejected_reservations`.
- Caller-owned activation/result buffers (`x`, `y`) and Python/runtime overhead are outside the managed budget and are reported separately.

### Kernels and unsupported formats
- Q4_0 consumes 18-byte blocks incrementally (fp16 scale + 16 nibble bytes), writes dot products in double accumulation, and supports rows split across arbitrary tiles.
- F32 consumes little-endian 4-byte elements incrementally across tiles.
- Only types 0 (F32) and 2 (Q4_0) are native. Unsupported/unknown types return `MMX_E_UNSUPPORTED` before any I/O and are never routed to ggml.

## Validation evidence

Build: `cmake -S . -B build-codex -DCMAKE_BUILD_TYPE=Release && cmake --build build-codex -j2`.
Test: `ctest --test-dir build-codex --output-on-failure`. Detailed log: `results/v03-tests.log`.

### Owned tests (`[MicroMaxxer-OWNED]`)
- Budget accounting: per-category/total limits, atomic rejection, peaks, release validation and rejected counter.
- Kernel registry: F32/Q4_0 support, row-byte calculations, rejection of unsupported formats and bad dimensions.
- TileStream: deterministic order and offsets, payload integrity, lease exclusivity, `MMX_E_BUSY`/`MMX_E_BAD_LEASE`, stats, budget release on close, invalid open cleanup.
- Async prefetch/backpressure: one-slot occupancy cap 1; two-slot occupancy reaches 2 while a lease is held.
- Fault injection: injected short reads and EINTR still produce byte-exact tiles; injected EIO/EOF and post-open truncation propagate errors; producer thread-start failure leaves no fd/budget leak.
- Cancellation/shutdown: cancel during delayed prefetch, cancel while holding a lease, clean close with slow producer, repeated 80 open/close cycles with fd and thread counts checked.
- Matvec: F32 and Q4_0 across tiny/odd/row-crossing tile sizes, buffer counts 1/2 and workers 1/2; bit-identical deterministic outputs across configurations; row subranges; invalid parameters; unsupported types do not read or write.
- Budget/failure paths: exact-fit budget success, pre-I/O total-limit rejection, kernel category rejection, second-worker thread-start failure, injected worker I/O failure, and clean recovery afterward.

### Reference tests (`[THIRD-PARTY REFERENCE]`)
- Real 2B GGUF Q4_0 `blk.0.attn_gate.weight`: selected 5 rows and tail 3 rows across tile sizes, one/two buffers and one/two workers, compared with ggml `dequantize_row_q4_0` dot products.
- Real 2B GGUF Q4_0 `blk.0.attn_qkv.weight`: tail 5 rows across 1000 B / 64 KiB / 1 MiB tiles and 1/2 workers.
- Real 2B GGUF F32 `blk.0.ssm_conv1d.weight`: 8 rows across odd/row-aligned tiles, buffers and workers.
- Tolerance: `abs(got - ref) <= 1e-5 * max(1, abs(ref))`. Outputs were identical across tested tile/buffer/worker configurations.
- Real tensor with unsupported format: rejected as `MMX_E_UNSUPPORTED` with zero bytes read and output untouched.

### Sanitizers
Debug ASan+UBSan build run against the full v0.3 suite: 17/17 passed. Leak detection was disabled in the Python host (`ASAN_OPTIONS=detect_leaks=0`) because the interpreter allocator is not a clean leak target; cleanup is instead checked by fd/thread counts, budget current returning to zero, and repeated lifecycle tests. Zero AddressSanitizer/UBSan diagnostics.

## Benchmark

Tensor: `blk.0.attn_qkv.weight`, Q4_0, `cols=2048`, `rows=6144`, 7,077,888 bytes, from `/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf`.
Method: fresh Python+ctypes subprocess per run; 24 configs × 5 repeats; workers {1,2}, buffers {1,2}, tiles {64 KiB, 256 KiB, 1 MiB}, cold-ish vs warm. Cold-ish applies advisory `posix_fadvise(DONTNEED)` to the tensor range per run; warm runs one unmeasured warm-up matvec in the same process. Full per-run data and min/median/max are in `results/v03-benchmarks.json`.

Median results (`wall` includes stream+compute; `compute`,`io_wait`,`backpressure` are worker-summed and can overlap wall time):

| cache | workers | buffers | tile | wall ms [min,max] | read MiB/s | compute ms | io_wait ms | backpressure ms | RSS KiB | physical read_bytes |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| cold-ish | 1 | 1 | 65536 | 120.55 [118.58,133.68] | 56.0 | 35.28 | 82.83 | 41.93 | 18504 | 7073792 |
| cold-ish | 1 | 1 | 262144 | 122.83 [120.65,134.44] | 55.0 | 35.53 | 87.60 | 33.32 | 18504 | 7073792 |
| cold-ish | 1 | 1 | 1048576 | 119.46 [111.21,122.22] | 56.5 | 33.60 | 81.76 | 32.68 | 19272 | 7073792 |
| cold-ish | 1 | 2 | 65536 | 120.81 [117.58,326.54] | 55.9 | 34.01 | 85.14 | 29.93 | 18568 | 7073792 |
| cold-ish | 1 | 2 | 262144 | 118.58 [107.60,144.18] | 56.9 | 34.25 | 78.43 | 25.74 | 18760 | 7073792 |
| cold-ish | 1 | 2 | 1048576 | 118.77 [113.25,132.67] | 56.8 | 40.61 | 77.05 | 13.30 | 20292 | 7073792 |
| cold-ish | 2 | 1 | 65536 | 145.41 [130.99,183.13] | 46.4 | 36.11 | 230.69 | 43.34 | 18592 | 7073792 |
| cold-ish | 2 | 1 | 262144 | 130.82 [88.57,148.72] | 51.6 | 39.21 | 218.49 | 40.68 | 18696 | 7073792 |
| cold-ish | 2 | 1 | 1048576 | 261.12 [104.94,307.69] | 25.9 | 36.84 | 412.22 | 31.42 | 20164 | 7073792 |
| cold-ish | 2 | 2 | 65536 | 123.41 [116.93,131.18] | 54.7 | 37.95 | 195.19 | 37.71 | 18716 | 7073792 |
| cold-ish | 2 | 2 | 262144 | 116.56 [92.33,138.38] | 57.9 | 39.32 | 174.17 | 25.78 | 19272 | 7073792 |
| cold-ish | 2 | 2 | 1048576 | 121.49 [116.39,124.89] | 55.6 | 47.57 | 169.86 | 0.00 | 22344 | 7073792 |
| warm | 1 | 1 | 65536 | 44.41 [41.49,51.90] | 152.0 | 31.64 | 10.47 | 35.33 | 18448 | 0 |
| warm | 1 | 1 | 262144 | 42.22 [38.96,48.02] | 159.9 | 33.24 | 7.33 | 35.09 | 18632 | 0 |
| warm | 1 | 1 | 1048576 | 42.07 [37.25,44.39] | 160.4 | 33.25 | 5.35 | 30.76 | 19392 | 0 |
| warm | 1 | 2 | 65536 | 38.40 [35.07,38.70] | 175.8 | 33.45 | 1.76 | 32.48 | 18512 | 0 |
| warm | 1 | 2 | 262144 | 35.93 [34.00,43.06] | 187.9 | 33.79 | 0.57 | 28.18 | 18872 | 0 |
| warm | 1 | 2 | 1048576 | 35.66 [32.65,43.60] | 189.3 | 32.94 | 0.37 | 22.03 | 20424 | 0 |
| warm | 2 | 1 | 65536 | 30.51 [25.18,38.35] | 221.2 | 40.43 | 14.51 | 47.57 | 18524 | 0 |
| warm | 2 | 1 | 262144 | 30.90 [24.97,35.16] | 218.4 | 41.26 | 10.42 | 40.70 | 18908 | 0 |
| warm | 2 | 1 | 1048576 | 27.99 [19.56,31.21] | 241.1 | 37.86 | 5.25 | 35.08 | 20440 | 0 |
| warm | 2 | 2 | 65536 | 25.10 [22.35,32.89] | 269.0 | 37.58 | 5.34 | 35.84 | 18656 | 0 |
| warm | 2 | 2 | 262144 | 28.10 [22.69,37.39] | 240.2 | 50.47 | 2.14 | 44.52 | 19420 | 0 |
| warm | 2 | 2 | 1048576 | 29.68 [23.44,31.49] | 227.4 | 43.41 | 1.76 | 21.89 | 22496 | 0 |

Observations:
- On this 5400 RPM HDD the cold-ish path is I/O-dominated: ~117–123 ms typical wall for 6.75 MiB, with two-worker/one-buffer/1 MiB showing outlier contention (median 261 ms, range 104.94–307.69 ms). Warm/cached runs are compute/scheduling-dominated (~25–44 ms) and benefit from two workers and double buffering.
- Kernel compute alone stays around 33–50 ms summed across workers for 12.58 M elements. Two workers roughly halve warm wall time versus one worker; on cold-ish runs HDD service time dominates and extra workers do not reliably improve wall time.
- Prefetch depth 2 lowers backpressure wait in warm runs and reduces consumer I/O wait relative to depth 1 where measured.

## Memory report

Source: `results/v03-memory-report.json`.

Managed accounting peak across all benchmark runs:
- staging: 4,194,304 B (2 workers × 2 buffers × 1 MiB)
- scheduler metadata: 8,192 B (2 × 4096 B)
- kernel workspace: 1,024 B (2 × 512 B)
- reader workspace: 0 B
- cache: 0 B
- **total managed peak: 4,203,520 B**
- budget enforcement: every run ended with current 0 and zero rejected reservations; configured limit equaled required peak for each run.
- caller-owned outside budget in benchmark: `x` 8,192 B, `y` 24,576 B.

Measured whole-process data:
- Peak RSS (`ru_maxrss`/VmHWM) across 120 fresh subprocess runs: median 18,842 KiB (~18.40 MiB), range 18,392–22,496 KiB (~17.96–21.97 MiB). This includes the Python interpreter, ctypes and harness, and is much larger than managed staging memory.
- System `MemAvailable` sampled by the parent every ~10 ms: minimum observed 1,691,688 KiB (~1.61 GiB) during the run set; median per-run minima ~1.69–1.76 GiB.
- Cold-ish runs showed physical read_bytes ≈ 7,073,792 B (tensor 7,077,888 B) per run; warm runs showed 0 physical read_bytes delta.
- Representative cgroup-limited run (2 workers, 2 buffers, 1 MiB, cold-ish) under `systemd-run --user --scope -p MemoryMax=64M -p MemorySwapMax=0`: exit 0, wall ~121.2 ms, process RSS peak 22,320 KiB, cgroup `memory.peak` = 20,398,080 B (~19.45 MiB), `memory.max` = 67,108,864 B. Cgroup peak includes charged page cache and runtime overhead, not just MicroMaxxer staging.

## Caveats and remaining limitations

- `posix_fadvise(DONTNEED)` is advisory; "cold-ish" is not proven cache-cold. No privileged cache drops were used. No claim of true cold-cache performance.
- Benchmark runs target one 7.08 MB Q4_0 tensor, not whole-model inference; no full transformer, tokenizer, KV cache, recurrent state or generation is implemented.
- Native execution supports only F32 and Q4_0. Future Q4_K/Q6_K/etc. have descriptor slots only; unsupported formats fail closed and are never routed to ggml.
- Managed budget covers staging, fixed metadata/kernel reserves and explicitly named categories only; it does not bound total process RSS, allocator overhead, page cache, Python interpreter memory or caller-owned `x`/`y`.
- TileStream cancellation is cooperative between syscalls; a blocked kernel `pread` is not forcibly interrupted. The fault injection delay path checks cancellation frequently.
- Metadata/kernel workspace reservations are conservative fixed estimates for bookkeeping/carry state, not per-allocation heap tracking.
- HDD timing is noisy; the 2-worker/1-buffer/1 MiB cold-ish outlier and wide ranges should be read as measurement variance, not a stable regression.
- No GPU backend, no Blood integration/dependency, no model modifications/downloads, and no 9B execution.

## Deliverables

- `include/mmx_engine.hpp`, `include/mmx_tensor.h`
- `src/budget.cpp`, `src/kernels.cpp`, `src/stream.cpp`, `src/matvec.cpp`, `src/c_api_v03.cpp`
- `tests/test_v03.py`, `tests/test_v02.py` (preserved)
- `scripts/run_v03_bench.py`
- `results/v03-design.md`, `results/v03-report.md`, `results/v03-benchmarks.json`, `results/v03-memory-report.json`, `results/v03-tests.log`
- updated `CMakeLists.txt`, `README.md`, `DEVELOPMENT.md`
