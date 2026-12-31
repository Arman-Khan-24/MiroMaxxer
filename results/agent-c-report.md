# Agent C report — AVX2 kernels with scalar fallback

## Scope delivered

Runtime-dispatched AVX2 row kernels for the existing streamed matvec paths
(F32, Q4_0, Q4_1), with the original kernels preserved as automatic scalar
fallback and an explicit force-scalar control. No graph/operator (block,
recurrent, attention, pipeline) implementation edits and no global mandatory
AVX2 compiler flags.

Files delivered in the main v0.5 working tree (agent worktree baseline remains
at commit `68b3464`; the lead copied sources into the main tree and integrated):

- `include/mmx_kernels_v05.hpp` — internal declarations:
  `mmx_kernel_avx2_available_v05()`, `mmx_kernel_avx2_selected_v05()`, and
  `mmx::make_avx2_row_kernel_v05(...)`.
- `src/kernels_avx2.cpp` — AVX2 implementation.
- `src/kernels.cpp` — minimal dispatch hook in `make_row_kernel` and
  `make_batch_row_kernel`, placed after the existing type/shape validation.
- `tests/test_kernels_v05.py` — synthetic kernel correctness tests (no model,
  no inference) and ctypes harness.
- `scripts/bench_kernels_v05.py` — repeated synthetic scalar vs auto benchmark.
- `CMakeLists.txt` additions by lead (`src/kernels_avx2.cpp`, CTest
  `v05-kernels-correctness`).

## Design

- Availability: `__builtin_cpu_supports("avx2")` on x86 GCC/Clang (compiler
  runtime also checks OS YMM state support); non-x86 or non-GCC/Clang builds
  compile availability as 0 and keep scalar behavior.
- Selection: `mmx_kernel_avx2_selected_v05()` returns true only when AVX2 is
  available and `MMX_FORCE_SCALAR` is not exactly `"1"`. No persistent state;
  read before each kernel construction so tests can toggle the environment
  per call. The existing kernels remain the fallback when selection is false.
- AVX2 functions use `__attribute__((target("avx2,no-fma")))`, so the binary
  needs no global `-mavx2`/`-mfma` and avoids FMA rounding differences. Q4_0
  and Q4_1 block scales/mins are decoded with a local fp16 helper using
  `ldexp` (no F16C dependency); values match scalar float rounding.
- `Avx2RowKernel` consumes streamed bytes directly, supports tile-boundary
  carry for 18/20-byte quant blocks and arbitrary F32 column counts, row ranges,
  and 1..16 positions (`kMaxPositions`), accumulating row dot products in
  double and writing float outputs in the same `[position, total_rows]` layout
  as the scalar kernels. No full-row decode allocation. Its size is guarded by
  `static_assert(sizeof(Avx2RowKernel) <= kKernelWorkspaceReserve)` so the
  existing per-worker `kKernelWorkspaceReserve` reservation still covers it.
- Dispatch is limited to the row/batch kernel factories used by all v0.3/v0.4/
  v0.5 streamed matvecs; legacy type registry/behavior (`mmx_kernel_supported`,
  unsupported-format rejection) is unchanged.

## Validation evidence

Release CTest `v05-kernels-correctness`:
`python3 tests/test_kernels_v05.py build-v05/libmmx-tensor.so` under
`scripts/v05-safe-run.sh`: **3/3 tests pass**.

- `test_formats_positions_tails_and_tiles`: F32 cols 1/7/33/65, Q4_0 cols
  32/96, Q4_1 cols 64; positions 1/2/4/16; tiles 1/7/19/4096; workers=2;
  both scalar and auto modes. Checks decoded fixture against independent
  Python nibble-order/scale decoder (`check_close`: rel 2e-6, abs 2e-5),
  `rows_processed`, return code, and budget current returning to zero.
- `test_partial_row_range`: F32/Q4_0/Q4_1 with a row-offset/row-count subrange
  and tile size 23 (boundary crossing); untouched rows remain sentinel;
  both scalar and auto.
- `test_cancel_and_legacy_registry`: pre-set cancel returns `MMX_E_CANCELLED`
  with outputs untouched in both modes; `mmx_kernel_supported(3)==0` legacy
  registry unchanged.
- Every Scenario asserts `mmx_kernel_avx2_selected_v05()` matches the requested
  mode (`available` for auto, `0` for forced scalar) and asserts the budget has
  no leaked reservation.

Release full CTest (all 7 entries / 59 Python test cases), including
v02/v03/v04 legacy suites, passes with AVX2 default and again with
`MMX_FORCE_SCALAR=1` forced scalar. Debug ASan+UBSan passes all 7 entries with
zero sanitizer log lines. Logs: `results/v05-tests.log`.

## Benchmark (synthetic streamed matvec, repeated trials)

`scripts/bench_kernels_v05.py build-v05/libmmx-tensor.so --repeats 7 --rows 64
--cols 2048 --output results/v05-kernels-bench.json`, run under
`scripts/v05-safe-run.sh`. Each case: 1 unmeasured warmup pair + 7 recorded
alternating-order pairs on a warm synthetic file (cols=2048, rows=64; 64 KiB
tile; workers=1); `compute_ns` is native kernel feed time, `wall_ns` includes
scheduler/IO overhead. Not model inference, not tokens/s.

Summary (auto AVX2 ÷ scalar speedup = scalar median / auto median):

| Type | Positions | Compute speedup | Wall speedup |
|---|---:|---:|---:|
| F32 | 1 | 5.41× | 2.35× |
| F32 | 2 | 4.09× | 2.16× |
| F32 | 4 | 2.47× | 1.30× |
| Q4_0 | 1 | 2.39× | 1.17× |
| Q4_0 | 2 | 2.11× | 1.34× |
| Q4_0 | 4 | 2.48× | 2.51× |
| Q4_1 | 1 | 1.80× | 1.11× |
| Q4_1 | 2 | 1.85× | 1.42× |
| Q4_1 | 4 | 2.03× | 1.46× |

Across types (3 positions each): median compute speedup 4.09× / 2.39× / 1.88×
for F32 / Q4_0 / Q4_1; median wall speedup 2.16× / 1.34× / 1.42×. Every auto
sample passed the same numerical check as scalar; raw per-repeat samples,
medians and speedups are in `results/v05-kernels-bench.json`.

Integrated effect on real GGUF P=4 warm calls in `results/v05-benchmarks.json`
(scalar `MMX_FORCE_SCALAR=1` median vs auto median):

| API | Auto | Forced scalar | Speedup |
|---|---:|---:|---:|
| Pipeline blocks 0–3 | 480.53 ms | 787.54 ms | 1.64× |
| Chain blocks 0–2 | 370.84 ms | 627.68 ms | 1.69× |
| Standalone block 3 | 96.64 ms | 175.67 ms | 1.82× |

## Limitations

- AVX2 targets x86-64 GCC/Clang; other platforms or CPUs without AVX2 keep the
  scalar path.
- Speedup depends on rows/positions/tile/config; synthetic results are not a
  model throughput claim and the integrated scalar-control medians use only 3
  repeats (absolute times vary with page cache and CPU frequency).
- Q4_1/Q4_0 block decode still uses scalar fp16 conversion (`ldexp`), not
  vectorized F16C; no FMA.
- No change to tensor formats supported, no new quant types, no graph math.
