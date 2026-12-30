# MicroMaxxer v0.4 report — first native Qwen3.5 model block

Date: 2026-12-30
Scope: execute **one complete real Qwen3.5 2B block (block 0)** on the local
Q4_0 GGUF using only MicroMaxxer-owned descriptor handling, streaming,
budgeting, native kernels, scheduler and C++ runtime. This is not token
generation and not full-model inference; timings below are for a single block
on a 4-position input and are never reported as tokens/second. No 9B model was
loaded or run, no model was modified or downloaded, and llama.cpp/ggml were
used only as architecture reference and as a separate test oracle.

## Outcome

- Implemented the complete real block-0 graph: 14 tensors (33,968,768 B)
  streamed through `TileStream`; eight multi-position batch matvecs; native
  Q4_0 and new native Q4_1; RMSNorm, causal depthwise conv + state update,
  per-head L2 norm, gated delta net recurrence, gated RMSNorm, SwiGLU and both
  residual additions.
- Executed deterministic `P = 4` positions with explicit nonzero initial conv
  and recurrent state. Returned `block_out` `[4, 2048]`, final conv state
  `[3, 6144]` and final recurrent state `[16, 128, 128]`, with optional
  caller-owned trace buffers exposing all 19 intermediates per position.
- Added v0.4 C ABI (`mmx_stream_matvec_batch`, `mmx_qwen35_block_run`, tensor
  descriptors, block params/inputs/outputs/trace/stats) and C++ interfaces.
  Legacy v0.1/v0.2/v0.3 APIs and tests remain intact and passing.
- Added 9-category `MemoryBudget` accounting: the five v0.3 categories plus
  activations, recurrent/conv state, attention/KV and hidden I/O, with
  caller-owned vs runtime-owned memory separated. Outputs and states commit
  only after all phases succeed; control is all-or-nothing.
- Added an independent test-only double-precision oracle
  (`tests/oracle_v04.cpp`, links neither engine nor ggml), 15 v0.4 tests,
  and the benchmark/memory harness `scripts/run_v04_bench.py`.
- Release: CTest 3/3 suites pass (v0.2 4/4, v0.3 17/17, v0.4 15/15).
  ASan/UBSan: v0.2 4/4, v0.3 17/17, v0.4 15/15 pass with zero sanitizer
  diagnostics.
- Benchmark: 24 configurations × 5 repeats = 120 successful fresh-subprocess
  block runs, zero failed configs, zero budget rejections. Representative
  warm median wall time 195.74 ms (2 workers, 2 buffers, 1 MiB tile); cold-ish
  median 614.92 ms for the same configuration. Exact data in
  `results/v04-benchmarks.json`.
- Representative cgroup-capped run under `MemoryMax=128M` and `MemorySwapMax=0`:
  exit 0, cgroup `memory.peak` 65,007,616 B (~62.00 MiB), swap peak 0 B.

## Ownership split

### MicroMaxxer-owned

- `src/block.cpp`: block-0 executor, tensor schema validation, small F32 weight
  streaming/cache, batch projections, conv/state update, gated delta net
  recurrence, gated RMSNorm, SwiGLU FFN, residuals, phase timing, trace copy
  and transactional output/state commit.
- `src/c_api_v04.cpp`: exception-safe v0.4 C ABI wrappers.
- `src/kernels.cpp`: native F32/Q4_0/Q4_1 row and multi-position batch kernels;
  v0.4 kernel registry and row-byte queries. Legacy v0.3 registry unchanged.
- `src/matvec.cpp`: streamed batch/legacy matvec executor, worker split/join,
  per-worker streams, cancel propagation and budget-clean failure handling.
- `src/stream.cpp`, `src/budget.cpp`: TileStream and 9-category MemoryBudget;
  external cancel polling in TileStream.
- `include/mmx_tensor.h`, `include/mmx_engine.hpp`: v0.4 C/C++ interfaces with
  preserved legacy declarations.
- `python/mmx_gguf.py`: bounded GGUF metadata inspection (existing owned code).
- `tests/oracle_v04.cpp`: independent double-precision test-only oracle with
  its own direct GGUF row reader; not linked into the engine and uses no ggml.
- `tests/test_v04.py`, `scripts/run_v04_bench.py`: validation and measurement.
- `results/v04-architecture.md`: verified graph, layouts, state formulas and
  tensor inventory (including the corrected `ssm_conv1d.weight[c*4+k]` layout
  and time-major conv state).

### Reference-only / outside the engine execution path

- Local `~/Projects/llama.cpp` Qwen3.5 model/delta-net/ggml-cpu sources were
  read to confirm the graph, operator order, state layout and Q4_1 format. They
  are not linked into `libmmx-tensor.so` and are not called by block execution.
- No llama.cpp inference was run in v0.4. The benchmark path uses only
  `libmmx-tensor.so`; it does not load ggml or llama.cpp.
- The model file was opened read-only for metadata, tests and benchmark; it was
  not modified.

## Implementation notes

### Verified block-0 graph

Block 0 is recurrent/linear-attention because
`(0 + 1) % full_attention_interval(4) != 0`; it is a gated delta net, not
full attention, and needs no KV cache or RoPE. The complete ordering is:

1. RMSNorm with `attn_norm.weight` and eps `1e-6`.
2. Streamed projections: `attn_qkv` [2048,6144] Q4_0, `attn_gate` [2048,2048]
   Q4_0, `ssm_beta` [2048,16] Q4_0, `ssm_alpha` [2048,16] Q4_0.
3. `beta = sigmoid(beta_raw)`; `gate = softplus(alpha_raw + ssm_dt.bias) *
   ssm_a`. Stored `ssm_a` values are negative; softplus uses
   `x > 20 ? x : log1p(exp(x))`.
4. Causal depthwise conv width 4 with state `[3,6144]` F32 time-major and
   `ssm_conv1d.weight[c*4+k]`, followed by SiLU; update state to the last three
   raw `qkv` columns.
5. Split `conv_out` into q/k/v `[P,2048]` and L2-normalize q and k per head
   (16 heads × 128).
6. Gated delta net recurrence per token/head with scalar decay
   `exp(gate)`: decay state by gamma, compute `delta = (v - M k) * beta`,
   rank-1 update `M += k delta`, output `M q / sqrt(128)`. State layout is
   `h*16384 + j*128 + i` with `M[j][i] = S[i][j]`.
7. Gated RMSNorm: per-head RMSNorm with shared `ssm_norm.weight` [128]
   multiplied by `silu(z)`.
8. `ssm_out` [2048,2048] Q4_0 projection; residual add with block input.
9. RMSNorm with `post_attention_norm.weight`.
10. SwiGLU FFN: `ffn_gate` and `ffn_up` [2048,6144] Q4_0 projections,
    `silu(gate) * up`, `ffn_down` [6144,2048] **Q4_1** projection, final
    residual add with the pre-post-norm `residual1`.

No `prism.hadamard` metadata exists in this model, so no GDN V-permutation or
Hadamard weight transforms apply. There is no SwiGLU clamp metadata. Full
derivations, offsets, dimensions and layout evidence are in
`results/v04-architecture.md`.

### Streaming, kernels and determinism

- Each of the eight matrix tensors is streamed once per block through
  `mmx_stream_matvec_batch` with `n_positions = 4`; rows are split across 1–2
  workers and carried across arbitrary tile boundaries. Total matrix bytes:
  33,853,440; matrix rows processed per run: `4 * 24,608 = 98,432`.
- Six small F32 tensors (115,328 B total) are loaded via TileStream into a
  runtime-owned cache: `attn_norm`, `post_attention_norm`, `ssm_conv1d`,
  `ssm_dt.bias`, `ssm_a`, `ssm_norm`. No matrix is fully dequantized into RAM.
- Native Q4_1 decoder: 32 elements / 20 bytes = fp16 `d`, fp16 `m`, 16 nibble
  bytes; `value = unsigned_nibble * d + m` with low nibble first. Added to
  the v0.4 registry and single-row/batch paths; the legacy v0.3 matvec still
  rejects Q4_1 as before.
- Row splitting and per-position batch accumulation are deterministic: all
  traced intermediates, final outputs and states are bitwise identical across
  tile sizes 64 KiB/256 KiB/1 MiB, workers 1/2, buffers 1/2, repeated runs,
  and chained `P=1`/`P=2` state updates.
- Unsupported formats fail closed with `MMX_E_UNSUPPORTED` before streaming;
  supported-but-wrong types, bad schema shapes/bytes, invalid block index or
  bad eps fail with `MMX_E_INVALID`. No path delegates to ggml/llama.cpp.

### Memory accounting

Managed accounting has nine categories. For `P=4`, 1 MiB tile, 2 workers and
2 buffers, exact managed peak is **6,326,400 B**:

| category | peak bytes | owner |
|---|---:|---|
| staging | 4,194,304 | runtime (`2 workers * 2 buffers * 1 MiB`) |
| reader workspace | 0 | runtime (pread writes into staging) |
| cache | 115,328 | runtime (small F32 weight cache) |
| scheduler metadata | 8,192 | runtime (`4096 * 2`) |
| kernel workspace | 1,024 | runtime (`512 * 2`) |
| activations | 885,248 | runtime (`4 * 55,328` floats) |
| recurrent/conv state | 1,122,304 | runtime working copies |
| attention/KV | 0 | unused for block 0 (recurrent layer) |
| hidden I/O | 0 | runtime-owned for this API; I/O is caller-owned |

Caller-owned buffers reported separately by `BlockStats` (outside managed
budget): benchmark input `x` 32,768 B, output `block_out` 32,768 B, initial
states 1,122,304 B, final states 1,122,304 B, trace 0 B when trace pointers
are NULL (trace-enabled tests report the actual `P * 55,328 * 4` trace bytes).
Budget category and total limits are checked atomically; failures return
`MMX_E_BUDGET` and increment rejection counters. Outputs/final states are
written only on success, so a failed, cancelled or budget-rejected run leaves
caller buffers untouched. All holds release on every exit path.

## Validation evidence

Detailed log: `results/v04-tests.log`.

- Release build from `cmake -S . -B build-codex -DCMAKE_BUILD_TYPE=Release`,
  `ctest --test-dir build-codex --output-on-failure`: 3/3 suites pass
  (v0.2 4 tests, v0.3 17 tests, v0.4 15 tests).
- ASan+UBSan Debug build (`-fsanitize=address,undefined -fno-omit-frame-pointer
  -g`): v0.2 4/4, v0.3 17/17, v0.4 15/15 pass; zero AddressSanitizer/UBSan
  diagnostics. Leak detection disabled for the Python host allocator;
  cleanup is checked via fd/thread counts, budget current returning to zero and
  repeated lifecycle tests.
- A test-helper race was fixed during sanitizer validation: `/proc/self/task`
  can briefly list already-joined dead TIDs, so `thread_count()` now counts
  only live tasks. The engine joins all threads before returning.

### v0.4 test coverage (15 tests)

- **Kernel registry / Q4_1**: legacy `mmx_kernel_supported(3) == 0` preserved;
  v0.4 supports F32/Q4_0/Q4_1, rejects unsupported IDs, verifies Q4_0/Q4_1/F32
  row bytes.
- **9-category budget**: per-category and total-limit reservations, peaks,
  rejection counts, invalid category/index handling, total-only rejection, and
  legacy five-category ABI compatibility.
- **Synthetic batch matvec**: Q4_1 across tile/worker/buffer configurations and
  F32/Q4_0 paths vs independent double reference; row-aligned subranges;
  unaligned range/unsupported type/invalid params rejection without output
  writes; budget rejection and cancellation; I/O and thread-start fault
  cleanup with fd/thread/budget checks.
- **Real GGUF block vs oracle**: all 19 intermediates per position plus
  `block_out`, final conv state and final recurrent state, each compared per
  sequence position against the independent double-precision oracle at
  `P=4` with explicit nonzero initial states.
- **Determinism/config sweep**: five tile/buffer/worker configurations produce
  bitwise-identical traces, output and final states; `P=4` output and states are
  bitwise identical to chained `P=1`×4 and `P=2`+`P=2` calls.
- **Zero state / partial trace**: NULL initial states behave as zeros;
  partial trace pointers copy only requested buffers; zero-state outputs differ
  from nonzero-state inputs; final conv state at `P=4` is init-independent as
  expected after three columns shift out.
- **Budget enforcement**: exact-peak budget succeeds; one-byte-short total
  budget returns `MMX_E_BUDGET` with rejections, zero current and sentinel
  outputs/states/traces untouched.
- **Failure injection / retry**: injected I/O error, producer/worker thread
  start failure, and recovery to a clean matching run with no fd/thread/budget
  leak and all-or-nothing outputs.
- **Cancellation**: pre-cancelled flag and mid-run cancel during delayed I/O
  return `MMX_E_CANCELLED` quickly, leave outputs/states untouched, budget
  current zero and no fd/thread leak.
- **Schema / unsupported / missing file**: wrong block index, unsupported Q6_K
  override, supported-but-wrong type, wrong shape/bytes, invalid eps, bad
  positions/tile/buffer/workers/alignment, missing path and truncated file
  return the expected negative error before reading weights, without mutating
  outputs.
- **Repeated execution**: four runs alternating 1/2 workers produce identical
  outputs/states and no fd/thread leaks.

### Tolerances and justification

Comparison is `abs(got - ref) <= 2e-5 + 1e-3 * abs(ref)` per checked element,
per sequence position, against the standalone double-precision oracle. The
engine runs in float32 with float32 accumulation in its kernels, while the
oracle accumulates in double; the tolerance accommodates float32 rounding
through 12+ chained operators (including exp/log1p/sigmoid/SiLU and recurrence
updates) without masking an omitted or misordered operator. A missing operator
or wrong state order changes activations far beyond this bound.

Measured maximum absolute deviation across all trace fields and final states
was **9.537e-07** (all normal-state comparisons and config sweep); the
zero-state/partial-trace comparison also measured **9.537e-07** max absolute.
Reported max relative deviation was up to 2.567e-03 on near-zero values (and
7.081e-03 in the zero-state case), where the absolute tolerance dominates; the
combined `atol + rtol*abs(ref)` threshold was never exceeded. Exact equality
tests separately confirm bitwise determinism across configurations and
sequential state chaining.

## Benchmark

Source: `results/v04-benchmarks.json`.
Model: `/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf`.
Block: index 0, `P=4`, trace disabled (all trace pointers NULL), 14 tensors,
33,968,768 B weights (33,853,440 B matrices + 115,328 B small F32 cache).
Method: fresh Python+ctypes subprocess per run; 24 configs × 5 repeats = 120
successful runs; workers {1,2}, buffers {1,2}, tiles {64 KiB, 256 KiB, 1 MiB},
cold-ish vs warm. Cold-ish applies advisory `posix_fadvise(DONTNEED)` to all 14
tensor ranges per run; warm performs one unmeasured block run in the same
process first. `wall` is block time; `compute`, `io_wait`, `pread` and
`backpressure` are sums across workers/streams and can overlap wall time.
`read MiB/s` is total weight bytes / wall time.

| cache | workers | buffers | tile | wall ms [min,max] | read MiB/s | compute ms | io_wait ms | pread ms | backpressure ms | RSS KiB | read_bytes |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cold_ish | 1 | 1 | 65536 | 835.90 [712.03,1099.90] | 38.8 | 314.45 | 469.28 | 425.70 | 340.38 | 35940 | 52346880 |
| cold_ish | 1 | 1 | 262144 | 848.14 [666.95,1073.08] | 38.2 | 302.35 | 530.34 | 511.86 | 307.89 | 36172 | 62173184 |
| cold_ish | 1 | 1 | 1048576 | 699.13 [628.40,751.55] | 46.3 | 306.62 | 384.24 | 377.64 | 280.08 | 36940 | 45805568 |
| cold_ish | 1 | 2 | 65536 | 683.04 [651.81,979.94] | 47.4 | 307.93 | 364.36 | 385.32 | 284.84 | 36064 | 45944832 |
| cold_ish | 1 | 2 | 262144 | 833.17 [724.39,844.17] | 38.9 | 309.54 | 496.75 | 559.56 | 229.15 | 36504 | 61259776 |
| cold_ish | 1 | 2 | 1048576 | 629.31 [596.16,736.53] | 51.5 | 308.93 | 301.01 | 374.95 | 149.54 | 38052 | 33927168 |
| cold_ish | 2 | 1 | 65536 | 660.43 [607.45,728.12] | 49.1 | 343.78 | 742.69 | 701.84 | 366.32 | 36040 | 33923072 |
| cold_ish | 2 | 1 | 262144 | 595.52 [582.25,622.08] | 54.4 | 330.96 | 750.64 | 737.34 | 313.02 | 36460 | 33923072 |
| cold_ish | 2 | 1 | 1048576 | 619.26 [600.76,672.61] | 52.3 | 343.15 | 732.71 | 727.75 | 300.73 | 37996 | 33923072 |
| cold_ish | 2 | 2 | 65536 | 597.85 [577.18,633.67] | 54.2 | 360.38 | 666.83 | 687.08 | 329.35 | 36216 | 33923072 |
| cold_ish | 2 | 2 | 262144 | 623.55 [592.49,633.10] | 52.0 | 360.39 | 710.84 | 769.52 | 261.66 | 37064 | 33923072 |
| cold_ish | 2 | 2 | 1048576 | 614.92 [593.06,700.74] | 52.7 | 344.39 | 645.20 | 727.46 | 123.43 | 40136 | 33923072 |
| warm | 1 | 1 | 65536 | 380.80 [357.53,420.03] | 85.1 | 312.00 | 54.81 | 18.79 | 330.91 | 35944 | 0 |
| warm | 1 | 1 | 262144 | 350.66 [345.10,360.93] | 92.4 | 299.09 | 38.46 | 19.01 | 298.03 | 36168 | 0 |
| warm | 1 | 1 | 1048576 | 338.84 [327.83,345.37] | 95.6 | 298.86 | 26.76 | 18.55 | 268.50 | 36940 | 0 |
| warm | 1 | 2 | 65536 | 325.47 [320.19,339.36] | 99.5 | 303.80 | 6.43 | 18.55 | 288.43 | 36068 | 0 |
| warm | 1 | 2 | 262144 | 314.10 [310.19,367.64] | 103.1 | 298.98 | 2.06 | 18.89 | 259.47 | 36528 | 0 |
| warm | 1 | 2 | 1048576 | 323.01 [317.97,333.37] | 100.3 | 305.79 | 4.44 | 18.18 | 208.13 | 38056 | 0 |
| warm | 2 | 1 | 65536 | 223.87 [217.78,251.22] | 144.7 | 349.31 | 47.84 | 18.01 | 360.25 | 36044 | 0 |
| warm | 2 | 1 | 262144 | 222.29 [210.25,275.96] | 145.7 | 357.92 | 43.92 | 21.86 | 330.66 | 36436 | 0 |
| warm | 2 | 1 | 1048576 | 203.08 [188.13,299.95] | 159.5 | 332.22 | 29.43 | 22.81 | 291.73 | 37976 | 0 |
| warm | 2 | 2 | 65536 | 204.46 [185.19,234.49] | 158.4 | 363.97 | 12.31 | 19.60 | 347.62 | 36224 | 0 |
| warm | 2 | 2 | 262144 | 203.43 [192.94,280.35] | 159.2 | 363.62 | 9.61 | 20.84 | 301.47 | 37048 | 0 |
| warm | 2 | 2 | 1048576 | 195.74 [185.01,221.22] | 165.5 | 341.58 | 11.00 | 23.50 | 168.16 | 40128 | 0 |

Phase medians for the 2-worker/2-buffer/1 MiB configuration (wall spans within
the sequential block; multiple kernels/streams overlap inside a phase):

| phase | cold-ish ms | warm ms |
|---|---:|---:|
| input norm + small loads | 19.68 | 0.85 |
| projections (qkv, gate, beta, alpha) | 291.92 | 54.58 |
| conv | 0.31 | 0.42 |
| gated delta net (L2, recurrence, gated RMSNorm) | 4.75 | 3.99 |
| output projection | 33.25 | 16.49 |
| residual + post-attention RMSNorm | 0.04 | 0.03 |
| FFN gate/up + SwiGLU | 206.34 | 72.70 |
| FFN down (Q4_1) | 40.73 | 43.03 |

Observations:

- On this 5400 RPM HDD, cold-ish block time is I/O-dominated: 595–848 ms
  median vs 629–615 ms for the best 1-worker/2-worker 1 MiB configs; cold-ish
  `pread` and `io_wait` sums exceed wall time because worker/stream I/O paths
  overlap. Physical read_bytes for most 2-worker cold-ish runs is ~33.92 MB
  (one pass over the block weights); some 1-worker configurations show read
  amplification up to ~62 MB from large-tile readahead/measurement variance.
  Advisory `fadvise(DONTNEED)` does not guarantee a cold cache.
- Warm runs are compute/scheduling-dominated. Moving from 1 to 2 workers with
  2 buffers and 1 MiB tiles reduces median wall time from 323.01 ms to
  195.74 ms (~1.65× speedup) for the same 33.97 MB of weights (100.3 →
  165.5 MiB/s effective streaming). At 2 workers, 1 MiB tiles and double
  buffering give the lowest wall median and lowest backpressure wait.
- The largest warm phases are FFN gate/up + SwiGLU, projections, and the Q4_1
  FFN-down projection; small conv/residual phases are sub-millisecond. The
  gated delta net recurrence itself is ~4 ms because it is scalar native C++.
- Per-worker kernel feed time stays ~299–364 ms summed; 2-worker runs have
  more summed worker time but lower wall time from overlap.

## Memory report

Source: `results/v04-memory-report.json`.

- Managed accounting peak across all 120 runs: **6,326,400 B** at 2 workers,
  2 buffers, 1 MiB tile. Category peaks: staging 4,194,304 B; reader workspace
  0; cache 115,328 B; scheduler metadata 8,192 B; kernel workspace 1,024 B;
  activations 885,248 B; recurrent/conv state 1,122,304 B; attention/KV 0;
  hidden I/O 0. Every run ended with budget current 0 and zero rejected
  reservations.
- Runtime-owned vs caller-owned at that config: runtime activations 885,248 B,
  runtime state 1,122,304 B, runtime small-weight cache 115,328 B; caller-owned
  input 32,768 B, output 32,768 B, initial states 1,122,304 B, final states
  1,122,304 B, trace 0 B (trace disabled). All caller buffers are outside
  MemoryBudget accounting.
- Process peak RSS (`VmHWM`/`ru_maxrss`) across 120 fresh subprocesses: median
  36,466 KiB (~35.61 MiB), range 35,880–42,192 KiB (~35.04–41.20 MiB). This
  includes Python, ctypes, the harness and native engine, and is larger than
  managed memory. Parent-sampled RSS agreed (median 36,446 KiB).
- Physical read_bytes delta: cold-ish median 33,923,072 B (min 33,923,072,
  max 65,798,144 across 60 runs; 1-worker large-tile runs showed readahead
  amplification); warm median 0 B in all 60 runs.
- Memory headroom: benchmark checked `MemAvailable` before launching every
  child and required at least 1,048,576 KiB (~1 GiB) free. Minimum sampled
  `MemAvailable` during the 120-run set was 1,432,804 KiB (~1.37 GiB); end
  value 1,527,872 KiB. No low-memory abort occurred.
- Representative safe cgroup run (2 workers, 2 buffers, 1 MiB, cold-ish) under
  `systemd-run --user --scope -p MemoryMax=128M -p MemorySwapMax=0`:
  exit 0; wall 598.42 ms; weight bytes read 33,968,768; physical read_bytes
  33,923,072; process RSS peak 40,140 KiB; cgroup `memory.peak` 65,007,616 B
  (~62.00 MiB) against `memory.max` 134,217,728 B; `memory.swap.peak` 0 B and
  `memory.swap.max` 0 B (swap disabled). Cgroup peak includes charged page
  cache and interpreter runtime, not just engine-owned memory.

## Caveats and remaining limitations

- v0.4 implements **block 0 only**. It does not implement full-attention
  blocks, KV cache, output norm/LM head or token generation. No full-model
  tokens/s claim is made. Block 3 would be the first full-attention block.
- Benchmark numbers are one block on a 4-position input; tile/worker/cache
  results may vary with host state, readahead and HDD noise. Warm mode is a
  same-process warm-up, not proof of a controlled cache state; cold-ish
  `fadvise` is advisory and no privileged cache-drop commands were used.
- Managed MemoryBudget covers the nine named categories only. It does not
  bound Python interpreter memory, allocator overhead, page cache, thread
  stacks or caller-owned buffers; process/cgroup figures are reported
  separately because they include those. `attention_kv` and `hidden_io` are 0
  for block 0 under this API.
- Cancellation is cooperative between POSIX syscalls/injected delay points; a
  kernel-blocked `pread` on a stalled device is not forcibly interrupted by the
  flag alone.
- Trace-enabled runs copy caller-owned trace buffers and are validated in
  tests; the benchmark disables trace copies to measure the production block
  path.
- No GPU backend, no Blood integration/dependency, no model modifications or
  downloads, and no 9B execution.

## Deliverables

- `results/v04-architecture.md`, `results/v04-report.md`,
  `results/v04-benchmarks.json`, `results/v04-memory-report.json`,
  `results/v04-tests.log`
- `include/mmx_tensor.h`, `include/mmx_engine.hpp`
- `src/block.cpp`, `src/c_api_v04.cpp`, updated
  `src/budget.cpp`, `src/kernels.cpp`, `src/stream.cpp`, `src/matvec.cpp`
- `tests/oracle_v04.cpp`, `tests/test_v04.py`, `CMakeLists.txt`
- `scripts/run_v04_bench.py`
- updated `README.md`, `DEVELOPMENT.md`
