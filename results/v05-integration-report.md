# MicroMaxxer v0.5 integration report — blocks 0 → 1 → 2 → 3

## 1. Mission and delivery status

v0.5 delivers a complete MicroMaxxer-owned, four-block execution path for the
local Qwen3.5 2B Q4_0 GGUF:

`Input x → Block 0 (recurrent) → Block 1 (recurrent) → Block 2 (recurrent) → Block 3 (full attention + KV cache) → Output`

It is still **not** full-model inference, token generation, sampling, LM head,
or a tokens/second claim. All four block graphs execute in
`libmmx-tensor.so`; llama.cpp/ggml were read only as architecture reference and
are never in the execution, test-oracle, or benchmark path.

Parallel contract: `results/v05-parallel-contract.md`. Baseline preserved at
commit `68b3464`; the isolated worktrees `mmx-v05-a/b/c` remain at that
baseline. Agent sources were copied into the main tree and integrated there;
v0.5 main-tree changes are **uncommitted** in the working tree (nothing in
earlier v0.4 files/reports was reverted or deleted).

## 2. Delivered components

| Component | Files | Status |
|---|---|---|
| Agent A recurrent blocks 0–2 + chain | `include/mmx_recurrent_v05.h`, `src/block.cpp`, `src/recurrent_v05.cpp`, `tests/oracle_recurrent_v05.cpp`, `python/recurrent_v05.py`, `tests/test_recurrent_v05.py` | 8/8 tests pass |
| Agent B block 3 + KV cache | `include/mmx_attention_v05.h`, `src/attention_v05.cpp`, `tests/oracle_attention_v05.cpp`, `python/attention_v05.py`, `tests/test_attention_v05.py` | 8/8 tests pass |
| Agent C AVX2 kernels + scalar fallback | `include/mmx_kernels_v05.hpp`, `src/kernels_avx2.cpp`, `src/kernels.cpp` dispatch hook, `tests/test_kernels_v05.py`, `scripts/bench_kernels_v05.py` | 3/3 tests pass |
| Lead integrated pipeline | `include/mmx_pipeline_v05.h`, `src/pipeline_v05.cpp`, `tests/test_pipeline_v05.py`, `scripts/run_v05_bench.py`, `scripts/v05-safe-run.sh` | 4/4 tests pass |
| Build/docs/evidence | `CMakeLists.txt`, `README.md`, `DEVELOPMENT.md`, reports + JSON/logs in `results/` | complete |

Deliverable artifacts written:

- `results/v05-parallel-contract.md` (baseline contract, preserved)
- `results/agent-a-report.md`, `results/agent-b-report.md`, `results/agent-c-report.md`
- `results/v05-attention-architecture.md`
- `results/v05-integration-report.md` (this file)
- `results/v05-benchmarks.json`, `results/v05-memory-report.json`
- `results/v05-tests.log`, `results/v05-kernels-bench.json`
- updated `README.md`, `DEVELOPMENT.md`, `CMakeLists.txt`

Earlier `v0.1`–`v0.4` sources, APIs, tests, reports and JSON/log evidence are
preserved.

## 3. Integrated API and transaction model

`include/mmx_pipeline_v05.h` exposes:

```c
int mmx_pipeline_v05_run(const mmx_pipeline_v05_params* params,
                         const mmx_pipeline_v05_inputs* inputs,
                         const mmx_pipeline_v05_outputs* outputs,
                         void* budget, mmx_pipeline_v05_stats* stats);
```

- `params.blocks[0..2]` are the v0.4 recurrent block descriptors
  (`blocks[i].block_index == i`, same `n_positions`).
- `params.attention` is the block-3 descriptor with explicit `past_length`,
  `cache_capacity`, residual policies and `block_index == 3`; all three
  recurrent blocks and block 3 must use the same `P`.
- `inputs`: `x [P,2048]`, three independent optional conv states and three
  independent optional recurrent states (`NULL` means zero), optional past K
  `[past,2,256]` and separate V cache.
- `outputs`: final block-3 `block_out [P,2048]`, six final recurrent states,
  final separate K/V caches `[cache_capacity,2,256]`, and `length_out`.
- Pipeline validation rejects wrong indices, mismatched `P`, invalid
  descriptors/constants, overlapping writable outputs, bad alignment/overflow,
  and pre-set cancellation before any work. Output buffers may alias inputs
  exactly (including in-place state/KV continuation) but must be pairwise
  disjoint from each other.

Execution order (`src/pipeline_v05.cpp`):

1. Reserve runtime-owned staging: hidden `P*2048*4` in `kHiddenIo`, three
   final state copies `3*(3*6144 + 16*128*128)*4 = 3,366,912 B` in
   `kRecurrentConvState`, final KV staging `2*cache_capacity*512*4` in
   `kAttentionKv`.
2. Run `mmx_qwen35_recurrent_chain_run` with staged hidden/states as outputs;
   chain itself runs blocks 0→1→2 sequentially with independent states and
   its own hidden ping-pong/state staging.
3. Run `mmx_qwen35_attention_run` with staged hidden as input/output and
   staged K/V as final-cache outputs.
4. Poll cancellation once more; only then copy staged hidden, all six states,
   valid KV prefix and length into caller outputs. Any failure/cancel before
   that final poll leaves every caller output (including length) untouched.

Nested block/chain/attention stats are retained in `mmx_pipeline_v05_stats`;
top-level `blocks_completed` counts 0..4, and top-level caller-owned bytes
cover `x`, final output, three initial/final state pairs, KV capacity and
length; runtime-owned staged bytes are reported separately.

## 4. Validation results

All heavy runs were serialized through `scripts/v05-safe-run.sh` (MemAvailable
>= 1 GiB check, active-model-backend refusal, systemd user scope
`MemoryMax=768M`, `MemorySwapMax=0`, `RuntimeMaxSec=900`, `Nice=10`). No 9B or
full-model inference was run; the read-only 2B GGUF was only streamed by the
owned runtime/oracles.

### CTest summary (Release `build-v05`)

| CTest entry | Tests | Result |
|---|---:|---|
| `v02-correctness` | 4 | Pass |
| `v03-correctness` | 17 | Pass |
| `v04-correctness` | 15 | Pass |
| `v05-kernels-correctness` | 3 | Pass (scalar + AVX2) |
| `v05-recurrent-correctness` | 8 | Pass |
| `v05-attention-correctness` | 8 | Pass |
| `v05-pipeline-correctness` | 4 | Pass |
| **Total** | **59** | **7/7 CTest, 59/59 test cases** |

- Release default (AVX2 runtime-selected): pass, 89.94 s.
- Release forced scalar (`MMX_FORCE_SCALAR=1`): pass, 100.34 s; confirms legacy
  suites and new APIs work identically on the scalar fallback.
- Debug ASan+UBSan (`build-asan`, `-fsanitize=address,undefined
  -fno-omit-frame-pointer -g`, `LD_PRELOAD=libasan.so`,
  `ASAN_OPTIONS=detect_leaks=0:abort_on_error=0`,
  `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`): all 7 CTest entries /
  59 cases pass; **0** sanitizer-related log lines.
- Full logs: `results/v05-tests.log`.

### Independent oracle comparison

The test-only oracles are standalone double-precision C++ libraries reading
GGUF rows directly (`tests/oracle_v04.cpp` + `tests/oracle_recurrent_v05.cpp`,
and `tests/oracle_attention_v05.cpp`); they link neither engine internals nor
ggml. Oracle outputs are converted to float32 at each graph boundary in the
oracle, so deviations are small float32 accumulation differences.

Meta-tests use per-element `abs(got-ref) <= atol + rtol*abs(ref)` with
`atol=3e-5`, `rtol=1e-3` for cross-block comparisons (v0.4 block-0 oracle
suite retained its own 2e-5/1e-3 tolerance). Measured maximum absolute
deviation across checked fields:

| Check | Max abs deviation |
|---|---:|
| Recurrent blocks 0/1/2 standalone (P=2, nonzero initial states, all trace fields + states) | block_out 2.384e-07; conv 4.768e-07; rec ≤5.960e-08; trace ≤9.537e-07 |
| Block 3 standalone (P=1/2/4, past=0/1/2, all trace fields + caches) | 1.907e-06 |
| Integrated pipeline P=1 (output, 3 states, K/V cache) | block_out 3.576e-07; K 9.537e-07; V 2.980e-07; conv ≤4.768e-07; rec ≤5.960e-08 |
| Integrated pipeline P=2 | block_out 7.153e-07; K 7.153e-07; V 2.384e-07; conv ≤4.768e-07; rec ≤8.941e-08 |
| Integrated pipeline P=4 | block_out 3.576e-07; K 7.153e-07; V 2.384e-07; conv ≤5.364e-07; rec ≤7.451e-08 |
| v0.4 block 0 suite (unchanged) | 9.537e-07 |

Additional pipeline tests verify: stage/owned-component equality with
sequential standalone calls; in-place output/input aliasing; invalid attention
and recurrent indices; IO/range fault in block 3 after the three recurrent
blocks completed leaves output, all six states and both K/V buffers untouched
(`blocks_completed=3`, chain completed 3); cancel polling; tiny budget returns
`MMX_E_BUDGET` with zero leaked reservations; overlapping writable outputs
rejected before writes with output and length sentinels preserved.

## 5. Memory report summary

Full data: `results/v05-memory-report.json` (integrated pipeline P=4,
past=0, cache_capacity=4, 2 workers, 2 buffers, 1 MiB tile, warm, 5 fresh
subprocess samples).

Managed `MemoryBudget` peak measured: **13,174,987 B** at P=4:

| Category | Peak bytes |
|---|---:|
| staging | 4,194,304 |
| reader_workspace | 0 |
| cache | 115,328 |
| scheduler_metadata | 8,267 |
| kernel_workspace | 1,024 |
| activations | 885,248 |
| recurrent_conv_state | 7,856,128 |
| attention_kv | 32,768 |
| hidden_io | 98,304 |
| **total** | **13,174,987** |

Recurrent state peak is pipeline staged final states (3,366,912) + chain staged
states (3,366,912) + one block working state (1,122,304) = 7,856,128.
`hidden_io` is pipeline staged hidden 32,768 + chain ping-pong 65,536 =
98,304. `attention_kv` is pipeline staged final KV 16,384 + attention working
KV 16,384 = 32,768. Budget total limit is 64 MiB; zero rejected reservations
and `current_after=0` on every run.

Caller-owned bytes reported separately (not budget-accounted): input 32,768,
output 32,768, initial states 3,366,912 (nonzero deterministic states) or
KV prefix when `past>0`, final states 3,366,912 + final KV
`cache_capacity*512*8` + 8 length slot = 3,383,304 at capacity 4.

Process measurements (fresh Python+ctypes child per run): VmHWM/RSS peak
median **61,888 KiB** (min 61,700, max 61,988); parent-sampled peak RSS median
60,032 KiB; sampled minimum `MemAvailable` 1,638,508 KiB. One representative
cold-ish pipeline run inside a nested `systemd-run --user --scope` with
**MemoryMax=128M, MemorySwapMax=0** completed with rc=0, error 0, wall
2,288,980,823 ns, swap peak 0, and cgroup `memory.peak=134,217,728 B` — this
peak equals the cap because cgroup accounting includes reclaimable charged
file page cache from streaming the 131 MB of block weights, not because the
managed runtime allocation reached 128 MiB (managed peak 13.2 MB).

Managed budget does not bound interpreter/libc/thread-stack/page-cache/caller
buffers; these are explicitly distinguished in the report and caveats.

## 6. Benchmarks summary

Full data: `results/v05-benchmarks.json` (real local GGUF, fixed-position
per-call latency in ms, warm = one unmeasured full invoke on the same fresh
child process before the measured invoke; cold-ish = advisory
`posix_fadvise(DONTNEED)` on used tensor ranges, not proof of eviction; 2w/2b/
1 MiB config unless noted; **not full-model inference and not tokens/s**).

| Case | P | past | Mode | Median wall | Min–Max | RSS median | Budget peak |
|---|---:|---:|---|---:|---|---:|---:|
| Pipeline 0→1→2→3 | 1 | 0 | warm | 289.09 ms | 283.86–366.43 | 61,592 KiB | 12,425,035 B |
| Pipeline 0→1→2→3 | 2 | 0 | warm | 362.28 ms | 329.39–462.83 | 61,768 KiB | 12,675,019 B |
| Pipeline 0→1→2→3 | 4 | 0 | warm | 480.53 ms | 449.19–547.12 | 61,888 KiB | 13,174,987 B |
| Pipeline 0→1→2→3 | 4 | 4 | warm | 475.29 ms | 470.52–537.92 | 62,036 KiB | 13,191,371 B |
| Pipeline 0→1→2→3 | 4 | 0 | cold-ish | 2069.26 ms | 1978.54–2449.95 | 61,976 KiB | 13,174,987 B |
| Chain blocks 0→1→2 | 1 | 0 | warm | 245.60 ms | 240.29–309.30 | 61,448 KiB | 9,045,835 B |
| Chain blocks 0→1→2 | 2 | 0 | warm | 275.36 ms | 265.07–382.45 | 61,696 KiB | 9,283,531 B |
| Chain blocks 0→1→2 | 4 | 0 | warm | 370.84 ms | 341.56–449.69 | 61,944 KiB | 9,758,923 B |
| Standalone block 3 | 4 | 0 | warm | 96.64 ms | 90.23–104.48 | 54,372 KiB | 5,057,627 B |
| Standalone block 3 | 1 | 4 | warm | 60.76 ms | 58.57–67.21 | 54,368 KiB | 4,447,327 B |
| Standalone block 3 | 4 | 4 | warm | 101.37 ms | 89.31–108.50 | 54,476 KiB | 5,074,027 B |

Pipeline P=4 warm repeats=5; cold-ish repeats=3; chain P=4 repeats=5, chain
P=1/2 repeats=3; attention repeats=5. Weight bytes per full pipeline call:
3 × 33,968,768 + 29,509,632 = **131,415,936 B** across 53 tensors; cold-ish
`/proc/self/io` read_bytes delta median 131,657,728 B per call; warm read_bytes
delta 0 (page cache).

In a representative warm P=4 pipeline run (first sample), block walls were
117.70 / 113.68 / 111.08 ms (blocks 0–2) and 100.63 ms (block 3); chain wall
346.32 ms, total stats wall 449.19 ms (this sample; median 480.53 ms includes
run-to-run variance). Fixed-position sequential latency scales gently with P
because weight streaming dominates: per-run warm pipeline P=1/P=2/P=4 medians
289 / 362 / 481 ms. These numbers are specific to this 4 GB / i5-5200U host
and warm-cache state.

### Scalar control vs AVX2 auto (same integrated APIs)

3 repeats, P=4 warm, `MMX_FORCE_SCALAR=1`:

| API | Auto AVX2 | Forced scalar | Speedup |
|---|---:|---:|---:|
| Pipeline 0→1→2→3 | 480.53 ms | 787.54 ms (min 761.79, max 793.23) | 1.64× |
| Chain 0→1→2 | 370.84 ms | 627.68 ms (min 590.55, max 658.15) | 1.69× |
| Block 3 standalone | 96.64 ms | 175.67 ms (min 160.68, max 176.94) | 1.82× |

Note: v0.4 benchmark numbers (195.74 ms warm median for block 0 alone) were
measured with the pre-v0.5 scalar kernel path; v0.5 runs select AVX2 by
default. Do not interpret the v0.5 block-3/chain/pipeline latencies vs v0.4
block-0 time as a like-for-like speedup; use the forced-scalar controls and
`results/v05-kernels-bench.json` for AVX2 attribution.

Kernel synthetic benchmark (`results/v05-kernels-bench.json`, 7 repeats ×
types F32/Q4_0/Q4_1 × positions 1/2/4): all outputs match scalar within its
numeric check; auto AVX2 median compute speedups by type are F32 4.09×,
Q4_0 2.39×, Q4_1 1.88×; wall speedups 2.16× / 1.34× / 1.42× (scheduler/IO
overhead limits small-row wall gains). See `results/agent-c-report.md`.

## 7. Build and test reproduction

```bash
cmake -S . -B build-v05 -DCMAKE_BUILD_TYPE=Release
cmake --build build-v05 -j2
ctest --test-dir build-v05 --output-on-failure

# Serialized safe runner (uses systemd user scope, MemoryMax=768M, swap off):
bash scripts/v05-safe-run.sh ctest --test-dir build-v05 --output-on-failure
```

Debug sanitizer build used for verification:

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -g"
cmake --build build-asan -j2
bash scripts/v05-safe-run.sh env \
  LD_PRELOAD="$(gcc -print-file-name=libasan.so)" \
  ASAN_OPTIONS="detect_leaks=0:abort_on_error=0" \
  UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1" \
  ctest --test-dir build-asan --output-on-failure -V
```

Benchmarks and memory run sequentially via
`bash scripts/v05-safe-run.sh python3 scripts/run_v05_bench.py` and
`bash scripts/v05-safe-run.sh python3 scripts/bench_kernels_v05.py build-v05/libmmx-tensor.so --repeats 7 --rows 64 --cols 2048 --output results/v05-kernels-bench.json`.

`CMakeLists.txt` additions (already applied): `src/kernels_avx2.cpp`,
`src/recurrent_v05.cpp`, `src/attention_v05.cpp`, `src/pipeline_v05.cpp` in
`mmx-tensor`; shared libraries `mmx-oracle-recurrent-v05` and
`mmx-oracle-attention-v05`; CTest entries `v05-kernels-correctness`,
`v05-recurrent-correctness`, `v05-attention-correctness`,
`v05-pipeline-correctness`; existing v02/v03/v04 tests unchanged.

## 8. Assumptions, deviations, and limitations

- Parallel agents' worktree commits were not created before the Codex usage
  limit; the lead imported and finished the agent deliverables directly in the
  main tree. All agent worktrees remain available at baseline.
- Lead harness fixes: `python/recurrent_v05.py` oracle trace field/`block_out`
  pointer overwrite and per-element tolerance helper; `tests/test_attention_v05.py`
  ctypes/error-name/floats-determinism fixes; `tests/test_pipeline_v05.py`
  alias buffer sizing; `src/attention_v05.cpp` Q4_1 20-byte block validation.
  None changed the modeled block math.
- Scope is the fixed local Qwen3.5 2B blocks 0–3 at `P=1/2/4` (max 16) and
  small KV prefixes; no full model, tokenizer, sampling, LM head, MoE,
  multimodal positions, cache eviction, or full-context performance claims.
- Managed budget does not bound process RSS, Python interpreter, page cache,
  thread stacks, allocator overhead, or caller-owned buffers.
- Cold-ish mode uses advisory `posix_fadvise(DONTNEED)` only; no privileged
  cache drops. Warm mode relies on page cache; `read_bytes` delta 0 in warm
  runs is expected.
- Cancellation is cooperative between `pread` syscalls and compute loops;
  commits are intentionally non-interruptible after the final poll.
- All v0.5 main-tree changes are uncommitted at the time of writing; preserve
  them and the earlier v0.1–v0.4 artifacts.
