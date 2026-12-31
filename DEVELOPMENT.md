# MicroMaxxer development

## v0.5 — blocks 0→1→2→3 integration and AVX2 kernels

Added `include/mmx_recurrent_v05.h`, `include/mmx_attention_v05.h`,
`include/mmx_pipeline_v05.h`, `include/mmx_kernels_v05.hpp`,
`src/recurrent_v05.cpp`, `src/attention_v05.cpp`, `src/pipeline_v05.cpp`,
`src/kernels_avx2.cpp`; generalized `src/block.cpp`; added a dispatch hook to
`src/kernels.cpp`; added independent oracles `tests/oracle_recurrent_v05.cpp`
and `tests/oracle_attention_v05.cpp`; added tests
`tests/test_kernels_v05.py`, `tests/test_recurrent_v05.py`,
`tests/test_attention_v05.py`, `tests/test_pipeline_v05.py`; added harnesses
`python/recurrent_v05.py`, `python/attention_v05.py` and harness scripts
`scripts/bench_kernels_v05.py`, `scripts/run_v05_bench.py`,
`scripts/v05-safe-run.sh`. `CMakeLists.txt` now builds all v0.5 sources/tests;
every v0.1–v0.4 executable, library, API and test is preserved.

- Blocks 0–2: v0.4 executor generalized to accept actual block indices 0, 1
  and 2 using dynamic 14-tensor GGUF descriptors (`blk.<i>.*`); each block's
  conv and recurrent states are explicit caller-owned separate buffers and are
  never shared. `mmx_qwen35_recurrent_run` accepts indices 0–2 while legacy
  `mmx_qwen35_block_run` still rejects nonzero indices. The chain runs
  `0→1→2` sequentially and commits hidden output and all six states only after
  all blocks succeed and a final cancel poll; staged hidden ping-pong and
  state copies continue to use `kHiddenIo` / `kRecurrentConvState`.
- Block 3: standalone full-attention layer with 11 GGUF descriptors (29,509,632
  bytes; Q4_0 matrices including Q4_0 `ffn_down`, four small F32 weights),
  RMSNorm input, joint `attn_q` per-head `[query 256, gate 256]`, Q/K per-head
  RMSNorm, partial split-half RoPE over 64 dims at absolute position
  `past_length + i`, causal GQA (8 query / 2 KV heads, scale 0.0625), separate
  token-major K cache (post-norm/post-RoPE) and V cache (unnormalized), sigmoid
  output gate, output projection, residual, post-attention RMSNorm, SwiGLU FFN
  and residual. `past_length`/`cache_capacity` are explicit, cache tail stays
  untouched, exact in-place input/output aliasing works, and every output/state
  /trace/length write occurs only after validation, IO, budget and final cancel
  succeed. Budget reserves activations, 18,432 B small cache, KV staging and
  path metadata; caller/runtime ownership is reported separately.
- AVX2: `mmx_kernel_avx2_available_v05()` uses `__builtin_cpu_supports("avx2")`;
  `mmx_kernel_avx2_selected_v05()` is false only when `MMX_FORCE_SCALAR=1`.
  The hook in `make_row_kernel`/`make_batch_row_kernel` runs after existing
  validation, so unsupported types still fail closed. `Avx2RowKernel`
  (`target("avx2,no-fma")`, no F16C/FMA dependency, double accumulation) handles
  F32/Q4_0/Q4_1 streamed tiles, row ranges and 1–16 positions; scalar kernels
  remain the fallback. Size is checked against `kKernelWorkspaceReserve`.
- Pipeline (`mmx_pipeline_v05_run`): validates three recurrent blocks (indices
  0/1/2, equal positions), block 3 (index 3, same positions, cache constraints)
  and disjoint outputs before work; stages hidden, six final states and final
  KV in budgeted buffers; runs chain then block 3; polls cancel; commits all
  outputs and length together. Failure/cancel/budget/IO leaves caller outputs
  untouched.
- Verification: Release CTest has 7 entries / 59 test cases (v02 4, v03 17,
  v04 15, v05 kernels 3, recurrent 8, attention 8, pipeline 4). All pass in
  Release with AVX2 default, with `MMX_FORCE_SCALAR=1`, and in Debug
  ASan+UBSan (`-fsanitize=address,undefined -fno-omit-frame-pointer -g`) with
  zero sanitizer log lines. Independent double oracles are test-only and link
  neither engine code nor ggml; measured max absolute deviations are ≤1.907e-06
  (block 3) and ≤9.537e-07 (recurrent/trace/integrated). Full log:
  `results/v05-tests.log`.
- Benchmarks/memory: `scripts/run_v05_bench.py` runs fresh subprocesses for
  pipeline, chain and block-3 cases (warm and advisory cold-ish, plus forced
  scalar controls), checks `MemAvailable >= 1 GiB` per child and records
  managed budget peaks, process RSS and a nested 128M/swap-0 cgroup run.
  `scripts/bench_kernels_v05.py` measures repeated synthetic scalar vs auto
  trials. Results are fixed-position per-call latencies, **not full-model
  inference and not tokens/s**. At P=4, 2w/2b/1MiB warm, pipeline median
  480.53 ms (forced scalar 787.54 ms), managed peak 13,174,987 B, process RSS
  median 61,888 KiB, cgroup 128M run rc=0 with swap peak 0; details and
  caveats are in `results/v05-integration-report.md`,
  `results/v05-benchmarks.json`, `results/v05-memory-report.json` and
  `results/agent-{a,b,c}-report.md`.
- Limitations: fixed local Qwen3.5 2B blocks 0–3 only, P ≤ 16, small tested
  KV prefixes; no tokenizer/sampling/LM head/cache eviction/full-context
  claim. Managed budget excludes Python/interpreter/page cache/thread
  stacks/caller buffers; cold-ish `fadvise(DONTNEED)` is advisory; cancellation
  is cooperative between syscalls. Heavy work must stay serialized through
  `scripts/v05-safe-run.sh`; v0.5 main-tree changes are uncommitted.

## v0.4 — first native Qwen3.5 model block

Added `src/block.cpp` (real block-0 executor), `src/c_api_v04.cpp` (exception-safe
C ABI wrappers), `tests/oracle_v04.cpp` (independent test-only double-precision
oracle library, linked to neither the engine nor ggml), `tests/test_v04.py`
and `scripts/run_v04_bench.py`; extended `include/mmx_tensor.h` and
`include/mmx_engine.hpp` while preserving every v0.2/v0.3 signature; extended
`CMakeLists.txt` with the `v04-correctness` CTest. `results/v04-architecture.md`
is the implementation contract; checked against local llama.cpp/ggml sources
and the real GGUF metadata.

- Block 0 is the recurrent/linear-attention layer for `qwen35`
  (`full_attention_interval=4`): RMSNorm → `attn_qkv`/`attn_gate`/`ssm_beta`/
  `ssm_alpha` projections → beta/softplus gate → causal depthwise conv width 4
  + SiLU → split → per-head L2 norm → gated delta net recurrence → gated
  RMSNorm → `ssm_out` → residual add → post-attention RMSNorm → SwiGLU FFN
  (`ffn_gate`, `ffn_up`, `ffn_down` Q4_1) → residual add. Complete ordering and
  exact state layouts are in `results/v04-architecture.md`.
- `mmx_stream_matvec_batch` projects 1–16 token positions in one weight pass
  with the native F32/Q4_0/Q4_1 kernels and TileStream carry across tile
  boundaries. Q4_1 is now native (32 elements / 20 bytes, `q*d + m`); v0.3
  legacy single-position matvec still accepts only F32/Q4_0.
- `src/block.cpp` loads the 115,328 byte small F32 weight set through
  TileStream into a runtime-owned cache, streams the eight large matrices
  (33,853,440 bytes) through batch matvecs, keeps activations/state in working
  copies, and commits outputs/states only after every phase succeeds. It never
  dequantizes a full matrix into RAM.
- `MemoryBudget` v0.4 uses nine categories (`staging`, `reader_workspace`,
  `cache`, `scheduler_metadata`, `kernel_workspace`, `activations`,
  `recurrent_conv_state`, `attention_kv`, `hidden_io`). Legacy five-category
  C ABI remains available. Caller-owned input/output/state/trace buffers are
  reported separately and excluded from managed accounting.
- Ownership boundary: all block math, state updates, GGUF descriptor use,
  streaming, budgeting and C++ runtime are MicroMaxxer-owned. llama.cpp/ggml
  were read only as architecture reference; the test oracle is standalone
  double-precision C++ reading GGUF rows directly. No llama.cpp inference is
  run by the block runtime, tests, or benchmark; no model files are modified.
- Validation: `tests/test_v04.py` covers v0.4 kernel registry/Q4_1, 9-category
  budget, batch matvec tile/worker/buffer determinism, cancellation, fault
  injection/cleanup, real GGUF block intermediates/final outputs vs oracle,
  incremental state chaining, determinism, budget enforcement, schema errors
  and repeated-run fd/thread leaks. Release and ASan/UBSan runs are logged in
  `results/v04-tests.log` and summarized in `results/v04-report.md`.
- Benchmark: `scripts/run_v04_bench.py` measures one real block-0 execution in
  fresh subprocesses across tile/worker/buffer/cache configurations with
  advisory `fadvise(DONTNEED)` cold-ish vs warm cache, reporting wall/phase/
  I/O/kernel times, weight bytes, throughput, managed peaks, process RSS,
  sampled `MemAvailable`, cgroup memory cap with swap disabled, and rejections.
  It checks at least 1 GiB `MemAvailable` before every child and aborts safely
  if desktop headroom is insufficient. Results are never tokens/s for a full
  model.
- Limitations: block 0 only (no full-attention block, no KV cache, no token
  generation, no LM head); managed budget does not bound Python/process/page
  cache; cancellation is cooperative between syscalls; advisory cold-ish mode
  is not proof of a cold cache. See `results/v04-report.md`.

## v0.3 — unified adaptive tensor streaming

Added native sources `src/budget.cpp`, `src/kernels.cpp`, `src/stream.cpp`, `src/matvec.cpp`, `src/c_api_v03.cpp`; public headers `include/mmx_engine.hpp` and extended `include/mmx_tensor.h`; tests `tests/test_v03.py`; benchmark `scripts/run_v03_bench.py`. `src/main.cpp` (v0.1) and `src/tensor.cpp` (v0.2) are unchanged.

- `TileStream` (`mmx_stream_*`) streams a tensor byte range through 1–2 staging slots using a POSIX `pread` producer thread, deterministic tile order, leases, backpressure, cancellation and RAII fd/budget cleanup.
- `MemoryBudget` (`mmx_budget_*`) accounts staging, reader workspace, cache, scheduler metadata and kernel workspace against per-category and total limits.
- Native incremental kernels (`src/kernels.cpp`) consume streamed bytes directly for F32 and Q4_0, including rows split across tile boundaries. Other formats return `MMX_E_UNSUPPORTED` and are never routed through ggml.
- `mmx_stream_matvec` splits a row-aligned range across 1–2 workers with per-worker streams, shared budget, deterministic outputs and failure cancellation.
- Test-only fault hooks `mmx_fault_set_io`, `mmx_fault_set_thread_fail` and `mmx_fault_reset` are process-global and never used by production paths.
- Ownership boundary: MicroMaxxer owns stream, budget, kernels, executor, C ABI and tests. The local ggml library is used only as a test numerical oracle (marked `[THIRD-PARTY REFERENCE]`); llama.cpp inference was not used in v0.3.
- Validation: Release CTest runs v0.2 and v0.3 suites; optional ASan/UBSan Debug build run with `-fsanitize=address,undefined -fno-omit-frame-pointer -g` (see `results/v03-report.md` and `results/v03-tests.log`).
- Limitations: no full inference, no GPU/Blood backend; cancellation is cooperative between `pread` syscalls; managed budget does not bound total process RSS/page cache/Python/caller-owned buffers; advisory `fadvise(DONTNEED)` "cold-ish" benchmark mode is not proof of a cold cache. Full measurements and caveats are in `results/v03-report.md`, `results/v03-benchmarks.json` and `results/v03-memory-report.json`.

## v0.2 baseline development

The v0.1 C++ producer/consumer executable remains intact. It distributes independent synthetic blocks; it is not a transformer runtime. The new C++ TensorReader is synchronous and bounded, suitable for calling from a reserved v0.1 producer slot. Tensor execution has not yet been wired into that scheduler: dependencies between transformer tensors require a graph-aware scheduler first.

Build: `cmake -S . -B build-codex -DCMAKE_BUILD_TYPE=Release && cmake --build build-codex -j2`. Test: `ctest --test-dir build-codex --output-on-failure`.

`build-codex/mmx-gguf-inspect MODEL.gguf` prints JSON descriptors without mapping weights. Python parser supports little-endian GGUF v2/v3, scalar metadata and flat arrays (summarized without retaining tokenizer arrays). Caps: 64 MiB serialized metadata, 1 MiB string, 20,000 tensors, 10,000 keys, 2 million array entries. Unknown tensor formats fail closed. It verifies shape, alignment, overflow-sized dimensions, overlap and file bounds. This validates structure, not whole-file integrity or model semantics. TensorReader uses O_RDONLY, pread, EINTR/short-read handling, RAII descriptors and cooperative cancellation between syscalls. Blocking pread cannot be interrupted by the cancellation flag alone. Callers must keep handles and buffers alive.

Native operations: F32 and Q4_0 scalar decode/matvec. Optional Python adapter calls locally installed ggml scalar decoders for Q4_1/Q6_K and the discovered 9B formats; these are third-party implementations, not MicroMaxxer kernels. Workspace checks precede allocation; streaming output must not be accumulated without a caller budget. No AVX2 optimization until correctness coverage is expanded. Model-wide inference belongs to llama.cpp. mmap is OS demand paging, not MicroMaxxer tensor scheduling or a hard resident-weight budget.

C interface in include/mmx_tensor.h is language-neutral groundwork for a future Blood FFI. No Blood APIs or integration are claimed. Future governor supplies budget; storage supplies reader handles; scheduler owns ordering/cancellation; cache must explicitly account for retained buffers; orchestration owns activation/KV/model lifetimes. Current parser/control prototype uses Python; hot storage/scalar code is C++.

References checked: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md ; local ~/Projects/llama.cpp/ggml/src/ggml-quants.c and ggml/include/ggml.h. Numerical reference library: ~/opt/local-9b/runtime/llama-b13759/libggml-base.so.1.3.0. Reference test currently requires that local library. No external implementation copied wholesale.

## Reproduce the bounded backend probe
First stop any existing model backend explicitly. On this host, with at least 2000 MiB available:

```bash
systemd-run --user --wait --pipe --unit=mmx-v02-probe \
  -p MemoryMax=1536M -p MemorySwapMax=0 -p Nice=10 -p RuntimeMaxSec=200 \
  python "$PWD/scripts/inference-probe.py"
```

This host-specific probe overwrites its inference telemetry files; archive them before another run. It refuses an unrestricted cgroup. It uses the existing 2B file only. No 9B launch path is provided. Real-tensor validation: `python scripts/validate-real-tensors.py`. It reads one complete small tensor and selected rows, never complete model weights.
