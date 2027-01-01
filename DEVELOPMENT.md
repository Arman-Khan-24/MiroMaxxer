# MicroMaxxer development

## v0.8 — native compressed KV backends and shared cross-layer prototype

Added `include/mmx_kv_cache.h`, `include/mmx_attention_v08.h`,
`include/mmx_session_v08.h`, `include/mmx_resource_v08.h`,
`src/kv_cache_internal.hpp`, `src/kv_cache.cpp`,
`src/kv_codec_runtime.cpp`, `src/kv_codec_train.cpp`,
`src/layer_attention_v08.cpp`, `tests/v08_common.py`,
`tests/test_kv_cache_v08.py`, `tests/test_session_v08.py`,
`tests/test_shared_codec_v08.py`, `scripts/train_codec_v08.py`,
`scripts/bench_v08.py`, and `docs/v08-resource-architecture.md`; extended
`src/session_v06.cpp` and `CMakeLists.txt`. The exact v0.2–v0.7 APIs, tests,
defaults, and thresholds are unchanged.

Status classification for this milestone:

- **Implemented and validated:** `mmx_kv_cache` EXACT, INT8 and experimental
  INT4 backends; transactional session integration; rollback/reset/cancel and
  budget accounting; synthetic, real-model and sanitizer tests listed below.
- **Experimental (isolated):** INT4 accuracy/performance and the shared
  cross-layer codec (`SHARED`); they are selectable but not default and do
  not replace EXACT or block INT8/INT4 validation. The shared codec is a
  simplified KVBits-inspired `mse` prototype, not full parity.
- **Interface declarations only:** future tier callbacks (`mmx_kv_tier_ops`,
  `mmx_kv_tier_block`, `mmx_memory_tier`), scheduler operations
  (`mmx_resource_scheduler_ops`, `mmx_resource_request`), and the
  WeightResidencyManager / KVMemoryManager cold tier /
  RecurrentStateManager / ResourceScheduler concepts in
  `include/mmx_resource_v08.h` and `docs/v08-resource-architecture.md`.
- **Future proposals (not implemented):** Magnitude-style weight/expert
  manager, HorizonKV-style cold disk KV tier, cross-manager scheduler,
  Blood control plane, sparse/MoE, and weight training. v0.8 implements no
  cold tier, scheduler, or weight-expert residency manager.

- **Cache abstraction:** `mmx_kv_cache` supports `EXACT`, `INT8`, `INT4`
  (group-32 or per-head) and an isolated `SHARED` cross-layer backend. It
  provides create/destroy, reset, rollback, transactional `begin_tx`/
  `commit_tx`/`rollback_tx`, incremental `append`, `attention`, inspection,
  and codec training. All persistent, metadata, and scratch allocations are
  held against `MemoryBudget` (`kAttentionKv`, `kSchedulerMetadata`, `kCache`);
  destroy returns the budget to its prior total. The exact v0.6 session path
  (`mmx_session_v06_create`) still uses its legacy float KV buffer; v0.8
  sessions use the abstraction via `mmx_session_v08_create`.
- **Exact and INT8:** exact uses 24,576 B/token. INT8 stores one INT8 code per
  K/V element plus per-head `float` scales: 6,240 B/token (6,144 B codes +
  96 B scales) with no full-precision history copy. Append quantizes
  incrementally; attention scores and value aggregation run directly over
  INT8 storage. AVX2 int8→f32 dot/axpy helpers are selected when available and
  fall back to scalar under `MMX_FORCE_SCALAR=1`.
- **Experimental INT4:** symmetric signed 4-bit codes in nibble pairs with
  per-group `float` scales. Group-32 uses 3,840 B/token (3,072 B codes +
  768 B scales); per-head (`int4_group=256`) uses 3,168 B/token (3,072 B
  codes + 96 B scales). Attention decodes codes on the fly with group scales;
  no reconstructed full-precision history is retained. The backend is
  isolated so INT8 remains the validated compressed option.
- **Shared cross-layer codec (KVBits-style, simplified “mse” variant):**
  native C++ runtime and trainer with no CUDA/ggml dependency. One shared INT4
  token code of `m` variables is used across all 6 attention layers’ K and V
  (`D=6144`). The codec stores RoPE pre-rotation key means, per-block RMS
  scales, decoder `W,c`, and seed map `Gk` (magic `MMXKVBC1`); token code bytes
  are `m/2` B/token. Defaults keep exact sinks (4) and an exact recent window
  (16) in RAM, while older history is scored and its values aggregated
  directly in code space without BF16/F32 historical reconstruction. Training
  freezes model weights and fits only codec parameters from captured K/V
  (PCA subspace initialization, alternating greedy code refinement and
  least-squares decoder refit, deployed seed + greedy sweeps). `m=64` gives
  32 code bytes/token plus fixed exact-window/sink/undo working buffers and a
  ~1.7 MB codec file; reported `bytes_per_token` is amortized data bytes
  including those fixed buffers, not a flat claim for every context.
- **Transactional session integration:** evaluation checks cache length,
  begins a cache transaction, runs all 24 blocks through the selected cache
  backend, appends each chunk, and commits only after logits and final cancel
  checks succeed. Failures/cancellation roll back cache and recurrent state;
  shared caches restore exact window rows from an undo buffer. Context reset,
  session rollback (replay from stored token history after reset),
  multi-turn continuation, capture/training, and buffer cleanup return the
  budget to its prior total. `mmx_session_v08_rollback` replays prefix tokens
  through the selected backend, so shared encoding is exactly re-derived.
- **Resource architecture extension contracts:** `include/mmx_resource_v08.h`
  defines compile-time tier block (`mmx_kv_tier_block`, `mmx_kv_tier_ops`) and
  scheduler (`mmx_resource_request`, `mmx_resource_scheduler_ops`) contracts
  for a future cold KV tier and cross-manager scheduler. v0.8 does not
  register or implement these managers. `docs/v08-resource-architecture.md`
  records the four planned subsystems, licensing/attribution review, and the
  context-128 bottleneck decision gate.
- **Synthetic validation:** 8/8 backend tests pass in Release AVX2 (8 tests,
  2.48 s), forced scalar (2.78 s), Debug ASan+UBSan (6.51 s), UBSan-only
  (4.58 s), and TSan (10.50 s), with zero sanitizer diagnostics on the final
  build (`results/v08-synthetic-*-final.log`). Cases cover
  bytes/token, config/budget accounting, independent double-precision exact
  attention oracle, INT8 scalar/AVX2 agreement and declared error bounds,
  INT4 group/per-head layouts, transactional cancel/rollback for every
  backend, shared codec training/rollback, and all-exact window parity.
- **Real-model validation:** under `scripts/v06-safe-run.sh` at 1.25 GiB
  (`MemoryMax=1280M`, swap disabled), the real 2B-model tests passed:
  - `tests/test_session_v08.py`: final build 3/3 OK in 262.93 s Release
    AVX2 and 225.31 s forced scalar (earlier run 219.47 s / 116.68 s;
    cgroup peak 1.2 GB, swap 0; logs `results/v08-session-real-scalar-final.log`,
    `results/v08-ctest-entries-final.log`). Exact cache vs v0.6:
    `max_abs=0.0`, `rel_rms=0.0`, greedy identical. Continuation logits vs
    exact: INT8 `max_abs=0.07897`, `rel_rms=0.007800` (limits 0.25 / 0.02);
    INT4 group-32 `max_abs=0.42459`, `rel_rms=0.036267` (limits 0.75 / 0.08);
    forced scalar values match to 1e-6. The 5-token prefill is scored from the
    in-chunk exact rows, so its logits match exact (`0.0`); compressed drift
    appears on the next token when quantized history is read. Rollback,
    cancellation, reset and budget restoration pass for every backend.
  - `tests/test_shared_codec_v08.py`: final build 1/1 OK in 97.74 s Release
    AVX2, 118.80 s scalar and 294.65 s Release ASan+UBSan with zero
    sanitizer diagnostics (earlier run 50.87 s / 59.06 s / 367.62 s; logs
    `results/v08-shared-real-*-final.log`).
    28 captured tokens, `m=64`, `levels=16`: codec 1,642,584 B, relative
    reconstruction error `5.20e-5` vs baseline 1.028; continuation logits
    `rel_rms=0.002593`, `max_abs=0.02825` (limits 0.35 / 6.0), greedy token 13
    matched exact. Cache at capacity 32: data 123,904 B, metadata 1,643,290 B
    (including codec), scratch 5,504 B, amortized 3,872 B/token.
  - Codec artifact: `results/v08_codec_m64.bin` (36 tokens, `m=64`,
    `levels=16`, `iters=2`, `seed=7`), 1,626,208 B, SHA-256
    `ae511c1a1befc5d7d0162a6cfd6a9decf874df16082ed615fca0e89eef67ac67`;
    relative reconstruction error `8.05e-5` vs baseline 1.0143.
- **Real-model micro benchmark** (`scripts/bench_v08.py --mode micro`, final
  build, 7.9 s, cap 768M, contexts 128/512/1024/4096; synthetic K/V template,
  one query at the last position over all history, six attention layers
  summed; `results/v08-micro-final.json`):

  | Kind | B/token | Fill ms (128→4096) | Attention ms (128→4096) | Attn rel err @128 |
  |---|---:|---|---|---:|
  | EXACT | 24,576 | 0.71 / 3.59 / 6.88 / 29.12 | 4.62 / 27.84 / 57.03 / 675.26 | 0 |
  | INT8 | 6,240 | 3.14 / 15.12 / 26.80 / 113.38 | 1.71 / 4.94 / 10.08 / 46.75 | 0.00739 |
  | INT4 g32 | 3,840 | 3.19 / 12.87 / 27.04 / 108.78 | 9.24 / 36.17 / 71.43 / 290.13 | 0.10264 |
  | SHARED | 32 code B/tok + fixed | 28.64 / 91.45 / 178.24 / 717.88 | 7.39 / 25.94 / 49.37 / 199.02 | n/a (codec OOD on synthetic) |

  An earlier run (`results/v08-micro.json`, 10.8 s) recorded identical memory
  bytes and errors with slower timings (e.g. EXACT attention 8.62 / 42.91 /
  125.46 / 1,066.97 ms).

  At context 128, 512, 1,024 and 4,096 the shared cache's `data_bytes` are
  888,832 / 901,120 / 917,504 / 1,015,808 B (32 B/token codes + 884,736 B
  fixed exact window/sink/undo rows), metadata 1,643,528 B, persistent
  total 2.53 / 2.54 / 2.56 / 2.66 MB, amortized `bytes_per_token` 6,944 /
  1,760 / 896 / 248 (NOT a flat 2 KB/token claim). The micro `rel err` is
  computed on synthetic Gaussian K/V; the shared codec is fitted to real
  activations, so its synthetic error is out of distribution and omitted.
- **Real-model autoregressive benchmark** (`scripts/bench_v08.py --mode e2e
  --gen-tokens 8`, prompt `The capital of France is`, 1.25 GiB safe-run,
  after four page-cache conditioning passes so all four runs read 0 B
  physically from disk; all backends generate the same 8 tokens
  `[11751, 13, 198, 760, 6511, 314, 9338, 369]`):
  - EXACT: prefill 3.613 s, decode 2,135.4 ms/token, 0.468 tok/s; cache
    1,573,536 B persistent; budget peak 50,243,126 B; RSS 76,738,560 B;
    cgroup peak 1,264,033,792 B.
  - INT8: prefill 3.486 s, decode 2,081.6 ms/token, 0.480 tok/s; cache
    400,032 B; budget peak 50,243,126 B; RSS 76,267,520 B.
  - INT4 g32: prefill 3.393 s, decode 2,115.4 ms/token, 0.473 tok/s; cache
    246,432 B; budget peak 50,243,126 B; RSS 76,267,520 B.
  - SHARED: prefill 3.442 s, decode 2,070.3 ms/token, 0.483 tok/s; cache
    2,530,312 B persistent (data 886,784 + metadata 1,643,528 + scratch
    5,632); budget peak 51,205,278 B; RSS 77,729,792 B; cgroup peak
    1,266,712,576 B.
  - Stage 0.2 v0.7 reference at the same 1.25 GiB operating point was
    2.21–2.23 s/token (~0.45 tok/s), prefill 3.53–3.57 s. v0.8 runs are in
    the same band; no inference speedup from compression is claimed. The
    first, incompletely conditioned e2e run had disk reads for EXACT
    (844 MB, 0.286 tok/s) and SHARED (187 MB, 0.327 tok/s) with identical
    tokens, illustrating page-cache sensitivity on the 4 GiB laptop.
  - Conditioning requires the host to keep the 1.2 GB model's clean page
    cache resident in the benchmark cgroup for four short passes. Later
    attempts under host memory pressure (zram swapping, browser renderers)
    did not converge and the benchmark now raises `RuntimeError` before
    writing results; `scripts/v06-safe-run.sh` gained optional
    `MMX_TEST_MEMORY_LOW`/`MMX_TEST_MEMORY_MIN` pass-through, but child
    protection is capped by the zero-protection parent slices, so it did not
    help on this host without root-level cgroup changes. A final-build retry
    likewise aborted after 12 non-converged passes (reads stayed at
    0.39–1.22 GB/pass; `results/v08-e2e-final.log`). Warm e2e numbers above
    remain those of the recorded `results/v08-e2e.json` run.
- **v0.8 verification matrix:** `tests/test_kv_cache_v08.py` 8/8 passed in
  Release AVX2 (2.5–3 s), forced scalar (2.66 s), Debug ASan+UBSan (9.21 s),
  UBSan-only (5.27 s), TSan (14.68 s), zero sanitizer diagnostics. Real-model
  tests passed in Release AVX2 and forced scalar, and the real shared-codec
  test passed under Release ASan+UBSan. On the final build, Release CTest
  entries 16–18 (`ctest -R v08`, `results/v08-ctest-entries-final.log`)
  passed 3/3 in 363.38 s (kv 2.48 s, session 262.93 s, shared 97.74 s;
  an earlier build's run took 521.48 s) under the 1.25 GiB safe-run gate.
  Logs and JSON are under `results/v08-*`.
- **Limitations:** the shared codec is a small CPU feasibility prototype
  (`mse`-style objective, no query/`W_O` weighting, fitted on captured K/V
  tokens, not full KVBits parity); all compressed histories remain resident
  in RAM; no cold tier/disk block store, expert scheduler, weight residency
  manager, or resource scheduler implementation exists yet; no inference
  speedup from memory compression alone is claimed; the implementation is
  optimized for the fixed 4 GB i5-5200U host and does not assume NVMe, CUDA,
  or Metal.

## v0.7 — native tokenizer, generation, full-graph verification, storage telemetry

Added `include/mmx_tokenizer_v07.h`, `src/tokenizer_v07.cpp`,
`scripts/gen_unicode_v07.py`, generated `include/mmx_unicode_v07.hpp`,
`include/mmx_eval_v07.h`, `include/mmx_generate_v07.h`,
`src/generate_v07.cpp`, `tests/ref_tokenizer_v07.py`,
`tests/test_tokenizer_v07.py`, `tests/test_generate_v07.py`,
`tests/test_fullgraph_v07.py`, `scripts/run_v07_memory_bench.py`; extended
`src/session_v06.cpp`, `src/stream.cpp`, `include/mmx_engine.hpp`, and
`CMakeLists.txt`. All v0.2–v0.6 APIs, tests, and defaults are preserved.

- **Tokenizer (Task 2):** native GPT-2 byte-level BPE driven by the actual GGUF
  metadata arrays (vocab 248,320; merges 247,587; 33 special tokens; `gpt2`
  model, `qwen35` pre-tokenizer; EOS 248046 `<|im_end|>`, pad 248044
  `<|endoftext|>`, no BOS). Implements the byte→Unicode alphabet, Unicode
  category/White_Space tables matching Python `unicodedata`, greedy
  minimum-rank merges with open-addressed lookup, atomic special-token
  matching, and UTF-8 safe incremental decode (incomplete trailing codepoint
  withheld; `DECODE_RAW` lossless). Tokenizer tables are reserved under
  `kSchedulerMetadata` within 16 MiB. Tested against an independent pure-Python
  reference (`tests/ref_tokenizer_v07.py`); 9/9 tests passed in 9.46 s, peak
  151.1 MiB, swap 0. Real vectors: `Hello` → `[9419]`, `Hello, world!\n` →
  `[9419, 11, 1814, 0, 198]`, `The capital of France is` →
  `[760, 6511, 314, 9338, 369]`.
- **Eval workspace and generator (Task 3):** `mmx_eval_v07_workspace` reserves
  shadow recurrent state (20,201,472 B), hidden ping-pong, and logits once;
  `mmx_session_v07_eval` accepts optional caller logits and/or an in-place
  `logits_view`. Legacy `mmx_session_v06_eval` semantics/tolerances unchanged.
  Sampler supports greedy, temperature, top-K, top-P, and repetition penalty
  with SplitMix64, preallocated arrays, and greedy lowest-ID tie-break.
  Generator owns workspace + sampler + history; resets the session, prefills
  the prompt, samples, checks EOS/stop-id/max/context/cancel, and commits every
  emitted token through the session; terminal EOS/stop token is excluded from
  `out_tokens`; failures leave prior state untouched. Native greedy run:
  prompt `The capital of France is` → tokens `[11751, 13]` → output
  ` Paris.` (prefill 19.12 s, per-token loop 34.85 s for 2 tokens, 5 prompt + 2
  generated evaluated; workspace logits match legacy path within `1e-5`).
  Five generation tests cover sampler modes/budget, validation/lifecycle,
  mock-tokenizer callback interface, workspace parity + native greedy,
  EOS/stop-id/context-full and cancellation.
- **Full-graph verification (Task 1):** `tests/test_fullgraph_v07.py` verifies
  all 248,320 logits against an independent incremental double-precision
  oracle for 1/2/4/8/16-token prefills, persistent 1+1+2+4+8 continuation,
  chunked (16/8/4) vs sequential, reset/determinism, IO/EOF/cancel rollback at
  first/mid/late reads, retry, and AVX2 vs forced scalar. Release run 5/5
  passed in 791.55 s: worst oracle abs diff `4.53e-06` (1 token, index 89936);
  chunked vs sequential `0.0`; forced scalar vs AVX2 `0.0`; all rollback cases
  left length, budget, and 248,320 caller sentinels untouched. Report:
  `results/v07-task1-verification.md` + JSON/log.
- **Streaming storage hooks (Task 4):** `TileStream::open` reads
  `MMX_V06_FADVISE` (`none` default, `sequential`, `willneed`, `noreuse`,
  `dontneed_after`) and applies `posix_fadvise` per tensor range; no API/ABI
  change and default behavior identical. `scripts/run_v07_memory_bench.py`
  runs isolated child processes per configuration and records engine budget,
  RSS/RssAnon/RssFile, cgroup memory/events/swap, model page-cache residency
  (mincore before/conditioned/after), `/proc/self/io` bytes, major/minor
  faults, context switches, PSI memory pressure, swap/zram counters, IO wait
  vs compute, and cache-hit estimates across cold-ish/warm, fadvise modes,
  tile sizes, workers, and buffers. Audit: weights stay file-backed read-only
  through bounded `pread`; active recurrent layer holds one extra 1,122,304 B
  working state copy plus eval shadow, making the 41,525,248 B recurrent-state
  peak at 2 tokens (18 persistent + 18 shadow + 1 working layer); tied Q6_K LM
  head re-streams `token_embd.weight` (417,177,600 B); F32 expansion would be
  2,034,237,440 B and a retained Q6_K copy 417 MB, both rejected.
- **Memory/storage matrix results (Task 4):** Release run under `MemoryMax=768M`,
  `MemorySwapMax=0` completed 16 configurations in 370.74 s with identical logits
  (SHA-256 `b2fac519…`, argmax `[220]`) and every budget returning to 0 B.
  Cache-dropped cold evals read 1,199–1,276 MB physically and took 20.0–27.8 s;
  warm kept-cache default repeats read 574–598 MB (≈50–52% page-cache hits) and
  took **10.8–11.5 s**. Engine budget peak stayed 47.4–63.1 MB and RSS 71.7–86.8
  MiB across all configs; scope cgroup peak reached the 768 MiB cap (805 MB) only
  because model page cache is charged to the scope, and the scope swap stayed 0
  (host zram0 swap/PSI/vmstat deltas are host-wide). `posix_fadvise` hints gave no
  consistent gain; `dontneed_after` evicted cache to 60 MB after the run and
  forced 1,370 MB reads. Workers/buffers/tile sweep traded 47.4→63.1 MB budget
  and 72→87 MiB RSS with no wall-time win; 2 workers × 2 buffers × 1 MiB tile
  remains the default. Report: `results/v07-memory-report.md` + JSON/per-run logs.
- **Validation:** Release CTest entries 1–14 passed 14/14 in 619.02 s
  (`results/v07-release-suite.log`); v0.7 full-graph 5/5 in 791.55 s
  (`results/v07-task1-test.log`). Debug ASan+UBSan (`build-v06-asan`
  rebuilt after the stream/engine changes) passed group A entries 1–8
  (8/8, 406.86 s, `results/v07-asan-groupA.log`), group B entries 9–12
  (4/4, 1,286.64 s, `results/v07-asan-groupB.log`), and v0.7 entries 13–14
  (2/2, 992.96 s: tokenizer 26.77 s, generator 965.83 s,
  `results/v07-asan-v07.log`); zero AddressSanitizer/UBSan diagnostics.
  Full-graph (entry 15) was run in Release only; the ASan run time would
  exceed the 1,800 s safe-run limit.
- **Limitations:** still one validated Qwen3.5 2B Q4_0 layout; CPU-only
  seconds-per-token streaming; no CLI/chat UI; host swap is zram0 configured
  outside MicroMaxxer and never used as engine memory; no custom swap manager;
  no sparse/MoE/Blood integration yet.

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
