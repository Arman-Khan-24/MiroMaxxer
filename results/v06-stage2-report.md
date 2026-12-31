# MicroMaxxer v0.6 Stage 2 — Complete Native 24-Block Forward Execution Engine

**Date:** 2026-12-31 (local)
**Host:** Intel Core i5-5200U (2 cores / 4 threads, AVX2/FMA/F16C/BMI1/BMI2), 4 GB DDR3, Arch Linux x86_64
**Model (read-only, unmodified):** `/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf`
**Evidence:** `results/v06-fullgraph-tests.log`, `results/v06-fullgraph-benchmarks.json`
**Stages:** Stage 1 (committed `2216073`, Q6_K decode/tensor ops) reused unchanged; Stage 2 adds the full 24-block graph and session API. All Stage 2 work is uncommitted.

## 1. Scope and result

Stage 2 delivers a complete, native, bounded-memory forward pass for the local Qwen3.5 2B GGUF:

`token IDs -> Q6_K embedding row -> blocks 0..23 (18 recurrent + 6 attention) -> final RMSNorm -> tied Q6_K LM head -> 248,320 logits`

What is in scope and working:

- Metadata-driven model parser that validates the GGUF and builds a verified 24-block plan from the actual tensor table. It fails closed on wrong architecture, constants, tensor names, types, layout, or counts.
- Generic recurrent executor for all 18 recurrent blocks (`0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22`), 14 tensors per block, with per-block `ffn_down` format (Q4_1 in blocks 0–2, Q4_0 in the rest).
- Generic attention executor for all 6 attention blocks (`3,7,11,15,19,23`), 11 tensors per block, with independent per-layer K/V caches, causal masking, absolute RoPE positions, decode, and multi-position prefill.
- Persistent session state: 18 recurrent states (conv 73,728 B + DeltaNet 1,048,576 B each; total 20,201,472 B) and 6 KV caches (24,576 B per context token), through `MemoryBudget`, with configurable capacity, reset, and destroy.
- Final `output_norm.weight` F32 RMSNorm and tied `token_embd.weight` Q6_K LM head (streamed through Stage 1 ops; no duplicate weight copy, no F32 expansion).
- Transactional `mmx_session_v06_eval`: validation, memory reservation, shadow recurrent state, staged KV append, all 24 blocks, final norm, tied head, final cancel check, then atomic commit. Failure or cancellation leaves prior state, context length, and caller logits untouched; retry matches a clean session.
- Chunked prefill: arbitrary token sequences are processed in chunks of at most `prefill_chunk` (1..16, default 16), with RoPE using absolute positions and causal masking against the full cache.

Explicit exclusions (not added, by design): tokenizer/BPE encoding or decoding, sampling, token generation, MoE, BitNet/ternary, KV compression, GPU backend, blood control-plane integration, autonomous agents. No tokenizer is loaded and the model file is never written.

## 2. Source layout (all new unless noted)

| File | Role |
|---|---|
| `include/mmx_qwen35_math_v05.hpp` | Shared block math extracted from v0.5 (RMSNorm, RoPE, GQA, SwiGLU, DeltaNet helper) |
| `src/block.cpp` | Refactored to use the shared math header (v0.5 behavior preserved) |
| `include/mmx_v06_io.hpp` | Shared small-tensor streaming loader (`load_small_tensor_v06`, `SmallLoadStats`) |
| `include/mmx_model_v06.h`, `src/model_v06.cpp` | Model open/info/close, GGUF validation, 24-block plan builder |
| `include/mmx_recurrent_v06.h`, `src/layer_recurrent_v06.cpp` | 18-block recurrent layer executor |
| `include/mmx_attention_v06.h`, `src/layer_attention_v06.cpp` | 6-block attention layer executor with KV append semantics |
| `include/mmx_session_v06.h`, `src/session_v06.cpp` | Session create/reset/destroy/eval and `mmx_session_v06_last_profile` |
| `tests/oracle_v06.cpp` | Independent double-precision oracle for embedding row, final RMSNorm, tied LM head |
| `tests/v06_common.py` | ctypes ABI, budget helpers, layer wrappers, oracle full-graph path |
| `tests/test_model_v06.py` | 8 model-open/budget/fail-closed tests |
| `tests/test_recurrent_full_v06.py` | 8 recurrent tests (18 blocks, decode/prefill, traces, continuity, scalar parity, fault) |
| `tests/test_attention_full_v06.py` | 9 attention tests (6 blocks, cached context, trace, KV prefix, aliasing, cancel/fault) |
| `tests/test_session_v06.py` | 7 session tests (lifecycle, validation, rollback, oracle logits, reset, prefill/chunk equivalence) |
| `scripts/run_v06_fullgraph_bench.py` | Single-run controlled full-graph benchmark + JSON emitter |

`CMakeLists.txt`: added the Stage 2 sources, the `mmx-oracle-v06` shared target, and four new CTest entries; Stage 1's 8 entries remain registered. Total 12 CTest entries.

## 3. Model validation and plan

`mmx_model_v06_open` rejects, before allocating anything or holding budget:

- bad magic, version other than 3, wrong tensor/metadata counts, truncated header or file, missing metadata;
- wrong `general.architecture` (`qwen35` required), wrong `tokenizer.ggml.model` (`gpt2` required), wrong vocab/merge counts (248,320 tokens/types, 247,587 merges, checked by walking string lengths only), bad metadata constants (block count 24, embedding length 2048, feed-forward 6144, 8 heads / 2 KV heads, key/value length 256, eps `1e-6f`, rope freq base `1e7f`, rope dim 64, rope sections `[11,11,10,0]`, full-attention interval 4, ssm conv kernel 4, state size 128, group count 16, time-step rank 16, inner size 2048);
- wrong tensor table: missing/extra/renamed tensors, wrong dims/types, misaligned or overlapping offsets, non-contiguous storage;
- exact storage total: 1,193,884,928 bytes (verified against the real file); `output_norm.weight` F32 `[2048]` (8,192 B) first, `token_embd.weight` Q6_K `[2048, 248320]` (417,177,600 B) second, no `output.weight`; tied head required.

Plan structure: per-block `mmx_qwen35_tensor_desc` arrays in canonical order (recurrent 14 entries, attention 11 entries), plus `token_embd.weight` and `output_norm.weight` descriptors. `mmx_model_v06_info_get` exposes counts: 24 blocks, 18 recurrent, 6 attention, 320 tensors, tied head true.

Test-only GGUF variants are built from the real header in `/tmp/opencode` and deleted immediately after each open attempt so tmpfs use stays bounded (~11 MB transient).

## 4. Execution contracts

### 4.1 Recurrent layer (`mmx_qwen35_recurrent_v06_run`)

- Accepts only the 18 recurrent block indices; rejects attention indices, out-of-range `n_positions` (0 or >16), wrong `ffn_down` format for the block (blocks 0–2 require Q4_1; others Q4_0), and bad/unaligned pointers.
- Reads 14 tensors per block (34 MB in blocks 0–2, 33.2 MB in others) through the shared streamed readers; holds kernel workspace, staging, and metadata through `MemoryBudget`; releases all holds on every exit path.
- Applies the layer math in float: input RMSNorm, Q/K/V path for the DeltaNet (conv + gate + decay), recurrent DeltaNet update, gated output, post-attention RMSNorm, SwiGLU FFN with per-block `ffn_down` format, residual. Numerical behavior matches the independent double oracle.
- Outputs: block output `[P,2048]`, updated conv state `3×6144 f32`, updated DeltaNet state `16×128×128 f32`. Outputs are written only after full validation and budget reservation; failures leave callers' buffers untouched (tested with sentinels).

### 4.2 Attention layer (`mmx_qwen35_attention_v06_run`)

- Accepts only the 6 attention indices; validates `cache_capacity`, `past_length`, input/output cache pointers, and disjointness rules.
- With `in.k_cache == out.k_cache` and `past_length > 0`, runs append-only in place: the existing prefix `[0, past_length)` is never written (verified byte-for-byte), new KV rows are written at `[past_length, past_length + P)`, and bytes beyond the new valid length are untouched (sentinel check).
- With distinct cache pointers, copies the valid prefix plus new rows into the output cache. `out_length` is set to `past_length + P`.
- RoPE uses absolute positions `past_length + i`; causal masking is against all `past_length + P` positions for each new token; GQA expands 2 KV heads to 8 query heads as in v0.5.
- Trace buffers (`scores`, `probabilities`, etc.) are written only when the trace pointer is supplied; they are sentinel-initialized in tests to prove no stray writes.

### 4.3 Session (`mmx_session_v06_*`)

- `create`: validates config (`prefill_chunk` 1..16, reserved flags 0, aligned cancel pointer), reserves `kSchedulerMetadata` 4,096 + path bytes and the persistent state through `MemoryBudget`:
  - recurrent states: 20,201,472 B;
  - KV caches: `capacity × 24,576` B (capacity 32 -> 786,432 B; capacity 128 -> 3,145,728 B).
  - Rejects capacity 0 or overflow with `MMX_E_INVALID`/`MMX_E_BUDGET` before any allocation; releases all holds on rejection.
- `reset`: zeroes all 18 recurrent states and 6 KV caches, sets `context_length = 0`; retains capacity and budget holds.
- `eval` flow, all fallible work before commit:
  1. Validate session, token array, count, capacity bound (`context_length + n_tokens <= capacity` or `MMX_E_RANGE`), logits pointer/capacity (if provided, capacity must be >= 248,320).
  2. Reserve eval transient budget: shadow recurrent copy 20,201,472 B, hidden ping-pong buffers (`2 × chunk × 2048 × 4` B), and logits scratch (993,280 B, only when `logits_out != NULL`).
  3. Copy persistent recurrent state into the shadow; process chunks of `min(prefill_chunk, remaining)`.
     - Per position: embedding row lookup (Q6_K, 1,680 B per token), then the 24 blocks in order, alternating recurrent blocks and attention blocks (attention `past_length = old_length + pos_done`, KV appended directly into the session cache; recurrent states updated only in the shadow).
  4. After the final chunk: final RMSNorm using streamed `output_norm.weight`; if logits requested, streamed tied Q6_K head (`248,320 × 2048`) into logits scratch.
  5. Final cancel check. If cancelled or any step failed: return the error, release all holds, set stats with `tokens_evaluated = 0`, `context_length_after = old_length`; do not touch caller logits (they remain the sentinel caller values in tests); session state and length unchanged. KV rows appended by a failed attempt lie at indices >= `old_length` and are overwritten on retry (no committed length exposed).
  6. Commit: copy shadow to persistent state, set `context_length += n_tokens`, copy logits scratch to `logits_out` if requested, fill stats and the profile.
- Cancellation: checked at chunk boundaries, per token, inside the stream prefetch loop (via `cancel_flag`), and before commit. Pre-cancelled flag returns `MMX_E_CANCELLED` immediately with no mutation. Mid-eval cancel (fault delay mode 5) aborts with state, length, and logits untouched; retry after clearing cancel matches a clean session.
- Stats: `wall_ns`, `tokenizer_ns` (always 0, no tokenizer), `io_ns`, `io_wait_ns`, `compute_ns`, `weights_bytes_read` (logical bytes), `tokens_evaluated`, `prefill_chunks`, `context_length_after`, `budget_peak_bytes`, `budget_rejected`, `workers`, `cancelled`. Profile extension: per-stage nanoseconds, bytes, and tiles (`embed`, 24 blocks, final norm, tied head, chunk/token counts).
- Allocations during eval are fixed and bounded; no per-token heap allocations.

### 4.4 Budget categories

| Index | Category | Use in Stage 2 |
|---|---|---|
| 0 | staging | tile double-buffers (weights + KV/activation IO through TileStream) |
| 1 | reader_workspace | reserved by v0.2–v0.5 readers |
| 2 | cache | small caches (logits/auxiliary) |
| 3 | scheduler_metadata | model hold 65,536 B; session hold 4,096 + path bytes; 512 B per live stream |
| 4 | kernel_workspace | 512 B per active worker kernel |
| 5 | activations | logits scratch 993,280 B + layer scratch |
| 6 | recurrent_conv_state | persistent 20,201,472 B + eval shadow 20,201,472 B |
| 7 | attention_kv | `capacity × 24,576` B |
| 8 | hidden_io | hidden ping-pong `2 × chunk × 2048 × 4` B |

Every hold is RAII and released on success, failure, cancel, session destroy, and model close.

## 5. Independent validation

No llama.cpp/ggml code is linked or executed; oracles are independent C++ double-precision implementations reading only the GGUF bytes:

- `tests/oracle_recurrent_v05.cpp`, `tests/oracle_attention_v05.cpp`: operator-level double oracles for recurrent and attention blocks (already used by v0.5, reused here for 24 different blocks and 18+6 index sets).
- `tests/oracle_v06.cpp`: `oracle_v06_embed_row` (Q6_K dequant in double), `oracle_v06_final_norm` (double RMSNorm with `1e-6f` eps), `oracle_v06_lm_head` (double Q6_K dot over all 248,320 rows).
- `tests/v06_common.py::oracle_full_logits`: independent full-graph path — oracle embedding, 24 block oracles with persistent oracle states (per-block conv/DeltaNet state for recurrent, per-block K/V cache for attention), oracle final norm, oracle tied LM head. Compares against the production `mmx_session_v06_eval` logits for the same token sequence.

Declared tolerances:

| Comparison | ATOL | RTOL |
|---|---|---|
| Production block vs double oracle (outputs, states, traces) | 3e-5 | 1e-3 |
| Forced scalar vs AVX2 parity | 1e-6 | 1e-5 |
| Full-model logits vs independent oracle | 1e-2 | 5e-3 |
| Production path equivalence (prefill vs chunked/sequential, reset) | 1e-4 | 1e-4 |

### 5.1 Test matrix (counts)

- `test_model_v06.py`: 8 tests — real GGUF open/info/budget hold; defaults and metadata; invalid params; unaligned/pre-cancelled cancel flags; budget rejection releases holds; fail-closed magic/version/counts; fail-closed metadata constants; fail-closed tensor table (types, rows, offsets, overlap, rename).
- `test_recurrent_full_v06.py`: 8 tests — all 18 blocks decode (P=1) vs oracle; all 18 blocks prefill (P=2) vs oracle; zero-state and Q4_1 blocks 0–2 at P=1/P=4; operator trace parity on blocks 0 and 22 at P=2; continuity (P=2 equals two sequential P=1 steps) on blocks 0 and 6; validation rejects wrong FFN format/block index/P bounds; forced-scalar parity on block 4; transactional failure + retry on block 5 + budget rejection.
- `test_attention_full_v06.py`: 9 tests — all 6 blocks decode vs oracle; all 6 blocks prefill P=2/P=4; cached context with past=2 (absolute positions) vs oracle; trace parity; KV prefix immutability + alias append-only + tail untouched; distinct-output copy writes full valid prefix; forced-scalar parity; cancel/fault leave outputs untouched (sentinels); validation rejects bad params, non-attention block index, bad cache capacity.
- `test_session_v06.py`: 7 tests — lifecycle/config/budget holds (capacity 32, `prefill_chunk=0` defaults to 16, exact per-category holds, reset/destroy releases, reject `flags=1` and `prefill_chunk=17`, null-pointer args); create budget rejection releases holds and counts rejections; invalid eval args leave session/logits/stats untouched; eval budget rejection is transactional (24 MiB category cap blocks the shadow state, logits sentinel untouched, `budget_rejected > 0`); failure + mid-eval cancel rollback, oracle full-model logits comparison, reset, retry equivalence; 4-token vs 2+2 chunked equivalence and null-logits path with exact byte accounting; 16+2 sequence vs 18-token chunk=4 (5 chunks) equivalence at capacity 32 and capacity-overflow rejection.

## 6. Workloads and path equivalence

`test_session_v06.py` exercises, against the real model and under the safe runner:

- Single-token eval (`[9707]`) compared to `oracle_full_logits` for the same token (tolerance 1e-2/5e-3). Measured worst absolute logit difference over all 248,320 logits: **4.53e-06** (at index 89,936: reference -2.041124, production -2.041120; relative 2.22e-06). Measured by `probe_worst` under the safe runner on the final Release binaries.
- 4-token prefill vs 2-token + 2-token sequential reuse of the same session (PREFILL_PATH 1e-4/1e-4), plus a no-logits eval that must skip the final norm and tied head bytes.
- 16 tokens (no logits) then 2 more tokens vs an 18-token sequence evaluated with `prefill_chunk=4` (5 chunks), compared at ATOL/RTOL 5e-4/5e-4; capacity overflow on the 18-token context is rejected with `MMX_E_RANGE` before mutation.
- Reset semantics: after reset, a session matches a fresh session exactly on the same token, and the prior context length resets to 0.
- Context length / capacity enforcement, validation-before-mutation, and failure/cancel rollback described above.

## 7. Performance — single controlled full-graph run

Command (via `scripts/v06-safe-run.sh`, `MMX_TEST_MEMORY_MAX=768M`, `MemorySwapMax=0`, `Nice=10`):

```
python3 scripts/run_v06_fullgraph_bench.py
```

Configuration: tokens `[9707, 11]` (2 positions), `capacity=128`, `workers=2`, `buffers=2`, default tile size, `prefill_chunk=16`, one full-model eval call. Regime: single run without dropping page cache; model file was 21.4% resident (63,059 / 294,153 pages) before and 54.6% resident (160,543 pages) after; no cache drop was performed. This run is the recorded artifact after the final matvec changes. Because the model pages faulted into the unit's page cache are charged to its cgroup, the cgroup reached its 768 MiB `MemoryMax` and the kernel reclaimed page cache during streaming (no OOM kill; rc=0). No tokens/second figure is claimed because Stage 2 has no generation loop.

| Stage | Wall | Logical bytes | Tiles |
|---|---:|---:|---:|
| Embedding (2 rows) | 13.9 ms | 3,360 | 2 |
| Recurrent blocks (18) | 9,441.2 ms | 599,641,344 | 900 |
| Attention blocks (6) | 4,174.1 ms | 177,057,792 | 252 |
| Final RMSNorm | 5.2 ms | 8,192 | 1 (streamed small load) |
| Tied LM head | 9,331.5 ms | 417,177,600 | 398 |
| **Sum of components** | **22,965.9 ms** | **1,193,888,288** | — |
| **Eval wall (`wall_ns`)** | **23,007.1 ms** | measured host wall 23,009.0 ms | |
| Eval io_ns / io_wait_ns | 36,428.6 / 34,912.4 ms (sum over 2 workers) | | |
| Eval compute_ns | 3,982.0 ms | | |

Logical bytes identity: embedding + 18 recurrent + 6 attention + final norm + tied head = **1,193,888,288** = `weights_bytes_read` (verified in the JSON `bytes_identity.matches=true`). This is 1,193,884,928 B of tensor storage plus one extra embedding row (1,680 B × 2 tokens), because the tied `token_embd.weight` is re-streamed by the head without caching or F32 expansion. `capacity` does not affect weight bytes; KV bytes are activation state, not weight reads.

Per-block wall times (ms) from the same run:

| Block | Kind | MS | Block | Kind | MS |
|---:|---|---:|---:|---|---:|
| 0 | recurrent (Q4_1 ffn) | 588.8 | 12 | recurrent | 385.5 |
| 1 | recurrent (Q4_1 ffn) | 596.0 | 13 | recurrent | 383.8 |
| 2 | recurrent (Q4_1 ffn) | 538.8 | 14 | recurrent | 484.3 |
| 3 | attention | 520.8 | 15 | attention | 614.7 |
| 4 | recurrent | 367.8 | 16 | recurrent | 315.2 |
| 5 | recurrent | 1,429.8 | 17 | recurrent | 520.5 |
| 6 | recurrent | 472.9 | 18 | recurrent | 488.4 |
| 7 | attention | 694.4 | 19 | attention | 685.3 |
| 8 | recurrent | 431.0 | 20 | recurrent | 294.6 |
| 9 | recurrent | 340.5 | 21 | recurrent | 563.5 |
| 10 | recurrent | 503.2 | 22 | recurrent | 736.7 |
| 11 | attention | 1,329.4 | 23 | attention | 329.6 |

Per-block numbers are wall clock inside the eval call and include their own streamed IO waits; on this single-HDD 4 GB machine the spread (recurrent 295–1,430 ms, attention 330–1,329 ms) tracks page-cache residency and background cache reclaim under the 768 MiB cgroup cap, not just compute. The tied LM head (417 MB over 398 tiles) dominates at 9.33 s because every weight tile had to be streamed again after the 24 blocks. Logical tile counts are deterministic across runs (recurrent 50/block, attention 42/block, head 398).

### 7.1 Memory observed (same run)

| Metric | Value |
|---|---:|
| Evaluator `MemoryBudget` limit / peak | 268,435,456 B / **50,528,278 B** (48.2 MiB) |
| Budget peak — recurrent state (persistent + shadow) | 41,525,248 B |
| Budget peak — attention KV (capacity 128) | 3,153,920 B |
| Budget peak — staging (2 workers × buffers) | 4,194,304 B |
| Budget peak — scheduler metadata | 77,974 B |
| Budget peak — activations | 1,435,904 B |
| Budget peak — hidden IO | 1,026,048 B |
| Budget peak — kernel workspace / cache | 1,024 B / 115,328 B |
| Budget after session destroy / model close | 65,536 B / 0 B |
| Native process peak RSS (VmHWM / sampler) | 71,868 KiB / 72,264 KiB (~70.6 MiB) |
| cgroup `memory.peak` (includes page cache, shmem, Python, libs) | 805,306,368 B (768.0 MiB; equals the configured 768 MiB `MemoryMax`) |
| cgroup sampled peak | 805,298,176 B (767.99 MiB) |
| Swap used | 0 B (`MemorySwapMax=0`) |
| MemAvailable before / min during / after | 1,535,984 / **1,541,380** / 1,646,368 KiB |
| Model file page residency before -> after | 258,289,664 B (21.4%) -> 657,584,128 B (54.6%) |

Engine-managed memory (budget) is separate from caller-owned memory (the Python harness's 993 KB logits buffer), file-backed memory (the read-only GGUF mapping/page cache), and the cgroup peak (which includes the file page cache touched by the run and the Python process). Native RSS excludes file page cache; the cgroup figure includes it. In this run the cgroup peak was capped at the 768 MiB `MemoryMax`: read-only weight pages faulted in by the unit are charged to its cgroup, so page-cache charging reached the limit and the kernel reclaimed cache pages to stay there. The engine's own managed peak stayed at 50,528,278 B and native RSS at ~70.6 MiB throughout; no OOM kill occurred, and swap was 0 B throughout. An earlier run under the same cap with a warmer shared page cache finished in 13.66 s with a 262.8 MiB cgroup peak; the difference is page-cache charging/reclaim, not engine memory.

## 8. Validation runs

All runs used `scripts/v06-safe-run.sh` (serialized lock, MemAvailable >= 1 GiB guard, systemd user scope, `MemorySwapMax=0`, `Nice=10`).

The final validation block at the end of `results/v06-fullgraph-tests.log` (headed "Final validation after matvec launch rendezvous + rejection-count hook") supersedes the earlier pre-fix sections kept above it for history.

### 8.1 Release CTest (`build-v06`, -O3)

Command: `MMX_TEST_MEMORY_MAX=768M ./scripts/v06-safe-run.sh ctest --test-dir build-v06 --output-on-failure`
Result: **12/12 CTest entries passed (100%)**, 391.75 s real, cgroup peak 768 MiB (page-cache-capped), `FINAL-release rc=0`.
Entries: v02, v03, v04, v05 kernels/recurrent/attention/pipeline, v06 q6k/model/recurrent-full/attention-full/session. V06 suites: model 8 tests, recurrent-full 8, attention-full 9, session 7; total 114 Python test cases across the 12 entries.

### 8.2 Forced scalar (`MMX_FORCE_SCALAR=1`)

Command: `MMX_FORCE_SCALAR=1 MMX_TEST_MEMORY_MAX=768M ./scripts/v06-safe-run.sh ctest --test-dir build-v06 -R "v06-(q6k|model|recurrent-full|attention-full|session)-correctness" --output-on-failure`
Result: **5/5 v0.6 CTest entries passed (100%)**, 301.71 s real, `FINAL-forced-scalar rc=0`. Includes forced-scalar parity checks in the recurrent and attention suites and the same full-model oracle/session path executed with scalar kernels.

### 8.3 Debug ASan + UBSan (`build-v06-asan`, `-fsanitize=address,undefined -fno-omit-frame-pointer -g`)

Split into two safe-runner invocations because a single CTest pass under sanitizers exceeds the runner's 1800 s `RuntimeMaxSec`:

- Group A (tests 1–8: v02, v03, v04, v05 kernels/recurrent/attention/pipeline, v06 q6k): **8/8 passed (100%)**, 421.12 s real, `FINAL-asan-groupA rc=0`.
- Group B (tests 9–12: v06 model/recurrent-full/attention-full/session): **4/4 passed (100%)**, 1307.18 s real, `FINAL-asan-groupB rc=0`.

Invocation for both: `MMX_TEST_MEMORY_MAX=768M ./scripts/v06-safe-run.sh /usr/bin/env LD_PRELOAD=$(gcc -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=0:abort_on_error=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 ctest --test-dir build-v06-asan -R <group regex> --output-on-failure`. No AddressSanitizer, UndefinedBehaviorSanitizer, or runtime-error lines appear in the final groups; leak detection is disabled as in v0.4/v0.5 (Python/ctypes process lifetime). Total 12/12 entries green under sanitizers.

### 8.4 Notes on pre-existing v0.3 races fixed during validation

No pre-existing v0.2–v0.5 tests were modified. Two timing-dependent failures in `tests/test_v03.py::test_memory_budget_enforcement_and_worker_failure` were exposed under sanitizer/nice-10 scheduling and fixed in the matvec/budget engine:

1. **Non-deterministic total-budget rejection.** Observed 3/40 in a dedicated probe: with `total_limit = need - 1` (9,727 B vs 9,728 B), the result was `rc=0` and correct output when the two workers ran serially (each holds 4,864 B) and `rc=-3` with `bytes_read=144` when they overlapped. `run_matvec_core` documented an "early total-budget check before spawning anything" but only performed overflow checks; the actual total-limit rejection happened inside each worker. Fix: `MemoryBudget::total_limit()` accessor and an early `staging_total + overhead > budget.total_limit()` rejection before any thread spawns or bytes are read; the early rejection calls `MemoryBudget::note_rejected()` so `rejected_reservations` still counts it (asserted by `test_v04.py`).

2. **Non-deterministic exact-fit peak.** With `total_limit = need` (exact fit), `total_peak` was sometimes 4,864 B instead of 9,728 B when one worker finished before the other started its reservations. Fix: a worker `LaunchGate` in `run_matvec_core`; workers acquire their kernel and stream budget reservations, then rendezvous, so all active workers hold reservations concurrently before streaming begins. Peak is now deterministic. Verified with 15 consecutive `test_v03.py` runs (15/15 green, previously 1/10 failed).

Separately, `tests/test_model_v06.py` now deletes each temporary GGUF variant right after its open attempt; without that, ~180 MB of 11 MB header copies accumulated on tmpfs and the ASan cgroup run hit its 768 MiB cap during the model test. With per-variant cleanup the model test passes under ASan (peak 640.6 MiB cgroup, no OOM).

## 9. Known limitations and non-claims

- No tokenizer, BPE, detokenization, sampling, or generation loop exists in Stage 2; `tokenizer_ns` is always 0 and no tokens/second is claimed. The measured 23.01 s wall time in the recorded benchmark is for one 2-position forward eval under the 768 MiB cgroup cap (including 34.9 s of summed worker IO wait on a desktop HDD while page cache was reclaimed), not generation throughput.
- `weights_bytes_read` is a logical byte count produced by the streaming kernels, not a physical disk measurement; page-cache hits replay the same logical bytes. The actual physical IO depends on cache residency (21.4% -> 54.6% resident in the recorded run, with the cgroup page-cache charge reaching its 768 MiB cap).
- Full-model correctness is validated against the independent double-precision oracle within the declared tolerances; the worst measured absolute logit difference across all 248,320 logits on the 1-token test is reported in section 6.
- Stage 2 keeps everything single-process, CPU-only (AVX2 with scalar fallback), max 2 compute workers, and bounded by `MemoryBudget`; no swappiness or swap-based tuning was used.
- All new Stage 2 changes remain uncommitted; only Stage 1 is committed (`2216073`). The model GGUF was opened read-only and never modified.

## 10. Artifacts

- `tests/oracle_v06.cpp`
- `tests/test_model_v06.py`
- `tests/test_recurrent_full_v06.py`
- `tests/test_attention_full_v06.py`
- `tests/test_session_v06.py`
- `scripts/run_v06_fullgraph_bench.py`
- `results/v06-fullgraph-tests.log`
- `results/v06-fullgraph-benchmarks.json`
- `results/v06-stage2-report.md`
