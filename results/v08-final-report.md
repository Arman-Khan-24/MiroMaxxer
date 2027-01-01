# MicroMaxxer v0.8 — Final Report

**Date:** 2027-01-01 (Asia/Kolkata)
**Repository:** `/home/aakaa/Projects/micromaxxer-v0.1`
**Baseline commit:** `861e4cc51cfa9745ec7fdbbf1940d82958ee698c` (v0.7)
**Status:** v0.8 implemented and validated; all changes and results remain **uncommitted**.
**Host:** Intel Core i5-5200U (2C/4T, AVX2/FMA/F16C), 4 GB DDR3, 1 TB 5400 HDD,
Arch Linux x86_64, Intel HD 5500, no usable GPU.
**Model (read-only, never modified/downloaded):**
`/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf`

---

## 1. Scope and deliverables

v0.8 adds a native, bounded, transactional KV-cache abstraction and compressed
KV backends to the existing v0.7 inference/session stack:

- Exact (v0.7-equivalent), symmetric INT8 (native + AVX2/scalar), experimental
  INT4 (group-32 and per-head), and an isolated KVBits-style shared
  cross-layer INT4 codec with a native CPU trainer.
- Transactional session integration: append/cancel/rollback/reset, multi-turn
  continuation, exact fallback, budget accounting and restoration.
- Future resource/cold-tier/scheduler contracts (compile-time definitions only;
  no managers implemented or registered).
- Synthetic and real-model correctness tests, sanitizer runs, micro and
  autoregressive benchmarks, documentation, and licensing/architecture study.

Not in scope / not implemented:
- Full Magnitude expert scheduler, HorizonKV clone, cold KV tier, weight
  residency manager, or resource scheduler implementation.
- Full KVBits training parity or a 17B / 5–10 tok/s result.
- No llama.cpp or ggml execution dependency; no CUDA/Metal/NVMe path.
- No immediate inference-speed claim from KV compression.

---

## 2. Decision gate: is KV the current bottleneck?

Qwen3.5-2B has 6 full-attention layers, 2 KV heads, head dimension 256, exact
K/V width 512 floats/layer:

`6 layers × 2 (K,V) × 512 × 4 B = 24,576 B/token`.

| Context | Exact KV bytes | Notes |
|---:|---:|---|
| 128 | 3,145,728 B (3.0 MiB) | ~6.2% of 50.5 MB v0.6 budget peak; ~4.4% of ~70.6 MiB RSS |
| 512 | 12,582,912 B (12.0 MiB) | |
| 1,024 | 25,165,824 B (24.0 MiB) | |
| 4,096 | 100,663,296 B (96.0 MiB) | Exceeds v0.6 engine budget peak |

Weights (1.2 GB read-only model) and OS page-cache behavior dominate physical
memory and wall time at short context. Compression is justified for larger
contexts and as the data model for future hot/cold tiering; **no speedup from
KV compression is claimed**.

---

## 3. Implementation

### 3.1 Cache abstraction and backends

`mmx_kv_cache` (`include/mmx_kv_cache.h`, `src/kv_cache.cpp`,
`src/kv_cache_internal.hpp`) supports `EXACT`, `INT8`, `INT4`, and `SHARED`
kinds with create/destroy, reset, rollback, begin/commit/rollback transaction,
incremental append, causal attention scoring/value aggregation, inspection,
and codec training. All persistent data/metadata/scratch allocations are
reserved through `MemoryBudget` (`kAttentionKv`, `kSchedulerMetadata`,
`kCache`) and return to the prior total on destroy.

| Kind | Storage | Bytes/token | Notes |
|---|---|---:|---|
| EXACT | float K/V per layer | 24,576 | exact v0.6/v0.7 math |
| INT8 | INT8 K/V + per-head float scales | 6,240 | 6,144 B codes + 96 B scales; AVX2 and scalar |
| INT4 group-32 | 4-bit nibble pairs + per-group float scales | 3,840 | 3,072 B codes + 768 B scales; isolated experimental |
| INT4 per-head (`int4_group=256`) | 4-bit nibbles + per-head scales | 3,168 | 3,072 B codes + 96 B scales |
| SHARED (m=64) | shared INT4 token code across 6 layers K+V (`D=6144`) | 32 code B/token + fixed | exact sinks/recent window; metadata includes codec |

INT8 attention scores and value aggregation run directly over INT8 storage;
INT4 decodes on the fly with scales; no reconstructed full-precision history
is retained.

### 3.2 Shared cross-layer codec (KVBits-style, simplified “mse” variant)

- `m=64` code variables across all 6 attention-layer K and V (`D=6144`);
  token code size `m/2 = 32 B/token`.
- Exact sinks (4 tokens) and exact recent window (16 tokens) plus undo rows
  kept in RAM: fixed exact-window/sink/undo data **884,736 B**.
- Codec stores RoPE pre-rotation key means, per-block RMS scales, PCA
  subspace/decoder `W,c`, seed map `Gk`; file magic `MMXKVBC1`.
- Old history is attended directly in code space without F32/BF16 historical
  reconstruction.
- Native C++ trainer (`src/kv_codec_train.cpp`) freezes model weights and fits
  only codec parameters from captured K/V: PCA subspace init, alternating
  greedy code refinement and least-squares decoder refit, deployed seed+greedy
  sweeps. Deterministic for fixed inputs.
- Shared metadata is **1,643,528 B** (includes the ~1.6 MB codec). Reported
  `bytes_per_token` amortizes data bytes (code + fixed 884,736 B buffers) over
  capacity; it is **not** a flat 2 KB/token claim.

| Context | Shared data bytes | Metadata | Scratch | Persistent (data+metadata) | Amortized B/token |
|---:|---:|---:|---:|---:|---:|
| 128 | 888,832 | 1,643,528 | 5,888 | 2,532,360 | 6,944 |
| 512 | 901,120 | 1,643,528 | 7,424 | 2,544,648 | 1,760 |
| 1,024 | 917,504 | 1,643,528 | 9,472 | 2,561,032 | 896 |
| 4,096 | 1,015,808 | 1,643,528 | 21,760 | 2,659,336 | 248 |

### 3.3 Session integration and future resource contracts

`include/mmx_session_v08.h` / `src/session_v06.cpp` add v0.8 session creation,
inspection, rollback and K/V capture. Evaluation begins a cache transaction,
runs all 24 blocks through the selected backend, appends chunks, and commits
only after logits and final cancel checks succeed. Failures/cancellation roll
back cache and recurrent state; shared caches restore exact window rows from
an undo buffer. Rollback replays prefix tokens so shared encoding is
re-derived. The legacy v0.6 session path remains unchanged.

`include/mmx_attention_v08.h` / `src/layer_attention_v08.cpp` run v0.6 block
attention math backed by `mmx_kv_cache`.

`include/mmx_resource_v08.h` defines compile-time task/cold-tier contracts:
`mmx_kv_tier_block`, `mmx_kv_tier_ops`, `mmx_resource_request`,
`mmx_resource_scheduler_ops`, `mmx_memory_tier`, `mmx_resource_class`. No
scheduler or tier backend is registered in v0.8.

### 3.4 Architecture references and licensing

Only architecture ideas were studied; no external source files, kernels, or
dependencies were copied.

| Project | License (observed upstream) | Mechanisms studied | Adapted in v0.8 |
|---|---|---|---|
| [Magnitude](https://github.com/magnitudedev/magnitude) | Apache-2.0 | multi-tier weight/expert residency, RAM/SSD streaming, per-chip kernel tuning, KV shrinking for concurrent sessions | architecture direction only; future manager/resource class contracts; not a v0.8 dependency |
| [HorizonKV](https://github.com/ashhart/HKV) | MIT | bounded hot working set, compressed cold history, block indexing/retrieval, async prefetch, direct scoring over compressed representations | exact recent window+sinks, compressed historical codes, direct code-space attention, cold-tier callback shapes; no NVMe/CUDA/Metal path; published numbers not imported |
| [KVBits](https://github.com/hashgrid-labs/kvbits) | MIT + NO CLAUDE (MITNC-1.0) | shared cross-layer token code, RoPE key-mean handling, quantized code with learned decoder, direct code-space attention, exact recent/sink attention | MicroMaxxer-owned simplified “mse” C++ variant; no KVBits source copied; not full parity |

`docs/v08-resource-architecture.md` records the longer architecture/licensing
discussion.

---

## 4. Validation (final build)

All heavy runs used `scripts/v06-safe-run.sh` with explicit
`MMX_TEST_MEMORY_MAX` (1280M for real model, 768M micro, 384M synthetic),
`MemorySwapMax=0`, `Nice=10`, host `MemAvailable >= 1 GiB` gate, and serialized
heavy-task lock. All reported cgroup swap is 0 B.

Build configurations:
- Release AVX2: `build-v06` (`cmake --build build-v06 -j2`)
- Debug ASan+UBSan: `build-v06-asan`
- Debug UBSan-only: `build-v06-ubsan`
- Debug TSan: `build-v06-tsan`
- Release ASan+UBSan: `build-v06-asan-release`

### 4.1 Synthetic KV backend suite (8/8 each, zero sanitizer diagnostics)

| Mode | Result | Time | Log |
|---|---:|---:|---|
| Release AVX2 (CTest entry 16) | 8/8 passed | 2.48 s | `results/v08-ctest-entries-final.log` |
| Forced scalar (`MMX_FORCE_SCALAR=1`) | 8/8 passed | 2.78 s | `results/v08-synthetic-scalar-final.log` |
| Debug ASan+UBSan | 8/8 passed | 6.51 s | `results/v08-synthetic-asan-ubsan-final.log` |
| Debug UBSan-only | 8/8 passed | 4.58 s | `results/v08-synthetic-ubsan-final.log` |
| Debug TSan | 8/8 passed | 10.50 s | `results/v08-synthetic-tsan-final.log` |

Cases cover bytes/token, config/budget accounting, independent
double-precision exact attention oracle (`ATOL=3e-5`, `RTOL=1e-3`), INT8
scalar/AVX2 agreement and declared error bounds, INT4 group/per-head layouts,
transactional rollback/cancel for every backend, shared codec
training/rollback, and all-exact-window parity with the exact backend.
Earlier-build logs (`results/v08-synthetic-*.log`, 2.66/9.21/5.27/14.68 s) are
retained.

### 4.2 Real-model session and shared codec tests (final build)

| Test | Mode | Result | Time | Log |
|---|---|---|---:|---|
| `tests/test_session_v08.py` | Release AVX2 (CTest 17) | 3/3 passed | 262.93 s | `results/v08-ctest-entries-final.log` |
| `tests/test_session_v08.py` | Forced scalar | 3/3 passed | 225.31 s | `results/v08-session-real-scalar-final.log` |
| `tests/test_shared_codec_v08.py` | Release AVX2 (CTest 18) | 1/1 passed | 97.74 s | `results/v08-ctest-entries-final.log` |
| `tests/test_shared_codec_v08.py` | Forced scalar | 1/1 passed | 118.80 s | `results/v08-shared-real-scalar-final.log` |
| `tests/test_shared_codec_v08.py` | Release ASan+UBSan | 1/1 passed, zero diagnostics | 294.65 s | `results/v08-shared-real-asan-release-final.log` |

Earlier-build timings (Release/scalar/ASan): session 219.47 / 116.68 s;
shared 50.87 / 59.06 / 367.62 s.

**Release CTest entries 16–18** (`ctest -R v08`, final build): 3/3 passed in
**363.38 s** (kv 2.48 s, session 262.93 s, shared 97.74 s); cgroup peak
983.4 MB, swap 0 B.

### 4.3 Real-model numerical correctness

Prompt tokenization: `PROMPT=[760, 6511, 314, 9338, 369]` ("The capital of
France is"); golden greedy continuation `[11751, 13]`. Tests score feeding
`[11751]` and predicting `13` so quantized history is actually exercised;
prefill logits use in-chunk exact rows and therefore match exact.

| Check | Measured | Bound |
|---|---:|---:|
| EXACT cache vs v0.6 session (all 248,320 logits) | `max_abs=0.0`, `rel_rms=0.0`, greedy identical | v0.7 bounds unchanged: `LOGIT_ATOL=1e-2`, `LOGIT_RTOL=5e-3`; `PATH_ATOL=1e-4`, `PATH_RTOL=1e-4` |
| INT8 continuation logits vs exact | `max_abs=0.07897234`, `rel_rms=0.00779959` (AVX2: 0.07897317 / 0.00779957) | `max_abs<=0.25`, `rel_rms<=0.02` |
| INT4 group-32 continuation vs exact | `max_abs=0.42458582`, `rel_rms=0.03626739` | `max_abs<=0.75`, `rel_rms<=0.08` |
| Shared codec continuation logits (m=64, 16 levels) | `max_abs=0.02825201`, `rel_rms=0.00259264`, greedy 13 matched exact | `SHARED_LOGIT_MAX_ABS=6.0`, `SHARED_LOGIT_REL_RMS=0.35` + greedy match |
| Shared codec reconstruction (28 captured tokens) | rel error `5.2015e-5` vs baseline `1.02845` | — |
| Prefill (5-token chunk) vs exact, all compressed backends | `max_abs=0.0`, `rel_rms=0.0` | — |

Shared test cache at capacity 32: data 123,904 B, metadata 1,643,290 B
(including codec 1,642,584 B), scratch 5,504 B, amortized 3,872 B/token.
Session metrics: INT8 cache data 199,680 B, metadata 672 B, scratch 128 B,
6,240 B/token; INT4 data 122,880 B, metadata 672 B, scratch 128 B, 3,840
B/token (capacity 32). Rollback, cancellation, reset, multi-turn continuation,
and budget restoration were exercised for every backend.

### 4.4 Training artifact

`results/v08_codec_m64.bin` — 1,626,208 B file; SHA-256
`ae511c1a1befc5d7d0162a6cfd6a9decf874df16082ed615fca0e89eef67ac67`.
Training (`results/v08-codec-train.json`, `results/v08-codec-train.log`):
36 tokens, `m=64`, `levels=16`, `iters=2`, `seed=7`, codec_bytes 1,642,584,
relative reconstruction error `8.05086e-5` vs baseline `1.0142945`, status 0.

---

## 5. Micro benchmark (KV memory + attention cost)

Final build: `scripts/bench_v08.py --mode micro --contexts
128,512,1024,4096 --codec results/v08_codec_m64.bin`, 768M cgroup, 7.92 s
service runtime, 110.1 MB peak, swap 0. Synthetic K/V template, six attention
layers, one query at the last position over all history. Raw data:
`results/v08-micro-final.json`, `results/v08-micro-final.log`.

| Kind | B/token | Data bytes @128/512/1024/4096 | Fill ms @128/512/1024/4096 | Attention ms @128/512/1024/4096 | Attn rel err @128 |
|---|---:|---|---|---|---:|
| EXACT | 24,576 | 3,145,728 / 12,582,912 / 25,165,824 / 100,663,296 | 0.71 / 3.59 / 6.88 / 29.12 | 4.62 / 27.84 / 57.03 / 675.26 | 0 |
| INT8 | 6,240 | 798,720 / 3,194,880 / 6,389,760 / 25,559,040 | 3.14 / 15.12 / 26.80 / 113.38 | 1.71 / 4.94 / 10.08 / 46.75 | 0.0073869 |
| INT4 g32 | 3,840 | 491,520 / 1,966,080 / 3,932,160 / 15,728,640 | 3.19 / 12.87 / 27.04 / 108.78 | 9.24 / 36.17 / 71.43 / 290.13 | 0.1026393 |
| SHARED | 32 code + fixed | 888,832 / 901,120 / 917,504 / 1,015,808 | 28.64 / 91.45 / 178.24 / 717.88 | 7.39 / 25.94 / 49.37 / 199.02 | OOD* |

\* Shared codec was fitted to real activations; the synthetic Gaussian K/V
relative error (`attn_vs_exact_rel=0.99764` at context 128) is out of
distribution and is not presented as real-model accuracy. Real-model shared
error is in §4.3.

Bootstrap memory overheads are metadata 672 B and scratch 512 / 2,048 / 4,096 /
16,384 B for EXACT/INT8/INT4; shared metadata is 1,643,528 B and scratch is
5,888 / 7,424 / 9,472 / 21,760 B. Persistent bytes (data+metadata) are:

| Kind | 128 | 512 | 1,024 | 4,096 |
|---|---:|---:|---:|---:|
| EXACT | 3,146,400 | 12,583,584 | 25,166,496 | 100,663,968 |
| INT8 | 799,392 | 3,195,552 | 6,390,432 | 25,559,712 |
| INT4 g32 | 492,192 | 1,966,752 | 3,932,832 | 15,729,312 |
| SHARED | 2,532,360 | 2,544,648 | 2,561,032 | 2,659,336 |

Earlier run `results/v08-micro.json` (10.8 s) recorded identical data bytes,
persistent bytes, and errors, with slower timings (e.g. EXACT attention
8.62 / 42.91 / 125.46 / 1,066.97 ms). Both runs are kept.

---

## 6. Real-model autoregressive (e2e) benchmark

Valid recorded warm run: `results/v08-e2e.json` (also produced at 2026-12-31
17:46 on the prior build; `results/v08-e2e-warm.log`). Command shape:
`scripts/bench_v08.py --mode e2e --gen-tokens 8 --codec results/v08_codec_m64.bin`,
1280M safe-run cgroup. Prompt `[760, 6511, 314, 9338, 369]`.

Page-cache conditioning dropped the read-only model's clean cache, then ran
full evals in the benchmark cgroup until a pass read `< 4 MiB` from the block
device. Passes (seconds, physical read bytes):

| Pass | Seconds | Physical read bytes |
|---:|---:|---:|
| 0 | 22.63 | 1,210,449,920 |
| 1 | 10.27 | 411,406,336 |
| 2 | 5.82 | 67,358,720 |
| 3 | 3.35 | 0 |

Converged cgroup after conditioning: memory.current 1,216,450,560 B, peak
1,261,879,296 B, file 1,194,512,384 B, anon 18,825,216 B, kernel 2,682,880 B.

| Backend | Prefill s | Decode ms/token | Decode tok/s | Total s | Persistent cache B | Budget peak B | RSS/VmHWM B | Cgroup peak B | Physical reads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| EXACT | 3.613 | 2,135.4 | 0.468 | 18.560 | 1,573,536 | 50,243,126 | 76,738,560 | 1,264,033,792 | 0 |
| INT8 | 3.486 | 2,081.6 | 0.480 | 18.057 | 400,032 | 50,243,126 | 76,267,520 | 1,264,033,792 | 0 |
| INT4 g32 | 3.393 | 2,115.4 | 0.473 | 18.201 | 246,432 | 50,243,126 | 76,267,520 | 1,264,033,792 | 0 |
| SHARED | 3.442 | 2,070.3 | 0.483 | 17.934 | 2,530,312 | 51,205,278 | 77,729,792 | 1,266,712,576 | 0 |

All four generated the identical 8-token greedy sequence
`[11751, 13, 198, 760, 6511, 314, 9338, 369]`.

SHARED cache detail: data 886,784 B + metadata 1,643,528 B + scratch 5,632 B;
codec 1,642,584 B; encoded/attention 108 queries; cache capacity 64.

**No speedup claim:** Stage 0.2 v0.7 reference at the same 1.25 GiB operating
point was 2.21–2.23 s/token (~0.45 tok/s) and 3.53–3.57 s prefill. v0.8 times
sit in the same band. An incompletely conditioned earlier run read 844 MB for
EXACT (0.286 tok/s) and 187 MB for SHARED (0.327 tok/s) with identical tokens,
showing page-cache dominance.

### Final-build e2e retry — aborted by design

A final-build retry (`results/v08-e2e-final.log`) failed page-cache
conditioning under host memory pressure (zram swapping + browser memory).
Passes stayed at 0.39–1.22 GB physical reads each:

`(0, 19.13 s, 1,218,252,800)`, `(1, 13.53 s, 786,878,464)`,
`(2, 13.07 s, 744,214,528)`, `(3, 14.00 s, 769,495,040)`,
`(4, 11.66 s, 736,206,848)`, `(5, 12.26 s, 744,316,928)`,
`(6, 11.40 s, 728,588,288)`, `(7, 11.57 s, 728,588,288)`,
`(8, 11.57 s, 728,588,288)`, `(9, 11.62 s, 719,310,848)`,
`(10, 11.66 s, 605,609,984)`, `(11, 10.64 s, 392,736,768)`.

`bench_v08.py` raises `RuntimeError` instead of reporting disk-bound timings
and does not write the output JSON when conditioning fails. Earlier retries
with `MMX_TEST_MEMORY_LOW`/`MMX_TEST_MEMORY_MIN` also failed; those properties
are passed through by `scripts/v06-safe-run.sh`, but effective child
protection is capped by parent cgroups with `memory.low`/`memory.min` 0, so
they cannot protect page cache on this host without root-level changes.

**Stale artifact warning:** `results/v08-e2e-bench.json` is a non-converged
run from 2026-12-31 23:55 and must not be cited. Use `results/v08-e2e.json`.

---

## 7. Limitations

- Warm final-build e2e timing is not reproducible while the host reclaims the
  1.2 GB model page cache; the valid warm run above predates the last small
  source revision. Final-build validation instead covers Release/scalar real
  model tests, Release ASan+UBSan shared test, all synthetic sanitizer modes,
  and the micro benchmark.
- Compressed KV backends remain resident in accounted RAM. No cold tier,
  disk block store, async KV prefetch, weight/expert residency manager, or
  resource scheduler is implemented; `include/mmx_resource_v08.h` is
  compile-time contracts only.
- Shared codec is a small CPU feasibility prototype trained on 36 captured
  tokens and verified on a 28-token continuation; not full KVBits parity and
  no broad prompt-generalization claim is made.
- No inference speedup from memory compression is claimed; only memory
  reduction and correctness were established.
- Full historical CTest suites (v0.2–v0.7) were not rerun on the final build;
  final-build validation was focused on v0.8 entries and related sanitizer
  runs. Earlier historical results remain documented in `README.md` /
  `DEVELOPMENT.md`.

---

## 8. Files changed (relative to baseline, uncommitted)

Tracked modified:
- `CMakeLists.txt`
- `README.md`
- `DEVELOPMENT.md`
- `ROADMAP.md`
- `scripts/v06-safe-run.sh`
- `src/session_v06.cpp`

New code, tests, scripts, docs:
- `include/mmx_kv_cache.h`, `include/mmx_attention_v08.h`,
  `include/mmx_session_v08.h`, `include/mmx_resource_v08.h`
- `src/kv_cache_internal.hpp`, `src/kv_cache.cpp`,
  `src/kv_codec_runtime.cpp`, `src/kv_codec_train.cpp`,
  `src/layer_attention_v08.cpp`
- `tests/v08_common.py`, `tests/test_kv_cache_v08.py`,
  `tests/test_session_v08.py`, `tests/test_shared_codec_v08.py`
- `scripts/bench_v08.py`, `scripts/train_codec_v08.py`,
  `scripts/eval_shared_generalization_v08.py` (present from earlier v0.8 work)
- `docs/v08-resource-architecture.md`
- `results/v08_codec_m64.bin`

Key result artifacts (all under `results/`):
- `v08-ctest-entries-final.log`
- `v08-synthetic-{scalar,asan-ubsan,ubsan,tsan}-final.log`
- `v08-session-real-scalar-final.log`,
  `v08-session-metrics-scalar-final.json`
- `v08-shared-real-scalar-final.log`,
  `v08-shared-metrics-scalar-final.json`
- `v08-shared-real-asan-release-final.log`,
  `v08-shared-metrics-asan-release-final.json`
- `v08-micro-final.json`, `v08-micro-final.log`
- `v08-e2e.json`, `v08-e2e-final.log`
- `v08-codec-train.json`, `v08-codec-train.log`, `v08_codec_m64.bin`
- Earlier-build/auxiliary logs remain in `results/v08-*`.

---

## 9. Reproduction commands

```bash
# Release build + library/tests
cmake -S . -B build-v06 -DCMAKE_BUILD_TYPE=Release
cmake --build build-v06 -j2

# Final-build v0.8 CTest entries
MMX_TEST_MEMORY_MAX=1280M ./scripts/v06-safe-run.sh \
  ctest --test-dir build-v06 -R v08- --output-on-failure

# Focused real tests (Release)
MMX_TEST_MEMORY_MAX=1280M ./scripts/v06-safe-run.sh \
  python3 tests/test_session_v08.py build-v06/libmmx-tensor.so \
  build-v06/libmmx-oracle-recurrent-v05.so \
  build-v06/libmmx-oracle-attention-v05.so build-v06/libmmx-oracle-v06.so
MMX_TEST_MEMORY_MAX=1280M ./scripts/v06-safe-run.sh \
  python3 tests/test_shared_codec_v08.py build-v06/libmmx-tensor.so \
  build-v06/libmmx-oracle-recurrent-v05.so \
  build-v06/libmmx-oracle-attention-v05.so build-v06/libmmx-oracle-v06.so

# Forced scalar
MMX_TEST_MEMORY_MAX=1280M ./scripts/v06-safe-run.sh \
  env MMX_FORCE_SCALAR=1 \
  python3 tests/test_session_v08.py build-v06/libmmx-tensor.so \
  build-v06/libmmx-oracle-recurrent-v05.so \
  build-v06/libmmx-oracle-attention-v05.so build-v06/libmmx-oracle-v06.so

# Micro benchmark
MMX_TEST_MEMORY_MAX=768M ./scripts/v06-safe-run.sh \
  python3 scripts/bench_v08.py --mode micro --contexts 128,512,1024,4096 \
  --codec results/v08_codec_m64.bin --out results/v08-micro-final.json \
  --lib build-v06/libmmx-tensor.so

# E2E benchmark (aborts without writing JSON if page-cache conditioning fails)
MMX_TEST_MEMORY_MAX=1280M ./scripts/v06-safe-run.sh \
  python3 scripts/bench_v08.py --mode e2e --gen-tokens 8 \
  --codec results/v08_codec_m64.bin --out results/v08-e2e.json \
  --lib build-v06/libmmx-tensor.so

# Codec training
MMX_TEST_MEMORY_MAX=1280M ./scripts/v06-safe-run.sh \
  python3 scripts/train_codec_v08.py --out results/v08_codec_m64.bin \
  --tokens 36 --m 64 --levels 16 --iters 2 --seed 7 \
  --lib build-v06/libmmx-tensor.so
```

Sanitizer builds (Debug ASan+UBSan / UBSan / TSan, Release ASan+UBSan) are
documented in `README.md` and `DEVELOPMENT.md`. Related evidence:
`results/v08-final-report.md` (this file).
