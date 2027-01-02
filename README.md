<div align="center">
<a name="readme-top"></a>

![MicroMaxxer — Native, bounded-memory LLM inference on a 4 GB laptop.](docs/assets/banner.svg)

<img src="docs/assets/logo.svg" alt="MicroMaxxer logo" width="80">

# MicroMaxxer

**Run a 1.2 GB language model natively on a 4 GB laptop.**

A bounded-memory, disk-backed inference runtime for quantized GGUF models.<br/>
Native Qwen3.5 forward pass, tokenizer, sampler, and autoregressive generation — no llama.cpp, no ggml, no GPU.

[**Final goal**](#final-goal) · [**Features**](#features) · [**The runtime**](#the-runtime) · [**Benchmarks**](#benchmarks) · [**Get started**](#setup) · [**Architecture**](#architecture) · [**Report an issue**][issues-link]

[![C++20][cpp-badge]](CMakeLists.txt)
[![CMake][cmake-badge]](CMakeLists.txt)
[![AVX2 + scalar fallback][avx2-badge]](src/kernels_avx2.cpp)
[![GGUF v3][gguf-badge]](python/mmx_gguf.py)
[![Qwen3.5 2B Q4_0][qwen-badge]](results/v06-model-inventory.md)

</div>

<br/>

<div align="center">

![Observed native greedy generation output on the 4 GB test laptop](docs/assets/terminal.svg)

<sub>Actual runtime behavior observed on the local test host, abbreviated. Timings are seconds-scale on a 2-core HDD laptop; see <a href="#benchmarks">Benchmarks</a> and <a href="#current-boundaries">Current boundaries</a>.</sub>

</div>

<details>
<summary><strong>Explore the README</strong></summary>

- [Why MicroMaxxer](#why-micromaxxer)
- [Final goal](#final-goal)
- [Features](#features)
- [The runtime](#the-runtime)
- [Engineering highlights](#engineering-highlights)
- [Benchmarks](#benchmarks)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Setup](#setup)
- [Development and verification](#development-and-verification)
- [Documentation](#documentation)
- [Current boundaries](#current-boundaries)
- [FAQ](#faq)
- [Author](#author)

</details>

## Why MicroMaxxer

A modern 2B-parameter model quantized to Q4_0 is still about 1.2 GB on disk. On a 4 GB RAM laptop with an HDD and no GPU, loading the model or dequantizing whole matrices into RAM pushes the operating system toward memory pressure and swap. MicroMaxxer takes the opposite path: it treats model weights as a read-only file-backed stream, reads bounded tiles through `pread()`, and keeps only a small, accounted working set in memory while computation runs natively on the CPU.

The project is built around three commitments:

- **Measured memory, not hope.** Every internal buffer is reserved through a nine-category `MemoryBudget`; the streaming path is bounded and the per-token generation hot path performs no heap allocation.
- **Independent verification.** Every layer, state update, logit, and generation path is checked against test-only double-precision oracles written from the GGUF bytes. No llama.cpp or ggml code is linked, called, or used as an oracle.
- **Honest performance.** This is correctness and memory discipline first on hardware that has neither spare RAM nor a GPU. On the recorded test laptop one full weight pass is tens of seconds, not milliseconds.

The repository contains the complete native 24-block full-model forward engine (v0.6), the native tokenizer, sampler, and autoregressive generation runtime (v0.7), compressed resident KV-cache backends (v0.8), a disk-backed INT8 cold-block KV store with streaming attention over committed cold blocks (v0.9 Stage 1/2A/2B1), an opt-in hot/cold KV session with bounded hot cache, synchronous demotion and transactional rollback (v0.9 Stage 2B2), and the KV-first UAIM Stage 1 resource plane with deterministic budget-checked admission and unified inspection (v10).

## Final goal

**Make MicroMaxxer a complete, self-contained, bounded-memory native inference runtime for quantized GGUF language models on ordinary low-memory computers — no GPU, no llama.cpp/ggml, no swap-as-memory, and no unbounded allocation.**

Concretely, the end state is:

- **Native end to end:** GGUF validation → tokenizer → full transformer forward pass → sampling → generation, with real tokens/s measured on the 4 GB target laptop (Intel i5-5200U, 2 cores / 4 threads, AVX2, HDD).
- **Hard memory discipline:** every buffer reserved in an explicit `MemoryBudget`, small managed peaks alongside a preserved OS memory reserve, page-cache-aware IO, and an allocation-free per-token hot path.
- **Verified numerics:** layers, recurrent/KV state continuity, all 248,320 logits, and generation behavior checked against independent double-precision oracles on AVX2 and forced-scalar builds, without weakening tolerances.
- **Storage-aware execution:** measured tile sizes, worker/buffer counts, readahead/cache behavior, and IO wait, so disk streaming is engineered rather than accidental.
- **A stable narrow C ABI:** native kernels remain usable on their own and form a replaceable boundary for the Blood control plane once it matures.
- **Then scale out:** sparse/MoE support and later original-architecture research on top of a verified, measured base (see [ROADMAP.md](ROADMAP.md)).

## Features

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>Full 24-block native forward pass</strong><br/>
      Loads and validates the real Qwen3.5 2B Q4_0 GGUF, runs 18 recurrent and 6 attention blocks with persistent per-layer state, final RMSNorm, and the tied Q6_K LM head — all 248,320 logits.
    </td>
    <td width="50%" valign="top">
      <strong>Bounded memory by construction</strong><br/>
      Weights stay file-backed and read-only. Nine budget categories account for staging, cache, activations, recurrent state, KV cache, hidden IO and metadata; v0.6 peaked at 50.5 MB managed memory and ~70.6 MiB process RSS.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Native tokenizer, no Python required</strong><br/>
      GPT-2 byte-level BPE with the GGUF's <code>qwen35</code> pre-tokenizer, read directly from <code>tokenizer.ggml.*</code>: 248,320 tokens, 247,587 merges, 33 special tokens, UTF-8 safe decoding, and a C ABI.
    </td>
    <td width="50%" valign="top">
      <strong>Native autoregressive generation</strong><br/>
      Prompt encoding and prefill reuse a preallocated workspace; sampling supports greedy, temperature, top-K, top-P and repetition penalty with a seeded SplitMix64 stream, EOS/stop/max/context/cancel stops, and in-place logits views with no per-token heap allocation.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Verified against independent oracles</strong><br/>
      Test-only double-precision C++ oracles for Q6_K decode, recurrent and attention blocks, embedding, final norm, and LM head. Failure and cancellation are transactional and leave state and caller buffers untouched.
    </td>
    <td width="50%" valign="top">
      <strong>Measured streaming telemetry</strong><br/>
      Logical weight bytes, per-block wall time, tile counts, I/O wait, compute time, cache residency, RSS, cgroup memory, and injectable IO/thread faults under a cgroup with swap disabled.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Compressed KV-cache backends (v0.8)</strong><br/>
      Exact, symmetric INT8, experimental INT4 (group-32 or per-head), and an isolated shared cross-layer INT4 codec with exact recent window and sink tokens. Historical K/V is attended directly in compressed form; every allocation is reserved in the nine-category <code>MemoryBudget</code>.
    </td>
    <td width="50%" valign="top">
      <strong>Transactional and fallback-safe</strong><br/>
      Cache append, attention, rollback, cancellation and reset are transactional for every backend; the exact v0.7 session path and exact cache remain available and unchanged. No v0.8 compressed tolerance replaces a v0.7 bound.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Disk-backed INT8 cold KV store (v0.9 Stage 2A)</strong><br/>
      Synchronous append-only store with CRC-64 records, committed-only visibility, exclusive writer lock, explicit caller path, bounded scratch/metadata, and deterministic IO-fault/cancellation tests. Committed blocks can be enumerated sorted by layer and token range.
    </td>
    <td width="50%" valign="top">
      <strong>Streaming cold-block attention (v0.9 Stage 2B1)</strong><br/>
      Single-token decode attends committed cold INT8 blocks one at a time through a blockwise online softmax, then folds the resident hot INT8 tail and local row — bounded scratch, cancellation-safe, no eviction or prefetch yet. Stage 1 also adds deterministic encoder preflight fault injection for transaction rollback proofs.
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <strong>Opt-in hot/cold KV session (v0.9 Stage 2B2)</strong><br/>
      <code>mmx_session_v09_create</code> bounds resident INT8 KV to <code>H</code> tokens and demotes complete <code>B</code>-token blocks synchronously into the Stage 2A cold store in <code>E</code>-token batches; chunked attention reads committed cold blocks plus hot rows, with lazy undo, savepoint rollback, poisoning and telemetry. The v0.8 resident path remains the default and fallback.
    </td>
    <td width="50%" valign="top">
      <strong>KV-first UAIM resource plane (v10 Stage 1)</strong><br/>
      <code>include/mmx_resource_v09.h</code> adds a resource contract, deterministic fixed/automatic admission planner over real <code>MemoryBudget</code> limits, opt-in <code>mmx_session_v09_create_admitted</code>, KV provider inspection and a side-effect-free unified resource snapshot. Cold file bytes are excluded from resident RAM and budget accounting; no eviction or cold-store logic is duplicated.
    </td>
  </tr>
</table>

## The runtime

### 01 · Validate the model, then plan every tensor

The model opens read-only and fails closed on wrong architecture, constants, tensor names, counts, types, dimensions, offsets or storage gaps. The real file validates to 320 tensors and 1,193,884,928 bytes of storage, with 24 blocks, 18 recurrent layers, 6 attention layers, and a tied Q6_K `token_embd.weight` reused as the LM head (no `output.weight`).

### 02 · Stream bounded tiles through a small scheduler

Large matrices are never materialized. `TileStream` prefetches bounded tiles on a dedicated I/O thread into staging buffers and compute workers consume them in deterministic order. Small F32 tensors are cached under a counted budget; large weights are read sequentially with `pread()` and released.

### 03 · Run a transactional, persistent session

`mmx_session_v06_eval` processes tokens in chunks of up to 16 positions using a shadow recurrent state and append-only KV staging. Only after all 24 blocks, the final norm, the tied head, and a final cancel check succeed does it atomically commit the new state, context length, and logits. Failure or cancellation leaves prior state untouched. v0.7 layers a reusable eval workspace over the same contract so generation can view the logits in place.

### 04 · Tokenize, sample, and generate natively

The v0.7 tokenizer parses the actual GGUF metadata, validates the `gpt2`/`qwen35` tokenizer, and implements the byte→Unicode alphabet, pre-tokenizer rules, greedy min-rank BPE merges, and special-token handling. The generator resets the session, prefills the prompt, samples one token at a time, commits each emitted token through the session, and decodes valid UTF-8 once generation stops. A real greedy run with `The capital of France is` produced ` Paris.` (token IDs `[11751, 13]`).

### 05 · Compress historical KV behind one transactional cache

v0.8 adds a native KV-cache abstraction with exact, symmetric INT8, experimental INT4, and isolated shared cross-layer INT4 codecs. Attention reads the compressed history directly: INT8 uses per-head scales with AVX2 dot/axpy helpers, INT4 uses symmetric group or per-head scales, and the shared backend keeps exact sink and recent-window rows while scoring historical codes directly in compressed space. The exact cache remains the default and the correctness reference; compressed backends never replace v0.7 tolerances. Architecture direction for future weight, KV, recurrent-state, and scheduler managers is in [docs/v08-resource-architecture.md](docs/v08-resource-architecture.md).

### 06 · Store cold KV blocks and attend across them

v0.9 Stage 2A adds a native synchronous INT8 cold-block KV store: explicit-path append-only files with a superblock, CRC-64-protected records, transactional commit markers, committed-only visibility, and a single block-sized scratch buffer accounted under `MemoryBudget`. Stage 2B1 adds streaming cold-block attention: a single-token decode walks committed cold blocks in `(layer, start_token)` order, materializes one block at a time, reuses the exact v0.8 INT8 codes/scales/masking and dot kernels, runs a double-precision blockwise online softmax, then folds the resident hot INT8 tail and the local K/V row. Scratch is constant per `block_tokens` (41,344 / 91,264 / 290,944 B at 16 / 64 / 256 tokens). Enumeration validates committed descriptors, rejects gaps/overlaps/straddles, and is metadata-only. Stage 2B2 wires these primitives into an opt-in hot/cold session (`mmx_session_v09_create`): `SessionImpl` owns the bounded hot INT8 cache, the coordinator owns the cold store, cold-attention context and lazy undo records, and `H`/`B`/`E` geometry is validated against the real `MemoryBudget`. Complete `B`-token blocks are demoted synchronously in `E`-token batches, eval transactions are atomic with savepoint/rollback, and the v0.8 resident path remains the reference and fallback. There is still no background prefetch, async I/O, `io_uring`, `O_DIRECT`, general scheduler, or dynamic hot-cache resize. See [Stage 2A report](results/v09-stage2a-report.md), [Stage 2B1 report](results/v09-stage2b1-report.md), [Stage 2B2 report](results/v09-stage2b2-report.md), and the [consolidated v0.9 report](results/v09-stage2b1-consolidated-report.md).

### 07 · Admit sessions against the real budget and inspect unified resources

UAIM Stage 1 (`include/mmx_resource_v09.h`) wraps the Stage 2B2 hot/cold session in a KV resource provider without duplicating eviction, cold-store or attention logic. `mmx_uaim_admission_plan` / `mmx_uaim_admission_plan_with_budget` deterministically predict the exact per-category `MemoryBudget` reservations from geometry and current budget usage: fixed policy preserves the requested `H` or rejects, while automatic policy selects the largest valid `H` that fits after `reserve_bytes`. `mmx_session_v09_create_admitted` consumes a fresh matching plan and rejects stale or infeasible plans without leaving allocations, open files, locks or a cold file behind; the existing `mmx_session_v09_create` is unchanged. `mmx_uaim_kv_provider_inspect` and `mmx_session_v09_resource_inspect` report resource contract/ownership, geometry, hot/cold bytes, undo peak, cold-file bytes (excluded from resident RAM/budget), telemetry, poison state and budget reconciliation without side effects. Recurrent and weight resource types are declared unimplemented; MoE/expert caching, weight residency, recurrent migration/compression, async I/O and a general scheduler remain out of scope. See [UAIM resource plane](docs/v09-uaim-resource-plane.md) and the [UAIM Stage 1 report](results/v10-uaim-stage1-report.md).

<div align="right">

[Back to top](#readme-top)

</div>

## Engineering highlights

| Challenge | Implementation | Explore the source |
| :--- | :--- | :--- |
| Never exceed the memory envelope | Nine-category `MemoryBudget` with rejection accounting; bounded staging ring; model pages remain file-backed. | [Budget](src/budget.cpp) · [Stream](src/stream.cpp) · [Engine header](include/mmx_engine.hpp) |
| Prove the full graph numerically | Independent double-precision oracles for Q6_K decode, embedding, recurrent/attention blocks, final norm, and tied LM head, composed into a full-graph reference. | [Full-graph oracle](tests/v06_common.py) · [Session tests](tests/test_session_v06.py) · [v0.6 report](results/v06-stage2-report.md) |
| Keep the graph correct at every layer | Generic executors for 18 recurrent blocks (14 tensors) and 6 attention blocks (11 tensors), per-layer recurrent state and K/V caches, chunked prefill with absolute RoPE positions and causal masks. | [Model](src/model_v06.cpp) · [Session](src/session_v06.cpp) · [Recurrent layer](src/layer_recurrent_v06.cpp) · [Attention layer](src/layer_attention_v06.cpp) |
| Stay native on CPU | AVX2 kernels for quantized matvec/Q6_K operations with a forced-scalar fallback; no llama.cpp or ggml linkage. | [AVX2 kernels](src/kernels_avx2.cpp) · [Q6_K](src/kernels_q6k_v06.cpp) · [Q6_K tensor](src/q6k_tensor_v06.cpp) |
| Make the tokenizer faithful | GGUF metadata parser, GPT-2 byte→Unicode alphabet, `qwen35` pre-tokenization, minimum-rank BPE, 33 special tokens, incremental UTF-8 decode. | [Tokenizer](src/tokenizer_v07.cpp) · [C ABI](include/mmx_tokenizer_v07.h) · [Reference](tests/ref_tokenizer_v07.py) · [Tests](tests/test_tokenizer_v07.py) |
| Generate without hot-path allocations | Preallocated eval workspace (shadow state, hidden ping-pong, logits) and sampler arrays; workspace logits are sampled in place. | [Generator](src/generate_v07.cpp) · [Generation ABI](include/mmx_generate_v07.h) · [Eval workspace](include/mmx_eval_v07.h) · [Tests](tests/test_generate_v07.py) |
| Measure the real bottleneck | Single controlled full-graph benchmark that records per-block time, logical bytes, tile counts, cache residency, RSS, cgroup memory, and I/O vs compute time. | [Benchmark script](scripts/run_v06_fullgraph_bench.py) · [Results JSON](results/v06-fullgraph-benchmarks.json) |
| Persist cold KV without unbounded RAM | Synchronous append-only INT8 cold-block store: CRC-64 records, committed-only reads, transactional markers, one block buffer, metadata/scratch independent of context length. | [Cold store ABI](include/mmx_kv_cold_store.h) · [Implementation](src/kv_cold_store.cpp) · [Tests](tests/test_cold_store_v09.py) · [Stage 2A report](results/v09-stage2a-report.md) |
| Stream cold attention safely | Single-token decode over committed blocks with blockwise double precision online softmax, exact v0.8 INT8 layout/kernels, resident hot tail, bounded scratch, cancellation and corruption isolation. | [Cold attention ABI](include/mmx_kv_cold_attention.h) · [Implementation](src/kv_cold_attention.cpp) · [Tests](tests/test_cold_attention_v09.py) · [Stage 2B1 report](results/v09-stage2b1-report.md) |
| Bound resident KV with hot/cold demotion | Opt-in hot/cold session with `H` hot INT8 rows, synchronous `B`-block demotion in `E`-token batches, transactional eval with lazy undo and savepoint rollback, bounded cold scratch, poisoning and telemetry. | [Session ABI](include/mmx_session_v09.h) · [Coordinator](src/kv_hot_cold.cpp) · [Tests](tests/test_hot_cold_v09.py) · [Stage 2B2 report](results/v09-stage2b2-report.md) |
| Admit KV sessions deterministically | UAIM Stage 1 resource contract, fixed/automatic planner over real `MemoryBudget` limits, opt-in admitted create, KV provider inspection and unified side-effect-free resource snapshot with cold-file exclusion. | [UAIM ABI](include/mmx_resource_v09.h) · [Planner](src/uaim_resource.cpp) · [Tests](tests/test_resource_v09.py) · [UAIM report](results/v10-uaim-stage1-report.md) |

These are implementation details readers can inspect in the repository. The performance numbers below are measured on one specific 4 GB laptop; they are not a claim about other hardware.

## Benchmarks

All recorded measurements below were taken on the local test host: **Intel Core i5-5200U (2 cores / 4 threads, AVX2/FMA/F16C/BMI), 4 GB DDR3, HDD, Arch Linux x86_64, no GPU**, with the model file read-only and never modified. Heavy work ran serialized through `scripts/v06-safe-run.sh` under a cgroup with `MemorySwapMax=0` and `Nice=10`.

### Full-graph forward pass — v0.6 baseline (recorded)

Configuration: 2 tokens `[9707, 11]`, `capacity=128`, `workers=2`, `buffers=2`, default tile size, `prefill_chunk=16`, one full-model eval call. Cache regime: single run without dropping page cache (model file 21.4% resident before, 54.6% after; no cache drop).

| Stage | Wall | Logical bytes | Tiles |
|---|---:|---:|---:|
| Embedding (2 rows) | 13.9 ms | 3,360 | 2 |
| Recurrent blocks (18) | 9,441.2 ms | 599,641,344 | 900 |
| Attention blocks (6) | 4,174.1 ms | 177,057,792 | 252 |
| Final RMSNorm | 5.2 ms | 8,192 | 1 |
| Tied LM head (Q6_K) | 9,331.5 ms | 417,177,600 | 398 |
| **Sum of components** | **22,965.9 ms** | **1,193,888,288** | |
| **Eval wall** | **23,007.1 ms** | measured host wall 23,009.0 ms | |

Eval `io_ns` was 36,428.6 ms and `io_wait_ns` 34,912.4 ms (summed across 2 workers); compute `compute_ns` was 3,982.0 ms. Logical bytes equal 1,193,884,928 B of tensor storage plus one extra embedding row (1,680 B × 2 tokens), because the tied `token_embd.weight` is streamed again by the head rather than cached or expanded to F32. `capacity` does not change weight bytes; KV bytes are state, not weight reads.

### Memory — v0.6 recorded run

| Metric | Value |
|---|---:|
| `MemoryBudget` limit / peak | 268,435,456 B / **50,528,278 B** (48.2 MiB) |
| Budget peak — recurrent state (persistent + shadow) | 41,525,248 B |
| Budget peak — attention KV (capacity 128) | 3,153,920 B |
| Budget peak — staging (2 workers × 2 buffers) | 4,194,304 B |
| Budget peak — activations | 1,435,904 B |
| Budget peak — hidden IO | 1,026,048 B |
| Budget peak — cache / metadata / kernel workspace | 115,328 / 77,974 / 1,024 B |
| Process RSS peak (`VmHWM`) | **72,264 KiB** (~70.6 MiB) |
| Cgroup memory peak under 768 MiB cap | 805,306,368 B (capped at 768 MiB) |
| Swap | disabled (`MemorySwapMax=0`), 0 B used |
| Budget after session destroy / model close | 65,536 B / 0 B |

**Cgroup caveat:** page cache faulted from the model file is charged to the cgroup. The recorded run reached its 768 MiB `MemoryMax`, so the kernel reclaimed page cache while streaming; there was no OOM kill and the eval returned `rc=0`. The engine's own managed peak (50.5 MB) and process RSS (~70.6 MiB) are independent of that cgroup accounting. An earlier warmer run under the same harness used 262.8 MiB cgroup peak.

### Native generation — v0.7 observed run

| Metric | Observed |
|---|---:|
| Prompt | `The capital of France is` → 5 tokens `[760, 6511, 314, 9338, 369]` |
| Greedy output | `[11751, 13]` → **` Paris.`** |
| Stop reason | `MAX_NEW_TOKENS` (max 2) |
| Tokens evaluated | 7 (5 prompt + 2 generated, each token committed) |
| Prefill time | 19.12 s |
| Per-token eval loop | 34.85 s |
| Total wall | 53.97 s |
| Managed budget peak during probe | 48,472,470 B (budget limit 160 MiB) |

This is a single observed run from the native generator with workspace logits parity against the legacy session path (all 248,320 logits within 1e-5). It is **not** a formal throughput benchmark: at ~54 s for 5 prompt + 2 generated tokens, this is seconds per token on the 4 GB HDD laptop.

### Full-graph verification — v0.7 (recorded)

`tests/test_fullgraph_v07.py` under `scripts/v06-safe-run.sh` (`MemoryMax=384M`, `MemorySwapMax=0`): **5/5 tests passed in 791.55 s** (independent double-precision oracle stream build 332.54 s; budget returned to 0 B after every case; cgroup swap 0 B). Every case compares all **248,320 logits**.

| Case | Result |
|---|---|
| Fresh prefills 1 / 2 / 4 / 8 / 16 tokens vs oracle | max abs `4.530e-06` (1 token, index 89,936; ref −2.041124, got −2.041120); others `2.861e-06`–`3.338e-06`; max rel for `\|ref\|≥0.01` ≤ `2.37e-04` |
| Persistent continuation 1+1+2+4+8 = 16 (recurrent state + 6 KV caches) | same envelope: `4.530e-06`, `2.980e-06`, `3.099e-06`, `2.861e-06`, `3.338e-06`; fresh 1-token `4.530e-06`; bit-identical determinism (`0.0` diff) |
| Chunked vs sequential prefill (16 / 8 / 4) | max abs `0.0` for chunks 8 and 4 vs sequential; all vs oracle `3.338e-06`; wall 18.79 s / 28.69 s / 57.21 s |
| IO fault rollback (first / mid / late tensors), EOF, pre-cancel, cancel at 0.1 s | all return `MMX_E_IO` / `MMX_E_EOF` / `MMX_E_CANCELLED`; length 2, budget current 20,467,787 B, all 248,320 caller sentinels untouched, `tokens_evaluated=0`; retry then matches oracle ≤ `3.815e-06`; reset is bit-identical |
| AVX2 vs forced scalar (`MMX_FORCE_SCALAR=1`) | both vs oracle `2.980e-06`; scalar vs AVX2 `0.0`; wall 18.385 s vs 19.441 s |

Tolerances are the v0.6 bounds, unchanged: oracle `1e-2 / 5e-3`, path equivalence `1e-4 / 1e-4`, chunked `5e-4 / 5e-4`, scalar parity `1e-6 / 1e-5`. Full report: [results/v07-task1-verification.md](results/v07-task1-verification.md) and JSON/log artifacts.

### Memory, storage, and cache — v0.7 matrix (recorded)

`scripts/run_v07_memory_bench.py` under `scripts/v06-safe-run.sh` (`MemoryMax=768M`, `MemorySwapMax=0`): 16 configurations, one isolated child process each, same 2-token eval `[9707, 11]`, all 16 producing **identical logits** (SHA-256 `b2fac519…`, argmax `[220]`). Full 16-row table: [results/v07-memory-report.md](results/v07-memory-report.md).

| Configuration | Wall s | Physical read MB | Hit est. | Cache before/cond/after MB | Engine budget MB | RSS MiB |
|---|---:|---:|---:|---|---:|---:|
| cold_default (`DONTNEED` drop, fadvise none) | 27.82 | 1198.9 | 0.00 | 0 / 0 / 685 | 50.5 | 74.7 |
| cold_sequential | 20.02 | 1276.0 | 0.00 | 685 / 0 / 688 | 50.5 | 74.8 |
| cold_willneed | 24.13 | 1234.1 | 0.00 | 715 / 0 / 678 | 50.5 | 74.8 |
| warm_default_first / repeat | 11.54 / **10.76** | 598.4 / **573.8** | 0.50 / **0.52** | 692 / 692 / 678 · 685 / 685 / 683 | 50.5 | 74.7 / 76.6 |
| warm_dontneed_after | 24.71 | 1370.3 | 0.00 | 455 / 455 / **60** | 50.5 | 74.8 |
| workers1_buffers1 | 18.62 | 1206.9 | 0.00 | 60 / 60 / 241 | **47.4** | 71.7 |
| tile_256k / 512k / 2M / 4M (warm sweep) | 26.11 / 22.53 / 18.55 / 18.56 | 755.6 / 1144.2 / 1094.6 / 1080.0 | 0.37 / 0.04 / 0.08 / 0.10 | — | 47.4 / 48.4 / 54.7 / **63.1** | 72.3 / 72.8 / 79.0 / **86.8** |

The 1 MiB default row is `cold_default` above; the dedicated `tile_*` sweep ran with the cache kept.

Key observed findings:

- **Cold vs warm dominates.** With the file cache dropped, each eval physically reads 1.20–1.28 GB (≈ logical 1.194 GB) and takes 20.0–27.8 s. With ~690 MB already resident, repeated default runs read 574–598 MB physically (≈ 50–52% served by page cache) and take **10.8–11.5 s** — roughly half. Engine-managed peak stays 50.5 MB either way.
- **Page cache cannot hold the full model under a 768 MiB scope cap.** The model file is 1.204 GB; the scope's charged page cache hits the 768 MiB cap (805 MB including RSS), so earlier cached pages get reclaimed as new misses are charged. The engine itself never exceeds its **50.5 MB** budget peak (recurrent states 41.5 MB, KV 3.2 MB, staging 2–4 MB, activations 1.4 MB, metadata 78 KB, hidden IO 1.0 MB) and process RSS peak is 72–87 MiB.
- **`posix_fadvise` hints do not beat default streaming here.** Cold `sequential`/`willneed` did not reduce physical reads; warm versions reached only 12–15% hits; `dontneed_after` evicted the cache to 60 MB after the run and forced 1,370 MB of physical reads. Keep `MMX_V06_FADVISE=none` as default. Hints are advisory and cannot override cgroup caps or host reclaim.
- **Worker/buffer/tile sweep is a memory trade, not a speed win.** `workers=1, buffers=1` drops engine budget to 47.4 MB and RSS to 71.7 MiB; larger tiles (2M/4M) raise budget to 54.7/63.1 MB and RSS to 79.0/86.8 MiB with no wall-time gain (18.55/18.56 s). Default 2 workers × 2 buffers × 1 MiB tile remains the recommended setting.
- **Memory accounting is separated cleanly.** Engine budget 47–63 MB; RSS 72–87 MiB; scope cgroup peak up to 805 MB only because model page cache is charged to the scope. Scope swap is strictly 0 (`MemorySwapMax=0`); host `/dev/zram0` is configured outside MicroMaxxer and its host-wide swap deltas (PSI and `/proc/vmstat` are host-wide) come from other processes.
- **Tied LM head reuse audit:** `token_embd.weight` is Q6_K 417,177,600 B and is re-streamed once per eval by the tied head (417 MB); the embedding phase reads only prompt rows (1,680 B each), so there is nothing to reuse. Retaining raw Q6_K (417 MB) exceeds the 50.5 MB engine peak and the 256 MiB default budget; F32 expansion would need 2,034,237,440 B (~2.03 GB), infeasible on this host. No in-budget partial reuse exists; the only lever is OS page cache, measured above. No custom swap manager or weight cache was added.

### Compressed KV and v0.8 real-model runs (recorded)

All v0.8 real-model runs used `scripts/v06-safe-run.sh` with `MemoryMax=1280M`, `MemorySwapMax=0` (swap used: 0 B), the read-only 2B model, and prompt `The capital of France is` = `[760, 6511, 314, 9338, 369]`.

**Correctness against exact v0.7 behavior:**

| Test | Observed | Declared v0.8 bound |
|---|---|---:|
| EXACT cache vs v0.6 session (all 248,320 logits) | `max_abs = 0.0`, `rel_rms = 0.0`, greedy identical | v0.7 bounds unchanged |
| INT8 continuation logits vs exact | `max_abs = 0.07897`, `rel_rms = 0.007800` | `0.25 / 0.02` |
| INT4 group-32 continuation logits vs exact | `max_abs = 0.42459`, `rel_rms = 0.036267` | `0.75 / 0.08` |
| Shared cross-layer codec continuation logits (m=64, 16 levels) | `max_abs = 0.02825`, `rel_rms = 0.002593`, greedy token 13 matched | `6.0 / 0.35` |
| Shared codec reconstruction (28 captured tokens) | relative error `5.20e-5` vs baseline 1.028 | — |
| Prefill (same 5-token chunk) vs exact | `0.0` for all backends (in-chunk rows are exact) | — |

On the final build, `tests/test_session_v08.py` passed 3/3 in 262.93 s Release AVX2 and 225.31 s forced scalar; `tests/test_shared_codec_v08.py` passed 1/1 in 97.74 s Release AVX2, 118.80 s forced scalar and 294.65 s Release ASan+UBSan. Earlier runs measured 219.47 s / 116.68 s (session) and 50.87 s / 59.06 s / 367.62 s (shared). Cache rollback, cancellation, reset, multi-turn continuation and budget restoration were exercised for every backend. On the final build, synthetic backend tests passed 8/8 in Release AVX2 (2.48 s), forced scalar (2.78 s), Debug ASan+UBSan (6.51 s), UBSan-only (4.58 s), and TSan (10.50 s) with zero sanitizer diagnostics (earlier runs 2.5–3 / 2.66 / 9.21 / 5.27 / 14.68 s). Logs: `results/v08-*-final.log`.

**KV memory and attention kernel cost** (`--mode micro`, 7.9 s, final build, contexts 128/512/1024/4096, synthetic K/V template, six layers, one query at the last position):

| Kind | Persistent B/token | Bytes @128 / 512 / 1024 / 4096 | Attention ms @128 / 512 / 1024 / 4096 |
|---|---:|---|---|
| EXACT | 24,576 | 3.15 / 12.58 / 25.17 / 100.66 MB | 4.62 / 27.84 / 57.03 / 675.26 |
| INT8 | 6,240 | 0.80 / 3.19 / 6.39 / 25.56 MB | 1.71 / 4.94 / 10.08 / 46.75 |
| INT4 group-32 | 3,840 | 0.49 / 1.97 / 3.93 / 15.73 MB | 9.24 / 36.17 / 71.43 / 290.13 |
| SHARED | 32 code B/tok + fixed | 2.53 / 2.54 / 2.56 / 2.66 MB persistent | 7.39 / 25.94 / 49.37 / 199.02 |

The shared backend's persistent total includes 32 B/token INT4 codes, **884,736 B** of fixed exact recent-window/sink/undo rows, **1,643,528 B** of metadata including the codec, and scratch. Its amortized `bytes_per_token` is 6,944 at context 128, 1,760 at 512, 896 at 1,024 and 248 at 4,096 — not a flat 2 KB/token claim. The micro relative errors at context 128 are 0.00739 (INT8), 0.10264 (INT4 group-32); the shared codec is fitted to real activations so its synthetic-data error is out of distribution and not reported. The earlier run in `results/v08-micro.json` (10.8 s) recorded identical memory bytes and errors with slower timings (EXACT attention 8.62 / 42.91 / 125.46 / 1,066.97 ms); both runs are kept.

**Real autoregressive timing** (`--mode e2e --gen-tokens 8`, after four page-cache conditioning passes so all four backends recorded 0 physical read bytes; each generated the identical 8-token greedy sequence `[11751, 13, 198, 760, 6511, 314, 9338, 369]`):

| Backend | Prefill s | Decode ms/token | Decode tok/s | Persistent cache B | Budget peak B | RSS B |
|---|---:|---:|---:|---:|---:|---:|
| EXACT | 3.613 | 2,135.4 | 0.468 | 1,573,536 | 50,243,126 | 76,738,560 |
| INT8 | 3.486 | 2,081.6 | 0.480 | 400,032 | 50,243,126 | 76,267,520 |
| INT4 g32 | 3.393 | 2,115.4 | 0.473 | 246,432 | 50,243,126 | 76,267,520 |
| SHARED | 3.442 | 2,070.3 | 0.483 | 2,530,312 | 51,205,278 | 77,729,792 |

The v0.7 baseline at the same 1.25 GiB operating point is 2.21–2.23 s/token (~0.45 tok/s) and 3.53–3.57 s prefill. v0.8 timings sit in the same band, so **no inference speedup from KV compression is claimed**. At context 128 exact KV is only 3.0 MiB (~6.2% of the 50.5 MB engine budget peak); compression is justified for larger contexts and future cold-tiering. An earlier, incompletely conditioned run spent 844 MB of disk reads on EXACT (0.286 tok/s) and 187 MB on SHARED (0.327 tok/s) while still generating identical tokens, showing how much the 1.2 GB model's OS page-cache residency dominates on this laptop. Consolidated report: `results/v08-final-report.md` (scope, validation, all measured tables, limitations, files changed, reproduction commands).

Raw data: `results/v08-micro-final.json` (final build; earlier `results/v08-micro.json`), `results/v08-e2e.json` (valid warm run; the final-build retry aborted without writing because page-cache conditioning did not converge, see `results/v08-e2e-final.log`), `results/v08-e2e-cold.json`, `results/v08-session-metrics-scalar-final.json`, `results/v08-shared-metrics-scalar-final.json`, `results/v08-shared-metrics-asan-release-final.json`, `results/v08-codec-train.json`.

### Cold KV storage and streaming attention — v0.9 Stage 1/2A/2B1 (recorded)

**Stage 2A cold-store benchmark** (6 layers × 4096 tokens/layer, 3 repeated safe runs per block size, `/tmp` tmpfs, no real-HDD claim in Stage 2A): cold file bytes ~25.60–25.88 MB depending on block size, wire overhead 0.156–1.235%, bounded scratch 25,024 / 41,664 / 74,944 / 141,504 B for 16/32/64/128 tokens/block. Post-fadvise read latency 69.5 / 121.3 / 228.7 / 445.2 µs and throughput 204 / 239 / 255 / 258 MiB/s; CRC-64 is 69–85% of read wall time on tmpfs. Cold file bytes sit in OS page cache (~25.6 MB), not process RSS (~20–21 MB); the engine reservation stays at scratch + metadata (~287–404 KB). Full detail: [Stage 2A report](results/v09-stage2a-report.md).

**Stage 2B1 cold attention benchmark** (single-layer single-token decode, synthetic committed blocks, 9 measured passes after one warmup; contexts 128/512/1024/2048/4096 × block size 16/64/256; warm vs best-effort cold with per-file `fsync` + `POSIX_FADV_DONTNEED`, no global cache drop). These are attention-layer timings only — **no tokens/sec claim**. Backing measured explicitly: `/tmp` tmpfs and a unique temp directory on `/home/aakaa` (`/dev/sda2`, ext4, rotational=1; removed after run):

| Backing | Config (block, ctx) | Cold blocks | Bytes read/decode | Warm median ms | Best-effort cold median ms (min–max) | Cold `pread` ms | Cold CRC ms | Cold arithmetic ms | Scratch B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tmpfs `/tmp` | 16, 4096 | 256 | 4,296,704 | 22.75 | 22.94 (21.14–25.82) | 1.51 | 13.63 | 7.40 | 41,344 |
| tmpfs `/tmp` | 64, 4096 | 64 | 4,269,056 | 23.11 | 22.75 (20.75–23.30) | 1.19 | 13.46 | 7.44 | 91,264 |
| tmpfs `/tmp` | 256, 4096 | 16 | 4,262,144 | 23.26 | 23.46 (20.74–24.24) | 0.86 | 13.69 | 8.20 | 290,944 |
| HDD `/dev/sda2` | 16, 4096 | 256 | 4,296,704 | 22.72 | 55.12 (51.94–153.70) | 26.82 | 18.95 | 9.99 | 41,344 |
| HDD `/dev/sda2` | 64, 4096 | 64 | 4,269,056 | 22.05 | 65.15 (59.41–181.94) | 38.07 | 16.38 | 9.42 | 91,264 |
| HDD `/dev/sda2` | 256, 4096 | 16 | 4,262,144 | 22.84 | 64.73 (60.73–81.17) | 40.76 | 14.30 | 8.42 | 290,944 |

At smaller contexts HDD cold medians scale with bytes read: 1.12/1.27/1.17 ms at 128, 3.63/4.44/4.48 ms at 512, 6.26/7.41/8.27 ms at 1024, 12.29/14.62/15.56 ms at 2048 (block 16/64/256). On tmpfs cold and warm are indistinguishable. Every decode rereads and re-CRCs every cold block; on the real HDD at context 4096 that reread dominates latency (~2.4–2.9× warm median). The cold numbers are conditioned under background desktop load with advisory cache eviction, so they are indications, not quiesced-disk guarantees. Correctness against the resident v0.8 INT8 oracle stayed at `max_abs` 1.04e-7–1.64e-7 (adversarial 9.54e-7) over contexts up to 4096, far inside the declared 1.5e-5 / 3e-6 / 0.9999999 bounds. Raw data: `results/v09-stage2b1-bench-tmpfs-final.json`, `results/v09-stage2b1-bench-hdd-final.json`. Full detail: [Stage 2B1 report](results/v09-stage2b1-report.md).

**UAIM Stage 1 four-variant real-model benchmark** (`scripts/bench_uaim_v10.py`, serialized under `scripts/v06-safe-run.sh` with `MemoryMax=1280M`, context 64, identical deterministic 64-token sequences, `B=16`, `E=16`, `H=48`, `P=16`, two eval calls 56+8 tokens, cold files on `/home/aakaa` `/dev/sda2` ext4 rotational=1 HDD and removed after each run; 2 warm passes + 1 best-effort cold pass per variant with alternating order; cold is advisory `fsync` + `POSIX_FADV_DONTNEED`, not quiesced-disk guarantees). All 12 runs completed without error and produced logits within `max_abs = 2.86e-06`, `rms = 3.92e-07`, `rel_rms = 3.80e-10` of the v0.8 resident reference; all runs recorded `budget_rejected_reservations = 0` and budget returned to the 65,536 B model baseline after session destroy.

| Variant | Admission (H) | Warm eval range ms (2 passes) | Warm tok/s range | Warm P2 cold/attn ms | Best-effort cold eval ms | Cold tok/s | Cold P2 cold/attn ms |
|---|---|---:|---:|---:|---:|---:|---:|
| v0.8 resident INT8 | legacy resident, H=64 | 78,255.6–89,690.2 | 0.714–0.818 | 7.165–7.302 | 73,790.1 | 0.867 | 5.163 |
| v0.9 fixed hot/cold | legacy create, H=48 | 75,870.6–113,707.4 | 0.563–0.844 | 7.051–141.293 | 73,358.9 | 0.872 | 142.649 |
| UAIM fixed | admitted, H=48 | 72,036.0–132,495.2 | 0.483–0.888 | 6.662–7.050 | 73,895.8 | 0.866 | 156.269 |
| UAIM automatic | admitted, chosen H=48 (6 candidates) | 75,689.1–111,333.1 | 0.575–0.846 | 6.076–6.663 | 77,652.2 | 0.824 | 357.692 |

UAIM fixed and automatic selected the same `H=48` geometry and produced identical working-set/budget snapshots: `session_managed_resident_bytes = 21,340,651` (breakdown `[0, 0, 437,120, 9,323, 0, 0, 20,201,472, 299,520, 393,216]` matching the create delta byte-for-byte), hot KV data 399,360 B (resident v0.8) vs 299,520 B (`H=48`), `cold_file_bytes = 105,248` excluded from resident RAM/budget, phase-2 cold read 100,704 B in 6 calls, `budget_total_peak = 50,852,022` B (v0.8 50,510,774 B), rejected reservations 0. Phase-2 cold attention showed the HDD stall in some passes (142–358 ms vs ~6–7 ms cached); order/page-cache effects dominated warm timings (first pass 89–132 s vs 72–78 s in pass 1). `reserve_bytes = 33,554,432` supplied eval headroom (shadow recurrent state, hidden/logits scratch), since an exact create-footprint budget admits create but fails the first eval with `MMX_E_BUDGET`. Full tables, snapshots, cgroup/process memory bounds, limits and GO/NO-GO: [UAIM Stage 1 report](results/v10-uaim-stage1-report.md); raw JSON `results/v10-uaim-stage1-bench.json`.

### Verification results

| Suite | Result | Time |
|---|---|---:|
| v0.9 Stage 2A cold-store suite (Release AVX2 / scalar / ASan+UBSan / TSan) | 6/6 each | <1–3 s each |
| v0.9 Stage 2B1 cold-attention suite (Release AVX2 / scalar / ASan+UBSan / TSan) | 12/12 each, zero sanitizer errors | 2.6 / 2.7 / 4.5 / 5.2 s |
| v0.8 synthetic KV backend suite re-run under v0.9 (Release / scalar / ASan+UBSan / TSan) | 10/10 each | — |
| Release CTest v0.9 entries 19–20 (`v09-cold-store-correctness`, `v09-cold-attention-correctness`) | Passed (cold attention 2.6 s) | — |
| v0.9 Stage 2B2 hot/cold session suite (Release / scalar / ASan+UBSan / TSan) | 15/15 each (1 real-model skipped in non-real modes), zero sanitizer errors; real-model release 15/15 | 8.2 / 8.2 / 15.4 / 23.1 / 279.9 s |
| v10 UAIM Stage 1 suite (Release / forced scalar / ASan+UBSan / TSan) | 18/18 each (3 real-model cases skipped in non-real modes), zero sanitizer diagnostics | 0.64 / 0.38 / 2.93 / 9.65 s |
| v10 UAIM Stage 1 real-model suite (Release, `MMX_V10_REAL_SESSION=1`) | 18/18 passed (all 17 required cases + invalid-inspect case) | 155.82 s |
| Release CTest UAIM entry 22 (`v10-uaim-resource-correctness`) | Passed; UAIM exact footprint/automatic-plan checks also passed | 1.04 s |
| Release CTest full suite after UAIM (22 entries, serialized; ranges 1–11 / 12–15 / 16–22) | 22/22 passed (range 16–22 rerun green after a 1,780 s wrapper timeout on the earlier combined invocation; no test failed or changed) | 372.87 / 1,287.18 / 399.79 s |
| v0.8 synthetic KV backend suite (Release AVX2 / scalar / ASan+UBSan / UBSan / TSan, final build) | 8/8 each, zero sanitizer errors | 2.48 / 2.78 / 6.51 / 4.58 / 10.50 s |
| v0.8 real session test (Release AVX2 / forced scalar, final build) | 3/3 each | 262.93 s / 225.31 s |
| v0.8 real shared codec test (Release AVX2 / forced scalar / Release ASan+UBSan, final build) | 1/1 each, zero sanitizer diagnostics | 97.74 s / 118.80 s / 294.65 s |
| Release CTest v0.8 entries 16–18 (`ctest -R v08`, final build) | 3/3 passed (kv 2.48 s, session 262.93 s, shared 97.74 s) | 363.38 s |
| Release CTest (v0.2–v0.6, 12 entries, 114 Python cases) | 12/12 passed | 391.75 s |
| Release CTest v0.7 regression (v0.2–v0.7 entries 1–14; excludes long full-graph entry, which passed separately 5/5) | 14/14 passed | 619.02 s |
| Forced scalar (`MMX_FORCE_SCALAR=1`, v0.6 suites) | 5/5 passed | 301.71 s |
| Debug ASan+UBSan group A (entries 1–8) | 8/8 passed, no sanitizer errors | 406.86 s |
| Debug ASan+UBSan group B (entries 9–12) | 4/4 passed, no sanitizer errors | 1,286.64 s |
| Debug ASan+UBSan v0.7 tokenizer + generator (entries 13–14) | 2/2 passed, no sanitizer errors | 992.96 s |
| v0.7 tokenizer tests (CTest entry) | 9/9 passed | 7.82 s |
| v0.7 generator tests (CTest entry: sampler, validation, mock, real greedy) | 5/5 passed | 206.99 s |
| v0.7 full-graph verification (all 248,320 logits, continuation, chunking, rollback/cancel, scalar) | 5/5 passed | 791.55 s |

Full-model logits against the independent double oracle: **worst absolute difference 4.53e-06** across all 248,320 logits at index 89,936 (reference −2.041124, production −2.041120; relative 2.22e-06), tolerance `1e-2 / 5e-3`. Production prefill-vs-chunked and reset equivalence uses `1e-4 / 1e-4`; forced-scalar parity `1e-6 / 1e-5`; block-level vs oracle `3e-5 / 1e-3`. Logs and artifacts: [v0.6 test log](results/v06-fullgraph-tests.log), [v0.6 Stage 2 report](results/v06-stage2-report.md).

## Architecture

```mermaid
flowchart TD
    GGUF[(Read-only GGUF model)] --> MODEL[Model validation and 24-block plan]
    MODEL --> TOK[Native GPT-2/Qwen35 tokenizer]
    MODEL --> SESS[Session state: 18 recurrent states + 6 KV caches]
    TOK --> GEN[Generator: prompt, sampling, stop rules]
    GEN --> SESS
    SESS --> WS[Eval workspace: shadow state, hidden, logits]
    GEN --> WS
    WS --> LAYERS[24 block executors + final norm + tied Q6_K head]
    LAYERS --> SAMP[Sampler: greedy, temp, top-K, top-P, repetition]
    SAMP --> GEN
    BUDGET[MemoryBudget: 9 categories] -.-> SESS
    BUDGET -.-> WS
    BUDGET -.-> STREAM[TileStream: pread, staging ring, 2 workers]
    BUDGET -.-> COLD[INT8 cold-block store on explicit file path]
    COLD --> ATT[v0.9 streaming cold-block attention: online softmax, hot INT8 tail]
    HC[v0.9 Stage 2B2 hot/cold session: H hot INT8 + B/E demotion] --> COLD
    HC --> ATT
    SESS -.-> HC
    UAIM[UAIM Stage 1: planner + admitted create + resource inspect] -.-> HC
    UAIM -.-> BUDGET
    LAYERS --> STREAM
    STREAM --> GGUF
    GEN --> ABI[libmmx-tensor.so C ABI]
    ABI -. future .-> BLOOD[Blood control plane]
```

Model validation happens once at open and produces a descriptor plan with exact tensor storage. The session owns persistent recurrent state and attention KV cache, reserved through `MemoryBudget`. Evaluation reserves a shadow recurrent state, stages KV appends, streams layer weights through `TileStream`, and commits atomically. The v0.7 workspace preallocates the shadow state, hidden ping-pong buffers, logits and sampler arrays once; generation reuses them without per-token heap allocation, and the sampler reads the logits view in place. v0.9 adds an explicit-path cold store for committed INT8 KV blocks, streaming cold-block attention, and an opt-in hot/cold session that bounds resident INT8 KV to `H` tokens and demotes complete blocks to the cold file; the v0.8 resident path remains the reference and fallback. v10 UAIM Stage 1 wraps that session with a deterministic budget-checked admission planner and unified resource inspection; `MemoryBudget` remains the sole accounting authority and cold file bytes never count as resident RAM. The public C ABI in `libmmx-tensor.so` is the boundary intended for future external control planes; the engine itself does not depend on Blood.

<details>
<summary><strong>Repository structure</strong></summary>

```text
micromaxxer-v0.1/
├── include/                      # Public C ABIs and shared C++ math/IO headers
│   ├── mmx_tensor.h               # v0.2/v0.3 tensor + stream C ABI
│   ├── mmx_model_v06.h            # Model open/info/close and plans
│   ├── mmx_session_v06.h          # Persistent session eval/reset/profile
│   ├── mmx_eval_v07.h             # Allocation-free eval workspace
│   ├── mmx_tokenizer_v07.h        # Tokenizer C ABI
│   ├── mmx_generate_v07.h         # Sampler + generator C ABI
│   ├── mmx_kv_cache.h             # v0.8 compressed KV cache C ABI
│   ├── mmx_attention_v08.h        # v0.8 cache-backed attention runner ABI
│   ├── mmx_session_v08.h          # v0.8 session/capture/training ABI
│   ├── mmx_fault_v09.h            # v0.9 test-only fault injection header
│   ├── mmx_kv_cold_store.h        # v0.9 Stage 2A/2B1 cold-block store ABI
│   ├── mmx_kv_cold_attention.h    # v0.9 Stage 2B1/2B2 cold attention ABI
│   ├── mmx_session_v09.h          # v0.9 Stage 2B2 hot/cold session ABI
│   ├── mmx_resource_v09.h         # v10 UAIM Stage 1 resource contract/planner ABI
│   ├── mmx_resource_v08.h         # Future tier/scheduler interface contracts
│   └── mmx_unicode_v07.hpp        # Generated Unicode category/whitespace table
├── src/                          # Native C++20 engine
│   ├── stream.cpp, budget.cpp     # TileStream and MemoryBudget
│   ├── kernels*.cpp, matvec.cpp   # Scalar + AVX2 quantized kernels
│   ├── model_v06.cpp              # GGUF validation and block plan
│   ├── layer_recurrent_v06.cpp    # 18 recurrent block executor
│   ├── layer_attention_v06.cpp    # 6 attention block executor
│   ├── session_v06.cpp            # Transactional session + v0.7 workspace
│   ├── tokenizer_v07.cpp          # Native BPE tokenizer
│   ├── generate_v07.cpp           # Sampler + autoregressive generator
│   ├── kv_cache.cpp               # Exact/INT8/INT4 backends, transactions, budget
│   ├── kv_codec_runtime.cpp       # Shared cross-layer codec runtime + cache
│   ├── kv_codec_train.cpp         # CPU codec fitter and error metrics
│   ├── layer_attention_v08.cpp    # Cache-backed attention block runner
│   ├── kv_cold_store.cpp          # v0.9 Stage 2A/2B1 cold store + enumeration
│   ├── kv_cold_store_internal.hpp # Cold store internal cursor/validation API
│   ├── kv_cold_attention.cpp      # v0.9 Stage 2B1/2B2 streaming cold attention
│   ├── kv_hot_cold.cpp            # v0.9 Stage 2B2 hot/cold coordinator
│   ├── uaim_resource.cpp          # v10 UAIM Stage 1 planner/validation
│   └── session_v06.cpp            # also v0.9 hot/cold + UAIM admitted session paths
├── tests/                        # Python test suites + independent C++ oracles
│   ├── oracle_*.cpp               # Test-only double-precision references
│   ├── helper_int8_v09.cpp        # Test helper deciding INT8 KV blocks
│   ├── helper_v09.cpp             # Test helper exposing hot/cold internals
│   ├── v06_common.py              # ctypes harness, budget helpers, full oracle path
│   ├── v09_common.py              # v0.9 ctypes bindings, CRC-64, block fixtures
│   ├── v09_session_common.py      # Stage 2B2 session bindings/helpers
│   ├── v10_uaim_common.py         # UAIM Stage 1 bindings/helpers
│   ├── ref_tokenizer_v07.py       # Independent tokenizer reference
│   └── test_*.py                  # v0.2–v0.9 + UAIM suites
├── scripts/                      # Benchmarks, safe runner, Unicode table generator
├── results/                      # Recorded logs, benchmark JSON, architecture reports
├── docs/                         # Research notes and README assets
├── python/                       # Optional Python GGUF inspection/harness helpers
├── CMakeLists.txt                # Builds libmmx-tensor.so, oracles and CTest entries
├── DEVELOPMENT.md                # Version-by-version implementation record
└── ROADMAP.md                    # Milestones from streaming proof to Blood/scale-out
```

</details>

## Technology stack

| Layer | Technologies |
| :--- | :--- |
| Language / build | C++20, CMake 3.20+, GCC with target attributes for AVX2 |
| Runtime | Native shared library (`libmmx-tensor.so`) with a C ABI; pthreads for the two compute workers and I/O thread |
| Model format | GGUF v3 metadata and tensor descriptors, read-only file I/O via `pread()` |
| Quantization | Q6_K decode/tensor operations, Q4_0/Q4_1/F32 row kernels, scalar fallback |
| Model | Local Qwen3.5 2B Q4_0 GGUF (`qwen35` architecture, tied Q6_K LM head, 24 blocks) |
| Tokenizer | Native GPT-2 byte-level BPE with `qwen35` pre-tokenizer and generated Unicode tables |
| Generation | Workspace eval, in-place logits view, preallocated sampler, SplitMix64 RNG |
| Memory | `MemoryBudget` (nine categories), bounded staging ring, cgroup/swap-disabled safety runner |
| Verification | Python `unittest` + `ctypes`, independent double-precision C++ oracles, ASan/UBSan builds |

## Setup

Build and run on Linux x86_64. The commands below assume Arch Linux (the test host) and a read-only local copy of the model GGUF; the model itself is not included in this repository.

### 1. Install build dependencies

```bash
sudo pacman -S --needed base-devel cmake python
```

### 2. Build the native library and test binaries

```bash
git clone https://github.com/Arman-Khan-24/MiroMaxxer.git
cd MiroMaxxer

cmake -S . -B build-v06 -DCMAKE_BUILD_TYPE=Release
cmake --build build-v06 -j2
```

This builds `build-v06/libmmx-tensor.so`, the test-only oracle libraries, and the original `mmx-streambench` binary. The library has no dependency on llama.cpp, ggml, or a GPU runtime.

### 3. Point the tests at your model file

The validation suite expects a read-only Qwen3.5 2B Q4_0 GGUF with this repository's verified layout. By default it looks at the local path recorded in `tests/v06_common.py`; override it without editing source:

```bash
export MMX_MODEL_PATH=/path/to/your/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf
```

The model is never written to or modified.

### 4. Run the test suite

```bash
ctest --test-dir build-v06 --output-on-failure
```

The heavy full-model tests take several minutes and expect the model path above. On a memory-constrained host, serialize heavy work through the provided safety runner, which refuses to start unless at least 1 GiB is available and runs under a cgroup with swap disabled. Optional `MMX_TEST_MEMORY_LOW` / `MMX_TEST_MEMORY_MIN` environment variables are forwarded as systemd cgroup `MemoryLow=` / `MemoryMin=` properties; on this host they cannot protect the model page cache because the parent user slices have `memory.low`/`memory.min` 0, so global reclaim still applies. The v0.8 e2e benchmark therefore aborts without writing results if its page-cache conditioning passes do not converge:

```bash
MMX_TEST_MEMORY_MAX=768M ./scripts/v06-safe-run.sh \
  ctest --test-dir build-v06 -R v06-session-correctness --output-on-failure
```

Focused v0.7 suites and benchmarks:

```bash
python3 tests/test_tokenizer_v07.py build-v06/libmmx-tensor.so
python3 tests/test_generate_v07.py build-v06/libmmx-tensor.so
MMX_TEST_MEMORY_MAX=384M ./scripts/v06-safe-run.sh python3 tests/test_fullgraph_v07.py
MMX_TEST_MEMORY_MAX=768M ./scripts/v06-safe-run.sh python3 scripts/run_v07_memory_bench.py
```

Focused v0.8 compressed-KV suites and benchmarks:

```bash
MMX_TEST_MEMORY_MAX=1280M ./scripts/v06-safe-run.sh \
  python3 tests/test_session_v08.py build-v06/libmmx-tensor.so \
  build-v06/libmmx-oracle-recurrent-v05.so \
  build-v06/libmmx-oracle-attention-v05.so build-v06/libmmx-oracle-v06.so
MMX_TEST_MEMORY_MAX=1280M ./scripts/v06-safe-run.sh \
  python3 tests/test_shared_codec_v08.py build-v06/libmmx-tensor.so \
  build-v06/libmmx-oracle-recurrent-v05.so \
  build-v06/libmmx-oracle-attention-v05.so build-v06/libmmx-oracle-v06.so
MMX_TEST_MEMORY_MAX=1280M ./scripts/v06-safe-run.sh \
  python3 scripts/train_codec_v08.py --out results/v08_codec_m64.bin \
  --tokens 36 --m 64 --levels 16 --iters 2 --seed 7 \
  --lib build-v06/libmmx-tensor.so
MMX_TEST_MEMORY_MAX=768M ./scripts/v06-safe-run.sh \
  python3 scripts/bench_v08.py --mode micro --contexts 128,512,1024,4096 \
  --codec results/v08_codec_m64.bin --out results/v08-micro-final.json \
  --lib build-v06/libmmx-tensor.so
MMX_TEST_MEMORY_MAX=1280M ./scripts/v06-safe-run.sh \
  python3 scripts/bench_v08.py --mode e2e --gen-tokens 8 \
  --codec results/v08_codec_m64.bin --out results/v08-e2e.json \
  --lib build-v06/libmmx-tensor.so
```

Focused v0.9 cold-store and cold-attention suites and benchmarks (tmpfs or an explicit real-HDD work directory):

```bash
MMX_TEST_MEMORY_MAX=640M ./scripts/v06-safe-run.sh \
  python3 tests/test_cold_store_v09.py build-v06/libmmx-tensor.so \
  build-v06/libmmx-int8-dump-v09.so
MMX_TEST_MEMORY_MAX=640M ./scripts/v06-safe-run.sh \
  python3 tests/test_cold_attention_v09.py build-v06/libmmx-tensor.so \
  build-v06/libmmx-int8-dump-v09.so
MMX_TEST_MEMORY_MAX=900M ./scripts/v06-safe-run.sh \
  python3 scripts/bench_cold_attention_v09.py build-v06/libmmx-tensor.so \
  results/v09-stage2b1-bench-local.json 5 /tmp 16,64,256
```

For a real rotational-disk measurement, pass a disposable work directory on the HDD (never the model directory); the benchmark creates and removes its own temp subdirectory and reports the backing filesystem/device/rotational flag. `scripts/bench_cold_store_v09.py build-v06/libmmx-tensor.so [out.json] [runs]` runs the Stage 2A storage microbenchmark.

Focused v0.9 Stage 2B2 and UAIM Stage 1 suites and benchmark (builds include `libmmx-test-v09.so`):

```bash
MMX_TEST_MEMORY_MAX=768M ./scripts/v06-safe-run.sh \
  python3 tests/test_hot_cold_v09.py build-v06/libmmx-tensor.so \
  build-v06/libmmx-oracle-recurrent-v05.so \
  build-v06/libmmx-oracle-attention-v05.so build-v06/libmmx-oracle-v06.so \
  build-v06/libmmx-test-v09.so
MMX_TEST_MEMORY_MAX=1536M ./scripts/v06-safe-run.sh \
  env MMX_V09_REAL_SESSION=1 python3 tests/test_hot_cold_v09.py \
  build-v06/libmmx-tensor.so build-v06/libmmx-oracle-recurrent-v05.so \
  build-v06/libmmx-oracle-attention-v05.so build-v06/libmmx-oracle-v06.so \
  build-v06/libmmx-test-v09.so
MMX_TEST_MEMORY_MAX=1280M ./scripts/v06-safe-run.sh \
  python3 tests/test_resource_v09.py build-v06/libmmx-tensor.so \
  build-v06/libmmx-oracle-recurrent-v05.so \
  build-v06/libmmx-oracle-attention-v05.so build-v06/libmmx-oracle-v06.so \
  build-v06/libmmx-test-v09.so
MMX_TEST_MEMORY_MAX=1536M ./scripts/v06-safe-run.sh \
  env MMX_V10_REAL_SESSION=1 python3 tests/test_resource_v09.py \
  build-v06/libmmx-tensor.so build-v06/libmmx-oracle-recurrent-v05.so \
  build-v06/libmmx-oracle-attention-v05.so build-v06/libmmx-oracle-v06.so \
  build-v06/libmmx-test-v09.so
MMX_TEST_MEMORY_MAX=1280M ./scripts/v06-safe-run.sh \
  python3 scripts/bench_uaim_v10.py --lib build-v06/libmmx-tensor.so \
  --helper build-v06/libmmx-test-v09.so \
  --work-dir /home/aakaa --out results/v10-uaim-stage1-bench.json \
  --contexts 64 --B 16 --E 16 --H 48 --reserve-bytes 33554432 \
  --warm-runs 2 --cold-runs 1
```

<details>
<summary><strong>Optional: Debug ASan + UBSan build</strong></summary>

```bash
cmake -S . -B build-v06-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -g"
cmake --build build-v06-asan -j2
```

Run individual CTests with the sanitizer preload as recorded in [DEVELOPMENT.md](DEVELOPMENT.md) and [results/v06-fullgraph-tests.log](results/v06-fullgraph-tests.log).

</details>

## Development and verification

MicroMaxxer is developed in measured stages. Every stage preserves earlier executables, libraries, APIs, tests, and results; validation never weakens tolerances to make a run pass.

```bash
# Release build + full suite
cmake --build build-v06 -j2
ctest --test-dir build-v06 --output-on-failure

# Forced scalar fallback (runtime switch; no rebuild required)
MMX_FORCE_SCALAR=1 ctest --test-dir build-v06 -R "v06-(q6k|model|recurrent-full|attention-full|session)-correctness" --output-on-failure

# Full-graph benchmark (records JSON)
python3 scripts/run_v06_fullgraph_bench.py
```

The current repository state covers: v0.1 streaming prototype, v0.2–v0.4 GGUF/tensor/block foundations, v0.5 AVX2 kernels plus attention/pipeline, v0.6 Stage 1 Q6_K operations and Stage 2 full 24-block forward execution, v0.7 native tokenizer + sampler + autoregressive generation + allocation-free eval workspace + full-graph verification (all 248,320 logits, 1/2/4/8/16 tokens, continuation, chunking, rollback/cancel, AVX2 vs forced scalar) + storage/cache telemetry matrix, v0.8 exact/INT8/INT4/shared compressed KV-cache backends, v0.9 Stage 1 encoder-fault injection, Stage 2A native cold-block INT8 store, Stage 2B1 streaming cold-block INT8 attention with committed-block enumeration, and Stage 2B2 opt-in hot/cold KV session, plus v10 UAIM Stage 1 KV-first resource plane (contract, deterministic admission planner, admitted create, unified inspection). Recorded evidence: [v0.6 Stage 2 report](results/v06-stage2-report.md), [v0.7 Task 1 report](results/v07-task1-verification.md), [v0.7 memory report](results/v07-memory-report.md), [v0.8 final report](results/v08-final-report.md), [v0.9 Stage 2A report](results/v09-stage2a-report.md), [v0.9 Stage 2B1 report](results/v09-stage2b1-report.md), [v0.9 Stage 2B2 report](results/v09-stage2b2-report.md), [v0.9 consolidated report](results/v09-stage2b1-consolidated-report.md), and [v10 UAIM Stage 1 report](results/v10-uaim-stage1-report.md).

<details>
<summary><strong>Validation boundaries</strong></summary>

- Oracles are test-only double-precision C++ code reading the GGUF bytes directly. They are independent of the engine but live in the same repository; they are not an external reference runtime.
- The recorded v0.6 benchmark and the v0.7 memory matrix are single controlled full-model eval runs per configuration, not statistical distributions; host-wide PSI, swap, and reclaim counters include unrelated desktop activity, and host swap is configured outside MicroMaxxer.
- The native generation run is a single observed run on the test laptop; it is not yet a formal latency/throughput benchmark.
- ASan+UBSan runs set `detect_leaks=0`; leak checks are covered by budget-accounting assertions and separate functional checks. The v0.7 full-graph suite is exercised in Release (including forced scalar); ASan+UBSan covers the v0.2–v0.6 suites plus the v0.7 tokenizer and generator suites.
- The v0.9 Stage 2B1 benchmark times one attention layer over synthetic INT8 blocks; best-effort cold uses per-file `fsync` + `posix_fadvise(POSIX_FADV_DONTNEED)` without root/global cache drop and without `O_DIRECT`. It is not an end-to-end tokens/sec benchmark and does not claim RAM savings (no eviction implemented).

</details>

## Documentation

| Resource | What's inside |
| :--- | :--- |
| [Development record](DEVELOPMENT.md) | Version-by-version implementation notes, APIs, contracts, and limitations for v0.4–v0.7 |
| [Roadmap](ROADMAP.md) | Milestones from streaming proof through native inference, sparse/MoE, and Blood |
| [v0.6 Stage 2 report](results/v06-stage2-report.md) | Full-model engine architecture, validation matrix, measured benchmark, memory breakdown |
| [v0.6 benchmark JSON](results/v06-fullgraph-benchmarks.json) | Full single-run telemetry artifact (per-stage and per-block timings, budget, RSS, cache) |
| [v0.6 test log](results/v06-fullgraph-tests.log) | Release, forced-scalar, and Debug ASan+UBSan logs |
| [v0.6 tokenizer analysis](results/v06-tokenizer-analysis.md) | Verified GGUF tokenizer facts, special token table, byte alphabet |
| [v0.7 Task 1 report](results/v07-task1-verification.md) | Full-graph verification: all 248,320 logits, continuation, chunking, rollback/cancel, AVX2 vs scalar |
| [v0.7 memory report](results/v07-memory-report.md) | 16-configuration storage/cache/telemetry matrix, memory accounting separation, tied LM head audit |
| [v0.8 final report](results/v08-final-report.md) | Compressed KV-cache backends, real-model verification, memory/attention/timing matrices, limitations |
| [v0.9 Stage 2A report](results/v09-stage2a-report.md) | Native synchronous INT8 cold-block store: format, API, fault/CRC tests, storage accounting, tmpfs benchmark |
| [v0.9 Stage 2B1 report](results/v09-stage2b1-report.md) | Committed-block enumeration, streaming online-softmax attention, correctness/tolerance matrix, tmpfs + real-HDD benchmarks, Stage 2B2 go/no-go |
| [v0.9 consolidated report](results/v09-stage2b1-consolidated-report.md) | Parts A–H: workstreams A/B/C status, CPU prototypes, performance, memory, UAIM proposal, MoE readiness, integration plan, next actions |
| [v0.9 Stage 2B2 report](results/v09-stage2b2-report.md) | Opt-in hot/cold KV session: ownership, eviction transaction, undo/rollback, focused tests, Tier A/B benchmarks |
| [v0.9 Stage 2B2 design](results/v09-stage2b2-design.md) | Stage 2B2 hot/cold cache design and acceptance gates |
| [UAIM resource plane](docs/v09-uaim-resource-plane.md) | UAIM Stage 1 resource contract, ownership, deterministic admission planner, accounting and inspection |
| [v10 UAIM Stage 1 report](results/v10-uaim-stage1-report.md) | Test matrix, CTest/regression results, four-variant real-model benchmark, budget reconciliation, limits and Stage 2 GO/NO-GO |
| [v0.6 full inference design](results/v06-full-inference-design.md) | Execution graph, contracts, and memory plan |
| [External research audit](docs/external-research-integration-v06.md) | Evidence-tagged review of related projects and integration constraints |
| [Source headers](include/) | Public C ABIs for tensor streaming, sessions, workspace eval, tokenizer, generator |

## Current boundaries

- **Model scope:** validated and tested against one local Qwen3.5 2B Q4_0 GGUF layout (`qwen35`, `gpt2` tokenizer metadata, 24 blocks, 18 recurrent + 6 attention, tied Q6_K LM head, 248,320 vocab). Other architectures or layouts fail closed during validation rather than guessing.
- **Speed:** this is a 4 GB dual-core HDD laptop with no GPU. One full weight pass streamed 1.19 GB in ~23 s in the recorded v0.6 run; the observed native generation run took ~54 s for 5 prompt + 2 generated tokens. It is correctness- and memory-first, not a competitive-speed runner.
- **No llama.cpp/ggml:** no external inference runtime is linked, executed, or used as an oracle. The runtime is MicroMaxxer-owned C++ and its test-only double-precision oracles.
- **No GPU:** CPU-only. AVX2 kernels are used when available; `MMX_FORCE_SCALAR=1` selects the scalar fallback at runtime.
- **Memory accounting:** the managed `MemoryBudget` excludes Python/interpreter overhead, thread stacks, caller buffers, and OS page cache. Page cache faulted from the model file is charged to the cgroup and can force reclaim; the recorded v0.6 run hit its 768 MiB cgroup cap through page cache without OOM.
- **Generation surface:** v0.7 provides the native tokenizer, sampler, and generator through a C ABI and Python tests. There is no polished CLI/chat UI, server, or streaming chat protocol yet. Context capacity is configured on the session; long-context generation has not been benchmarked.
- **v0.7 verification scope:** full-graph verification covers the recorded Qwen3.5 2B Q4_0 layout with the fixed 16-token prefix set; longer contexts and other layouts are not yet verified.
- **v0.9 Stage 2B2 hot/cold session scope:** eviction is synchronous and session-local with bounded hot cache `H`, complete `B`-token block demotion in `E`-token batches, and lazy undo records. There is no dynamic hot-cache resize, background prefetch, asynchronous I/O, `io_uring`, `O_DIRECT`, cross-session eviction scheduler, weight streaming change, or Blood integration. The resident v0.8 path remains the reference and fallback.
- **v0.9 Stage 2B2 / v10 UAIM Stage 1 performance and memory:** cold attention rereads and re-CRCs committed blocks each decode; the measured Stage 2B2 HDD cold cost at context 4096 is ~55–65 ms median per layer for single-token decode (conditioned under background load). UAIM Stage 1 admission makes hot/cold geometry explicit, budget-checked, deterministic and inspectable but does not itself speed up cold attention; see the [Stage 2B2 report](results/v09-stage2b2-report.md) and [UAIM Stage 1 report](results/v10-uaim-stage1-report.md) for measured working-set and e2e numbers. Real-HDD cold numbers are advisory-fadvise conditioned, not quiesced-disk guarantees.
- **UAIM Stage 1 scope:** the KV resource provider, planner, admitted create and unified inspection are implemented and tested; recurrent and weight resource types are declared only (`implemented == 0`). There is no MoE/expert cache, `WeightResidencyManager`, recurrent-state migration or compression, general scheduler, async cold I/O, new KV compression, Stage 2A format change, or Blood integration. Cold file bytes are excluded from resident RAM and `MemoryBudget`; actual process RSS and cgroup file cache still reflect OS page-cache behavior and are measured separately.

## FAQ

<details>
<summary><strong>Why is the repository named MiroMaxxer while the project is MicroMaxxer?</strong></summary>

The GitHub repository slug is `MiroMaxxer`; the engine, documents, and binaries use the project name **MicroMaxxer**. It is the same codebase.

</details>

<details>
<summary><strong>Does this use llama.cpp or ggml under the hood?</strong></summary>

No. MicroMaxxer parses GGUF metadata and tensor descriptors itself, streams tensors with its own `TileStream`, and implements its own quantized kernels and reference oracles. Related projects were read as architecture references only; none are linked or executed by the runtime or tests.

</details>

<details>
<summary><strong>Why is it slow? Can't a 4 GB laptop run a 2B model faster?</strong></summary>

MicroMaxxer streams weights through bounded buffers instead of loading or dequantizing whole matrices, on a 2-core HDD laptop with 4 GB RAM. The recorded full-graph pass is ~23 s for two tokens in one pass because the 1.19 GB file and page-cache behavior dominate. Speed work (tiling, cache policy, fused kernels) is measured and staged; the current milestone is native correctness and memory discipline.

</details>

<details>
<summary><strong>Does it need a GPU or swap?</strong></summary>

No GPU is used or required. The safety runner disables swap (`MemorySwapMax=0`) and the engine's working set is bounded by `MemoryBudget`; the kernel page cache is the only large file-backed memory consumer and is reclaimable.

</details>

<details>
<summary><strong>What can I run today?</strong></summary>

The current tree provides the native library and test harnesses: full-model session evaluation, native tokenizer encode/decode, sampling, and autoregressive generation over the verified local Qwen3.5 2B Q4_0 model; v0.8 exact/INT8/INT4/shared compressed KV-cache backends; and v0.9 native cold-block INT8 storage plus streaming cold-block attention tests and benchmarks. The v0.7 suites exercise the tokenizer and generator end to end, including real greedy text generation (`The capital of France is` → ` Paris.`); the v0.9 suites exercise enumeration, cold attention, corruption/IO-fault/cancellation safety, and bounded-budget accounting.

</details>

<details>
<summary><strong>What is the final goal?</strong></summary>

A self-contained, bounded-memory native inference runtime for quantized GGUF models on low-memory machines, verified against independent oracles, measured on real hardware, and ready to serve as the native core beneath a future Blood control plane. See [Final goal](#final-goal) and [ROADMAP.md](ROADMAP.md).

</details>

## Author

Built by **[Arman Khan](https://github.com/Arman-Khan-24)**.

[Back to goal](#final-goal) · [Browse the source](src/) · [Report an issue][issues-link]

<div align="right">

[Back to top](#readme-top)

</div>

[repo-link]: https://github.com/Arman-Khan-24/MiroMaxxer
[issues-link]: https://github.com/Arman-Khan-24/MiroMaxxer/issues
[cpp-badge]: https://img.shields.io/badge/C%2B%2B-20-00599c?logo=cplusplus&logoColor=white
[cmake-badge]: https://img.shields.io/badge/CMake-3.20%2B-064f8c?logo=cmake&logoColor=white
[avx2-badge]: https://img.shields.io/badge/AVX2-sc%2Bfallback-38bdf8
[gguf-badge]: https://img.shields.io/badge/GGUF-v3-818cf8
[qwen-badge]: https://img.shields.io/badge/Qwen3.5-2B%20Q4__0-34d399
