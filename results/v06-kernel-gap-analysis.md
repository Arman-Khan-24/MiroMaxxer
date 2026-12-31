# MicroMaxxer v0.6 Stage 0 — Kernel and Operator Gap Analysis

**Base:** v0.5 native streaming engine (`libmmx-tensor.so`) for blocks 0–3 on the local GGUF.
**Target:** full 24-block Qwen3.5 2B forward pass + tokenizer + sampling, native on x86-64 AVX2 (i5-5200U, no usable GPU), no ggml/llama.cpp execution dependency.

## 1. Existing native capability (verified in v0.5 source)

| Area | Existing support | Limits/notes |
|---|---|---|
| Tensor file access | `TileStream` bounded `pread`, 1–2 staging buffers, ≤2 workers, 1 MiB test tile, read-only, cancellation | File-backed streaming only; no persistent weight cache beyond OS page cache |
| Matrix formats | F32 (type 0), Q4_0 (type 2), Q4_1 (type 3) | Scalar row/batch kernels in `src/kernels.cpp`; AVX2 row/batch kernel in `src/kernels_avx2.cpp` |
| AVX2 target | `__attribute__((target("avx2,no-fma")))`, runtime `__builtin_cpu_supports("avx2")`; `MMX_FORCE_SCALAR=1` selects scalar | No FMA/F16C use in current kernels; software half decode; double-precision accumulation |
| Batch positions | `P = 1..16` in streamed matvec and blocks | `kMaxPositions = 16`; prefill larger than 16 requires chunking or new kernel expansion |
| Q6_K | Recognized as GGUF type 14, block 256, 210 B; **marked non-native** in `kDescriptors` | `row_bytes_impl` returns `MMX_E_UNSUPPORTED`; no decoder, no GEMV, no embedding lookup |
| Norms | RMSNorm (RMS with double sum, F32 scale, weight multiply) in block/attention; L2 head norm; gated RMSNorm | Scalar C++; no standalone final-norm API; no SIMD |
| Recurrent attention | Causal depthwise conv1d (k=4) + SiLU + state; gated DeltaNet recurrence; sigmoid/softplus/SiLU | Blocks 0–2 only (`block_index ≤ 2`); `ffn_down` schema forced Q4_1; scalar state loops |
| Full attention | Fused Q+gate split, per-head Q/K RMSNorm, partial 64-dim split-half RoPE, causal GQA 8/2, head gate, KV cache | Block 3 only (`block_index == 3`); single cache; scalar attention loops; no multi-layer cache |
| FFN | SwiGLU `silu(gate)*up` then down; residual adds | Works for Q4_0/Q4_1 down; recurrent schema blocks allow only Q4_1 down |
| Transaction/error model | Validation, budget 9 categories, staged commits, cancellation polls, stats | Pipeline hard-wired to blocks 0→1→2→3; no embedding/head/tokenizer/sampler |

The v0.5 baseline is real and measured: 59 tests pass across Release/AVX2, forced scalar and Debug ASan+UBSan; integrated blocks 0→3 at P=4 warm median **480.53 ms**, managed budget peak **13,174,987 B**, fresh-process RSS median **61,888 KiB** (budget does not include page cache or process overhead). Those numbers cover 131,415,936 B of weights across 53 tensors, not full-model inference.

## 2. Format requirement set for this model

| Format | Tensors | Stored bytes | Share | v0.5 native? | Needed work |
|---|---:|---:|---:|---|---|
| F32 | 133 | 2,194,688 | 0.18% | Yes | Final norm wiring; standalone small-vector ops |
| Q4_0 | 183 | 750,919,680 | 62.90% | Yes | Layer-general schemas; performance tuning |
| Q4_1 | 3 | 23,592,960 | 1.98% | Yes | None in kernel; allow on blocks 0–2 only |
| Q6_K | 1 | 417,177,600 | 34.94% | **No** | Native scalar + AVX2 row decode, GEMV, embedding lookup, tests |
| **Total** | **320** | **1,193,884,928** | **100%** | — | — |

No F16/Q8_K/Q4_K/Q5_K/IQ tensors exist in this file; they must remain explicitly unsupported/fail-closed rather than routed through ggml.

## 3. Q6_K specification and missing kernel surface

The single Q6_K tensor is `token_embd.weight`, dims `[2048, 248320]`, 508,559,360 elements, 417,177,600 B. It serves both embedding lookup and the tied LM head.

**GGML Q6_K block layout (256 elements, 210 B, 6.5625 bits/weight):**

```c
typedef struct {
    uint8_t  ql[128];   // lower 4 bits of quants
    uint8_t  qh[64];    // upper 2 bits of quants
    int8_t   scales[16];// 16 sub-block scales, 16 elements each
    uint16_t d;         // fp16 super-block scale
} block_q6_K;           // 210 bytes
```

Reference decode (from `ggml-quants.c` `dequantize_row_q6_K`, read-only reference):
- One block covers 256 weights. Process two 128-element halves (`ql += 64`, `qh += 32`, `scales += 8` per half).
- For each half, loop `l = 0..31`, `is = l / 16`:
  - `q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) - 32`
  - `q2 = ((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32`
  - `q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32`
  - `q4 = ((ql[l+32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32`
  - `y[l] = d * scales[is+0] * q1`; `y[l+32] = d * scales[is+2] * q2`; `y[l+64] = d * scales[is+4] * q3`; `y[l+96] = d * scales[is+6] * q4`
- `d` is IEEE binary16 converted to F32 (reuse existing software `decode_half` semantics for exact scalar/AVX2 roundoff parity; F16C is available on this CPU but not used in v0.5 kernels).
- Row width 2048 = 8 blocks × 210 B = **1,680 B per vocab/embedding row**.

**Missing Q6_K work items:**
1. **Native descriptor** in `kDescriptors`: change type 14 to native after implementation; add `kernel_row_bytes` support.
2. **Scalar streaming row kernel** with incremental `feed()` carry for partial blocks/rows; must not allocate a full-row decode buffer per row (consistent with v0.5 design); carry size must cover bytes of one block (210 B) plus partial row logic. Existing `kKernelWorkspaceReserve = 512 B` can hold a 210 B block carry plus state, but budget verification is required.
3. **Scalar double-accumulation batch GEMV kernel** for `P = 1..16`, matching existing F32/Q4_0/Q4_1 semantics.
4. **AVX2 Q6_K kernel** under the same `avx2,no-fma` target or a documented safe subset; unpack 6-bit quants to int16/int32 lanes, multiply by `d * scale`, accumulate in double or float-to-double like existing kernels. Must preserve `MMX_FORCE_SCALAR=1` equivalence within tolerances.
5. **Embedding row decode API**: read one 1,680 B row (`row_id × 1680` offset within tensor data) and decode to 2,048 F32 values; uses bounded stream/reader, no full-tensor read. Handle invalid token IDs (≥248,320) with `MMX_E_INVALID`/range error.
6. **Tied LM-head GEMV**: apply the Q6_K matrix rows to the final normalized hidden vector; output layout `[vocab=248320]` F32 for one position (or `[P,248320]` only if explicitly requested; generation needs last position only). 248,320 rows × 1,680 B = 417,177,600 B read per logits computation if not page-cached. Support optional row range/logits top-k later; baseline full-vocab logits for correctness.
7. **Q6_K scalar/double oracle** in tests only: independent direct dequantization and dot product from GGUF bytes; compare scalar kernel, AVX2 kernel, and full embedding/logits against oracle. Include synthetic 2-block tensors with edge quants/scales and real rows from the local GGUF.

## 4. Operator-by-operator status for the full graph

| Operator | Required by | v0.5 status | Gap |
|---|---|---|---|
| Q6_K row decode (embedding) | token id → `[2048]` | Missing | New decoder + API |
| RMSNorm (input/post-attn/final) | every block + final | Implemented scalar for blocks; no final op | Wire final norm; optionally vectorize |
| Fused QKV projection (recurrent) | 18 recurrent blocks | Matrix kernel works; block schema limited to 0–2 | Layer-general schema |
| Fused Q+gate / K / V (attention) | 6 attention blocks | Works for block 3 only | Layer-general schema + 6-layer dispatch |
| Q/K per-head RMSNorm | attention | Implemented scalar; fixed block 3 | Reuse per block |
| Partial split-half RoPE (64 dims, base 1e7) | attention | Implemented scalar; fixed block 3 | Reuse; confirm absolute position indexing |
| Causal GQA attention (8 query / 2 KV, scale 1/16) | attention | Implemented scalar; single cache, P≤16 | Multi-layer caches; performance work later |
| Head gate sigmoid multiply | attention | Implemented | — |
| Depthwise causal conv1d (k=4, channels=6144) + state | recurrent | Implemented scalar; fixed dims/schema | Layer-general state slots |
| DeltaNet recurrence (16 heads, 128×128 state) | recurrent | Implemented scalar; fixed schema | Layer-general state slots; optional SIMD later |
| Gated RMSNorm (`ssm_norm` × SiLU(z)) | recurrent | Implemented | — |
| SwiGLU FFN (gate/up/down) | all blocks | Implemented for allowed FFN types | Recurrent validator must accept Q4_0 `ffn_down` on blocks 4–23 |
| Residual adds | all blocks | Implemented | — |
| Final RMSNorm (`output_norm`) | model output | Weights understood; no standalone op | New final-norm step |
| Tied LM-head projection (`token_embd` Q6_K) | logits | Missing | New Q6_K GEMV + logits buffer + tied-weight rule |
| Logits → token sampling | generation | Missing | Argmax first; temperature/top-k/top-p optional |
| GPT-2 byte-level BPE tokenizer | input/output | Missing | New module (not an arithmetic kernel) |
| Chat template formatting | optional UI/helper | Missing | Host-side or minimal text-only helper |
| Model-wide tensor/schema validation | model load | Only 4-block fixed schemas | New validator for all 320 tensors and 24 blocks |
| Full-model orchestration | all layers | 4-block pipeline only | New session/state/prefill/decode API |

Everything in the "Implemented" rows is scalar C++ (some with scalar double accumulation), not yet optimized for the full model. Functional correctness is present for those pieces on blocks 0–3; the remaining gaps are concentrated in Q6_K, layer generalization, model-wide state, tokenizer, head, and sampling.

## 5. Tensor/operator dependency and kernel requirements summary

- **Weights read per generated token (cold, streaming):** 1,193,884,928 B layers+head + 1,680 B embedding row ≈ **1.1939 GB**. If the LM head only computes the final position, it still reads all 248,320 Q6_K rows (417,177,600 B) every token. With page-cached weights, disk reads drop toward zero but the same bytes must still be read from RAM through decode kernels.
- **Per-token matrix work:** 18 recurrent blocks (each ~8 matrix-vector multiplies including small gates), 6 attention blocks (7 matrix-vector multiplies each), plus final Q6_K LM head 248,320×2048 dot products. The Q6_K LM head is 34.94% of stored weight bytes and currently has no kernel at all.
- **Batch behavior:** prefill batches `P` positions (up to 16 per call) reuse each weight row across `P` positions via the batch kernels; decode uses `P=1`. For a prompt longer than 16 tokens, chunk into sequential ≤16-position calls; recurrent and KV state carry across chunks just as across decode tokens.
- **Workspace:** Q4 kernels use `kKernelWorkspaceReserve = 512 B` plus existing activation/small-cache budgets; Q6_K carry must be accommodated, and tied LM head needs a new F32 logits buffer of 993,280 B per output row (accounted in memory plan, not hidden in kernel workspace).
- **Error semantics:** all new kernels must distinguish unsupported format/type from invalid dimensions/bytes, enforce bounded reads and row counts, poll cancellation between rows/tiles, and never commit partial outputs.

## 6. Design constraints carried forward

1. No ggml/llama.cpp linkage or calls in engine, tests, or benchmarks; llama.cpp is reference reading only. Independent scalar/double C++ oracles remain test-only.
2. Keep the streaming incremental kernel contract (`feed`/`finish`/`rows_done`) so Q6_K works through the same bounded `TileStream` and does not require mapping or copying the 417 MB embedding table.
3. `MMX_FORCE_SCALAR=1` must continue to select functionally identical scalar paths, including new Q6_K kernels.
4. Compilation target remains portable x86-64 with runtime AVX2 dispatch; do not assume AVX-512, FMA or a GPU on the target i5-5200U.
5. Avoid mlock/anonymous full-weight copies; kernel code reads file ranges; page cache is an OS behavior, not engine memory.

## 7. Estimated arithmetic lower-bound sanity check (not a measurement)

v0.5's warm four-block pipeline moved 131,415,936 B of weights in 480.53 ms median (measured, page-cached). Full-model tensor bytes are 9.08× larger. A naive linear scaling of that measured four-block latency gives ~4.37 s/token, which is **only an arithmetic order-of-magnitude pointer**: it assumes identical efficiency, ignores six attention layers' context-length growth, unbounded tile/row sizes, and the completely different Q6_K decode/GEMV cost. No full-model tokens/second number has been measured and none should be quoted as measured until Stage 1/2 benchmarks run under the serialized memory guard.
