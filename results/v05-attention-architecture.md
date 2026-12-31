# MicroMaxxer v0.5 — Qwen3.5 block 3 full-attention architecture

Source of architecture truth: local `~/Projects/llama.cpp/src/models/qwen35.cpp`,
`src/models/delta-net-base.cpp`, `src/llama-graph.cpp`, and
`ggml/src/ggml-cpu/ops.cpp` at commit
`de32b268c4ad55d45f3b7b16c029f4e077f4ba74`. Actual execution is
MicroMaxxer-owned; llama.cpp/ggml are reference-only and never called by the
engine, tests' independent oracle, or benchmark path.

Model file inspected read-only:
`/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf`
(1,204,847,328 bytes, GGUF v3, 53 metadata keys, 320 tensors).

## 1. Relevant metadata

| Key | Value |
|---|---|
| `general.architecture` | `qwen35` |
| `qwen35.block_count` | 24 |
| `qwen35.embedding_length` | 2048 |
| `qwen35.feed_forward_length` | 6144 |
| `qwen35.full_attention_interval` | 4 |
| `qwen35.attention.layer_norm_rms_epsilon` | 1e-6 (float32 `9.999999974752427e-07`) |
| `qwen35.attention.head_count` | 8 |
| `qwen35.attention.head_count_kv` | 2 |
| `qwen35.attention.key_length` | 256 |
| `qwen35.attention.value_length` | 256 |
| `qwen35.rope.dimension_count` | 64 |
| `qwen35.rope.freq_base` | 10000000 |
| `qwen35.rope.dimension_sections` | `[11, 11, 10, 0]` |

Layer rule: block index `i` is full attention when `(i + 1) % 4 == 0`; block 3
is the first full-attention layer. Blocks 0–2 are the recurrent linear-attention
layers covered by Agent A. No metadata clamp value was found on this layer.

Derived dimensions for block 3: hidden `H = 2048`, head dim `D = 256`, query
heads `8`, KV heads `2` (GQA group ratio `4`), KV width `KV = 2 × 256 = 512`,
FFN width `F = 6144`, attention scale `1/sqrt(D) = 1/16 = 0.0625`.

## 2. Block-3 tensor inventory

All 11 tensors are contiguous in the file and span **29,509,632 bytes**.
`ne0` is GGUF `dims[0]` (columns), `ne1` is `dims[1]` (rows). The caller passes
descriptors in the fixed order below; the native API validates names/shapes by
position (the Python harness reads them by stripping the `blk.3.` prefix).

| id | name | GGUF type | ne0 × ne1 | bytes | role |
|---:|---|---|---:|---:|---|
| 0 | `blk.3.attn_norm.weight` | F32 | 2048 × 1 | 8,192 | input RMSNorm |
| 1 | `blk.3.attn_q.weight` | Q4_0 | 2048 × 4096 | 4,718,592 | joint Q + gate projection (per-head interleaved) |
| 2 | `blk.3.attn_k.weight` | Q4_0 | 2048 × 512 | 589,824 | K projection |
| 3 | `blk.3.attn_v.weight` | Q4_0 | 2048 × 512 | 589,824 | V projection |
| 4 | `blk.3.attn_q_norm.weight` | F32 | 256 × 1 | 1,024 | per-head Q RMSNorm |
| 5 | `blk.3.attn_k_norm.weight` | F32 | 256 × 1 | 1,024 | per-head K RMSNorm |
| 6 | `blk.3.attn_output.weight` | Q4_0 | 2048 × 2048 | 2,359,296 | gated attention output projection |
| 7 | `blk.3.post_attention_norm.weight` | F32 | 2048 × 1 | 8,192 | pre-FFN RMSNorm |
| 8 | `blk.3.ffn_gate.weight` | Q4_0 | 2048 × 6144 | 7,077,888 | SwiGLU gate |
| 9 | `blk.3.ffn_up.weight` | Q4_0 | 2048 × 6144 | 7,077,888 | SwiGLU up |
| 10 | `blk.3.ffn_down.weight` | Q4_0 | 6144 × 2048 | 7,077,888 | SwiGLU down |

Small F32 vector weights retained in runtime cache: 4,608 floats =
**18,432 B** (`attn_norm` + `post_attention_norm` + `q_norm` + `k_norm`).
All seven large matrices are Q4_0 (32 elements / 18 bytes). Block 3 differs
from blocks 0–2 in that its `ffn_down.weight` is Q4_0 rather than Q4_1, and it
has no SSM tensors. Total matrix bytes: 29,491,200.

## 3. Verified graph

Input `x` is `[P, H]` for `P` consecutive text positions; `past_length` is the
number of cached tokens, so new positions are `pos = past_length + i` for
`i = 0..P-1`; `N = past_length + P`.

### 3.1 Input norm and projections

1. `attn_norm[i] = RMSNorm(x[i], attn_norm.weight, eps)` for each position:
   `scale = 1 / sqrt(mean(v^2) + eps)`, `y = v * scale * weight`
   (float32 arithmetic with double sum-of-squares accumulation).
2. `q_gate = attn_norm @ attn_q.weight^T` → `[P, 4096]`.
   Because the weights are stored per head as interleaved `[query 256, gate 256]`,
   for head `h = 0..7`:
   - `q[i, h*256 : (h+1)*256] = q_gate[i, h*512 : h*512+256]`
   - `gate[i, h*256 : (h+1)*256] = q_gate[i, h*512+256 : (h+1)*512]`
3. `k = attn_norm @ attn_k.weight^T` → `[P, 512]` (2 KV heads × 256).
4. `v = attn_norm @ attn_v.weight^T` → `[P, 512]` (2 KV heads × 256),
   stored unnormalized.

### 3.2 Per-head norms and RoPE

5. RMSNorm each Q head independently with `attn_q_norm.weight` (`D = 256`):
   `q_norm[i, h, :] = RMSNorm(q[i, h, :], q_norm.weight, eps)`.
6. RMSNorm each K head independently with `attn_k_norm.weight`:
   `k_norm[i, kh, :] = RMSNorm(k[i, kh, :], k_norm.weight, eps)`.
   **V is not normalized.**
7. RoPE: the model uses MRoPE with sections `[11, 11, 10, 0]` and
   `rope.dimension_count = 64`. For text-only inputs the temporal, height and
   width position components are equal (`t = h = w = pos`), so all three
   non-empty sections rotate the same first 64 dimensions and the section split
   collapses to the standard partial split-half (NEOX-style) rotation on
   dimensions `0..63`:
   for `j = 0..31` and pair `(a, b) = (v[j], v[j+32])`,
   `theta_j = pos * freq_base^(-2j/64)` (with `freq_base = 1e7`),
   `y[j] = a*cos(theta_j) - b*sin(theta_j)`,
   `y[j+32] = a*sin(theta_j) + b*cos(theta_j)`.
   Dimensions `64..255` of each 256-wide head are copied unchanged.
   This is applied to each of the 8 Q heads and 2 K heads at absolute position
   `past_length + i`. There are no multimodal position IDs, sequence packing
   offsets, or scaling.

### 3.3 KV cache

8. The K cache stores **post-norm, post-RoPE** K; the V cache stores **raw
   (unnormalized) V**. Proposed layouts are token-major, KV-head-major,
   channel-minor:
   - `k_cache[token, kv_head, dim]` address `(token*2 + kv_head)*256 + dim`
   - `v_cache[token, kv_head, dim]` same layout, in a **separate** buffer.
   Each token row is 512 floats; prefilled prefix is
   `past_length * 512` floats; total capacity is `cache_capacity` tokens.
   Only the valid prefix `N * 512` floats is written; capacity tail is untouched.
   New tokens are appended at indices `past_length .. past_length+P-1` before
   attention for those positions; causal attention for position `i` may read
   cache tokens `0 .. past_length+i` inclusive.
   Initial K and V caches are explicit caller inputs; final caches and
   `past_length + P` are explicit caller outputs. Exact in-place cache aliasing
   (input buffer == output buffer) is supported because the engine stages the
   valid prefix internally and commits after success.

### 3.4 Attention, gate, output projection

9. Causal grouped-query attention, per position `i` and query head `h`:
   `kv_head = h / 4` (`h // 4`); for cached token `j <= past_length + i`:
   `score[i,h,j] = dot(q_rope[i,h,:], k_cache[j,kv_head,:]) / 16`.
   Scores are float32; masked positions `j > past_length+i` are `-INFINITY`
   in the optional score trace. Softmax subtracts the per-row maximum over valid
   positions, exponentiates, normalizes; masked probabilities are 0.
   `attn_context[i,h,d] = sum_j p[i,h,j] * v_cache[j,kv_head,d]`.
   Only one head's probability scratch row is held at a time (no `P×8×N`
   default allocation unless score/probability traces are requested).
10. Per-channel sigmoid gate from the split gate half of `attn_q`:
    `gate_sigmoid[i,c] = 1 / (1 + exp(-gate[i,c]))`,
    `attn_gated[i,c] = attn_context[i,c] * gate_sigmoid[i,c]`.
11. `attn_out = attn_gated @ attn_output.weight^T` → `[P, 2048]`.
12. `residual1 = x + attn_out`.
13. `post_norm[i] = RMSNorm(residual1[i], post_attention_norm.weight, eps)`.

### 3.5 FFN and block output

14. SwiGLU:
    `ffn_gate = post_norm @ ffn_gate.weight^T`,
    `ffn_up = post_norm @ ffn_up.weight^T`,
    `ffn_act = (ffn_gate / (1 + exp(-ffn_gate))) * ffn_up` (SiLU(gate) * up).
15. `ffn_down = ffn_act @ ffn_down.weight^T` (Q4_0 here).
16. `block_out = residual1 + ffn_down`.

No final activation/clamp exists on `block_out`; the residual additions are
plain float32 adds.

## 4. API, trace, and transaction semantics

Public header `include/mmx_attention_v05.h`:

- `mmx_qwen35_attention_params`: path, 11 descriptors, `block_index` (must be
  3), `n_positions` (1..16), `tile_size`, `buffer_count` (1..2), `workers`
  (1..2), `rms_eps` (must be 1e-6f), `rope_freq_base` (must be 10000000.0f),
  `rope_dimensions` (must be 64), `cache_capacity` (1..262144),
  `past_length` (`past_length + P <= cache_capacity`), optional `cancel_flag`.
- `mmx_qwen35_attention_inputs`: `x [P,2048]`, `k_cache` and `v_cache`
  (`[past_length,2,256]` each, required when `past_length > 0`).
- `mmx_qwen35_attention_outputs`: `block_out [P,2048]`, `k_cache` and `v_cache`
  (`[cache_capacity,2,256]` separate allocations), `length_out` (`uint64_t*`).
- `mmx_qwen35_attention_trace`: 22 optional float pointers (`attn_norm`,
  `q_gate`, `q`, `gate`, `k`, `v`, `q_norm`, `k_norm`, `q_rope`, `k_rope`,
  `scores`, `probabilities`, `attn_context`, `gate_sigmoid`, `attn_gated`,
  `attn_out`, `residual1`, `post_norm`, `ffn_gate`, `ffn_up`, `ffn_act`,
  `ffn_down`, `block_out`). `scores`/`probabilities` are
  `[P,8,past_length+P]`; `q_gate` is `[P,4096]`; FFN gate/up/act are
  `[P,6144]`; others as documented in the header. All optional pointers are
  copied only on success. `trace.block_out` may alias `out.block_out`; other
  writable buffers must be pairwise disjoint (input/output exact alias is
  allowed, including in-place KV).
- `mmx_qwen35_block_stats`: reuses the v0.4 nine-category stats layout;
  `phase_ns[0..7]` are (0) small loads + input norm, (1) Q/gate/K/V
  projections, (2) split/norm/RoPE/cache append, (3) causal GQA/softmax/gate,
  (4) output projection, (5) residual + post-attn norm, (6) FFN gate/up +
  activation, (7) FFN down + residual. `matvec_calls = 7` per invocation,
  `rows_processed = P * (4096+512+512+2048+2*6144+2048) = P*21504`.
- On validation error, cancellation, IO fault, or budget rejection: outputs,
  length, and trace buffers are not written; `length_out` stays unchanged.
  All runtime allocations are reserved through `MemoryBudget` before
  allocation, released on every exit path; commit occurs after the final
  cancellation poll and is non-interruptible.

## 5. Memory accounting

- `kActivations`: `P * 51,200 + N` floats without score traces (the 21
  activation widths sum to 51,200), plus `P * 8 * N` floats for each requested
  `scores`/`probabilities` trace. At P=4, past=0, no trace: `204,804` floats =
  **819,216 B** (including the one-head scratch row).
- `kCache`: fixed 4,608 floats = 18,432 B small F32 weight cache.
- `kAttentionKv`: `N * 512 * 8 B` (`2 * KV` floats = K and V working/staging).
  At N=4: 16,384 B.
- `kSchedulerMetadata`: `strlen(path)+1` bytes reserved before constructing the
  path string.
- Staging/reader/kernel workspace come from the shared `mmx_stream_matvec_batch`
  path (`workers * buffer_count * tile_size` staging, 4096*workers scheduler,
  512*workers kernel carry).
- Caller-owned bytes reported separately: input `P*2048*4`, output
  `P*2048*4`, initial KV `past_length*512*8`, final KV
  `cache_capacity*512*8 + 8` length slot, plus optional trace bytes. Caller
  buffers are excluded from managed budget accounting.
- Note: capacity tail beyond `N` is caller-owned and never touched; runtime
  KV working copy is sized `N` (not `cache_capacity`).

## 6. Independent validation

- `tests/oracle_attention_v05.cpp`: standalone double-precision test-only
  oracle. Reads descriptor rows directly from the GGUF file (F32/Q4_0/Q4_1
  decode, no engine code and no ggml), evaluates every operator in double and
  stores float32 intermediates for comparison.
- `python/attention_v05.py`: descriptor reader (`blk.3.*` by name) and ctypes
  harness for engine/oracle.
- `tests/test_attention_v05.py` (8 tests): all 23 trace fields, final output
  and caches vs oracle at `(P,past) = (1,0),(2,0),(4,0),(1,1),(2,1),(2,2)`;
  multi-position sequential cache continuation equals a full run; untouched
  capacity tail; in-place cache and all-alias path; trace/output `block_out`
  alias; validation rejections (index, capacity, RoPE/eps constants, partial
  `n_positions`, tensor shape/type, unsupported type, overlapping outputs) leave
  sentinels/length untouched; cancel, IO fault injection and tiny budget are
  transactional with budget returning to zero; determinism and stats/trace
  accounting.
- Measured maximum absolute deviation vs oracle across all checked trace
  fields/caches (Release, P=1..4, past=0..2): **1.907e-06**. Passed tolerance
  `atol=3e-5` or `rtol=1e-3`.
- ASan+UBSan Debug build passes all 8 tests with zero sanitizer log lines.

## 7. Limitations

- Fixed local Qwen3.5 2B block-3 graph and real tensor schema; no generic
  model support, multimodal positions, sequence packing, cache eviction,
  sliding window, or attention scaling variants.
- `P` is capped at 16 by the shared v0.4/v0.5 `kMaxPositions`; validation tests
  target P=1/2/4 and past_length 0..2. Cache capacity up to 262144 tokens is
  accepted by validation but was not stress-tested at full context.
- This is one block, not token generation or full-model inference; timings are
  per-call latencies, never tokens/s claims.
- Managed budget does not bound Python/interpreter/page-cache/caller-owned
  memory; cancellation is cooperative between syscalls.
