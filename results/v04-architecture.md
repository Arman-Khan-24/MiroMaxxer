# MicroMaxxer v0.4 — Qwen3.5 block 0 architecture

Source of architecture truth: local `~/Projects/llama.cpp/src/models/qwen35.cpp`,
`src/models/delta-net-base.cpp`, `src/llama-graph.cpp`, and
`ggml/src/ggml-cpu/ops.cpp` at commit `de32b268c4ad55d45f3b7b16c029f4e077f4ba74`.
Actual execution is MicroMaxxer-owned; llama.cpp/ggml are reference-only and are
never called by the engine or benchmark path.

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
| `qwen35.attention.layer_norm_rms_epsilon` | 9.999999974752427e-07 (float32 1e-6) |
| `qwen35.attention.head_count` / `head_count_kv` | 8 / 2 (full-attention layers only) |
| `qwen35.attention.key_length` / `value_length` | 256 / 256 (full-attention layers only) |
| `qwen35.rope.dimension_count` / `freq_base` | 64 / 10000000 (full-attention layers only) |
| `qwen35.ssm.conv_kernel` | 4 |
| `qwen35.ssm.group_count` | 16 |
| `qwen35.ssm.inner_size` | 2048 |
| `qwen35.ssm.state_size` | 128 |
| `qwen35.ssm.time_step_rank` | 16 |

Layer type rule: layer `i` is recurrent/linear-attention when
`(i + 1) % full_attention_interval != 0`; block 0 is therefore recurrent
(gated delta net), not scaled-dot-product attention. Block 3 is the first
full-attention block. v0.4 implements block 0 only; no RoPE, no KV cache, no
full-attention operator is needed.

Derived linear-attention dimensions (`qwen35.cpp`):

- `head_k_dim = head_v_dim = ssm.state_size = 128`
- `n_k_heads = ssm.group_count = 16`
- `n_v_heads = ssm.time_step_rank = 16`
- `key_dim = 128 * 16 = 2048`
- `value_dim = 128 * 16 = 2048`
- `conv_dim = 2 * key_dim + value_dim = 6144`
- `P` = number of input positions; delivered run uses `P = 4`.

## 2. Block-0 tensor inventory

All 14 tensors are contiguous in the file (offsets span exactly 33,968,768
bytes). `ne0` is GGUF `dims[0]` (contiguous columns); `ne1` is GGUF `dims[1]`
(or 1 for vectors). Matrix rows in the streamed matvec are the `ne1` output
rows, each row encoding `ne0` input columns.

| id | name | GGUF type | ne0 × ne1 | bytes | role |
|---:|---|---|---:|---:|---|
| 0 | `blk.0.attn_norm.weight` | F32 | 2048 × 1 | 8,192 | input RMSNorm weight |
| 1 | `blk.0.attn_qkv.weight` | Q4_0 | 2048 × 6144 | 7,077,888 | Q/K/V projection |
| 2 | `blk.0.attn_gate.weight` | Q4_0 | 2048 × 2048 | 2,359,296 | z gate projection |
| 3 | `blk.0.ssm_beta.weight` | Q4_0 | 2048 × 16 | 18,432 | beta projection |
| 4 | `blk.0.ssm_alpha.weight` | Q4_0 | 2048 × 16 | 18,432 | alpha projection |
| 5 | `blk.0.ssm_conv1d.weight` | F32 | 4 × 6144 | 98,304 | causal depthwise conv, width 4 |
| 6 | `blk.0.ssm_dt.bias` | F32 | 16 × 1 | 64 | alpha bias |
| 7 | `blk.0.ssm_a` | F32 | 16 × 1 | 64 | per-head log-decay multiplier |
| 8 | `blk.0.ssm_norm.weight` | F32 | 128 × 1 | 512 | gated RMSNorm weight per value head |
| 9 | `blk.0.ssm_out.weight` | Q4_0 | 2048 × 2048 | 2,359,296 | attention output projection |
| 10 | `blk.0.post_attention_norm.weight` | F32 | 2048 × 1 | 8,192 | pre-FFN RMSNorm weight |
| 11 | `blk.0.ffn_gate.weight` | Q4_0 | 2048 × 6144 | 7,077,888 | SwiGLU gate projection |
| 12 | `blk.0.ffn_up.weight` | Q4_0 | 2048 × 6144 | 7,077,888 | SwiGLU up projection |
| 13 | `blk.0.ffn_down.weight` | **Q4_1** | 6144 × 2048 | 7,864,320 | SwiGLU down projection |

Total block weight bytes: **33,968,768**. Large matrix bytes: 33,853,440.
Retained small F32 vector bytes: 115,328. Q4_0: 32 elements / 18 bytes.
Q4_1: 32 elements / 20 bytes (fp16 `d`, fp16 `m`, 16 nibble bytes;
`value = unsigned_nibble * d + m`). Q4_1 is the only format in block 0 not
already native in v0.3; v0.4 adds a native MicroMaxxer Q4_1 decoder and
streamed kernel.

## 3. State: explicit initial state and update rules

### 3.1 Causal conv state

Shape `[d_conv - 1, conv_channels] = [3, 6144]`, F32, time-major:
`conv_state[t * 6144 + c]`, `t = 0` oldest (three tokens before the first new
token), `t = 2` newest (one token before). Null initial-state pointer means
all zeros.

`ssm_conv1d.weight` is channel-major: shape `[4, 6144]` with per-channel
contiguous taps `conv1d_weight[c * 4 + k]`, not `weight[k * 6144 + c]`.

For each new token's projected `qkv` row (`6144` channels) the causal depthwise
conv window is the concatenation of the 3 state columns and the new column,
i.e. 4 columns total (newest at index 3). With the combined timeline
`input = [conv_state[0], conv_state[1], conv_state[2], qkv[0], ..., qkv[P-1]]`:

```
conv_raw[t, c] = sum_{k=0..3} input[t + k, c] * conv1d_weight[c * 4 + k]
conv_out[t, c] = silu(conv_raw[t, c])
```

State update after each token: drop the oldest column, append that token's raw
`qkv` projection column (pre-conv, 6144 channels). After `P` tokens the state is
the last 3 columns of `input`, in ascending time order: if `P >= 3` it is
`qkv[P-3, P-2, P-1]` (for `P = 4`: tokens 1, 2, 3); if `P < 3` it is the last
`3 - P` prior state columns followed by all `P` new `qkv` columns.

### 3.2 Recurrent SSM state

Shape `[n_v_heads, head_v_dim, head_v_dim] = [16, 128, 128]`, F32,
1,048,576 bytes. Memory layout follows llama.cpp / ggml:

```
index(h, j, i) = h * 16384 + j * 128 + i
M[j][i] = S[i][j]
```

where `i` indexes the key dimension and `j` indexes the value dimension. Row
`j` of `M` is therefore column `j` of `S` and is contiguous in memory. Null
initial-state pointer means all zeros.

### 3.3 Gated delta net recurrence

For token `t` and value head `h` (key head = value head because both counts are
16), with scalar per-head gate `g_{t,h}` and scalar beta `beta_{t,h}`:

```
gamma = exp(g_{t,h})                    # scalar decay in (0, 1)
M[j][i] = M[j][i] * gamma               # for all i, j
delta[j] = (v[t, h, j] - sum_i M[j][i] * k[t, h, i]) * beta_{t,h}
M[j][i] = M[j][i] + k[t, h, i] * delta[j]
out[t, h, j] = (sum_i M[j][i] * q[t, h, i]) * (1 / sqrt(128))
```

Order matters: decay first, compute residual `delta` from the decayed state,
apply rank-1 update, then read the output from the updated state. `k`, `q`
are L2-normalized per token and per head before the recurrence; `v` is not
normalized.

## 4. Complete block-0 computation graph (ordering)

Notation: `x` is the caller input `[P, 2048]` (token-major, row `t` is position
`t`), `W @ x` means per-position row-major matvec `y[t, r] = sum_c W[r, c] *
x[t, c]`. All elementwise operations are per position.

1. **Input RMSNorm**
   `n[t] = rms_norm(x[t], attn_norm_weight, eps)`
   `rms_norm(v, w, eps)[i] = (v[i] / sqrt(mean(v^2) + eps)) * w[i]`
   (`mean` over the 2048 elements).
2. **Input projections** (4 weights, each streamed once across all `P` positions)
   - `qkv[t] = attn_qkv @ n[t]` → `[P, 6144]`
   - `z[t] = attn_gate @ n[t]` → `[P, 2048]`
   - `beta_raw[t] = ssm_beta @ n[t]` → `[P, 16]`
   - `alpha_raw[t] = ssm_alpha @ n[t]` → `[P, 16]`
3. **Beta and gate parameterization**
   - `beta[t, h] = sigmoid(beta_raw[t, h]) = 1 / (1 + exp(-x))`
   - `a[t, h] = alpha_raw[t, h] + ssm_dt_bias[h]`
   - `softplus(a) = (a > 20) ? a : log1p(exp(a))` (ggml op_softplus)
   - `gate[t, h] = softplus(a[t, h]) * ssm_a[h]`
   Note `ssm_a` is used directly from the tensor; stored values are negative.
4. **Causal conv + SiLU (section 3.1)**
   `qkv` raw columns → conv over 3-state + current token → `silu` →
   `conv_out[t]` `[P, 6144]`. State updated per token as above.
5. **Split** (within each token's 6144 channels)
   - `q[t] = conv_out[t][0:2048]` → 16 heads × 128
   - `k[t] = conv_out[t][2048:4096]` → 16 heads × 128
   - `v[t] = conv_out[t][4096:6144]` → 16 heads × 128
6. **Q/K L2 normalization per head** (`build_gdn_l2_norm`)
   For each token `t`, head `h`, vector `u` of 128 elements:
   `u_norm = u / sqrt(sum_i u_i^2 + eps)`.
   This is exactly ggml `rms_norm(u, eps/128)` followed by `scale(1/sqrt(128))`.
   `q_norm`, `k_norm` are `[P, 2048]`, head-major `h*128 + j`; `v` unchanged.
7. **Gated delta net recurrence (section 3.3)**
   Initial recurrent state (working copy of explicit initial state) + conv
   state + per-token `q_norm`, `k_norm`, `v`, `gate`, `beta` →
   `gdn_out[t]` `[P, 2048]` (head-major `h*128 + j`) and updated recurrent
   state `[16, 128, 128]`.
8. **Gated RMSNorm** (`build_norm_gated`)
   For token `t`, head `h`, 128-element slice:
   - `normed = rms_norm(gdn_out[t, h, :], ssm_norm_weight[:], eps)`
   - `gated[t, h, j] = normed[j] * silu(z[t, h, j])`
   `gated_norm[t]` is `[P, 2048]` with head-major concatenation (same order as
   `gdn_out` and `z`).
9. **Output projection**
   `attn_out[t] = ssm_out @ gated_norm[t]` → `[P, 2048]`.
10. **Attention residual + post-attention norm**
    - `residual1[t] = x[t] + attn_out[t]`
    - `post_norm[t] = rms_norm(residual1[t], post_attention_norm_weight, eps)`
11. **SwiGLU FFN projections** (parallel gate/up, `LLM_FFN_SILU` + `LLM_FFN_PAR`)
    - `ffn_gate[t] = ffn_gate_weight @ post_norm[t]` → `[P, 6144]`
    - `ffn_up[t] = ffn_up_weight @ post_norm[t]` → `[P, 6144]`
    - `ffn_act[t] = silu(ffn_gate[t]) * ffn_up[t]`
      (`ggml_swiglu_split(cur=gate, tmp=up)` computes `silu(gate) * up`).
12. **FFN down projection (native Q4_1)**
    `ffn_down[t] = ffn_down_weight @ ffn_act[t]` → `[P, 2048]`.
13. **Final residual**
    `block_out[t] = ffn_down[t] + residual1[t]` → `[P, 2048]`.

The block ends after `post_ffn` residual; output norm, LM head and token
sampling are intentionally not implemented. No token is generated and
throughput is never reported as tokens/second.

## 5. Operator list v0.4 adds

| Operator | Notes |
|---|---|
| native Q4_1 decode / streamed batch row kernel | 32 elements / 20 bytes, fp16 `d`, fp16 `m`, `q*d+m`; also exposed in single-row `mmx_decode`/`mmx_matvec` and v0.4 registry |
| multi-position streamed matvec | 1..16 input positions per weight pass, types F32/Q4_0/Q4_1, row-split over 1..2 workers, TileStream tiles/carry |
| RMSNorm | double sum of squares, float32 output |
| sigmoid / softplus / SiLU | ggml-matching scalar float formulas |
| causal depthwise conv1d width 4 + SiLU | conv state `[3,6144]` update |
| per-head L2 norm | formula in section 4 step 6 |
| gated delta net recurrence | exact order in section 3.3 |
| gated RMSNorm | RMSNorm + `silu(z)` elementwise multiply |
| SwiGLU FFN + residuals | graph in section 4 |

Unsupported GGUF formats (anything outside native F32/Q4_0/Q4_1) fail closed
with `MMX_E_UNSUPPORTED`; schema mismatches fail with `MMX_E_INVALID`. No
format is delegated to ggml/llama.cpp.

## 6. v0.4 memory model and accounting

Legacy v0.3 C ABI is preserved unchanged (5 categories). v0.4 adds four
categories in a separate 9-category config/stats ABI:

0. staging — TileStream staging buffers: `workers * buffer_count * tile_size`
   peak for a matvec; small weight stream uses one stream with a capped tile.
1. reader workspace — 0 (pread writes directly into staging slots).
2. cache — retained small F32 vector weights: 115,328 bytes.
3. scheduler metadata — `4096 * workers` during each batch matvec plus 4096
   while a small-weight TileStream is open.
4. kernel workspace — `512 * workers` per batch matvec (carry bytes + up to 16
   double accumulators fit inside the fixed reserve).
5. activations — runtime-owned contiguous workspace for all intermediates:
   55,328 floats per position (`D` terms 12×2048, qkv/conv 2×6144, FFN 3×6144,
   beta/gate 2×16). At `P = 4`: 885,248 bytes.
6. recurrent/conv state — runtime-owned working copies of conv state
   (3×6144×4 = 73,728 bytes) and recurrent state (16×128×128×4 = 1,048,576
   bytes): 1,122,304 bytes. Caller input/final state buffers are never mutated
   until success; outputs and state are committed only after all phases succeed.
7. attention/KV — 0 for block 0 (linear attention uses category 6; no KV cache).
8. hidden I/O — 0 runtime-owned for this API; input/output are caller-owned.
   Caller-owned bytes are reported separately in block stats (x, block_out,
   optional initial/final states, optional caller trace buffers).

Caller-owned buffers are never reserved in the budget; runtime-owned buffers,
staging, metadata, kernel workspace and small weight cache are reserved and
released with RAII on every success/failure/cancel path. Managed peak for a
1 MiB tile, 2 workers, 2 buffers, P=4 run is about 6.03 MiB
(4,194,304 staging + 8192 metadata + 1024 kernel + 115,328 cache + 885,248
activations + 1,122,304 state), excluding Python/process overhead and caller
buffers. Total process RSS and cgroup peak are measured separately, not claimed
equal to managed peak.

## 7. Initial state and validation plan

Delivered validation uses `P = 4` positions with deterministic float32 input
`x[P, 2048]` and explicit nonzero deterministic initial conv and recurrent
states generated by the test/benchmark harness (formula recorded in
`tests/test_v04.py`). Every operator and intermediate/final output is compared
per position against an independent standalone C++ double-precision reference
implemented from this document with its own GGUF parser (reference-only, never
linked into the engine). Tolerances are documented in `results/v04-report.md`
after measuring float32-engine vs float64-reference error; they account for
float32 intermediate rounding vs double-precision reference and are not used
to hide missing operators. Engine determinism is checked bitwise across tile
sizes, 1 vs 2 workers, 1 vs 2 staging buffers, repeated runs, and 4-position
vs sequential 1-position state updates.
