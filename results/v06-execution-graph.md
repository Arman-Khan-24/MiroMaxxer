# MicroMaxxer v0.6 Stage 0 — Full-Model Execution Graph

**Target:** local dense Qwen3.5 2B, 24 blocks, 18 recurrent (gated DeltaNet) + 6 full-attention (blocks 3, 7, 11, 15, 19, 23), vocab 248,320, hidden 2,048, FFN 6,144.
**Reference:** verified against the local GGUF metadata/tensors and `llama.cpp` `src/models/qwen35.cpp` + `delta-net-base.cpp` read-only as architecture reference. No ggml code is linked or executed.

## 1. Top-level graph

```
token_id (0..248319)
  │
  ▼  token_embd.weight [Q6_K, 2048 × 248320] — row lookup, decode one 2048-float row
h [P, 2048]  (F32)
  │
  ├─ for block i = 0..23:  h = block_i(h, state_i, positions)
  │     ├─ i ∈ {0,1,2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22}: recurrent block (gated DeltaNet + SwiGLU)
  │     └─ i ∈ {3,7,11,15,19,23}: full-attention block (partial-RoPE GQA + gate + SwiGLU)
  │
  ▼  output_norm.weight [F32, 2048] — final RMSNorm
h_norm [P, 2048]  (F32)
  │
  ▼  token_embd.weight [Q6_K] again — tied LM head, 248320 dot products per logits row
logits [P, 248320]  or  [1, 248320] for last position only (F32 baseline: 993,280 B for one row)
  │
  ▼  sampler (greedy / temperature / top-k / top-p — not yet implemented)
next token_id
```

- **Prefill:** tokens `past_length .. past_length+P-1` enter all layers together in position order; each block receives `P` positions; KV caches append `P` K/V rows on full-attention layers; recurrent layers advance their state through the `P` positions in order. v0.5 caps `P ≤ 16`, so larger prompts must be chunked into calls of at most 16 positions.
- **Decode:** one new token at position `past_length` (`P=1`), using the state left by the previous call; only the final position's logits are needed for sampling (computing logits for all prompt positions is unnecessary for generation).
- **State carried between calls:** 18 independent recurrent pairs (conv state + DeltaNet matrix state) and 6 independent K/V caches (one per full-attention layer). No cross-layer weight sharing.
- **Only one sequence / one conversation stream per model instance** in the draft v0.6 design; sequence packing is out of scope.

## 2. Layer schedule and state ownership

| Block index | Kind | Weight schema variant | Persistent state | State bytes at context N |
|---:|---|---|---|---|
| 0, 1, 2 | recurrent | Q4_1 `ffn_down` | conv [3,6144] F32 + rec [16,128,128] F32 each | 3 × 1,122,304 = 3,366,912 B |
| 3 | full attention | Q4_0 all matrices | K cache [N,2,256] F32 + V cache [N,2,256] F32 | N × 4,096 B |
| 4, 5, 6 | recurrent | Q4_0 `ffn_down` | conv + rec each | 3 × 1,122,304 = 3,366,912 B |
| 7 | full attention | Q4_0 all matrices | K/V cache [N,2,256] × 2 | N × 4,096 B |
| 8–10 | recurrent | Q4_0 `ffn_down` | conv + rec each | 3 × 1,122,304 = 3,366,912 B |
| 11 | full attention | Q4_0 all matrices | K/V cache [N,2,256] × 2 | N × 4,096 B |
| 12–14 | recurrent | Q4_0 `ffn_down` | conv + rec each | 3 × 1,122,304 = 3,366,912 B |
| 15 | full attention | Q4_0 all matrices | K/V cache [N,2,256] × 2 | N × 4,096 B |
| 16–18 | recurrent | Q4_0 `ffn_down` | conv + rec each | 3 × 1,122,304 = 3,366,912 B |
| 19 | full attention | Q4_0 all matrices | K/V cache [N,2,256] × 2 | N × 4,096 B |
| 20–22 | recurrent | Q4_0 `ffn_down` | conv + rec each | 3 × 1,122,304 = 3,366,912 B |
| 23 | full attention | Q4_0 all matrices | K/V cache [N,2,256] × 2 | N × 4,096 B |

Totals: 18 recurrent layers × 1,122,304 B = **20,201,472 B** fixed state; 6 attention layers × N × 4,096 B = **24,576 B per context token** (24 KiB/token).

## 3. Recurrent block graph (18 blocks)

Dimensions: hidden `H=2048`; FFN `F=6144`; conv kernel `K=4`; conv channels `C = 2048 + 2048 + 2048 = 6144`; key head count `16`, value head count `16`, head dim `128`; per-head gate dimension `16`; `rms_eps = 1e-6`.

```
x [P,2048]
  │
  ├─ RMSNorm(attn_norm.weight) ─────────────────────────────► n [P,2048]
  │
  ├─ attn_qkv.weight [Q4_0, 2048×6144] × n ─────────────────► qkv [P,6144]
  │      = Q[P,2048] (16 heads ×128) | K[P,2048] | V[P,2048]
  ├─ causal depthwise conv1d, kernel K=4, weight ssm_conv1d [F32, 4×6144]
  │      input timeline = previous 3 raw qkv columns (conv state) + current P columns
  │      conv_out[t,c] = SiLU( Σ_{k=0..3} win[t+k,c] * ssm_conv1d[c,k] )
  │      state write: keep last 3 raw qkv columns in chronological order
  │                                                    ───► conv_out [P,6144] = [q_c | k_c | v]
  │
  ├─ split q_c [P,16,128], k_c [P,16,128], v [P,16,128]
  ├─ L2 norm per head on q_c, k_c (no learned weight; eps/N scaling, 1/sqrt(128))
  │
  ├─ attn_gate.weight [Q4_0, 2048×2048] × n ────────────────► z [P,2048] (gate for gated norm)
  ├─ ssm_beta.weight  [Q4_0, 2048×16]  × n ────────────────► beta_raw [P,16] → sigmoid → beta
  ├─ ssm_alpha.weight [Q4_0, 2048×16]  × n ────────────────► alpha [P,16]
  │      alpha' = softplus(alpha + ssm_dt.bias [F32,16])
  │      g = alpha' * ssm_a [F32,16]          (stored decay factor; reference comment: -A_log.exp)
  │
  ├─ gated DeltaNet recurrence per head h (state M_h [128,128] F32, initial zero or prior state):
  │      for t in 0..P-1:
  │          γ = exp(g[t,h]);  β = beta[t,h]
  │          M_h ← γ · M_h
  │          for j in 0..127 (value row):
  │              δ = (v[t,h,j] − dot(M_h[j,:], k_norm[t,h])) · β
  │              M_h[j,:] ← M_h[j,:] + k_norm[t,h] · δ
  │              out[t,h,j] = dot(M_h[j,:], q_norm[t,h]) / sqrt(128)
  │                                                    ───► gdn_out [P,2048]
  │
  ├─ gated RMSNorm per head: RMSNorm(gdn_out, ssm_norm.weight [F32,128]) · SiLU(z)
  │                                                    ───► gated_norm [P,2048]
  ├─ ssm_out.weight [Q4_0, 2048×2048] × gated_norm ────────► attn_out [P,2048]
  │
  ├─ residual: h1 = x + attn_out
  ├─ RMSNorm(post_attention_norm.weight) on h1 ────────────► post_norm [P,2048]
  ├─ SwiGLU FFN:
  │      ffn_gate.weight [Q4_0,2048×6144] × post_norm ─────► g [P,6144]
  │      ffn_up.weight   [Q4_0,2048×6144] × post_norm ─────► u [P,6144]
  │      a = SiLU(g) · u
  │      ffn_down.weight [Q4_1 blk0–2 | Q4_0 blk4–23, 6144×2048] × a ─► d [P,2048]
  └─ residual: block_out = h1 + d
```

Notes:
- The fused QKV projection order is `Q (16×128) | K (16×128) | V (16×128)`; each channel is convolved with its own 4-tap filter (depthwise), then SiLU.
- State layout used by v0.5: conv state is `[3, 6144]` columns of raw qkv (**3×6144 = 18,432 floats = 73,728 B**); recurrent state is `[16,128,128]` = 262,144 floats = 1,048,576 B per layer.
- DeltaNet output is scaled by `1/sqrt(128)`; gated norm applies `ssm_norm.weight[128]` after RMS over each 128-dim head and multiplies by `SiLU(z)`.
- `ssm_a`, `ssm_dt.bias`, `ssm_norm.weight`, `ssm_conv1d.weight` are F32 and small; they are loaded once per block in v0.5.

## 4. Full-attention block graph (6 blocks)

Dimensions: `H=2048`; query heads `8`; KV heads `2`; head key/value dim `256`; Q+gate width `4096`; K width `512`; V width `512`; RoPE rotary dims `64` of `256`; `rope_freq_base = 1e7`; sections `[11,11,10,0]` (text uses equal t/h/w positions); `rms_eps = 1e-6`; attention scale `1/sqrt(256) = 0.0625`.

```
x [P,2048]
  │
  ├─ RMSNorm(attn_norm.weight) ─────────────────────────────► n [P,2048]
  ├─ attn_q.weight [Q4_0, 2048×4096] × n ───────────────────► q_gate [P,4096]
  │      per token, for head h=0..7: q_raw[256] at columns h*512..h*512+255,
  │                                    gate[256] at columns h*512+256..h*512+511
  ├─ attn_k.weight [Q4_0, 2048×512] × n ────────────────────► k_raw [P,2,256]
  ├─ attn_v.weight [Q4_0, 2048×512] × n ────────────────────► v_new [P,2,256]
  │
  ├─ per-head RMSNorm(q_raw, attn_q_norm [F32,256]) for 8 query heads
  ├─ per-head RMSNorm(k_raw, attn_k_norm [F32,256]) for 2 KV heads
  ├─ partial split-half RoPE on first 64 dims of every 256-dim head (Q and K):
  │      for j=0..31: rotate pair (x[j], x[j+32]) by angle pos * (1e7)^(-2j/64)
  │      dims 64..255 unchanged. Text MRoPE reduces to this because t=h=w=pos.
  ├─ append K_rope, V_new to this layer's KV cache at positions past..past+P-1:
  │      K_cache[layer][pos, kv_head, 256]   (post-norm, post-RoPE, F32)
  │      V_cache[layer][pos, kv_head, 256]   (post-projection, F32)
  │
  ├─ causal GQA attention: query head h reads KV head h/4
  │      for token i, head h, valid keys j=0..past+i:
  │          score = dot(q_rope[i,h], K[j,h/4]) * 0.0625
  │          prob = softmax_j(score)   (numerically stable max-subtraction)
  │          context[i,h] = Σ_j prob_j * V[j,h/4]
  ├─ sigmoid gate per head: gated[i,h,d] = context[i,h,d] * sigmoid(gate[i,h,d])
  ├─ attn_output.weight [Q4_0, 2048×2048] × gated ──────────► attn_out [P,2048]
  │
  ├─ residual: h1 = x + attn_out
  ├─ RMSNorm(post_attention_norm.weight) on h1 ────────────► post_norm [P,2048]
  ├─ SwiGLU FFN:
  │      ffn_gate.weight [Q4_0,2048×6144] × post_norm ─────► g [P,6144]
  │      ffn_up.weight   [Q4_0,2048×6144] × post_norm ─────► u [P,6144]
  │      a = SiLU(g) · u
  │      ffn_down.weight [Q4_0,6144×2048] × a ─────────────► d [P,2048]
  └─ residual: block_out = h1 + d
```

The gate in `attn_q.weight` is not a separate projection weight; it is interleaved into each head's 512-wide slice. All six full-attention layers share this exact graph; only weights, KV cache slice and layer index change.

## 5. Embedding, final norm and tied LM head

```
token_id
  └─ token_embd.weight [Q6_K, ne0=2048, ne1=248320]: row token_id
        row = 2048/256 = 8 Q6_K blocks = 8 × 210 = 1,680 B
        decode 8 blocks → h0 [2048] F32

after block 23:
  h_last (or [P,2048] for all positions)
  └─ RMSNorm(output_norm.weight [F32,2048], eps=1e-6) → h_norm [2048]
  └─ LM head using the same token_embd.weight matrix (tied):
        for v in 0..248319:
            logits[v] = dot(h_norm, decode_q6k_row(v))   # no bias
  logits: 248,320 F32 = 993,280 B per row
```

- For generation only the final position's hidden state is normalized/projected; the 248,319 intermediate prompt positions need not allocate logits rows.
- The embedding table is Q6_K; no F32 embedding copy exists. The LM head therefore needs a Q6_K dot-product kernel (or row decode) and dominates per-token weight bytes: 417.18 MB of the 1,193.88 MB tensor total.
- `output_norm.weight` is the only global F32 tensor outside per-layer norms.

## 6. Tensor → operator dependency matrix

| Operator | Weight tensors consumed | Formats | State read/written | Output / consumer |
|---|---|---|---|---|
| Embedding row decode | `token_embd.weight` | Q6_K | none | `[P,2048]` → block 0 input, residual |
| RMSNorm (pre-attn) | `blk.i.attn_norm.weight` | F32 | none | normalized block input |
| Recurrent QKV matmul | `blk.i.attn_qkv.weight` | Q4_0 | none | Q/K/V for conv |
| Recurrent conv + SiLU | `blk.i.ssm_conv1d.weight` | F32 | read/write conv state [3,6144] | q_c/k_c/v |
| Recurrent gates | `attn_gate`, `ssm_beta`, `ssm_alpha`, `ssm_dt.bias`, `ssm_a` | Q4_0 / F32 | none | z, beta, g |
| DeltaNet recurrence | none | — | read/write rec state [16,128,128] | gdn_out |
| Gated RMSNorm | `blk.i.ssm_norm.weight` | F32 | none | gated_norm |
| Recurrent output proj | `blk.i.ssm_out.weight` | Q4_0 | none | attn_out → residual |
| Attention Q+gate proj | `blk.i.attn_q.weight` | Q4_0 | none | q_raw, gate |
| Attention K/V proj | `attn_k`, `attn_v` | Q4_0 | none | k_raw, v_new |
| Q/K RMSNorm | `attn_q_norm`, `attn_k_norm` | F32 | none | normalized Q/K |
| Partial RoPE | none (constants only) | — | reads absolute position | q_rope, k_rope |
| KV cache append | none | — | write K_cache/V_cache layer slice at past..past+P-1 | keys, values |
| Causal GQA + softmax + gate | none | — | read this layer's cache [0..past+P) | gated context |
| Attention output proj | `blk.i.attn_output.weight` | Q4_0 | none | attn_out → residual |
| Residual + post-attn RMSNorm | `blk.i.post_attention_norm.weight` | F32 | none | post_norm |
| FFN gate + up + SiLU mul | `blk.i.ffn_gate.weight`, `ffn_up.weight` | Q4_0 | none | ffn_act [P,6144] |
| FFN down + residual | `blk.i.ffn_down.weight` | Q4_1 (blk 0–2) / Q4_0 (others) | none | block output / next block input |
| Final RMSNorm | `output_norm.weight` | F32 | none | h_norm |
| Tied LM head | `token_embd.weight` | Q6_K | none | logits [248320] |

## 7. Ordering, hazards and cancellation boundaries

1. Layers are strictly sequential `0 → … → 23`; layer `i+1` consumes the output hidden of layer `i`. No layer can begin its weights until the previous layer's hidden state is complete (batch matmul over P positions within a layer is allowed).
2. Within a recurrent block, the conv and DeltaNet updates are ordered over time `t = 0..P-1`; state at the end of the block must be committed atomically with the hidden output so a failed/cancelled step leaves the previous conversation state intact.
3. Within a full-attention block, all `P` new K/V rows for the layer are appended (and become visible to later positions causally), and queries attend over `[0, past+i]`. KV cache tail beyond `past+P` is untouched.
4. All six attention layers own independent caches; the v0.5 single-cache pipeline cannot represent the model. Each cache is `N × 2 × 256` floats for K and the same for V.
5. Weight tensors are read-only file ranges; a layer's weights are streamed/read in row order. Q4_0/Q4_1/Q6_K row blocks never cross tensor or row boundaries; F32 scalar/small vectors load fully.
6. Cancellation must be polled between tiles, rows, heads and positions, and before the final commit; any cancellation/error before commit must leave hidden output, all 18 recurrent state pairs, all 6 K/V caches and `length` unchanged.
7. Sampling happens only after the final layer norm + LM head; greedy argmax is the minimum deterministic path for first correctness tests. Tokenizer encode happens before embedding; decode happens after sampling.

## 8. Delta from the implemented v0.5 four-block graph

| v0.5 capability | Full-model requirement | Gap |
|---|---|---|
| Blocks 0→1→2 recurrent, block 3 attention, one transactional call | 24 blocks: 18 recurrent, 6 attention, full schedule | New orchestrator/API |
| Recurrent schema fixed to blocks 0–2, `block_index ≤ 2`, `ffn_down` must be Q4_1 | Recurrent blocks 4–23 have Q4_0 `ffn_down` | Schema validator/descriptor generalization |
| Attention schema fixed to `block_index == 3` and one KV cache | Six attention blocks each with own cache | Per-layer descriptors + 6 cache slices |
| No embedding lookup; `x` supplied by caller | Q6_K `token_embd` row lookup | New Q6_K row decoder + embedding op |
| No final norm / LM head | RMSNorm F32 + tied Q6_K projection over 248,320 rows | Final-norm wiring + Q6_K GEMV + logits buffer |
| No tokenizer | GPT-2 byte-level BPE with Qwen3.5 pre-tokenizer, 247,587 merges | New tokenizer/detokenizer module |
| No sampling/token loop | Argmax → optional temperature/top-k/top-p, stop IDs, context cap | New sampler + generation loop |
| `P ≤ 16` | Prefill may be longer; chunk to ≤16 per call initially | Chunking loop over prompt; optional larger P later |
| One `mmx_pipeline_v05_run` | Session/state object with prefill/decode/reset/cancel + stats | New v0.6 API |
