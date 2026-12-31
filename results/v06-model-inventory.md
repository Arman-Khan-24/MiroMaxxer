# MicroMaxxer v0.6 Stage 0 — Model Inventory

**Target (read-only):** `/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf`
**Machine-readable companion:** `results/v06-tensor-inventory.json` (all 320 tensors, all 53 metadata keys)
**Scope:** Stage 0 inspection only. The model file was opened read-only, never modified, never copied into the repository, and no inference was executed.

## 1. Container and verification summary

| Property | Verified value |
|---|---:|
| Container | GGUF v3, little-endian |
| File size | 1,204,847,328 B (1,149.03 MiB / 1.1221 GiB) |
| Declared alignment key | absent (`general.alignment` not present; effective default 32 B) |
| Metadata section | 10,943,551 B, 53 keys |
| Tensor descriptor section | 18,837 B, 320 descriptors |
| Header end | 10,962,388 B |
| Header-to-data padding | 12 B to 32 B alignment |
| Data offset | 10,962,400 B |
| Tensor storage | 1,193,884,928 B (1,138.58 MiB) over 320 tensors |
| Tail after last tensor | 0 B |
| Total stored elements | 1,881,825,088 |
| Contiguity | 320/320 tensors aligned to 32 B, 0 B inter-tensor padding, exact end at file size |
| Full-attention blocks | 6: indices **3, 7, 11, 15, 19, 23**; `(i+1) % 4 == 0`; matches `full_attention_interval=4` |
| Recurrent blocks | 18: all other indices 0–23 |
| Per-block tensor counts | recurrent = 14; full attention = 11; totals 18×14 + 6×11 = 320 |
| Unique tensor names | 320/320; no unknown/orphan tensors |
| `output.weight` | **absent** — LM head is tied to `token_embd.weight` |
| Extra/MTP `blk.24+` tensors | none |
| Tensor formats present | F32, Q4_0, Q4_1, Q6_K (all recognized by `python/mmx_gguf.py`) |

The filename says `Q4_0`, but the file is **mixed-precision**: 183 Q4_0 tensors, 3 Q4_1 tensors, 1 Q6_K tensor and 133 F32 tensors. Treating every matrix as Q4_0 would misread or reject the file.

## 2. Verified architecture metadata

| Key | Value |
|---|---|
| `general.architecture` | `qwen35` |
| `general.name` / `size_label` | `Huihui Qwen3.5 2B Abliterated` / `2B` |
| `general.license` | `apache-2.0` |
| `general.quantization_version` | `2` |
| `qwen35.block_count` | `24` |
| `qwen35.context_length` | `262144` |
| `qwen35.embedding_length` | `2048` |
| `qwen35.feed_forward_length` | `6144` |
| `qwen35.attention.head_count` | `8` |
| `qwen35.attention.head_count_kv` | `2` |
| `qwen35.attention.key_length` | `256` |
| `qwen35.attention.value_length` | `256` |
| `qwen35.attention.layer_norm_rms_epsilon` | `9.999999974752427e-07` (float32 `1e-6`) |
| `qwen35.rope.dimension_count` | `64` (rotated dims per 256-wide head; 192 dims pass through) |
| `qwen35.rope.dimension_sections` | `[11, 11, 10, 0]` (sum 32 half-dims → 64 rotary dims; text positions equal t/h/w) |
| `qwen35.rope.freq_base` | `10000000.0` (`1e7`) |
| `qwen35.full_attention_interval` | `4` |
| `qwen35.ssm.conv_kernel` | `4` |
| `qwen35.ssm.state_size` | `128` (head key/value dim) |
| `qwen35.ssm.group_count` | `16` (key/value heads = 16) |
| `qwen35.ssm.time_step_rank` | `16` (value heads = 16) |
| `qwen35.ssm.inner_size` | `2048` (16 × 128) |
| `tokenizer.ggml.model` / `pre` | `gpt2` / `qwen35` |
| Tokenizer vocab / merges | `248,320` / `247,587` |
| `tokenizer.ggml.add_bos_token` | `false` |
| `tokenizer.ggml.eos_token_id` | `248046` (`<|im_end|>`) |
| `tokenizer.ggml.padding_token_id` | `248044` (`<|endoftext|>`) |
| Chat template | present, 7,755 UTF-8 bytes |

Derived constants: key width = 16×128 = 2048; value width = 16×128 = 2048; recurrent conv channels = 2×2048 + 2048 = **6144**; vocabulary = **248,320**; attention Q+gate width = 8×(256+256) = 4096; K/V widths = 2×256 = 512 each.

## 3. Storage totals by tensor type

| GGUF type | Tensor count | Stored bytes | MiB | Share of tensor storage |
|---|---:|---:|---:|---:|
| F32 | 133 | 2,194,688 | 2.093 | 0.18% |
| Q4_0 | 183 | 750,919,680 | 716.13 | 62.90% |
| Q4_1 | 3 | 23,592,960 | 22.50 | 1.98% |
| Q6_K | 1 | 417,177,600 | 397.85 | 34.94% |
| **Total** | **320** | **1,193,884,928** | **1,138.58** | **100.00%** |

Block size / element arithmetic confirmed against `mmx_gguf.py`: F32 4 B/elem; Q4_0 18 B per 32 elems (4.5 bits/weight); Q4_1 20 B per 32 elems (5.0 bits/weight); Q6_K 210 B per 256 elems (6.5625 bits/weight). Every matrix `ne0` is divisible by its format block size (Q4 32, Q6_K 256).

## 4. Storage totals by model region

| Region | Count | Bytes | MiB |
|---|---:|---:|---:|
| `token_embd.weight` (Q6_K, tied LM head) | 1 | 417,177,600 | 397.85 |
| `output_norm.weight` (F32) | 1 | 8,192 | 0.008 |
| Recurrent blocks 0–2 (Q4_1 FFN down) | 3 | 101,906,304 | 97.18 |
| Full-attention blocks 3, 7, 11, 15, 19, 23 | 6 | 177,057,792 | 168.85 |
| Recurrent blocks 4–23 (excl. attention indices; Q4_0 FFN down) | 15 | 497,735,040 | 474.68 |
| **Total tensor storage** | **320** | **1,193,884,928** | **1,138.58** |

- Recurrent block 0–2 variant: **33,968,768 B** (Q4_0 ×7, Q4_1 ×1, F32 ×6).
- Recurrent block 4–23 variant: **33,182,336 B** (Q4_0 ×8, F32 ×6); FFN down is Q4_0, 786,432 B smaller than the Q4_1 variant.
- Full-attention block variant: **29,509,632 B** (Q4_0 ×7, F32 ×4), identical in schema across all six attention indices.

## 5. Tensor schema — recurrent (gated DeltaNet) blocks

14 tensors per recurrent block. Dimensions are GGUF `[ne0, ne1]` = `[input_width, output_rows]`; stored row-major, one row per output element.

| Tensor suffix | Type | Dims `[ne0, ne1]` | Bytes | Function |
|---|---|---:|---:|---|
| `attn_norm.weight` | F32 | `[2048]` | 8,192 | Input RMSNorm weight |
| `attn_qkv.weight` | Q4_0 | `[2048, 6144]` | 7,077,888 | Fused QKV projection: Q[2048] \| K[2048] \| V[2048] |
| `attn_gate.weight` | Q4_0 | `[2048, 2048]` | 2,359,296 | Gate `z` projection for gated RMSNorm |
| `ssm_beta.weight` | Q4_0 | `[2048, 16]` | 18,432 | Beta projection, 16 value heads |
| `ssm_alpha.weight` | Q4_0 | `[2048, 16]` | 18,432 | Alpha projection, 16 value heads |
| `ssm_conv1d.weight` | F32 | `[4, 6144]` | 98,304 | Depthwise causal conv1d, 4 taps × 6144 channels |
| `ssm_dt.bias` | F32 | `[16]` | 64 | Time-step bias |
| `ssm_a` | F32 | `[16]` | 64 | Decay parameter (llama.cpp `ssm_a`; used directly by reference graph) |
| `ssm_norm.weight` | F32 | `[128]` | 512 | Gated RMSNorm weight per 128-dim head |
| `ssm_out.weight` | Q4_0 | `[2048, 2048]` | 2,359,296 | Linear-attention output projection |
| `post_attention_norm.weight` | F32 | `[2048]` | 8,192 | Post-attention RMSNorm weight |
| `ffn_gate.weight` | Q4_0 | `[2048, 6144]` | 7,077,888 | SwiGLU gate projection |
| `ffn_up.weight` | Q4_0 | `[2048, 6144]` | 7,077,888 | SwiGLU up projection |
| `ffn_down.weight` | **Q4_1** (blk 0–2) / **Q4_0** (blk 4–23 recurrent) | `[6144, 2048]` | 7,864,320 / 7,077,888 | SwiGLU down projection |

No biases exist for any projection matrix; the only bias is `ssm_dt.bias`. There are no separate `attn_gate`/`ssm_beta_alpha_cat` fused tensors; the local file uses the separate-tensor layout (`attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha`).

## 6. Tensor schema — full-attention blocks

11 tensors per block, identical schema on blocks 3, 7, 11, 15, 19, 23.

| Tensor suffix | Type | Dims `[ne0, ne1]` | Bytes | Function |
|---|---|---:|---:|---|
| `attn_norm.weight` | F32 | `[2048]` | 8,192 | Input RMSNorm weight |
| `attn_q.weight` | Q4_0 | `[2048, 4096]` | 4,718,592 | Fused Q+gate projection: 8 heads × [Q 256 \| gate 256] |
| `attn_k.weight` | Q4_0 | `[2048, 512]` | 589,824 | K projection: 2 KV heads × 256 |
| `attn_v.weight` | Q4_0 | `[2048, 512]` | 589,824 | V projection: 2 KV heads × 256 |
| `attn_q_norm.weight` | F32 | `[256]` | 1,024 | Per-head Q RMSNorm weight |
| `attn_k_norm.weight` | F32 | `[256]` | 1,024 | Per-head K RMSNorm weight |
| `attn_output.weight` | Q4_0 | `[2048, 2048]` | 2,359,296 | Attention output projection |
| `post_attention_norm.weight` | F32 | `[2048]` | 8,192 | Post-attention RMSNorm weight |
| `ffn_gate.weight` | Q4_0 | `[2048, 6144]` | 7,077,888 | SwiGLU gate projection |
| `ffn_up.weight` | Q4_0 | `[2048, 6144]` | 7,077,888 | SwiGLU up projection |
| `ffn_down.weight` | Q4_0 | `[6144, 2048]` | 7,077,888 | SwiGLU down projection |

No biases; no separate gate tensor for `attn_q` (gate is interleaved inside the 4096-wide projection, per-head `[q 256, gate 256]`); Q/K RMSNorm weights are 256-wide, not 2048/512-wide.

## 7. Global tensors and tied LM head

| Tensor | Type | Dims | Elements | Bytes | Function |
|---|---|---|---:|---:|---|
| `output_norm.weight` | F32 | `[2048]` | 2,048 | 8,192 | Final RMSNorm before LM head |
| `token_embd.weight` | Q6_K | `[2048, 248320]` | 508,559,360 | 417,177,600 | Token embedding table; also the tied LM-head matrix |

- `output.weight` is absent from the file. `llama.cpp`'s dense `qwen35` model loader requests `output.weight` as optional and falls back to duplicating `token_embd.weight` for the LM head. Embedding lookup reads row `token_id` (8 Q6_K blocks = 1,680 B, decoded to 2,048 F32 values). LM head computes 248,320 dot products of the final hidden vector with every row of the same Q6_K matrix; there is no bias and no second weight copy.
- `token_embd.weight` occupies 34.94% of tensor storage and is the single largest tensor. It cannot be handled by the v0.5 runtime: Q6_K is marked non-native in `src/kernels.cpp`.

## 8. Layer map (all 24 blocks)

| Block | Kind | Tensor count | Storage bytes | Type counts |
|---:|---|---:|---:|---|
| 0 | recurrent | 14 | 33,968,768 | Q4_0 ×7, Q4_1 ×1, F32 ×6 |
| 1 | recurrent | 14 | 33,968,768 | Q4_0 ×7, Q4_1 ×1, F32 ×6 |
| 2 | recurrent | 14 | 33,968,768 | Q4_0 ×7, Q4_1 ×1, F32 ×6 |
| 3 | full attention | 11 | 29,509,632 | Q4_0 ×7, F32 ×4 |
| 4 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 5 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 6 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 7 | full attention | 11 | 29,509,632 | Q4_0 ×7, F32 ×4 |
| 8 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 9 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 10 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 11 | full attention | 11 | 29,509,632 | Q4_0 ×7, F32 ×4 |
| 12 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 13 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 14 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 15 | full attention | 11 | 29,509,632 | Q4_0 ×7, F32 ×4 |
| 16 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 17 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 18 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 19 | full attention | 11 | 29,509,632 | Q4_0 ×7, F32 ×4 |
| 20 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 21 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 22 | recurrent | 14 | 33,182,336 | Q4_0 ×8, F32 ×6 |
| 23 | full attention | 11 | 29,509,632 | Q4_0 ×7, F32 ×4 |

## 9. Implications for v0.6

1. **Mixed format is mandatory:** native Q6_K is required for `token_embd.weight` (embedding and tied LM head); Q4_1 is required only for blocks 0–2 `ffn_down.weight`; Q4_0 covers the remaining 183 tensors; F32 norms/scalars/conv weights must remain F32.
2. **Two recurrent schema variants:** block-index checks and the hard-coded Q4_1 FFN-down schema in v0.5 reject blocks 4–23; v0.6 needs per-layer schema validation accepting Q4_0 FFN down on recurrent blocks 4–23 and Q4_1 on 0–2.
3. **Attention schema is uniform:** blocks 7, 11, 15, 19, 23 use the same 11-tensor layout as block 3; only the block index, tensor offsets, KV cache slice and layer state differ.
4. **No separate LM head weight:** embedding and output projection share the same 417 MB Q6_K tensor; resident storage is not doubled.
5. **Text-only tensors only:** the file contains no vision encoder/mmproj tensors and no MTP/NextN block. Special vision/audio token IDs exist in the shared vocabulary and chat template, but this GGUF carries the 24 text decoder blocks only.
6. **All 320 tensors are mapped by name, offset, type, shape and function** in `results/v06-tensor-inventory.json`; no tensor was omitted.
