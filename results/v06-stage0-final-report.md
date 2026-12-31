# MicroMaxxer v0.6 Stage 0 — Final Audit Report

**Target:** local dense Qwen3.5 2B, `/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf`, read-only.
**Host:** i5-5200U (2 cores / 4 threads, AVX2/FMA/F16C/BMI), 4 GB DDR3, HDD, Arch Linux, no usable external GPU.
**Stage 0 scope:** inspect and plan only. No v0.6 implementation, no full-model inference, no model download or modification, no package install, no llama.cpp/ggml linkage or execution. No v0.5 source, API, test, or prior result was altered; the pre-existing uncommitted v0.5 worktree was left as found.
**Measurement status:** Stage 0 produced **verified facts, calculated memory sizes, and designs only**. No full-model wall time, RSS, or tokens/second value exists yet. The only measured performance/memory figures quoted are the prior v0.5 four-block results, identified as such.

## 1. Executive verdict

Full native MicroMaxxer inference for this model is **feasible on the target host but not complete**, and the remaining work is concentrated in seven concrete areas:

1. **Native Q6_K support** for the 417,177,600 B `token_embd.weight` tensor, which is both the embedding table and the tied LM head. This is the single largest tensor (34.94% of tensor storage) and v0.5 has no Q6_K decoder or kernel.
2. **Layer-general 24-block orchestration** with 18 recurrent gated-DeltaNet blocks and 6 full-attention blocks, replacing the fixed blocks 0–3 pipeline and fixed block-index checks.
3. **Recurrent schema variant support**: blocks 0–2 use Q4_1 `ffn_down.weight`, blocks 4–23 use Q4_0; v0.5 rejects blocks 4+.
4. **Per-layer persistent state**: 18 recurrent state pairs (20,201,472 B fixed) and 6 independent K/V caches (24,576 B per context token).
5. **Final `output_norm` RMSNorm + tied LM-head projection + logits**.
6. **Tokenizer**: GPT-2 byte-level BPE, 248,320 tokens, 247,587 merges, `qwen35` pre-tokenizer with Unicode categories and combining marks; no tokenizer exists in v0.5.
7. **Sampling and the generation loop**, plus full-model validation, lifecycle, cancellation, and memory accounting.

No blocker requires a RAM or GPU upgrade for the bounded design: the 1.205 GB model file fits in 4 GB in isolation and is read through bounded `pread` streaming with OS page cache. However, full-file page-cache residency is **not guaranteed** on this host (v0.5 measured as little as 1.56 GiB `MemAvailable` while running), and a fully cold HDD streaming pass has a calculated **~37 s/token** arithmetic floor. Those are feasibility boundaries, not measured full-model results.

## 2. Verified model facts

All 53 metadata keys and all 320 tensor descriptors were decoded/validated against the actual GGUF:

| Check | Result |
|---|---|
| GGUF container | v3, little-endian |
| File size | 1,204,847,328 B = 1,149.03 MiB = 1.1221 GiB |
| Data offset | 10,962,400 B (metadata 10,943,551 B + 320 descriptors 18,837 B + 12 B alignment padding) |
| Tensor count | **320/320**, all unique names, no unknown/orphan tensors |
| Tensor storage | **1,193,884,928 B** = 1,138.58 MiB |
| Total stored elements | 1,881,825,088 |
| Alignment / contiguity | effective 32 B (no explicit `general.alignment`); 0 B padding between tensors; 0 B tail after last tensor |
| Format counts | F32 ×133 (2,194,688 B), Q4_0 ×183 (750,919,680 B), Q4_1 ×3 (23,592,960 B), Q6_K ×1 (417,177,600 B) |
| Architecture key | `general.architecture = qwen35` |
| Blocks | 24 |
| Block kinds | 18 recurrent, 6 full attention at **3, 7, 11, 15, 19, 23** (`full_attention_interval = 4`) |
| Tensors per block | recurrent 14; full attention 11; 18×14 + 6×11 = 320 |
| Block storage | blocks 0–2: 33,968,768 B each; recurrent blocks 4–23: 33,182,336 B each; attention blocks: 29,509,632 B each |
| Hidden / FFN / vocab | 2,048 / 6,144 / 248,320 |
| Attention | 8 query heads, 2 KV heads, head dim 256, scale 1/16, RoPE 64 of 256 dims, base 1e7, sections [11,11,10,0] |
| Recurrent (SSM/DeltaNet) | conv kernel 4, inner size 2,048, state size 128, group count 16, time-step rank 16, conv channels 6,144 |
| RMS epsilon | `9.999999974752427e-07` (float32 1e-6) |
| LM head | `output.weight` **absent**; tied to `token_embd.weight` Q6_K `[2048, 248320]` |
| Global tensors | `output_norm.weight` F32 `[2048]` 8,192 B; `token_embd.weight` Q6_K 417,177,600 B |
| Tokenizer | `gpt2` model, `qwen35` pre-tokenizer, 248,320 tokens, 247,587 merges, no BOS/UNK IDs, EOS 248046, pad 248044, chat template 7,755 bytes |

The filename says `Q4_0`, but the file is mixed precision: Q4_0, Q4_1 for three FFN-down tensors, Q6_K for embeddings, and F32 for norms/scalars/conv weights. Any plan or validator that treats the model as uniformly Q4_0 is wrong.

Full detail and all 320 rows are in `results/v06-tensor-inventory.json` and `results/v06-model-inventory.md`.

## 3. Implemented vs missing work

| Capability | v0.5 status (verified) | Needed for v0.6 |
|---|---|---|
| Bounded read-only tensor I/O | `TileStream`: `pread`, 1–2 staging buffers, ≤2 workers, cancellation, 1 MiB test tile | Reuse; add measured I/O telemetry options |
| F32 / Q4_0 / Q4_1 row & batch matrix kernels | Implemented scalar + AVX2 (`avx2,no-fma`), runtime dispatch, `MMX_FORCE_SCALAR=1`; P ≤ 16 | Reuse; layer-general wiring; optional tuning |
| Q6_K | Recognized in descriptor table, marked **non-native**; no decoder/GEMV | Descriptor enable, scalar + AVX2 streaming kernels, embedding row decode, tied-head GEMV, oracle |
| Embedding lookup | None; caller supplies hidden input | Q6_K row decode from `token_embd.weight` |
| RMSNorm / L2 / gated RMSNorm / SiLU / softplus / sigmoid / RoPE / GQA / conv1d / DeltaNet / SwiGLU | Implemented and validated for blocks 0–3 | Reuse as shared helpers; add final RMSNorm; generalize per-layer dimensions/state pointers |
| 24-block execution | `mmx_pipeline_v05_run` fixed blocks 0→1→2→3 only | Full 24-layer orchestrator/session |
| Recurrent block schema | `block_index` 0..2 only; `ffn_down` forced Q4_1 | Accept 18 recurrent indices; Q4_1 on 0–2, Q4_0 on blocks 4–23 |
| Full-attention block schema | `block_index == 3`, fixed 11 tensors, single KV copy | Any of the six attention indices; 6 independent KV cache slices |
| Final norm + LM head | None | `output_norm` + tied Q6_K projection + F32 logits buffer |
| Tokenizer | None | GGUF array loader, GPT-2 byte map, `qwen35` pre-tokenizer, BPE, special tokens, decode, ≤16 MiB budget |
| Sampler / generation loop | None | Deterministic greedy first, then temperature/top-k/top-p; stop/EOS/context/cancel handling |
| Transaction & accounting | Staged commit, cancel polling, 9-category `MemoryBudget`, measured peak 13,174,987 B | Extend accounting for tokenizer, 18 recurrent states + shadow, 6 KV caches, logits; transactional full-model eval |
| Chat template | Embedded in GGUF, not consumed | Host-side/minimal text-only formatter optional; core tokenizer must support special tokens |

Existing v0.5 baseline remains intact and measured: 59 tests across Release/AVX2, forced scalar, and Debug ASan+UBSan; warm P=4 pipeline median **480.53 ms**, forced scalar **787.54 ms**, managed budget peak **13,174,987 B**, fresh-process RSS median **61,888 KiB** (Python+ctypes harness, includes overhead). That pipeline covers 131,415,936 B of weights (53 tensors), 9.08× less than full-model tensor storage.

## 4. Tensor and operator dependencies

The full graph is documented operator-by-operator in `results/v06-execution-graph.md`; every tensor is mapped in `results/v06-tensor-inventory.json`.

- **Path:** `token_id` → Q6_K embedding row (1,680 B → 2,048 F32) → 24 blocks in order → final RMSNorm → tied Q6_K LM head over 248,320 vocabulary rows → logits `[248320]` → sampler → tokenizer decode.
- **Block dispatch:** blocks 0,1,2 recurrent; 3 full attention; 4,5,6 recurrent; 7 attention; 8–10 recurrent; 11 attention; 12–14 recurrent; 15 attention; 16–18 recurrent; 19 attention; 20–22 recurrent; 23 attention.
- **Recurrent block (14 tensors):** `attn_norm.weight` → `attn_qkv.weight` (Q|K|V, 6,144 wide) → depthwise causal conv1d (kernel 4, weight `ssm_conv1d.weight`) + SiLU; `attn_gate.weight` → gate `z`; `ssm_beta.weight` + sigmoid; `ssm_alpha.weight` + `ssm_dt.bias` + softplus × `ssm_a`; 16-head gated DeltaNet recurrence with state `[16,128,128]`; gated RMSNorm with `ssm_norm.weight` and SiLU(`z`); `ssm_out.weight` → residual; `post_attention_norm.weight` → SwiGLU `ffn_gate`/`ffn_up`/`ffn_down` → residual. Q4_1 `ffn_down` on blocks 0–2; Q4_0 on recurrent blocks 4–23.
- **Full-attention block (11 tensors):** `attn_norm.weight` → fused `attn_q.weight` (8 heads × [Q 256 | gate 256]) plus `attn_k.weight` (2×256) and `attn_v.weight` (2×256); per-head RMSNorm Q/K using `attn_q_norm.weight`/`attn_k_norm.weight`; partial 64-dim split-half RoPE (base 1e7); append K/V to that layer's cache; causal GQA 8:2 (scale 0.0625); per-head sigmoid gate; `attn_output.weight` → residual; post-attention norm → SwiGLU FFN with Q4_0 `ffn_down` → residual.
- **State:** only recurrent conv+matrix states and the six attention K/V caches persist between calls; no cross-layer weight sharing; all weights read-only.
- **Cancellation/transaction boundaries:** cancellation polled between layers/tiles/heads/positions and before final commit. Recurrent updates use shadow state and attention writes go only to positions `≥ old_length`; before commit, any error/cancel leaves committed state and `length` unchanged and caller logits untouched.

## 5. Full-model memory (calculated, not measured)

### 5.1 Weight storage

| Region | Bytes | MiB |
|---|---:|---:|
| `token_embd.weight` Q6_K (embedding + tied LM head) | 417,177,600 | 397.85 |
| 18 recurrent blocks | 599,641,344 | 571.86 |
| 6 full-attention blocks | 177,057,792 | 168.85 |
| `output_norm.weight` F32 | 8,192 | 0.008 |
| **Tensor storage total** | **1,193,884,928** | **1,138.58** |
| Full file including metadata/descriptors/header | 1,204,847,328 | 1,149.03 |

Tied head adds no second weight copy. Engine weights are not copied into heap in the recommended design.

### 5.2 Persistent state (calculated)

- Per recurrent layer: conv state `3×6144` F32 = 73,728 B + DeltaNet state `16×128×128` F32 = 1,048,576 B = **1,122,304 B**.
- 18 recurrent layers = **20,201,472 B (19.27 MiB)**, constant in context length.
- Per full-attention layer: K `N×2×256` F32 + V `N×2×256` F32 = `N×4,096 B`; six layers = **24,576 B per context token (24 KiB/token)**.

| Context N | KV bytes | KV MiB | Total persistent state bytes | Total MiB |
|---:|---:|---:|---:|---:|
| 128 | 3,145,728 | 3.00 | 23,347,200 | 22.27 |
| 256 | 6,291,456 | 6.00 | 26,492,928 | 25.27 |
| 512 | 12,582,912 | 12.00 | 32,784,384 | 31.27 |
| 1,024 | 25,165,824 | 24.00 | 45,367,296 | 43.27 |
| 2,048 | 50,331,648 | 48.00 | 70,533,120 | 67.27 |
| 4,096 | 100,663,296 | 96.00 | 120,864,768 | 115.27 |
| 32,768 | 805,306,368 | 768.00 | 825,507,840 | 787.27 |
| 262,144 (metadata max) | 6,442,450,944 | 6,144.00 | 6,462,652,416 | 6,163.27 |

The metadata context limit 262,144 is infeasible with F32 KV on 4 GB (6 GiB KV alone). v0.6 must expose an explicit context capacity and fail closed above it; default/test range is capped at 4,096 until KV compression or other work exists (out of scope).

### 5.3 Working memory and eval peak (calculated)

Baseline formulas use one active block at a time, P ≤ 16 per call, logits for one row, 16 MiB tokenizer reserve, 1 MiB metadata reserve, and a 20,201,472 B eval shadow copy of recurrent states for transactional commit:

| N | P | Persistent+working MiB (no shadow) | Eval peak MiB (with shadow) | Eval peak + full 1.205 GB file as cached pages |
|---:|---:|---:|---:|---:|
| 128 | 1 | 40.55 | 59.82 | 1.181 GiB |
| 128 | 16 | 43.95 | 63.22 | 1.184 GiB |
| 512 | 16 | 52.95 | 72.22 | 1.193 GiB |
| 1,024 | 16 | 64.95 | 84.22 | 1.204 GiB |
| 2,048 | 16 | 88.95 | 108.22 | 1.228 GiB |
| 4,096 | 16 | 136.95 | 156.22 | 1.275 GiB |
| 4,096 | 64 (extension only) | 147.83 | 167.10 | 1.285 GiB |

Key components: recurrent working 221,312 B/position; hidden double buffer 16,384 B/position; shared active-block working 237,696 B/position; small weights cache 115,328 B; logits 993,280 B; metadata reserve 1,048,576 B; tokenizer design cap 16,777,216 B. P=64/128 are extension illustrations; v0.6 baseline chunks prefill into calls of at most 16 positions.

**These are calculated allocation sizes, not RSS.** v0.5's managed 4-block peak was 13,174,987 B while fresh-process RSS median was 61,888 KiB with the Python harness, a gap of ~47.6 MiB demonstrating that `MemoryBudget` does not include interpreter, libraries, stacks, or kernel cache. Native v0.6 process RSS overhead has not been measured.

### 5.4 Recommended storage strategy

**Use bounded `pread` streaming + OS page cache; no resident heap copy, no `mlock`, no required `mmap`.**

- The 1.205 GB file fits within 4 GB in isolation, but page cache is reclaimable kernel memory, is charged under cgroup v2, and is **not free memory** and **not engine-owned memory**.
- With warm pages, disk reads disappear but all 1.194 GB of weights still pass through RAM decode kernels every generated token.
- With cold pages or eviction, correctness is unchanged; every decode token re-reads layers + tied head. At 32.3 MB/s sustained effective HDD bandwidth the arithmetic I/O floor is **36.96 s/token** (6.16 min per 10 tokens), excluding compute, tokenizer, allocation, and OS overhead.
- Resident anonymous copy (~1.14 GiB) and `mlock` are rejected: they duplicate file pages, compete with the measured 1.56 GiB minimum `MemAvailable`, and risk OOM.
- Optional sequential read-ahead (`posix_fadvise` `WILLNEED`) can be a hint only, never a residency guarantee.
- Report warm and cold-streaming regimes separately, with wall time, `/proc/self/io` `read_bytes`, cgroup `memory.current`/`memory.peak`, `RssAnon` vs `RssFile`, and `MemAvailable`.

## 6. Tokenizer requirements

- Decode the GGUF tokenizer arrays read-only. `python/mmx_gguf.py` returns only array counts; Stage 0 used a bounded inline decoder to verify the actual arrays. The engine needs a real tokenizer loader, not `mmx_gguf.py`.
- **Byte-level GPT-2 BPE:** IDs 0..255 are the standard GPT-2 byte-to-Unicode alphabet covering all 256 byte values (not raw bytes). Verified exact match with canonical `bytes_to_unicode`; `Ġ` is a space and `Ċ` a newline. Encode bytes → symbols → merge; decode symbols → bytes → UTF-8.
- **Vocab/merges:** 248,320 unique tokens; 247,587 unique merge pairs, all two-part and all parts present in vocab; ranks 0..247,586; greedy BPE must choose the minimum-rank adjacent pair.
- **Token types:** 248,044 normal (IDs 0..248,043), 27 control, 6 user-defined, 243 unused `[PAD#]` slots (248,077..248,319), 0 unknown. Longest token is 128 symbols.
- **Special tokens:** match the 33 declared control/user-defined tokens atomically before pre-tokenization when enabled, notably `<|im_start|>` 248045, `<|im_end|>` 248046 (EOS), `<|endoftext|>` 248044 (pad), ` thinking` 248068, `</think>` 248069, `<tool_call>` 248058, etc. Do not split `<|im_end|>` into ordinary text. No BOS token; `add_bos_token=false`; no BOS/UNK metadata IDs.
- **`qwen35` pre-tokenizer:** differs from Qwen2 by including Unicode combining marks (`\p{M}`) in letter runs. Rules: case-insensitive contractions (`'s|'t|'re|'ve|'m|'ll|'d`), optional non-letter/non-newline/non-number prefix plus letters+marks, single Unicode number per pre-token, punctuation runs with optional leading space and optional trailing CR/LF, newline runs, and whitespace runs with lookahead distinction. Requires full Unicode category tables, not ASCII checks; no normalization is declared.
- **Decode:** incremental UTF-8 buffering for generation so tokens ending mid-codepoint are held; unknown IDs are errors (no UNK ID exists). Raw-byte encode entry is recommended for lossless arbitrary input.
- **Chat template:** 7,755-byte Jinja template with `<|im_start|>`/`<|im_end|>`, roles, tool/vision/audio branches, `enable_thinking`, and `add_generation_prompt`. Verified template tail: generation prompt starts with `<|im_start|>assistant\n`; if `enable_thinking` is true it emits ` thinking\n`, otherwise it emits ` thinking\n\n</think>\n\n`. A full Jinja engine is not needed for inference bring-up; core tokenizer special-token handling is mandatory; text-only ChatML formatting can be host-side or a minimal helper that fails closed on unsupported multimodal/tool-schema paths.
- **Memory bound:** raw token strings 2,866,798 B + merge strings 3,105,672 B + types 248,320 B + NUL terminators 495,907 B = **6,716,697 B (6.41 MiB)**; design budget **≤16 MiB** for arena + lookup tables + scratch. Avoid per-token `std::string`/`unordered_map` allocation.
- **Golden vectors:** Stage 0 did not run tokenizer implementation tests; Stage 3 must lock reference vectors from an independent implementation (offline; engine never links/calls llama.cpp) covering ASCII, whitespace/CRLF, contractions, digits, CJK/Cyrillic/Arabic/combining marks, emoji/ZWJ, invalid UTF-8, all special tokens, and long repeated symbols.

## 7. New APIs and source organization (proposed)

Full declarations and semantics are in `results/v06-full-inference-design.md`.

**C ABI additions (new v0.6 headers, no v0.5 contract changes):**

- Model: `mmx_model_v06_open(params, budget, &model, &err)`, `mmx_model_v06_close`, `mmx_model_v06_info_get` returning block counts (24/18/6), vocab 248,320, hidden 2,048, FFN 6,144, tensor count 320, file/tensor bytes, tied-head flag, tokenizer flag. Open validates every required tensor/format/shape/constant and fails closed on unknown tensors or unsupported formats.
- Tokenizer: `mmx_tokenizer_v06_create`, `_destroy`, `_encode` (bounded, query mode, special-token parsing flag), `_decode` (skip-special/UTF-8 handling), `_token_text`, `_vocab_size`, `_eos_id`, `_pad_id`.
- Session/eval: `mmx_session_v06_create`, `_destroy`, `_reset`, `_eval(token_ids, n, logits_out, logits_capacity, stats)`. `eval` accepts `n≥1`, chunks prefill at ≤16, runs all 24 layers, returns logits for the final position only, commits state + length + logits transactionally, and reports timing, logical bytes read, tokens, chunks, context length, managed peak, and error.
- Sampler/generation: `mmx_sample_v06(logits, vocab, params, rng_state, &token)` and `mmx_session_v06_generate(params, callback, user, stats)` with prompt text or IDs, max new tokens, EOS/stop sets, greedy default, temperature/top-k/top-p, callback return-to-stop, cancellation, and finish reason.
- Error codes: reuse v0.5 codes 0..-11; propose new `MMX_E_STATE=-12` and `MMX_E_TOKENIZER=-13`. Do not reuse `-11` (`MMX_E_BUSY` already exists).
- Budget: extend `MemoryBudget` accounting rather than shadow allocations; add tokenizer reserve, logits/head scratch, six KV caches (`capacity × 24,576 B`), 18 recurrent states + shadow copy (`2 × 20,201,472 B` during eval), and existing working/staging categories.

**Proposed new source layout (implementation stage only):**

- `include/mmx_tokenizer_v06.h`, `src/tokenizer_v06.cpp`
- `include/mmx_model_v06.h`, `src/model_v06.cpp`
- `src/layer_recurrent_v06.cpp`, `src/layer_attention_v06.cpp` (layer-general executors sharing extracted internal helpers with v0.5 math)
- `include/mmx_session_v06.h`, `src/session_v06.cpp`
- `include/mmx_sampler_v06.h`, `src/sampler_v06.cpp`
- `src/kernels_q6k_v06.cpp` (or Q6_K sections in existing kernel files) and descriptor update
- optional `include/mmx_pipeline_v06.h` low-level eval for tests/benchmarks
- test-only `tests/oracle_q6k_v06.cpp`, `tests/oracle_v06.cpp`, plus Python tests for Q6_K/model/layers/tokenizer/session
- `tools/mmx_v06_cli.cpp` (`inspect`, `encode`, `decode`, `eval-logits`, `generate`, stats JSON)
- `scripts/run_v06_bench.py`, `scripts/v06-safe-run.sh` (serialized memory-limited harness extended from v0.5)

The design must not fork the block math into two copies; share RMSNorm/conv/DeltaNet/RoPE/GQA/SwiGLU helpers while keeping v0.5 public contracts and tests unchanged.

## 8. Implementation order, test gates, benchmark gates

### 8.1 Implementation order

| Stage | Work | Exit gate |
|---|---|---|
| 0 | This audit + eight `results/v06-*` artifacts | All artifacts present; inventory JSON valid; v0.5 untouched; facts match real GGUF |
| 1 | Native Q6_K descriptor, scalar+AVX2 streaming row/batch kernels, embedding row decode, tied-head GEMV; oracle; full model validator skeleton | Synthetic and real-row Q6_K values match independent double oracle at scalar and AVX2; all 320 descriptors validate; unsupported formats fail closed; ASan/UBSan clean |
| 2 | Layer-general recurrent/attention executors, 18-state+6-KV allocation, final norm, tied LM head, minimal session eval by token IDs | Both recurrent variants and all 6 attention layers match independent block oracles; state continuity/reset/transaction tests; fixed-token full-model logits match an independent golden fixture; budget leak tests |
| 3 | Tokenizer loader, GPT-2 byte map, Unicode-aware `qwen35` pre-tokenizer, BPE, special tokens, decode | Round-trip and golden-vector tests pass; malformed arrays fail closed; measured tokenizer footprint ≤ design cap |
| 4 | Sampler, generation loop, callback/stop/EOS/context/cancel, CLI | Deterministic greedy; seeded sampling reproducible; all failure paths leave committed state consistent; scalar/AVX2 parity; ASan/UBSan clean |
| 5 | Full-model serialized benchmark + memory validation; docs/results | Recorded measured values under cgroup/no-swap/no-concurrent-backend harness; warm vs cold-ish regimes; pass all gates below |

### 8.2 Test gates

1. **Descriptor/inventory:** every tensor present by name/type/shape/offset/bytes; 320 count; tied-head rule (`token_embd` used for both embedding and head, no `output.weight`); block kinds and interval; reject copies with missing/extra/unknown/unsupported tensors or wrong constants.
2. **Kernel independence:** test-only double-precision scalar oracles read GGUF bytes directly; no engine headers/ggml in oracles; never link or call llama.cpp. Compare scalar kernel, AVX2 kernel, and oracle with explicit `abs(got-ref) ≤ atol + rtol*abs(ref)` tolerances recorded per test. `MMX_FORCE_SCALAR=1` must pass the same suite.
3. **Layer coverage:** blocks 0–2 with Q4_1 `ffn_down`, recurrent blocks 4–23 with Q4_0, and all six attention blocks; verify offsets/state slots select the correct layer.
4. **State semantics:** prefill chunked at 1/2/4/16 equals unchunked reference within tolerance; KV prefix immutable; tail beyond committed length untouched; reset zeroes all 18 recurrent states, 6 KV caches, length; injected I/O or cancellation fault mid-eval leaves length, state, and caller logits unchanged and retry matches clean run.
5. **End-to-end:** fixed token IDs and greedy decoding vs an independent full-graph golden fixture with tolerances; identical greedy tokens with AVX2 and scalar; callback/EOS/stop/max-new/context-full outcomes; invalid IDs, `n=0`, capacity overflow, small logits buffer, budget rejection, and cancel-at-each-phase.
6. **Tokenizer:** all gates in `results/v06-tokenizer-analysis.md` §8, including every ID decode, all byte values, Unicode categories, special-token boundaries, incremental decode, and malformed-array rejection.
7. **Sanitizers:** Debug ASan+UBSan and Release/scalar/AVX2 suites green for all v0.6 tests; no v0.5 regression (v0.5 59 tests/7 CTest entries stay green).

### 8.3 Benchmark and memory gates

- All model/tokenizer tests and benchmarks run **serialized** through the memory-limited harness: no concurrent model backend, `MemorySwapMax=0`, limited threads (`workers ≤ 2`), cgroup v2 memory cap and parent `MemAvailable` sampling. v0.5's safe harness (`scripts/v05-safe-run.sh`) is the pattern to extend.
- Run at least two memory regimes with measured values recorded: (a) a streaming-capped run sized for engine + process overhead where page cache cannot hold the whole file, proving bounded memory and correct cold streaming; (b) a warm-page-cache run with cap large enough for engine + file cache, measuring warm speed. Treat caps as test parameters, never as claims that the full file stays resident.
- Context matrix: 128, 512, 1,024, 4,096 at prefill chunks ≤16 and decode P=1; verify context overflow fails closed.
- Record per run: wall time, prefill/decode token counts and chunks, tokens/s (only as measured for that regime), evaluation phase breakdown, `/proc/self/io` `read_bytes`, `/proc/self/status` `RssAnon`/`RssFile`, cgroup `memory.current`/`memory.peak`, budget peak/rejections, min `MemAvailable`, and whether weights were page-warm or cold-ish (`posix_fadvise DONTNEED` test-only). Label all calculated budget limits separately from measured RSS.
- No hard full-model tokens/s acceptance threshold is set in Stage 0 because none has been measured. Stage 1–5 first establish correctness and memory-bound compliance; then record a baseline and gate regressions against that measured baseline. The 480.53 ms four-block result and ~4.37 s/token linear scaling pointer are not full-model predictions or measurements.

## 9. External research integration (prior audit)

`docs/external-research-integration-v06.md` (completed in the prior audit, not re-run here) evaluated BitNet (MIT, ternary-only), PowerInfer/SmallThinker (MIT, ReLU-sparse, not SwiGLU/Qwen3.5), picchio (HTTP 404 unresolved), Pithos (MIT, C11 AVX2 + MoE streaming, `qwen35moe` not dense `qwen35`), kvbits (MITNC-1.0, CUDA/Triton only), KIVI (MIT, algorithm reference only), LocalMaxxer (MIT, Vulkan/GPU, 8 GB RAM+4 GB VRAM min), airllm (Apache-2.0, PyTorch layer streaming), MoE-Infinity (Apache-2.0, CUDA/Python MoE offload), fiddler (Apache-2.0, AVX-512 FP16 research PoC), T-MAC (MIT, TVM LUT research), Sparse Upcycling arXiv:2212.05055 (training only), and llama.cpp (MIT; strongest correctness reference, dense `qwen35` graph verified; never embedded or called by the engine).

Decisions carried into this design: complete the local dense 24-block model first; no BitNet/PowerInfer/Pithos/MoE/non-x86 runtime adoption; use llama.cpp only as architecture reference; keep independent scalar/double oracles. Dense 17B 4-bit streaming is a no-go on this laptop (~8.5 GB packed weights → ~4.4–4.7 min/token HDD lower bound), and 17B-class sparse MoE remains research-only pending active-byte/hit-rate evidence.

## 10. Risks and unresolved questions

| Risk / open item | Impact | Mitigation / status |
|---|---|---|
| Q6_K is new and is the largest tensor (417 MB) and tied LM head; every decode token reads all 248,320 rows | Correctness and throughput risk concentrated in one kernel; scalar fallback may be slow | Independent oracle, synthetic edge blocks, real-row tests, scalar+AVX2 parity; benchmark in Stage 1 before full model |
| No full-model inference or golden logits exist yet | Cannot claim end-to-end correctness or performance | Stage 2 must generate/check independent golden fixture from offline reference; never ship unmeasured claims |
| Page-cache residency not guaranteed; only 1.56 GiB `MemAvailable` observed during v0.5 runs; native process RSS unmeasured | Warm speed may not reproduce; cold streaming is ~37 s/token I/O floor; cgroup OOM risk | Bounded streaming + accounting, two-regime memory tests, cgroup no-swap harness, measure native RSS in Stage 2/5 |
| Tokenizer exactness (`\p{M}`, Unicode whitespace/numbers, contractions, GPT-2 byte map) and absent golden vectors | Silent token-ID mismatches would corrupt all inference outputs | Locked golden vectors from independent offline reference; extensive Unicode/special-token tests; Stage 3 gate |
| Chat template is Jinja with tool/vision/audio branches; no C++ template engine planned | Prompt formatting differences for chat use | Core tokenizer handles special tokens; host/examples render text-only ChatML; unresolved whether a minimal formatter ships in v0.6 |
| Metadata context 262,144 infeasible with F32 KV (6 GiB) | Accidental allocation impossible on 4 GB; users may expect declared max | Explicit capacity, default/test max 4,096, fail-closed overflow, documented limitation |
| Attention at long context is O(N) per token × 6 layers; scalar attention loops likely bottleneck earlier than Q6_K at long N | Performance at 4,096 context could be poor | Benchmark baseline first; optimize after correctness; KV compression/eviction out of scope |
| Prefill capped at P ≤ 16 means long prompts need many passes and state updates | Prefill latency overhead; chunking bugs | Chunking tests for P=1/2/4/16 equivalence; larger P optional later |
| Transaction shadow recurrent state adds 20,201,472 B during eval | Raises eval peak to ~156.22 MiB at N=4096/P=16 | Account explicitly in budget; table includes it; test budget rejection and rollback |
| `picchio` reference unresolved (HTTP 404) | External comparison incomplete for that project | Recorded as unresolved; no dependency; not required for native design |
| llama.cpp reference licensing/escaping | Any accidental copying or runtime linkage violates constraints | Read-only reference; independent implementations/oracles; no ggml headers/libs in build or tests |
| v0.5 uncommitted worktree state | Risk of conflating Stage 0 with implementation or losing prior work | Stage 0 changed no v0.5 source/API/test/results; implementation should be a separate scoped change set after review |

## 11. Stage 0 artifact manifest

All eight required artifacts are under `results/`:

| Artifact | Contents |
|---|---|
| `results/v06-tensor-inventory.json` | Machine-readable verification of all 320 tensors: name, index, layer/kind, function, type/dims/elements/bytes/offsets, metadata summary, tokenizer summary, validation invariants |
| `results/v06-model-inventory.md` | Verified container/model metadata, type/region/block storage totals, per-block tensor schemas, LM-head tie, layer map |
| `results/v06-execution-graph.md` | Full embedding→24-block→final-norm→tied-head→sampler graph; recurrent and attention block equations; state ownership; tensor→operator dependency matrix; cancellation/commit hazards; v0.5 delta |
| `results/v06-tokenizer-analysis.md` | GGUF tokenizer arrays, byte alphabet, special tokens, `qwen35` pre-tokenizer rules, BPE/decode requirements, chat template notes, API/memory budget, verification gates |
| `results/v06-kernel-gap-analysis.md` | v0.5 capability audit, format requirement table, Q6_K layout/decode spec and missing kernel work, operator-by-operator gap matrix, design constraints, arithmetic sanity check |
| `results/v06-memory-plan.md` | Accounting rules, measured v0.5 anchors, weight/state/working/eval-peak formulas and tables, tokenizer memory, storage strategy comparison/recommendation, HDD lower-bound arithmetic, budget/test guardrails |
| `results/v06-full-inference-design.md` | Design principles, proposed source organization, full C API proposal, eval transaction/lifetime semantics, execution pipeline, oracle/test strategy, implementation order, risks |
| `results/v06-stage0-final-report.md` | This report: verdict, facts, implemented vs missing, dependencies, memory/storage summary, tokenizer requirements, APIs/source plan, order/gates/benchmarks, risks, artifact manifest |

**Stage 0 completion statement:** inventory verification, architecture analysis, memory calculation, tokenizer analysis, gap analysis, design, and artifact validation are complete. Full-model inference, tokenizer, Q6_K kernels, session/generation implementation, full-model golden logits, and all full-model measured RSS/timing values remain future stages.
