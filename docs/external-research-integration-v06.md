# MicroMaxxer v0.6 — External Research and Integration Audit

Audit date: 2026-12-30 (host clock; repository snapshots as cloned that day).  
Scope: research and planning only. This document does not modify v0.5 source, APIs, tests, benchmarks, or results. No external runtime is linked into MicroMaxxer.

## 0. Executive decision

The actual laptop is a 4 GB RAM, 2-core/4-thread i5-5200U (AVX2, FMA, F16C, BMI) with an HDD that sustains about 31 MiB/s. On that machine:

1. **Finish the local Qwen3.5 2B path before importing ambitious scheduling or MoE machinery.** v0.5 is a verified four-block graph and a strong streaming/memory foundation, but it is not full-model inference: it stops after block 3 of 24, has no tokenizer, embedding lookup, final norm, LM head, or sampling, and only implements F32/Q4_0/Q4_1 row kernels.
2. **Turn MicroMaxxer into a complete 24-block, token-in/token-out engine for the already-present 1.20 GB Q4_0 GGUF.** That is the shortest path to a truthful tokens/second measurement and to validating resident-versus-streaming behavior on 4 GB RAM. The whole 1.2 GB file can fit in 4 GB system RAM/page cache; blind per-token HDD streaming of it would be far slower.
3. **Do not build a dense 17B streaming path for the HDD laptop.** Dense 17B at packed 4-bit is roughly 8.5 GB of weights. At 31 MiB/s, reading that once per token is a lower bound of roughly 4.4–4.7 minutes per token (`~0.0038 tok/s` before any compute, fault, or scheduling overhead). Dense 17B is not a realistic goal on this hardware.
4. **Treat 17B-class as a sparse-MoE research question, not a v0.6 deliverable.** Even a 1B-active-parameter MoE at ~4.5 bits reads roughly 0.5–0.6 GB of active weights per token on a cold miss, giving a 17–19 s/token HDD floor; a 3B-active model such as Qwen3.5/3.6-35B-A3B gives roughly 50 s/token. Caching can remove some of those reads only when the working set is small enough and reused, which is not established for this laptop.
5. **The highest-value reusable ideas are:**
   - llama.cpp as the Qwen3.5 dense/MoE graph and kernel reference plus an independent correctness compare point.
   - Pithos as the closest source-verified design reference for CPU AVX2/FMA/F16C in-place quantized kernels, expert streaming/LRU, router-based next-layer prediction, and `madvise`-driven prefetch.
   - llama.cpp's `docs/moe-cache.md` expert cache/ring-buffer/direct-I/O reasoning and PowerInfer/SmallThinker's expert bundle/predictor design for later MoE work.
   - KIVI/KVBits as evidence that CPU KV-cache compression is worth a later isolated experiment, not a drop-in dependency.
6. **Avoid direct code reuse from KVBits** (MIT + NO CLAUDE / MITNC-1.0, non-OSI excluded-party terms) and avoid embedding AirLLM, LocalMaxxer, MoE-Infinity, Fiddler, PowerInfer, BitNet, or T-MAC as the runtime. Use their verified ideas, build MicroMaxxer-owned code, and keep licences clean.

The prioritized order for v0.6 is: **complete local 2B inference → native quantized/fused AVX2 kernels → HDD-aware planning and prefetch → CPU KV compression → sparse-MoE prototype → ternary/1.58-bit research.**

---

## 1. Evidence discipline

Every substantive statement below is tagged by source class:

- **[Measured-MMX]** measured on this laptop by the existing MicroMaxxer v0.5 artifacts.
- **[Verified-external]** read directly from the project's cloned source or documentation at the recorded commit on 2026-12-30.
- **[Project-claim]** a benchmark, capability, memory figure, speed, or accuracy statement asserted by an upstream project; not independently reproduced on this laptop.
- **[Inference]** arithmetic or engineering conclusion derived from verified numbers; explicitly not a measurement.

External benchmark numbers are never presented as MicroMaxxer measurements. No external model was downloaded or executed for this audit, and no v0.5 code or result was changed.

### 1.1 Verified repository snapshots

| Project | Repository / source | Snapshot inspected | License seen |
|---|---|---|---|
| Microsoft BitNet | `microsoft/BitNet` | `0b341e5` (2026-07-27) | MIT |
| Tiiny-AI/PowerInfer | `Tiiny-AI/PowerInfer` | `8bd56d6` (2026-05-11) | MIT |
| SmallThinker | `Tiiny-AI/PowerInfer/smallthinker` | same snapshot | MIT |
| benmaster82/picchio | `https://github.com/benmaster82/picchio` | HTTP 404 on 2026-12-30 | none retrievable |
| Pithos | `benmaster82/Pithos` (adjacent active engine; see §2.3) | `e83edb9` (2026-12-29) | MIT |
| AirLLM | `lyogavin/airllm` | `923978a` (2026-12-30) | Apache-2.0 |
| KVBits | `hashgrid-labs/kvbits` | `26adf82` (2026-12-29) | MIT + NO CLAUDE (MITNC-1.0) |
| KIVI | `jy-yuan/KIVI` | `876b4d2` (2025-11-20) | MIT |
| LocalMaxxer | `LocalMaxxer/LocalMaxxer` | `9e79fe7` (2026-12-26) | MIT |
| MoE-Infinity | `EfficientMoE/MoE-Infinity` | `b2090f1` (2026-12-28) | Apache-2.0 |
| Fiddler | `efeslab/fiddler` | `227715b` (2024-04-28) | Apache-2.0 |
| T-MAC | `microsoft/T-MAC` | `b7dd3dc` (2026-12-04) | MIT |
| llama.cpp | `ggml-org/llama.cpp` | `4697453` (2026-12-31 +0800) | MIT |
| Sparse Upcycling | arXiv:2212.05055 | paper reference | not verified here |

### 1.2 MicroMaxxer v0.5 baseline, as measured

**[Measured-MMX]** from `results/v05-integration-report.md`, `results/v05-attention-architecture.md`, `results/v05-benchmarks.json`, and `results/v05-memory-report.json`:

- Local model: `Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf`, 1,204,847,328 bytes, 320 tensors, 53 metadata keys, architecture `qwen35`, 24 blocks. Metadata declares `qwen35.block_count=24`, embedding width 2048, FFN width 6144, `full_attention_interval=4`, 8 query heads, 2 KV heads, head dim 256, partial RoPE 64 dims. Blocks 0–2 are recurrent Gated DeltaNet-style layers; block 3 is the first full-attention layer; full attention repeats every fourth block.
- v0.5 executes only blocks 0→1→2→3. It has no tokenizer, embedding lookup, final norm, LM head, token sampling, or full-model loop.
- v0.5 block-3 tensor span: 29,509,632 bytes (11 tensors, 7 Q4_0 matrices, small F32 norms). Four-block weight total across 53 tensors: 131,415,936 bytes.
- Integrated pipeline P=4, warm, 2 workers / 2 buffers / 1 MiB tile: median 480.53 ms, RSS median 61,888 KiB, managed budget peak 13,174,987 B. Forced scalar: 787.54 ms (1.64× AVX2 speedup). Cold-ish run: 2,069.26 ms median.
- Synthetic kernel compute speedups (AVX2 vs scalar, same API): F32 4.09×, Q4_0 2.39×, Q4_1 1.88×; wall speedups 2.16× / 1.34× / 1.42× because scheduler and I/O dominate.
- All 7 CTest entries / 59 cases passed in Release, forced scalar, and Debug ASan+UBSan with zero sanitizer hits.

**What v0.5 does not measure:** full-model latency, tokens/s, complete-prompt prefill, LM-head memory, or long-context KV memory. None of the numbers above are tokens/s.

### 1.3 Relevant MicroMaxxer implementation facts

**[Verified-external / local source]**:

- `src/stream.cpp`: `TileStream` opens one file, spawns a producer that issues sequential `pread` calls into one or two staging buffers, uses a fixed tile size (benchmarked at 1 MiB), deterministic tile order, bounded backpressure, and cancellation checks. It is not `mmap`-based and does not perform expert-aware or look-ahead prefetch.
- `src/kernels_avx2.cpp`: AVX2 target attribute is `avx2,no-fma`. Each 32-weight Q4_0/Q4_1 block is decoded into a temporary `float values[32]`, then dotted with the activation using float loads converted to double accumulators. F32 rows use AVX2 double dot products. There is no FMA, F16C, int8 activation quantization, integer dot product, kernel fusion, or in-register quantized weight consumption.
- Only F32, Q4_0, and Q4_1 row types are implemented in the v0.5 kernel path. The full local GGUF also contains Q6_K tensors, and other Qwen3.5 repositories/quantizations use Q4_K/Q5_K/Q6_K/Q8_0 families.
- v0.5 attention: separate K and V F32 caches, token-major / KV-head-major / channel-minor, 512 floats per token per full-attention layer. For the full 24-block model there are 6 full-attention layers, so uncompressed KV state is `6 × 512 × 4 bytes = 12,288 bytes/token` for K plus the same for V = **24,576 bytes/token** (24 KiB/token).

---

## 2. Repo-by-repo technical analysis

### 2.1 Microsoft BitNet (`microsoft/BitNet`, MIT)

- **Problem.** Make 1.58-bit/ternary-trained LLMs fast on CPUs without depending on floating-point matrix multipliers. The repository is also the reference implementation for BitNet b1.58 inference and the I2_S conversion/runtime path.
- **Architecture.** A llama.cpp-derived C/C++ engine with BitNet-specific lookup-table/ternary kernels. The README and source identify CPU AVX2 on x86 and NEON/ARM paths, I2_S bit packing, and T-MAC-derived lookup-table ideas. The official model `BitNet-b1.58-2B-4T` is a 2.4B-parameter, 4-trillion-token ternary model.
- **CPU-only / AVX2.** **[Verified-external]** CPU inference is supported, with x86 AVX2 and ARM CPU kernels; the README documents AVX2 x86 support and x86-vs-ARM benchmark claims. Build requires clang 18+ and recommends conda; it is a separate llama.cpp-derived build, not a library designed for MicroMaxxer's API.
- **RAM / disk / layer loading.** It is a normal resident/llama.cpp-style inference build. No layer-by-layer disk streaming for a model larger than RAM was found in the inspected docs/source. Memory is dominated by the chosen BitNet model plus normal inference buffers.
- **MoE / sparse experts.** Not the focus; this is a dense BitNet inference engine. It is not a routed-expert runtime.
- **Real quantized kernels vs conversion.** Both: `setup_env.py` converts/downloads into an I2_S (or TL1/TL2-family) BitNet GGUF and the C++ runtime executes specialized ternary kernels. Generic Q4/Q4_K weights are not its target; the engine does not simply reinterpret ordinary Q4_0 weights as 1.58-bit.
- **Qwen3.5.** No verified Qwen3.5 support. The documented supported model families are BitNet/1-bit checkpoints and selected ternary models (`BitNet-b1.58-2B-4T`, `bitnet_b1_58-large/3B`, Llama3-8B-1.58, Falcon3-1.58 variants). An existing Qwen3.5 dense checkpoint is not a BitNet checkpoint and cannot be expected to run correctly as one.
- **License / reuse.** **[Verified-external]** MIT. Kernel encoding and lookup-table principles can inform a future ternary experiment. Directly linking its fork of llama.cpp into MicroMaxxer would import a large runtime and is unnecessary.
- **What outperforms MicroMaxxer.** Real ternary/1.58-bit kernels, production CPU build, full tokenizer/LM-head/sampler path for its supported models, and published AVX2 throughput claims. The README claims 2.37×–6.17× x86 speedups and a 100B BitNet model at human-reading speed on one CPU; those are **[Project-claim]**, not reproduced here.
- **Rewrite / integration needs.** Very high for the current target. MicroMaxxer would need a ternary-trained/QAT model, a new format and kernel family, and full-architecture support. The local Qwen3.5 Q4_0 model cannot be converted to a valid 1.58-bit model by a runtime-only rewrite. This belongs in a later research track, not v0.6 completion.

### 2.2 Tiiny-AI/PowerInfer and SmallThinker (MIT)

- **Problem.** PowerInfer targets CPU/GPU hybrid LLM serving by exploiting activation locality: hot neurons/experts live in VRAM, cold ones run on CPU. SmallThinker extends this to on-device sparse MoE models and limited-memory execution.
- **Architecture.** PowerInfer is a llama.cpp fork with sparse/ReLU-family FFN operators, predictor weights packed into PowerInfer GGUF, and CPU-GPU split placement. SmallThinker ships a framework with expert bundles, Q4_0 weights, limited-memory mode, and router/lm-head prediction. The SmallThinker docs describe CPU deployment targets including x86 and ARM boards.
- **CPU-only / AVX2.** **[Verified-external]** PowerInfer lists x86-64 CPUs with AVX2 under Linux and Windows, with CPU-only and CPU+GPU modes. SmallThinker builds an x86 CPU path and uses GGML CPU kernels with AVX2/FMA/F16C flags in its CMake files, plus ARM/Android instructions. The speedups advertised for the original PowerInfer are primarily GPU-hybrid, not proof of a fast CPU-only MoE engine.
- **RAM / disk / layer loading.** SmallThinker's documented limited-memory mode is the relevant part: it builds an expert bundle once, can run a stripped GGUF without routed MoE tensors, and swaps/caches expert matrices under `MAX_N_CACHED` with an `EXPERT_BUNDLE_PATH`. Its README gives configurations such as 21B under an 8 GB limit (`MAX_N_CACHED=6144`) and 4B under a 1 GB limit (`MAX_N_CACHED=768`), using `-ub 4`. Those are **[Project-claim]** configurations and still exceed the laptop for the 21B case.
- **MoE / sparse experts.** Yes: sparse FFN execution for ReLU-family models with predictor weights and expert bundles. The key requirement is that the model and operator family are **ReLU/ReGLU/Squared-ReLU sparse** models. PowerInfer's FAQ explicitly says models such as Mistral and Qwen are not supported because their activation functions are not in that family.
- **Real quantized kernels vs conversion.** Real Q4_0 sparse FFN/host kernels and predictor-guided sparse execution, but they operate on converted PowerInfer/SmallThinker GGUF files. `convert.py` changes/verifies activation and predictor metadata; this is not a transparent replacement for a generic Qwen3.5 SwiGLU Q4_0 GGUF.
- **Qwen3.5.** No. The dense local Qwen3.5 model uses SwiGLU; PowerInfer's documented sparse support is ReLU/ReGLU-family. SmallThinker models are specialized architectures, not Qwen3.5.
- **License / reuse.** **[Verified-external]** MIT (including the SmallThinker tree). Reuse the predictor/expert-bundle/LRU lifecycle and the split "resident dense + cached experts" concept. Do not copy the fork or import its GGUF format spec blindly.
- **What outperforms MicroMaxxer.** Predictor weight format, expert bundle generation, bounded expert-cache budget, `-ub` small-batch behavior, complete tokenizer/model loop, and production Q4_0 sparse kernels. Its reported `8 GB` / `1 GB` memory modes and tok/s figures are **[Project-claim]** on other hardware.
- **Rewrite / integration needs.** High. MicroMaxxer would need a generic MoE router graph, predictor/cache implementation, a specialized model or operator contract, and its own on-disk expert layout. The v0.6 Qwen3.5 2B target has no routed experts, so this is a Stage 5 design reference, not an immediate dependency.

### 2.3 `benmaster82/picchio` (404) and adjacent `benmaster82/Pithos`

- **picchio result.** **[Verified-external]** Direct fetch of `https://github.com/benmaster82/picchio` returned HTTP 404 on 2026-12-30. No README, licence, source, or redirect was retrievable. There is no evidence here that it was renamed; do not cite picchio capabilities as established.
- **Pithos is the relevant active engine to inspect instead.** The same author handle's `benmaster82/Pithos` is a dependency-free C11 inference engine (MIT) whose README explicitly describes Qwen3.5/3.6 MoE support (`qwen35moe`), expert streaming, prediction, and CPU AVX2 kernels. It is documented separately here, without asserting that picchio and Pithos are the same project.
- **Pithos: problem and architecture.** A compact C inference engine for local LLMs, especially Liquid AI LFM2/LFM2.5/LFM3 and experimental Qwen3.6/4 and Inkling architectures, designed to run models larger than RAM by streaming routed experts from disk while keeping hot experts/dense layers resident.
- **Pithos: CPU-only / AVX2.** **[Verified-external]** CPU inference is supported, with scalar, 128-bit AVX/F16C (no AVX2), and AVX2/FMA/F16C integer kernels that read quantized weights in place. README lists supported formats including Q4_K, Q5_K, Q6_K, Q8_0, Q5_0, Q4_0, Q2_0, NVFP4, IQ1/IQ2/IQ3/IQ4-family, F16, and F32; scalar kernels exist for all, AVX2 for all formats, and NEON for a subset. Source includes `quant_avx2.c` with FMA integer dot products on Q4_K/Q4_0/Q8_0/IQ/NVFP4 paths.
- **Pithos: RAM / disk / layer loading.** **[Verified-external]** mmap is used with `MADV_RANDOM`; background read-ahead calls `madvise(MADV_WILLNEED)` (or `PrefetchVirtualMemory`); `--stream-experts MB` keeps at most that many routed-expert bytes in RAM and reads the rest from the model file on demand through an LRU cache (`experts_need` / `evict_one` in `src/model.c`). Its documented model table says 16 GB RAM for Qwen3.6-35B-A3B (19.1 GiB file), Qwen4 (21.8 GiB), and LFM2.5-24B (13.5 GiB); it also documents 4 GB for small dense LFM3-1.7B and 8 GB for LFM2.5-8B. Those are **[Project-claim]** documentation figures, not this laptop's fit.
- **Pithos: MoE / sparse experts.** Yes. Source has a `qwen35moe` graph with routed experts plus shared experts; README describes 256 experts/top-8 for Qwen3.6-35B-A3B. `predict_next_experts` applies the next layer's router to the current state and prefetches predicted experts not recently used; README claims about 85% top-k prediction accuracy. That accuracy is **[Project-claim]**; the source logic is **[Verified-external]**. LRU eviction and expert streaming are real source paths.
- **Pithos: real quantized kernels vs conversion.** Real in-place quantized CPU kernels, no per-row float dequantization scratch in the main Q4_K/Q4_0 path; weights are consumed directly by quantized dot products with activation quantization. It has a full tokenizer, server, sampler, and CPU/GPU paths.
- **Pithos: Qwen3.5.** Partial by architecture family: **[Verified-external]** the README support list says `qwen35moe` (Qwen3.6 experimental) and `inkling2_loop`, alongside `lfm2`/`lfm2moe`/`lfm3`; it does **not** list dense `qwen35`. The local 2B Qwen3.5 model is dense/hybrid `qwen35`, so Pithos cannot be assumed to load it. It is a valuable graph and engine reference, not a drop-in runtime for the local file.
- **Pithos: benchmark claims.** **[Project-claim]** On the Pithos reference laptop (i5-10500H, 6 cores, 16 GB DDR4, GTX 1650 4 GB, NVMe), README reports Qwen3.6-35B-A3B Q4_K_M CPU-only at 8.1–8.5 tok/s generation (llama.cpp CPU-only 4.4 tok/s) and notes that CPU passes read about 4.8 GB per pass; with Vulkan it reports 22–22.5 tok/s. Those figures are not this laptop's 2-core/4 GB/HDD hardware and are not tokens/s evidence for MicroMaxxer.
- **License / reuse.** **[Verified-external]** MIT. Reuse verified design ideas: in-place AVX2/FMA/F16C integer kernels, AVX-vs-scalar runtime dispatch, expert LRU, next-layer router prediction, `MADV_RANDOM`/`MADV_WILLNEED` read-ahead, and dense+expert planning. Copying C code into MicroMaxxer should follow MIT notice obligations and be rewritten to MicroMaxxer's API/budget model.
- **What outperforms MicroMaxxer.** Complete model lifecycle for its supported architectures, in-place quantized kernels across many formats, CPU-only path, expert streaming, router prediction/prefetch, large-model disk execution, and measured CPU-only MoE throughput on its own reference machine. It does not outperform on 4 GB RAM fit for its advertised MoE models because it documents 16 GB systems for them.
- **Rewrite / integration needs.** Medium for kernel/scheduler design; very high for direct runtime integration (different architecture coverage, different GGUF implementation, different model target). No Qwen3.5 dense support means the local 2B path must remain MicroMaxxer-owned.

### 2.4 AirLLM (`lyogavin/airllm`, Apache-2.0)

- **Problem.** Reduce GPU VRAM needed for large models by never holding the whole model on the GPU at once.
- **Architecture.** Python/PyTorch (Transformers) wrapper that decomposes a checkpoint into per-layer shards on disk, streams one layer at a time to the compute device, and optionally uses prefetching and bitsandbytes 4/8-bit block-wise compression. CPU inference was added in v2.10.1; macOS has an MLX path for Llama/Mistral-style models.
- **CPU-only / AVX2.** **[Verified-external]** CPU inference support is listed (v2.10.1); no native C++/AVX2 kernel backend exists in this repository. It relies on PyTorch CPU/GPU kernels. On a 2-core/4 GB machine, Python/PyTorch RSS plus a layer's weights would be a serious constraint and there is no evidence it fits this laptop comfortably.
- **RAM / disk / layer loading.** Layer-wise disk sharding and optional prefetch; every generated token streams through all layers from disk unless cached by the OS/page cache. The project's headline target is GPU VRAM (<4 GB), not total host RAM, and its own docs warn about checkpoint disk consumption and model splitting.
- **MoE / sparse experts.** Current README mentions MoE/Flash-Next/Kimi K3 and per-expert streaming for recent models, but the core mechanism is layer-streaming; no general custom CPU expert cache like Pithos was verified. Do not assume MoE-specific timing on this laptop.
- **Real quantized kernels vs conversion.** Conversion/splitting plus optional bitsandbytes 4/8-bit block-wise quantization; not MicroMaxxer-owned native quantized AVX2 kernels. No CPU AVX2 kernel implementation was verified.
- **Qwen3.5.** README's supported-model list claims Qwen 1/2/2.5/3/3.5/3.8, including MoE/Flash-Next/FP8/VL variants. Exact support for the local `qwen35` GGUF path was not verified; AirLLM's native path operates on Hugging Face Transformers checkpoints, not GGUF. Treat Qwen3.5 as architecture-list-level **[Project-claim]**, not proof of local GGUF compatibility.
- **License / reuse.** **[Verified-external]** Apache-2.0. Reuse only the layer-shard streaming/prefetch concept; Python/PyTorch runtime is not a fit for MicroMaxxer's C++ engine.
- **What outperforms MicroMaxxer.** Complete layer-wise checkpoint splitting and streamer, prefetch overlap, support for many Transformers architectures, and a full generation pipeline. Its headline claims (70B on a 4 GB GPU without quantization; larger current models under 4 GB VRAM) are **[Project-claim]** and address GPU memory, not host RAM or HDD throughput.
- **Rewrite / integration needs.** High for direct integration; low-to-medium if only using the conceptual "plan one layer at a time and overlap reads" pattern, which MicroMaxxer already partly has in `TileStream`.

### 2.5 KVBits (`hashgrid-labs/kvbits`, MIT + NO CLAUDE / MITNC-1.0)

- **Problem.** Compress the transformer KV cache to very small per-token codes and avoid full float dequantization during attention.
- **Architecture.** Python/PyTorch model wrappers plus CUDA/Triton kernels. **[Verified-external]** codecs compress K/V into int4 codes, with exact attention over sink tokens and recent tokens (code/docs describe 4 sink + 128 recent exact tokens), a fused CUDA online-softmax kernel that attends directly to codes, and a per-layer cyclic slice (source/doc description notes 768 B slice) for streaming updates. Base weights stay frozen; codecs are trained/folded per model.
- **CPU-only / AVX2.** None found. The inspected implementations are PyTorch/CUDA/Triton; there is no CPU or AVX2 backend. It is not runnable on this laptop's CPU-only target.
- **RAM / disk / layer loading.** Not a layer-streaming engine. Its relevance is reducing KV memory, not reducing weight reads from HDD. Project claims around **2 KB int4 KV code/token**, and **64–128× smaller** than floating KV, are **[Project-claim]** dependent on model/config.
- **MoE / sparse experts.** Not applicable; attention/KV compression only.
- **Real quantized kernels vs conversion.** Real fused CUDA kernels over compressed codes, but not CPU kernels and not drop-in for an existing GGUF. Needs per-model trained codecs and integration into the model's attention implementation.
- **Qwen3.5.** No verified Qwen3.5 support. The local Qwen3.5 hybrid has only 6 full-attention layers out of 24 (the rest are recurrent Gated DeltaNet layers whose state is not a standard KV cache); a KVBits-style codec would cover only those 6 layers and would need retraining/folding for that model.
- **License / reuse.** **[Verified-external]** MIT + NO CLAUDE (`LicenseRef-MITNC-1.0`), a non-OSI licence with an excluded-party restriction and flow-down terms. **Do not copy code, trained codecs, datasets, or benchmark-derived fixtures into MicroMaxxer without legal review.** Treat the idea as research inspiration only; implement any CPU KV codec independently.
- **What outperforms MicroMaxxer.** Extreme KV compression and fused attention directly over compressed codes on CUDA. MicroMaxxer's KV path is plain F32; KVBits shows the magnitude of KV memory savings possible for long context.
- **Leverage / limitations.** 64–128× is not a target for a simple CPU int4 codec, and CUDA performance does not transfer to i5 AVX2. Potential value on 4 GB is context length, not immediate short-prompt speed.
- **Rewrite / integration needs.** Very high for the full design; medium/high for a later MicroMaxxer-owned CPU codec experiment (quantize/dequantize K/V + attention, with a learned-codebook-free KIVI-style baseline first).

### 2.6 KIVI (`jy-yuan/KIVI`, MIT)

- **Problem.** Training-free/low-overhead KV-cache quantization for long-context serving.
- **Architecture.** **[Verified-external]** PyTorch/Transformers attention wrapper. Keys are quantized per-channel and values per-token at 2-bit or 4-bit, with residual exact tokens for recent positions; custom CUDA/Triton kernels live under `quant/`. Requires flash-attention in the inspected model code. Tested primarily on Llama/Mistral/GQA-style models.
- **CPU-only / AVX2.** No CPU/AVX2 backend; the linear/quant kernels are CUDA/Triton and the model integration is Python/PyTorch. Not deployable in MicroMaxxer as-is.
- **RAM / disk / layer loading.** Not a weight-streaming runtime. It reduces KV state size; weights still need normal residency/streaming.
- **MoE / sparse experts.** Not applicable.
- **Real quantized kernels vs conversion.** Real GPU quantized attention kernels; conversion of the attention path is Python-level. No native CPU kernel.
- **Qwen3.5.** No verified Qwen3.5 hybrid/Qwen3.5-MoE integration. Its per-channel/per-token KIVI scheme is nevertheless a cleaner algorithmic baseline for MicroMaxxer's CPU KV experiment than KVBits because it is training-free and conceptually simpler.
- **License / reuse.** **[Verified-external]** MIT. Reuse the asymmetric K-per-channel / V-per-token quantization rule and residual-window idea with attribution; rewrite the kernels and cache layout for CPU.
- **What outperforms MicroMaxxer.** KV compression ratio: 2/4-bit cache with exact recent tokens versus MicroMaxxer's F32 cache. It does not outperform on CPU suitability or full local-model support.
- **Leverage / limitations.** On the local Qwen3.5 hybrid, only the full-attention layers need KV compression (6 layers), and recurrent layers still need their own state compression strategy. Potential memory win for long contexts is large (roughly 4× at 4-bit, more at 2-bit plus residual overhead), but CPU dequantization may slow attention and must be measured.
- **Rewrite / integration needs.** Medium for a research prototype inside `attention_v05`-style code; high for production quality and Qwen3.5-specific layout.

### 2.7 LocalMaxxer (`LocalMaxxer/LocalMaxxer`, MIT)

- **Problem.** Run large MoE models at interactive speed on consumer 8 GB GPUs by keeping hot experts in VRAM and streaming cold experts.
- **Architecture.** Rust engine plus Vulkan compute, with a GUI/agent shell. GPU hot-expert cache, CPU computation of non-resident experts in parallel with GPU work, mmap/madvise-based prefetch and release, speculative/MTP drafting in the product design, and a catalog of compressed expert packs. The engine is not a CPU-only runtime: CPU execution is the fallback path for experts not resident on the GPU.
- **CPU-only / AVX2.** **[Verified-external]** Requires Vulkan 1.3-capable GPU with at least 4 GB VRAM (8 GB recommended), 8 GB RAM minimum (32 GB ideal), AVX2 CPU, and an SSD with 5–49 GB free for Qwen4-class models. There is no CPU-only mode for the advertised workloads. AVX2 is listed as a minimum CPU feature but not as a standalone execution target.
- **RAM / disk / layer loading.** mmap model with expert prefetch/release; hot experts cached in VRAM and cold experts read from SSD; storage requirement is explicitly SSD and 5–49 GB (236 GB for DeepSeek). This is incompatible with the 4 GB RAM / 31 MiB/s HDD laptop as a usable runtime.
- **MoE / sparse experts.** Yes: designed around routed experts, hot-expert cache, GPU/CPU parallel expert execution, and PCIe streaming for prefill. This is a good conceptual reference for hot-expert caching, but not a CPU-only implementation to copy.
- **Real quantized kernels vs conversion.** Vulkan GPU kernels plus quantized expert pack catalog. Not native CPU AVX2 kernels.
- **Qwen3.5.** README covers Qwen4 35B-A3B, DeepSeek V4.1, LFM2.5 8B-A1B, etc.; no verified support for the local Qwen3.5 2B Q4_0 GGUF. Its target is Qwen4/MoE models, not dense Qwen3.5.
- **License / reuse.** **[Verified-external]** MIT. Reuse the hot-expert cache concept and placement policy ideas; do not copy Vulkan engine code or assume its speed claims apply to CPU-only.
- **What outperforms MicroMaxxer.** GPU VRAM expert cache, concurrent GPU/CPU expert execution, production packaging, and huge MoE support with hot/cold SSD streaming. Claims such as Qwen4 at 100 tok/s on an 8 GB GPU and DeepSeek V4.1 at 30 tok/s on 16 GB RAM + 8 GB GPU are **[Project-claim]** and require a GPU.
- **Rewrite / integration needs.** Very high and mostly irrelevant for this laptop. No CPU-only path means it cannot serve as a dependency.

### 2.8 MoE-Infinity (`EfficientMoE/MoE-Infinity`, Apache-2.0)

- **Problem.** Serve large MoE models on GPU servers with limited GPU memory by offloading routed experts to host memory and SSD.
- **Architecture.** Python/CUDA runtime using PyTorch/Transformers, with expert offloading, activation-aware GPU expert cache, tracing, and speculative/router-driven prefetch. The inspected docs/source identify explicit Qwen3.5-MoE support: `Qwen3_5MoeForConditionalGeneration`, with 256 routed experts offloaded while the text backbone/shared expert/LM head stay resident on GPU; it requires Transformers ≥5.12 and CUDA GPUs. It is a serving stack, not a standalone C/C++ CPU engine.
- **CPU-only / AVX2.** Not CPU-only: requires CUDA GPU, Python 3.10+, and multi-GPU/GPU-serving focus. No CPU AVX2 inference backend was verified.
- **RAM / disk / layer loading.** Offloads routed MoE experts to host RAM and SSD, with cache/prefetch logic. Not designed for 4 GB total RAM and CPU-only execution; its host-memory overhead and GPU residency requirements exceed this laptop.
- **MoE / sparse experts.** Yes, routed MoE experts are the primary target. Qwen3.5-MoE is explicitly represented, which makes it a useful graph-level reference for later Qwen3.5 MoE support, but not a runtime option.
- **Real quantized kernels vs conversion.** Uses PyTorch/CUDA kernels and model objects; no MicroMaxxer-compatible CPU quantized GGUF kernels. Integration requires Python/CUDA stack.
- **Qwen3.5.** Yes for Qwen3.5-MoE via the Transformers model class; no evidence for dense local Qwen3.5 2B GGUF or CPU-only serving.
- **License / reuse.** **[Verified-external]** Apache-2.0. Reuse ideas around activation-aware expert caching, router logit speculative prefetch, trace collection, and offload policy. Do not copy the CUDA/Python runtime into MicroMaxxer.
- **What outperforms MicroMaxxer.** Explicit Qwen3.5-MoE model integration, large-scale expert offload/caching, tracing and speculative prefetch. Its serving claims are GPU-server claims, not CPU/4 GB claims.
- **Rewrite / integration needs.** Very high; effectively a separate engine class. Use as design reference only.

### 2.9 Fiddler (`efeslab/fiddler`, Apache-2.0)

- **Problem.** Prove that CPU–GPU orchestration can avoid moving all MoE expert weights to GPU: CPU computes non-resident experts and transfers activations instead of weights.
- **Architecture.** Research proof of concept in Python/PyTorch with custom CPU/GPU execution and placement logic. Its evaluated workload is Mixtral-8x7B in FP16 (>90 GB model); CPU fallback expert computation is PyTorch CPU code. The README/paper report >3 tok/s with a 24 GB GPU plus a 48-core Skylake or 32-core Cascade Lake host; notes CPU performance is poor without AVX-512 and no quantized models.
- **CPU-only / AVX2.** No; it is explicitly CPU+GPU orchestration and needs a GPU to be meaningful. CPU side relies on high-core-count AVX-512-capable hardware in its evaluation; not a 2c/4t laptop design.
- **RAM / disk / layer loading.** Not a disk-streaming engine; weights are distributed between host/device memory or computed on CPU, and total model memory remains huge (>90 GB FP16 for Mixtral). It cannot fit 4 GB RAM.
- **MoE / sparse experts.** Yes, routed MoE experts, but only a research prototype for FP16 Mixtral-class models.
- **Real quantized kernels vs conversion.** None verified; FP16 PyTorch compute. Not a quantized CPU kernel source.
- **Qwen3.5.** No verified Qwen3.5 support.
- **License / reuse.** **[Verified-external]** Apache-2.0. Reuse the high-level split-work principle ("compute cold experts locally instead of moving weights") only. No drop-in code.
- **What outperforms MicroMaxxer.** Research evidence that CPU expert compute can be coordinated with GPU work for MoE. On this laptop without a GPU/AVX-512, it has no usable advantage.
- **Rewrite / integration needs.** Very high and not worth pursuing for v0.6.

### 2.10 T-MAC (`microsoft/T-MAC`, MIT)

- **Problem.** Accelerate low-bit (1/2/4-bit, mixed-precision) CPU matrix multiplication using lookup-table (LUT) methods instead of only dequantize-then-dot.
- **Architecture.** A code-generation and kernel library using TVM to generate LUT-based GEMM/GEMV kernels for x86 AVX2/AVX-512, ARM, and other CPUs. It includes an integration into a llama.cpp fork for prefill/GEMM acceleration, with support described for 1/2/4-bit GPTQ-style and low-bit models; it is not a standalone end-to-end Qwen3.5 runtime.
- **CPU-only / AVX2.** Yes for kernel execution on CPU, with AVX2/Intel/ARM support documented. Build/integration uses TVM code generation and a specialized build flow; the inspected docs focus on prefill/GEMM rather than the full generation stack.
- **RAM / disk / layer loading.** No disk streaming engine. Memory is model-dependent and ordinary resident inference.
- **MoE / sparse experts.** Not an expert runtime; it is a low-bit matmul kernel approach.
- **Real quantized kernels vs conversion.** Real low-bit LUT kernels for supported packed formats; requires model packing/conversion and compatible low-bit representation, not generic Q4_0/Q4_K GGUF weights as-is.
- **Qwen3.5.** No verified Qwen3.5 hybrid/recurrent graph support. It can theoretically accelerate low-bit matrix multiplies inside a supported llama.cpp fork/model graph, but Qwen3.5 Gated DeltaNet integration was not verified here.
- **License / reuse.** **[Verified-external]** MIT. Reuse the LUT idea, not the TVM build system, for a later low-bit kernel experiment. Its reported large speedups over dequantization-based llama.cpp are **[Project-claim]** and tied to model/precision/hardware.
- **What outperforms MicroMaxxer.** LUT-based low-bit GEMM design and AVX2/AVX-512/ARM kernel generation. MicroMaxxer currently decodes quantized weights to float arrays; T-MAC shows a more sophisticated family of low-bit kernels.
- **Rewrite / integration needs.** High for adopting TVM; medium/high for an independent small LUT prototype on MicroMaxxer-owned rows. Not needed for the local Q4_0 2B v0.6 path.

### 2.11 Sparse Upcycling (arXiv:2212.05055)

- **Problem.** Create a sparse MoE model by initializing experts from a dense checkpoint and continuing training, reducing training cost versus training a large MoE from scratch.
- **Architecture / scope.** A training method from the paper (initialize/duplicate dense parameters into expert blocks and train), not an inference runtime, kernel library, or disk loader. The paper/algorithm does not provide a model loader or CPU inference path by itself.
- **CPU-only / AVX2 / RAM / disk / MoE / kernels / Qwen3.5.** Not applicable as a runtime: no CPU/AVX2 engine, no layer streaming, no inference kernels, no Qwen3.5 integration. It concerns training sparse experts.
- **License / reuse.** Paper reference; code license for any implementation was not verified here. No code reuse proposed.
- **Relevance.** It explains why a dense Qwen3.5 2B model cannot simply be "upcycled at inference time" into a fast sparse MoE on this laptop: additional training and a new model checkpoint are required. It is a research/roadmap reference only, not a v0.6 dependency.
- **Rewrite / integration needs.** Not applicable to inference integration.

### 2.12 llama.cpp (`ggml-org/llama.cpp`, MIT)

- **Problem.** General-purpose local LLM inference in C/C++ across CPU and accelerators with GGUF format support.
- **Architecture.** GGUF loader, architecture-specific graph builders under `src/models/`, ggml tensor/backend library, CPU kernels in `ggml/src/ggml-cpu/`, mmap and mlock paths in `src/llama-mmap.cpp`/`src/llama-model.cpp`, and optional MoE cache/expert offload logic in `src/llama-moe-cache.cpp` and `docs/moe-cache.md`.
- **CPU-only / AVX2.** **[Verified-external]** Full CPU path with AVX2/FMA/F16C code in `ggml-cpu`; quantized Q4_0/Q4_K/Q5_K/Q6_K/Q8_0 and related formats have AVX2 kernels in `arch/x86/quants.c` and optimized repacking paths in `arch/x86/repack.cpp`. Runtime CPU feature dispatch exists. No GPU is needed for CPU inference.
- **RAM / disk / layer loading.** mmap model loading with optional mlock and direct I/O modes; MoE CPU offload flags documented in server/bench/help: `-cmoe`/`--cpu-moe`, `-ncmoe`/`--n-cpu-moe N`, plus MoE cache controls (`--moe-cache-mib`, `--moe-cache-host-mib`, `--moe-cache-cpu-share`, `--moe-cache-fit`). `docs/moe-cache.md` explains that when unpinned expert host weights exceed ~1.2× available memory, the cache switches to direct I/O ring-buffer reads instead of page-faulting mmap uploads; this is directly relevant to HDD-aware scheduling and ring-buffer design. That logic is GPU-upload/cache-oriented, not a ready CPU-only HDD MoE engine.
- **MoE / sparse experts.** Full support across multiple MoE architectures, including Qwen3.5-MoE: `src/models/qwen35moe.cpp` implements routed experts plus gated shared experts; `src/models/qwen35.cpp` implements dense Qwen3.5 and explicitly comments that Qwen3.5 (dense) does not use MoE FFN. Both are verified in source.
- **Real quantized kernels vs conversion.** Real quantized CPU kernels and in-place/repacked quantized matmuls; GGUF files run directly. It is not merely a converter.
- **Qwen3.5.** Yes for both dense `qwen35` and MoE `qwen35moe`: source files exist and implement Gated DeltaNet/recurrent + full-attention hybrid graphs, Qwen3.5 q/k norm/RoPE, dense SwiGLU, and MoE routed/shared experts respectively. The README also references Qwen3.5 model commands. This makes llama.cpp the strongest correctness/reference baseline for MicroMaxxer's local Qwen3.5 2B target.
- **License / reuse.** **[Verified-external]** MIT. MicroMaxxer's architecture methodology already treats llama.cpp/ggml as read-only reference and never links it into execution/oracle/benchmark paths. Continue that boundary: use it as an independent compare point and for algorithm study, not as an embedded runtime.
- **What outperforms MicroMaxxer.** Complete graph coverage (tokenizer through sampling), Qwen3.5 dense+MoE support, optimized quantized kernels across formats, mmap/direct-I/O and MoE cache mechanisms, and production testing. MicroMaxxer v0.5's advantage is a small, explicit, transaction-safe, memory-budgeted pipeline with independent double-precision oracles and deterministic streaming; keep that identity rather than becoming a llama.cpp wrapper.
- **Rewrite / integration needs.** If MicroMaxxer tried to reuse it wholesale, integration would be a rewrite of the engine boundary and would compromise ownership/budget accounting. Reuse concepts and rewrite only what v0.6 needs (metadata-driven graph, quantized row kernels, scheduler, persistent cache).

### 2.13 Cross-project gaps relative to v0.5

| Need in v0.6 | Strongest verified reference | What MicroMaxxer must build itself |
|---|---|---|
| Full Qwen3.5 dense graph (24 blocks) + tokenizer/LM head/sampling | llama.cpp `qwen35.cpp` + `llama.cpp` CLI | Own metadata planner, all 24 block dispatch, embedding/final norm/LM head, tokenizer, sampler, full-model tests/oracles |
| Faster quantized CPU rows | Pithos `quant_avx2.c`, llama.cpp `arch/x86/quants.c`/`repack.cpp` | FMA/F16C/int8-activation kernels for the actual local types; Q4_0/Q4_1 first, then Q6_K/Q4_K as needed |
| HDD-aware streaming | MicroMaxxer `TileStream`; llama.cpp `docs/moe-cache.md` direct-I/O ring reasoning; Pithos read-ahead | Predictive tensor/block plan, multi-buffer/overlap, optional aligned direct I/O, cold/warm benchmark harness |
| Long-context KV memory | KIVI (training-free asymmetric quantization), KVBits (compressed-code attention idea) | CPU KV codec integrated into Qwen3.5 full-attention layers; accuracy/latency/memory tests under 4 GB |
| MoE streaming/caching later | Pithos `experts_need`/`evict_one`/`predict_next_experts`, PowerInfer/SmallThinker expert bundles, llama.cpp MoE cache | Own MoE graph/runtime/format, expert cache and simulation tests; no 17B download needed for prototype |
| Ternary 1.58-bit future | BitNet I2_S/T-MAC LUT ideas | A ternary-trained model (not available locally) and independent kernels; research only |

---

## 3. Architecture comparisons

### 3.1 Execution-model comparison

| Project | Full CPU inference path | Quantized weights consumed in place | Disk/layer streaming | Routed MoE / experts | KV compression | Qwen3.5 dense 2B fit |
|---|---|---|---|---|---|---|
| MicroMaxxer v0.5 | Partial: 4 of 24 blocks only; no sampler | No: Q4 rows decoded to float scratch; F32/Q4_0/Q4_1 only | Yes: pread double-buffer tiles; no expert-aware prefetch | No | No: F32 KV only | Incomplete |
| llama.cpp | Yes | Yes, many formats + AVX2/FMA/F16C | mmap, mlock, direct-I/O/MoE cache modes | Yes, incl. Qwen3.5-MoE | F16/quantized KV options, not the KVBits design | Yes, reference implementation |
| Pithos | Yes for its supported architectures | Yes, in-place AVX2/FMA/F16C kernels; many formats | mmap + `MADV_RANDOM`, `MADV_WILLNEED` prefetch, expert LRU streaming, router prediction | Yes (`qwen35moe`, LFM MoE) | Not verified as a compressed KV engine | No dense `qwen35` support verified; `qwen35moe` listed |
| BitNet | Yes for BitNet/ternary models | Yes, ternary/I2_S/LUT kernels | No layer streaming verified | No | No | No (needs BitNet-formatted ternary model) |
| PowerInfer/SmallThinker | CPU-only and CPU+GPU modes exist | Yes, Q4_0 sparse FFN kernels | Expert bundle + bounded expert cache | Yes, ReLU/ReGLU sparse MoE | No | No (SwiGLU; converted sparse models only) |
| T-MAC | Kernel library + llama.cpp integration | LUT-based 1/2/4-bit kernels | No | No (matmul only) | No | Not verified |
| AirLLM | CPU inference added; PyTorch runtime | No native CPU AVX2 kernels; optional 4/8-bit bitsandbytes | Layer-sharded streaming + prefetch | Some MoE per-expert streaming claimed in current README, not CPU-verified | No | Qwen3.5 listed at framework level, not GGUF/local verified |
| KVBits | No (CUDA/Triton/PyTorch) | GPU codecs | No | No | Yes: int4 codes + exact sink/recent tokens | No |
| KIVI | No (CUDA/Triton/PyTorch) | GPU quantized attention | No | No | Yes: 2/4-bit per-channel K, per-token V | No |
| LocalMaxxer | No CPU-only mode | Vulkan GPU + expert packs | mmap/prefetch/release + SSD expert streaming | Yes, hot GPU cache + CPU cold experts | Not verified | No GPU-free path |
| MoE-Infinity | No (CUDA GPU serving) | CUDA/PyTorch kernels | Host-RAM/SSD routed-expert offload + cache/prefetch | Yes, explicit Qwen3.5-MoE class | Not the focus | No CPU-only/4GB path |
| Fiddler | CPU+GPU research PoC | No (FP16 PyTorch) | No disk streaming | Yes, FP16 Mixtral PoC | No | No |
| Sparse Upcycling | N/A (training method) | N/A | N/A | Training method | N/A | N/A |

### 3.2 Reference-chip for `TileStream`, `MemoryBudget`, and no-ggml boundary

v0.5 uses explicit per-allocation reservations and transaction semantics: errors/cancellation leave caller outputs untouched until final commit. Any borrowed architecture must preserve those invariants. Do not replace `TileStream` with a hidden third-party allocator or opaque mmap mapping that bypasses budget accounting. For v0.6:

- Keep `MemoryBudget` as the authority for engine-owned allocations.
- Keep `TileStream` as a small, testable streaming primitive; add scheduling policy above it rather than turning it into an engine.
- If adding a resident/mmap mode for the local 2B model, account for its policy explicitly and keep page-cache use distinct from engine-owned bytes, as v0.5 already distinguishes managed budget from process/page-cache RSS.
- Never link llama.cpp/ggml into the execution, oracle, or benchmark path. Keep independent double-precision oracles.

---

## 4. License and compatibility analysis

| Project | License (as observed) | Direct reuse status in MicroMaxxer | Practical constraint |
|---|---|---|---|
| llama.cpp | MIT | Reference only; no runtime linking | Preserve MIT notice if any code is adapted; maintain clean no-ggml boundary |
| Pithos | MIT | Design/algorithm reference; any code adaptation needs MIT notice | C11 code is not directly compatible with MicroMaxxer C++ APIs/budget model |
| BitNet | MIT | Ideas / future isolated experiment | Requires BitNet/ternary model format; not drop-in for Qwen3.5 |
| PowerInfer / SmallThinker | MIT | Ideas for expert predictor/bundle/cache | Requires ReLU-family sparse models and converted GGUF; not Qwen3.5 |
| T-MAC | MIT | Ideas / isolated LUT prototype | TVM codegen build dependency; low-bit packed format compatibility |
| AirLLM | Apache-2.0 | Conceptual layer streaming only | Python/PyTorch/Transformers runtime; Apache notices if any code is ever copied |
| KVBits | MIT + NO CLAUDE (MITNC-1.0) | **Do not copy code/codecs** without legal clearance | Non-OSI excluded-party and flow-down terms; incompatible with a casual MIT-only reuse path |
| KIVI | MIT | Algorithm reimplementation with attribution | CUDA/Triton/PyTorch code is not a CPU backend |
| LocalMaxxer | MIT | Conceptual hot-expert caching only | Vulkan/GPU required; Rust engine not drop-in |
| MoE-Infinity | Apache-2.0 | Conceptual offload/cache/prefetch only | CUDA/Python/Transformers runtime; not CPU/4GB |
| Fiddler | Apache-2.0 | Conceptual split-work study only | FP16/Avx-512/GPU PoC; not applicable |
| Sparse Upcycling | Paper; code license not verified | No code reuse | Training method, not inference runtime |
| picchio | None retrievable (404) | Do not use | Unresolved; no verified source/license |
| Local Qwen3.5 2B GGUF | Model metadata declares `general.license = apache-2.0` | Runtime reads it read-only | Model licence applies independently of engine code |

**Compatibility conclusions:**
- MIT/Apache-2.0 projects are compatible with using ideas and, where needed, small adapted snippets with proper notices, but MicroMaxxer should remain an independent implementation.
- KVBits is the only inspected codebase with a non-OSI licence and an excluded-party clause. Keep it out of the dependency graph and out of copied tests/codecs.
- Qwen3.5 hybrid support is the real compatibility boundary: llama.cpp covers dense `qwen35` and `qwen35moe`; Pithos covers only `qwen35moe` among Qwen3.5-family files; BitNet/PowerInfer/T-MAC/AirLLM/KVBits/KIVI/Fiddler have no verified path for the local dense Qwen3.5 2B GGUF. License compatibility does not equal model compatibility.

---

## 5. CPU and RAM requirements against the actual laptop

Actual target: i5-5200U, 2 cores / 4 threads, AVX2/FMA/F16C/BMI, 4 GB DDR3, HDD ~31 MiB/s, Arch Linux, no GPU assumption. Do not recommend RAM or GPU upgrades. Numbers below separate measured, documented, and claimed values.

| System | CPU-only on this laptop? | RAM / storage implication | Verdict for this laptop |
|---|---|---|---|
| MicroMaxxer v0.5 | Yes, measured 2c/4t AVX2 (plus scalar control) | 61.9 MiB RSS, 13.2 MB managed peak, 4-block streaming of 131 MB weights; 4 GB comfortably holds v0.5 runtime plus model page cache | Foundation; incomplete model path |
| MicroMaxxer v0.6 local Qwen3.5 2B target | Yes by design | Full file 1.20 GB; 4 GB can hold runtime + page cache in resident/warm mode; cold mode reads 1.20 GB from HDD if not cached | Feasible target; must measure full-model latency/RSS on this hardware |
| llama.cpp + Qwen3.5 2B Q4_0 | Yes; AVX2 CPU path exists | Model file ~1.2 GB; resident inference fits in 4 GB with careful context/buffer sizing but llama.cpp baseline RSS on this laptop would be higher than v0.5 | Use as reference/oracle; not embedded |
| Pithos | Yes CPU-only build | Documented small dense LFM3-1.7B around 4 GB RAM; advertised MoE targets Qwen3.6 19.1 GiB and LFM2.5-24B 13.5 GiB require 16 GB RAM | Good design reference; not runnable for its MoE models on 4 GB; no dense qwen35 support |
| AirLLM | CPU inference exists but PyTorch; no native AVX2 engine | Headline <4 GB is GPU VRAM; host RAM/PyTorch overhead not bounded at 4 GB; per-token layer streaming is HDD-hostile | Not usable as runtime here |
| LocalMaxxer | No CPU-only path | Requires 8 GB RAM minimum, 4 GB VRAM minimum, SSD 5–49 GB | Incompatible |
| PowerInfer / SmallThinker | CPU and CPU+GPU modes | SmallThinker 21B: 11.47 GiB normal / 8 GB limited; 4B: 2.24 GiB normal / 1 GB limited (project claims); specialized models only | Not Qwen3.5; at most design inspiration |
| BitNet | Yes for BitNet models | Model-size-dependent; 2.4B ternary is small, but no Qwen3.5 compatibility and no ternary Qwen3.5 locally | Future research only |
| T-MAC | CPU kernels; TVM build | Model-dependent resident inference; no streaming engine | Kernel research only |
| KVBits / KIVI | No CPU backend | GPU/PyTorch/CUDA; KV compression only | Algorithm inspiration for later CPU KV experiment |
| MoE-Infinity / Fiddler | No, CUDA/GPU server/PoC | Require GPU and far more RAM/storage; Fiddler >90 GB FP16 model | Incompatible |

### 5.1 HDD and 4 GB working-set math

All arithmetic below is **[Inference]**, not a measurement.

**Assumptions:** sustained sequential HDD throughput ~31 MiB/s = ~32.5 MB/s; packed 4-bit ≈ 0.5 bytes/parameter; all per-token bytes must cross the HDD when not cached in RAM/page cache. Real throughput is lower once seek, compute, and memory overhead are included.

- **Dense 17B at 4-bit packed weights:** `17e9 × 0.5 B = 8.5e9 B = 8,106 MiB` (if 8.5 GiB is used as a rounded figure, 8,704 MiB). At 31 MiB/s that is **261–281 s/token**, i.e. **4.4–4.7 min/token**, or at most **~0.0036–0.0038 tok/s** before compute/overhead. Even a perfect overlap of all compute cannot beat the read floor if every token must read all weights from HDD.
- **Sparse MoE 17B-class with 1B active parameters at 4.5 bits:** `1e9 × 4.5/8 = 562.5 MB = 536 MiB/token` → **~17.3 s/token** from HDD on cold misses. At 2B active → **~34.6 s/token**. This is the *floor*, not expected interactivity. Performance only improves when hot experts are already in the 4 GB RAM cache/page cache and reused across tokens.
- **Qwen3.5/3.6-35B-A3B class, ~3B active at 4.25–4.5 bits:** roughly **1.59–1.69 GB/token** active weights → **~49–52 s/token** HDD floor if all active weights are cold; the full file is 19.1 GiB, far beyond 4 GB RAM. Pithos's own CPU-only result is on a 16 GB/6-core/NVMe reference machine and is not transferable to 4 GB/HDD.
- **Local Qwen3.5 2B Q4_0 file:** 1,204,847,328 B ≈ 1.12 GiB. If streamed fully from HDD every token without cache: `1.2048e9 / 32.5e6 ≈ 37.1 s/token` floor. In resident/warm mode the 1.20 GB file fits in 4 GB system RAM/page cache, so HDD bandwidth is not the per-token bottleneck; CPU compute and memory bandwidth dominate. This is why v0.6's first milestone must distinguish cold streaming from resident/warm inference and measure both.
- **KV memory for the local hybrid model:** only 6 of 24 blocks are full attention. F32 K+V at 512 values/token/layer = 24 KiB/token → 8k context ≈ 192 MiB; 32k ≈ 768 MiB. A 4-bit-ish codec could cut this roughly 4× before residual overhead, but only after attention correctness and CPU speed are checked. The recurrent blocks have separate fixed-size conv/recurrent state, not a growing KV cache.

**4 GB planning consequence:** For the local 2B model, a resident/page-cache path plus a small managed runtime budget is the realistic target. For any larger MoE, the only defensible design is routed-expert streaming with a hot-expert cache and prediction; its feasibility depends on active-expert bytes per token and hit rate, not on the total model size alone.

---

## 6. Evaluation of proposed improvements A–E

### A. Ternary / 1.58-bit formats and kernels

- **Evidence.** BitNet provides real I2_S/ternary kernels and CPU AVX2 support; T-MAC provides LUT-based 1/2/4-bit approaches. Both require compatible low-bit/ternary representations. The local Qwen3.5 2B is a Q4_0 model with Q6_K/F32 tensors, not a ternary-trained checkpoint.
- **What it could improve.** Memory footprint and integer/LUT compute density for a future ternary model; possibly much lower per-token bytes if a sparse or compact model is also used.
- **Benefits.** 1.58-bit weights can be near 2 bits/parameter or lower before scales, well below 4-bit; LUT/bit-serial methods can avoid float dequantization on CPUs that support them.
- **Limitations.** Cannot simply re-encode an existing Qwen3.5 model as 1.58-bit at inference time without major quality risk; BitNet-style results depend on ternary-aware training/QAT. No local ternary model exists; no Qwen3.5 ternary support was verified in BitNet/T-MAC/Pithos/llama.cpp. Mainstream AVX2 lacks the specialized ternary hardware instructions some newer CPUs have, so work remains per-laptop.
- **Integration difficulty.** Very high for real Qwen3.5 value; medium for a synthetic kernel/format experiment.
- **Potential gain.** Unquantified on this laptop; no measured gain possible without a ternary model and kernels. Do not use BitNet/T-MAC project speedups as predictions for local Qwen3.5.
- **Reuse vs build.** Reuse concepts (ternary packing, I2_S/TL2/LUT lookup) and license-compatible references; build MicroMaxxer's own format/kernel only after an isolated synthetic experiment.
- **Experiment proposal (strictly isolated, no downloads):** implement a small test-only ternary matvec/GEMM encoding (e.g. {-scale, 0, +scale} packed bits) on existing dimensions and compare against scalar/Double oracle under `MemoryMax=128M`, no swap, 2 threads. Do not modify model files or claim Qwen3.5 support.

### B. Sparse MoE streaming, prediction, caching, and 17B feasibility

- **Evidence.** Pithos source has expert LRU streaming (`--stream-experts`), next-layer router prediction, `MADV_WILLNEED`/`PrefetchVirtualMemory` read-ahead, and `qwen35moe`; PowerInfer/SmallThinker have predictor weights and expert bundles; llama.cpp has MoE CPU offload/cache and direct-I/O ring behavior; MoE-Infinity has activation-aware GPU caching/speculative prefetch but is CUDA-only; LocalMaxxer has GPU hot-expert caching. Sparse Upcycling is training-only.
- **What it could improve.** For a future sparse MoE model, reduce bytes read per token by keeping hot experts in RAM and predicting/prefetching next-layer experts; overlap HDD reads with CPU compute through a bounded expert cache.
- **Benefits.** Sparse activation can reduce active bytes per token dramatically versus dense models. Pithos's source demonstrates a practical LRU + prediction + mmap design; SmallThinker demonstrates expert bundles with strict cache limits.
- **Limitations.** Every cold routed expert read is still at 31 MiB/s; prediction misses and eviction thrash are catastrophic on HDD; 4 GB RAM leaves little room for expert cache plus KV/runtime. Pithos's 19.1 GiB Qwen3.6 runs on 16 GB and depends on SSD-class random/sequential behavior; none of its tok/s claims apply here. There is no 17B-class MoE model in the workspace, and the dense local 2B has no experts.
- **17B feasibility conclusion.** A dense 17B path is a **no-go** on this HDD laptop. A 17B-class sparse MoE with ~1–2B active is **conditionally feasible only for non-interactive or highly cached workloads**, with a cold-miss floor of ~17–35 s/token; interactive generation is not supported by the HDD math unless active working-set misses are rare. Do not market "17B on 4 GB" without measured active-byte/hit-rate data.
- **Integration difficulty.** Very high for real MoE runtime; medium/high for a synthetic simulation and cache/prediction prototype after v0.6 full-model work.
- **Potential gain.** Depends entirely on model/working set/cache hit rate; no defensible local speedup number before choosing a real target and measuring trace hit rates.
- **Reuse vs build.** Reuse Pithos's LRU/prediction design and PowerInfer/SmallThinker's bundle/predictor ideas (MIT), plus llama.cpp direct-I/O ring reasoning; build MicroMaxxer-owned MoE graph, expert table, cache, and trace simulator. Do not copy Pithos C code blindly into the budget/transaction model.
- **Experiment proposal (strictly isolated):** Build a trace-driven expert-cache simulator in tests using synthetic expert IDs and sizes (or a small synthetic MoE block), with a 31 MiB/s latency model, evaluating LRU vs next-layer prediction vs prefetch distance under a 1–2 GB cache budget. No large model download or execution.

### C. Predictive scheduling, multibuffering, and HDD-aware tiles

- **Evidence.** MicroMaxxer v0.5 has a real producer/consumer `TileStream` with 1–2 buffers and 1 MiB tiles; measured warm pipeline 480.53 ms vs cold-ish 2,069.26 ms for 131 MB. That gap shows I/O scheduling/cache effects are large. llama.cpp `docs/moe-cache.md` documents ring-buffer directed I/O when host experts exceed available RAM, and Pithos uses `MADV_RANDOM`/`MADV_WILLNEED` prefetch. v0.5's `TileStream` currently has no tensor-level look-ahead plan and no mmap path.
- **What it could improve.** Hide HDD latency behind compute by prefetching the next tensor/tile/block while current rows are consumed; align reads; avoid redundant seeks; support resident/page-cache mode for the local 2B; keep CPU cores busy during cold reads.
- **Benefits.** Directly applicable to current code with no model or licence risk. Improves cold-start and cold-cache latency; can make warm inference more consistent by avoiding unnecessary read-ahead thrash.
- **Limitations.** On a warm cache, scheduler changes cannot beat compute/RAM bandwidth; on the HDD, total bytes read per token still sets the floor. Aggressive read-ahead can evict useful page cache or cause extra HDD traffic, especially with only 4 GB RAM. `O_DIRECT` requires alignment and a robust error path and may reduce throughput on small/unaligned reads; benchmark it rather than assuming it wins.
- **Integration difficulty.** Low-to-medium; fits cleanly above `TileStream` and the existing `MemoryBudget`.
- **Potential gain.** Directionally positive for cold paths, unmeasured on full model. Gate adoption on actual cold-cache A/B timings and read-byte counters. Do not claim a fixed speedup from Pithos/llama.cpp results.
- **Reuse vs build.** Build an explicit MicroMaxxer tensor/block access plan and read-ahead scheduler; reuse llama.cpp's direct-I/O/ring caution and Pithos's `madvise` policy as design references. Add optional resident/mmap mode only if budget and test semantics remain explicit.
- **Experiment proposal:** A/B the existing four-block pipeline and, after Stage 1, the full 24-block local model with: (1) current 1 MiB/2-buffer stream, (2) 2–4 MiB aligned tiles/2 buffers, (3) one-block lookahead prefetch, (4) `posix_fadvise(WILLNEED)` optional mode, under `MemoryMax=512M`, no swap, repeated fresh processes; measure wall time, `/proc/self/io` read bytes, and RSS.

### D. CPU KV-cache compression

- **Evidence.** v0.5 stores F32 K/V; KIVI demonstrates training-free 2/4-bit asymmetric K-per-channel/V-per-token quantization with residual exact tokens; KVBits demonstrates int4 KV codes with fused CUDA attention and per-model codecs. Local Qwen3.5 has only 6 full-attention layers; the others maintain recurrent state.
- **What it could improve.** Long-context memory: at 24 KiB/token F32, 32k context is ~768 MiB; 4-bit compression could reduce the KV payload roughly 4× before residual/metadata overhead. This helps keep 4 GB generation contexts viable.
- **Benefits.** Algorithmically simple for a KIVI-style baseline; can be integrated into MicroMaxxer's own attention layer without external runtime; meaningful memory savings for long contexts.
- **Limitations.** Attention speed on CPU may drop if dequantization is per-token/per-head; accuracy loss is model/context dependent; the hybrid recurrent layers need separate state compression (fixed-size states, not KV). KVBits's learned codecs/training flow are not CPU-ready and its license excludes casual reuse. Existing v0.5 short-context workloads (past 0–4 tokens) see negligible benefit.
- **Integration difficulty.** Medium for a KIVI-style 4-bit CPU prototype; high for learned-codec/attention-fused designs.
- **Potential gain.** Memory reduction is roughly proportional to bit width before residuals (4-bit ~4×; 2-bit ~8×), with latency impact to be measured; do not promise speedup. On this laptop it extends context, not steady-state short-prompt speed.
- **Reuse vs build.** Reuse KIVI's training-free quantization scheme conceptually (MIT); build MicroMaxxer-owned CPU pack/dequant/attention kernels and tests. Do not copy KVBits code/codecs.
- **Experiment proposal (isolated):** Add a test-only quantized KV path for the existing attention block, comparing F32 vs per-channel-K/per-token-V 4-bit vs 2-bit with a recent-exact-token window, on P=1..4 and past lengths 0..64; require output error bounds and measure memory/wall time under `MemoryMax=256M`. Long-context (>4k) tests come only after full model exists.

### E. Native AVX2 Q4/ternary/fused/cache-aware kernels

- **Evidence.** Current v0.5 AVX2 path uses `avx2,no-fma`, decodes each Q4 block to 32 floats, then accumulates in double; only Q4_0/Q4_1/F32. Synthetic compute speedups are already 4.09× F32 / 2.39× Q4_0 / 1.88× Q4_1 vs scalar, but wall speedups only 2.16/1.34/1.42×. Pithos uses in-place AVX2/FMA/F16C integer kernels with Q4_K/Q4_0/Q8_0 etc.; llama.cpp uses AVX2 quantized dot/repack kernels. The laptop hardware supports AVX2, FMA, F16C, BMI.
- **What it could improve.** Q4_0/Q4_1 row throughput, memory traffic, and code size; enable Q4_K/Q5_K/Q6_K/Q8_0 for other Qwen3.5 quantizations and the local model's Q6_K tensors; fuse RMSNorm/projection/residual/SiLU/gating to reduce repeated activation traffic.
- **Benefits.** Directly improves the v0.5 execution path and the future full-model path; no model conversion or external runtime needed. In-place quantized dot products can avoid the per-row float scratch and exploit `maddubs/madd` and FMA/F16C. Fused ops can cut intermediate activation traffic.
- **Limitations.** Need to preserve tested numerical tolerances and scalar fallback; FMA changes rounding versus no-FMA, so oracle bounds must be revalidated. AVX2 without AVX-512 requires careful widening/accumulation. Kernel speedups may be hidden by I/O/scheduler in full pipeline; must measure end-to-end. Ternary kernels only matter for a future ternary model (A).
- **Integration difficulty.** Medium for AVX2+FMA/F16C Q4_0/Q4_1 and a few additional GGUF types; medium/high for broad K-quant coverage and fusion; high for ternary.
- **Potential gain.** Existing synthetic evidence shows the current AVX2 kernel is already useful; moving from decode-to-float+double to int8/FMA kernels should improve Q4 compute further, but the exact gain is unmeasured. Treat a measured ≥1.25× kernel-row improvement (without losing accuracy) as a reasonable adoption gate, not a promised number.
- **Reuse vs build.** Reimplement core row kernels in MicroMaxxer style, informed by llama.cpp/Pithos algorithms and MIT notices; do not vendor ggml. Add a small dispatch table selected at runtime (`MMX_FORCE_SCALAR` retained for tests).
- **Experiment proposal (isolated):** Add test-only kernel variants for a representative Q4_0/Q4_1 matrix row set and existing dimensions, compare scalar/current AVX2/new int8/FMA against double oracle for accuracy and measure rows/s under `MemoryMax=128M`; only adopt after correctness + measured speedup on real local GGUF rows.

### A–E priority summary

| Improvement | Local value now | Risk | Dependency | Verdict |
|---|---|---|---|---|
| E. Native AVX2/Q4/fused kernels | High | Medium numerical risk | Existing blocks; no new models | Do in v0.6 after full-model path starts, incrementally |
| C. HDD-aware multi-buffer/prefetch planner | High for cold paths; limited warm | Low-medium | Existing `TileStream`; full-model plan | Do in v0.6; benchmark A/B |
| D. CPU KV compression | Medium/future long context | Medium accuracy/latency | Full model attention layers | Later isolated experiment (v0.6.x) |
| B. MoE streaming/prediction/cache | Low for local 2B; high research | High complexity, HDD-bound | Real sparse MoE target | Prototype only after full model; no 17B runtime claim |
| A. Ternary/1.58-bit | None for current Q4_0 path | Very high quality/model risk | Ternary-trained model | Research track only |

---

## 7. Proposed v0.6 architecture

### 7.1 One-sentence target

A MicroMaxxer-owned, budgeted, streaming-capable **full-sequence Qwen3.5 2B inference engine** with a complete 24-block forward pass and greedy generation on the existing local GGUF, plus a pluggable storage/kernel layer ready for isolated kernel, scheduler, KV, MoE, and ternary experiments.

### 7.2 Components

```
GGUF metadata + tensor table
        │
        ▼
Model/Capability Planner ──────► memory/access plan (resident vs streamed)
        │
        ▼
Tokenizer / Embedding ─► 24-block graph dispatcher
        │                       │
        │             ┌─────────┴──────────┐
        │             ▼                    ▼
        │     Recurrent blocks      Full-attention blocks
        │     (Gated DeltaNet)      (KV cache + RoPE)
        │             └─────────┬──────────┘
        │                       ▼
        │              Row/Matmul kernel layer
        │        scalar | AVX2+FMA+F16C | int8/Q4 | fused ops
        │                       │
        ▼                       ▼
   LM head + sampler ◄── final norm + logits
        │
        ▼
Token output / stats / oracles

Storage path:
Model file ─► Resident/page-cache mode (local 2B warm path)
          └─► TileStream (pread, bounded buffers)
              └─► Tensor/block plan + look-ahead prefetch (future MoE expert cache)
```

### 7.3 Concrete design decisions

1. **Complete the block contract first.** Keep v0.5's per-block graph and independent oracle methodology. Generalize the model driver to all 24 blocks: block index rule `(i + 1) % 4 == 0` selects full attention (`3, 7, 11, 15, 19, 23`), all others recurrent. The local GGUF metadata is authoritative; do not hard-code only the first four indices.
2. **Tokenizer/embedding/final norm/LM head/sampler.** Add a tokenizer matching the GGUF metadata (`tokenizer.ggml.model = gpt2` in the inspected metadata) and a full-vocabulary LM head path. Check tensor types actually present in the local file (Q6_K/F32/Q4_0/Q4_1) and implement a correct scalar path first; only then optimize the hot matmuls. This is required to measure real tokens/s.
3. **Storage modes with explicit accounting.** For the 1.20 GB local model, support a warm/resident page-cache path so the whole file can stay cached in 4 GB RAM; keep bounded `pread` streaming for cold starts and larger models. A "resident" option must still be inspectable (RSS/file-cache reporting) and must not bypass memory-limit test harnesses. Do not assume HDD streaming is the best default when the model fits in RAM.
4. **Kernel dispatch with scalar fallback.** Runtime-detect AVX2/FMA/F16C/BMI. Implement Q4_0 and Q4_1 integer/FMA kernels first, preserving `MMX_FORCE_SCALAR=1`; add Q6_K/Q4_K only where the local file/full LM head requires them or a tested target model uses them. Maintain double-precision oracles and tolerance checks; FMA changes rounding, so keep a scalar no-FMA reference path for regression.
5. **Planner, not magic.** Build an explicit plan per token/block: tensor offsets, type, size, buffer slots, prefetch target. The scheduler may issue read-ahead for the next tensor/block and choose tile sizes; every allocation still goes through `MemoryBudget`. Keep `TileStream` deterministic by default; make prefetch a policy layered on top.
6. **KV and recurrent state separation.** Keep separate K/V F32 buffers for the six full-attention layers and independent fixed-size conv/recurrent state for the 18 recurrent layers. For the full model, size caches for a bounded default context; add a separate quantized-KV experiment after correctness. Do not conflate recurrent state with KV compression.
7. **No runtime import of external engines.** Do not link llama.cpp/ggml, Pithos, BitNet, PowerInfer, AirLLM, or others. Keep external projects as source references and independent compare points only.
8. **Generation loop and evidence.** v0.6 must emit real tokens with tokenizer round-trip checks, deterministic greedy decoding, per-stage timing, `rss`/read-byte counters, and independent logits/token comparisons. Report tokens/s separately from prefill and kernel microbenchmarks; include cold vs warm state.

### 7.4 4 GB memory envelope for the local 2B path (planning, not measured)

- Whole model file: 1.20 GB. Managed runtime in v0.5: ~13 MB for four blocks; full model adds LM head/tokenizer/activation buffers and full-attention KV; keep managed runtime target well under ~512 MiB for short contexts.
- F32 KV at 24 KiB/token for 6 full-attention layers: 8k context ~192 MiB, 32k ~768 MiB; default context should be conservative and configurable. Quantized KV is the later lever for long context.
- OS/page-cache + other processes must still fit in 4 GB; use cgroup/scope memory limits in tests and never assume page cache is free for engine allocations.

---

## 8. Staged roadmap

Each stage is a gate; do not start later-stage work until the prior gate's correctness and measurement requirements pass. All local runs must go through a serialized low-memory wrapper (e.g. systemd user scope `MemoryMax`/`MemorySwapMax=0`, `Nice=10`) and must not run large downloads/benchmarks or edit v0.5 results.

### Stage 0 — Freeze and map (no code changes required)
- Preserve v0.5 baseline and test artifacts; record the local GGUF metadata and all 24 block tensor types/offsets.
- Confirm tensor inventory for embedding, all 24 blocks, final norm, LM head, tokenizer metadata. Verify whether LM head/output tensors are Q6_K or another type.
- Define full-model oracle strategy (independent scalar/double reference for operators; cross-check with an external llama.cpp run only as an optional compare point, never in the engine path).
- **Gate:** complete tensor map and oracle plan; v0.5 remains untouched.

### Stage 1 — Complete local Qwen3.5 2B inference
- Implement metadata-driven block driver for all 24 blocks, recurrent + full-attention state handling, tokenizer, embedding, final norm, LM head, greedy sampler.
- Implement scalar-correct path first; support resident/page-cache and streaming storage modes with explicit budget accounting.
- **Gate:** full forward and generated tokens match oracle within declared tolerances; tokenizer round-trip passes; fresh-process RSS within test cap; report measured warm/cold prefill and tokens/s on this laptop. No speed claims before this gate.

### Stage 2 — Native kernel path (Improvement E)
- Add AVX2+FMA/F16C in-place/int8 Q4_0/Q4_1 row kernels and fused norm/residual/SiLU where they preserve API semantics; add only the K-quant formats the local full model actually needs (e.g., Q6_K) plus agreed test formats.
- Keep scalar no-FMA reference; rerun v0.5 and v0.6 oracles/tests; benchmark kernels on real local tensor rows.
- **Gate:** numerical tolerances pass with zero sanitizer findings; measured end-to-end improvement on full local model; no regression in scalar controls.

### Stage 3 — HDD-aware scheduling (Improvement C)
- Layer an explicit tensor/block access plan over `TileStream`; test tile sizes/buffer counts, look-ahead prefetch, `posix_fadvise(WILLNEED)`/direct-I/O options, and resident/warm policy.
- **Gate:** cold-cache A/B wall-time and read-byte evidence; no unbounded memory; cancellation/transaction tests still pass. Keep only improvements that beat baseline on real runs.

### Stage 4 — CPU KV-cache compression experiment (Improvement D)
- Isolated attention cache prototype: F32 vs KIVI-style 4-bit/2-bit per-channel K/per-token V with exact recent window; test short/long past lengths, memory, stability, latency.
- **Gate:** accuracy within declared tolerance, measured memory reduction, no unacceptable latency; otherwise reject/postpone. Do not copy KVBits code.

### Stage 5 — MoE/expert streaming prototype (Improvement B)
- First a synthetic/trace-driven MoE cache simulation; if a real local sparse-MoE target is later chosen, build a minimal MoE graph/expert table/LRU/prediction path.
- Use the HDD lower-bound model and measured trace hit rates to answer whether 17B-class sparse MoE is viable. Do not download or claim to run a 19 GB model on this laptop.
- **Gate:** simulated/real trace shows active bytes/token and hit rate; explicitly decide feasible/infeasible for the hardware. Dense 17B streaming is already a no-go.

### Stage 6 — Ternary/1.58-bit research (Improvement A)
- Only if a ternary-trained model is available or as an isolated synthetic kernel exercise. Define ternary format, synthetic matvec oracle, and memory/throughput test; no Qwen3.5 conversion claims without quality proof.
- **Gate:** correctness + measured microbenchmark; model-quality evaluation is a separate, much larger project.

---

## 9. Isolated experiment proposals (memory-limited, no large models)

These are separate proposed items, not executed in this audit.

1. **Full-model scalar correctness harness (Stage 1):** local 2B GGUF only, `MemoryMax=1G`/`MemorySwapMax=0` per run scope, 2 threads, no model download. Measure token outputs, max deviation, RSS, and wall time. This is the mandatory precursor.
2. **Kernel A/B (Stage 2):** synthetic + real local tensor rows; `MemoryMax=128M`; test current scalar, current AVX2, new Q4/FMA variants; verify against double oracle. Report kernel-only and end-to-end separately.
3. **Scheduler A/B (Stage 3):** existing 4-block graph first, then full 2B; `MemoryMax=512M`; 1–4 MiB tiles, 1–2 buffers, optional lookahead; report cold/warm wall, read bytes, RSS. Avoid over-claiming cold-ish `fadvise` as true HDD cold.
4. **KV codec (Stage 4):** extended attention test up to bounded past length; `MemoryMax=256M`; F32 vs 4-bit/2-bit schemes; report error bound, cache bytes/token, attention wall.
5. **MoE trace simulation (Stage 5):** synthetic expert trace + 31 MiB/s latency model, cache budget 0.5–2 GB, no 19 GB file; compare LRU vs predicted prefetch and compute active bytes/token and expected s/token. No runtime model quality claim.
6. **Ternary microkernel (Stage 6):** synthetic packed ternary matrix and random activations; `MemoryMax=128M`; compare scalar/AVX2 and exactness. No Qwen3.5 quality claim.

Every experiment must run through the serialized scope guard (no active model backend, no swap, no OOM risk) and must not modify prior v0.5 artifacts.

---

## 10. Ranked comparison for the actual laptop

Columns exactly as required. Ranking favors what is genuinely actionable on 4 GB RAM / 2c-4t AVX2 / 31 MiB/s HDD / no GPU, then design relevance.

| Project | Main innovation | CPU suitability | 4GB suitability | Integration difficulty | Recommendation |
|---|---|---|---|---|---|
| 1. llama.cpp | Complete GGUF engine with Qwen3.5 dense + MoE graphs, mmap and quantized AVX2 CPU kernels | High: full CPU AVX2 path | High for local Qwen3.5 2B (~1.2 GB file); not a stripped engine | Low as reference/oracle; high as embedded runtime | Reference and correctness compare point only; keep no-ggml boundary |
| 2. Pithos | Dependency-free C11 engine with in-place AVX2/FMA/F16C kernels, expert streaming/LRU, router prediction, read-ahead | High: CPU-only build and kernels for its supported models | Low for its advertised MoE models (16 GB stated); no dense qwen35 support | Medium for design patterns; very high as runtime | Primary design reference for kernels, scheduler prefetch, expert cache; do not embed |
| 3. PowerInfer + SmallThinker | Activation-locality sparse FFN, predictor-laden GGUF, expert bundles and bounded RAM cache | Medium-high for its native sparse models; AVX2 CPU paths exist | Low for 21B (8 GB limited); only tiny SmallThinker 4B class approaches small RAM; not Qwen3.5 | Very high (different activation/model format) | Study expert bundle/cache lifecycle for later MoE; not a v0.6 dependency |
| 4. T-MAC | TVM-generated LUT kernels for 1/2/4-bit CPU matmul | Medium-high for kernel research | Model-dependent; no streaming engine | High (TVM codegen, format conversion) | Research reference for low-bit LUT kernels; not v0.6 |
| 5. BitNet | Ternary/1.58-bit packed kernels and CPU runtime | High for BitNet models, AVX2 documented | Small ternary models fit, but no Qwen3.5 path and no local ternary model | Very high for current Q4_0 target | Future research only; requires ternary-trained model |
| 6. AirLLM | Layer-sharded disk streaming + prefetch with PyTorch/Transformers | Low: Python/PyTorch CPU overhead, no native AVX2 engine | Poor for 4 GB host RAM; headline is GPU VRAM | High (different runtime/model format) | Concept inspiration only for layer streaming; do not deploy |
| 7. KIVI | Training-free per-channel K / per-token V KV quantization | Low: GPU/PyTorch/CUDA attention wrapper | No runtime fit; useful algorithm for future long-context KV | Medium for algorithm reimplementation; high for direct integration | Later CPU KV experiment reference (MIT) |
| 8. KVBits | Int4 KV codes and fused CUDA compressed-code attention | None (CUDA/Triton/PyTorch) | No runtime fit; license impediment | Very high; non-OSI licence | Do not copy; research awareness only |
| 9. LocalMaxxer | GPU hot-expert cache + CPU cold-expert parallel execution | Low: CPU-only mode not supported | Unsuitable: requires 8 GB RAM + 4 GB VRAM + SSD | High; Rust/Vulkan engine | Not applicable; study hot-expert caching only |
| 10. MoE-Infinity | Qwen3.5-MoE expert offload/cache/tracing/speculative prefetch | None CPU-only; requires CUDA/Python | Unsuitable (GPU server focus) | Very high | Design reference for future Qwen3.5-MoE graphs; do not deploy |
| 11. Fiddler | CPU computes non-resident MoE experts, transfers activations | Low for x86 AVX2; AVX-512/high-core and GPU PoC | Unsuitable: >90 GB FP16 Mixtral model | Very high | Not applicable to this laptop |
| 12. Sparse Upcycling | Train sparse MoE from dense checkpoints | N/A (training method) | N/A | Not applicable | Training research only; no inference reuse |
| 13. benmaster82/picchio | Unknown; repository HTTP 404 | Unknown | Unknown | None possible | Unresolved; do not rely on it; inspect Pithos instead as separate adjacent project |

---

## 11. Final scorecard and recommendation

- **Immediate build (v0.6):** Stage 1 complete local 24-block Qwen3.5 2B tokenizer/embedding/LM-head/sampler path on the existing GGUF, then Stage 2 native AVX2+FMA/F16C kernels and Stage 3 HDD/resident-aware scheduling. These directly address the gap between v0.5's verified four-block graph and useful inference on the actual laptop.
- **Deferred isolated experiments:** Stage 4 CPU KV compression (KIVI-inspired), Stage 5 MoE trace/cache prototype (Pithos/PowerInfer/llama.cpp-inspired), Stage 6 ternary research (BitNet/T-MAC-inspired). Each has explicit gates and strict memory limits.
- **Explicit no-go:** dense 17B 4-bit streaming on this HDD/4 GB laptop; CPU-only LocalMaxxer/AirLLM/MoE-Infinity/Fiddler as dependencies; importing KVBits code; converting Qwen3.5 Q4_0 to ternary at inference time; claims of Pithos/llama.cpp/upstream tokens/s on this hardware.
- **Keep what works:** v0.5's complete tests, independent oracles, `MemoryBudget` accounting, transaction semantics, `TileStream` cancellation/backpressure, and the no-llama.cpp/no-ggml execution boundary.

The clean next move is not another engine. It is the remaining 20 blocks and the real token loop, measured honestly on this laptop.
