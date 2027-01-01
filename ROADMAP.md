# MicroMaxxer roadmap

## Milestone 0 — streaming proof (this project)
- [x] Bounded staging ring (one slot per worker plus one prefetch slot)
- [x] Dedicated sequential I/O producer
- [x] Configurable CPU worker pool
- [x] Synthetic quantized-integer compute workload
- [ ] Measure 1-worker vs 2-worker scaling on target laptop
- [ ] Measure block sizes (4, 8, 16 MiB)

## Milestone 1 — actual model container
- [ ] GGUF v3 header and metadata reader
- [ ] Tensor descriptor table (name, dimensions, type, relative offset)
- [ ] Alignment-aware absolute tensor offsets
- [ ] Validate tensor ranges against file size
- [ ] Stream one selected tensor by descriptor

## Milestone 2 — memory-aware execution
- [ ] Hard resident-memory budget
- [ ] Bounded staging buffers and page-cache policy
- [ ] Prefetch distance controller
- [ ] Cancellation, I/O error recovery and telemetry

## Milestone 3 — inference integration
- [ ] Support one existing architecture first
- [ ] Correct quantization decode and matrix operations
- [ ] Compare outputs with a trusted reference runtime
- [ ] Add KV cache accounting

## Milestone 4 — sparse models
- [ ] Support an existing MoE architecture
- [ ] Expert index and contiguous expert packs
- [ ] Hot-expert cache and eviction policy
- [ ] Router-aware prefetching

## Milestone 5 — Blood control plane
- [ ] Blood hardware governor
- [ ] Blood scheduler and memory policy
- [ ] Narrow C ABI to native kernels
- [ ] Keep native fallback if Blood compiler/API changes

## Milestone 6 — original architecture and training
- [ ] Small model research implementation
- [ ] Quality/performance evaluation
- [ ] External compute training plan for scale-up

## Milestone 7 — compressed KV backends (v0.8, in progress)
- [x] Preserve exact KV backend and v0.7 inference/session guarantees
- [x] Clean `mmx_kv_cache` abstraction: append, position tracking, attention
      scoring, value aggregation, inspection, transactions, rollback, reset,
      destroy, and `MemoryBudget` integration
- [x] Native INT8 backend: INT8 historical K/V + per-head scales, incremental
      insert, direct attention, AVX2/scalar paths, bounded scratch
- [x] Experimental INT4 backend: symmetric group-32 and per-head layouts,
      measured bytes/token, direct attention, isolated behind the same API
- [x] KVBits-inspired shared cross-layer codec prototype: native C++ runtime
      and CPU trainer, RoPE key means, shared INT4 token codes, exact
      sink/recent window, direct code-space attention, rollback
- [x] Transactional session integration for append/cancel/rollback/reset/
      multi-turn/budget restoration and exact fallback
- [x] Synthetic backend/codec tests under Release AVX2, scalar, ASan+UBSan,
      UBSan-only, and TSan
- [x] Real-model EXACT/INT8/INT4/shared logits and greedy checks under the
      1.25 GiB safe-run residency budget (see `results/v08-*`)
- [x] Real-model micro and autoregressive benchmarks at contexts 128–4096
      (`results/v08-micro-final.json`, `results/v08-e2e.json`; see README/DEVELOPMENT for measured numbers and limitations)
- [x] Real-model codec artifact training and evaluation (`results/v08-codec-train.json`, `results/v08_codec_m64.bin`)

## Milestone 8 — unified resource plane (after v0.8)
- [ ] `WeightResidencyManager`: model tensor placement, future expert
      residency, prefetch/eviction, HDD/RAM coordination
- [ ] `KVMemoryManager`: hot exact/compressed working set, cold file-backed
      block tier with async prefetch and direct compressed attention
- [ ] `RecurrentStateManager`: recurrent/convolution state storage and
      separate state-compression policy
- [ ] `ResourceScheduler`: physical budgets, I/O scheduling, prefetch
      decisions, telemetry, and coordination across all managers
- [ ] Blood control-plane surface over the native ABI
- [ ] Measure cold-tier I/O on the actual 5400 RPM HDD; do not assume NVMe
      or GPU performance from reference projects

Interface contracts for Milestone 8 are declared in
`include/mmx_resource_v08.h`; no manager implementation is claimed yet.
Architecture notes and the context-128 KV bottleneck gate are in
`docs/v08-resource-architecture.md`.
