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

### KV-first steps landed (v0.9 Stage 2A/2B1/2B2, v10 UAIM Stage 1)
- [x] Native synchronous INT8 cold-block store (`mmx_cold_store_*`, Stage 2A):
      explicit path, CRC-64 records, commit markers, fault/cancel rollback
- [x] Streaming/batched cold-block attention (`mmx_cold_attention_*`, Stage
      2B1/2B2): online softmax over committed blocks + hot tail, bounded
      scratch, P<=16 chunked decode
- [x] Opt-in hot/cold KV session (`mmx_session_v09_*`, Stage 2B2): bounded
      hot INT8 cache (`H`), synchronous `B`-block demotion in `E`-token
      batches, lazy undo, savepoint reset/rollback, poisoning, inspection;
      v0.8 resident path remains the default/fallback
- [x] UAIM Stage 1 KV-first unified resource plane (`include/mmx_resource_v09.h`):
      resource contract/validation, deterministic fixed/automatic admission
      planner over real `MemoryBudget` limits and current usage, opt-in
      `mmx_session_v09_create_admitted`, KV provider inspection and unified
      side-effect-free resource snapshot; cold file bytes excluded from RAM
      and budget accounting
- [x] Focused tests in Release AVX2, forced scalar, ASan+UBSan and TSan;
      real-model gated cases; full CTest suite green; reproducible four-variant
      real-model benchmark (`results/v10-uaim-stage1-report.md`)
- [x] UAIM Stage 2 adaptive KV backend selection and resource-aware session
      creation (`include/mmx_resource_v10.h`, `docs/v10-uaim-stage2.md`):
      deterministic admission planner with explicit reason codes and full
      per-category create/evaluation-reserve/peak footprints; resident,
      hot/cold and `AUTO` selection for latency-first, memory-first and
      automatic preferences; opt-in `mmx_session_uaim_create_v10` with live
      budget recheck, stale/forged plan rejection and clean failed-admission
      teardown; unified v10 inspection plus resident/hot-cold KV provider
      inspection; resident borrows `SessionImpl.cache` with zero cold fields;
      cold file bytes excluded from resident/budget accounting; v0.8/v0.9 APIs
      and Stage 2A format unchanged
- [x] Stage 2 tests green (Release AVX2, forced scalar, ASan+UBSan, TSan;
      real-model gated cases), full 23-entry CTest green, and five-variant
      real-model E2E plus synthetic six-attention-layer KV matrix benchmark
      (`results/v10-uaim-stage2-report.md`,
      `results/v10-uaim-stage2-bench.json`)

### Still open
- [ ] `WeightResidencyManager`: model tensor placement, future expert
      residency, prefetch/eviction, HDD/RAM coordination
- [ ] `KVMemoryManager` remaining work: asynchronous prefetch, `io_uring` /
      `O_DIRECT`, scheduler-driven eviction policy across sessions, direct
      compressed cold attention (cold tier is currently synchronous Stage 2A
      INT8 blocks read by the hot/cold coordinator)
- [ ] `RecurrentStateManager`: recurrent/convolution state storage and
      separate state-compression policy (declared unimplemented in
      `mmx_resource_v09.h`)
- [ ] `ResourceScheduler`: general multi-session scheduling, I/O scheduling
      and prefetch decisions; Stage 1 provides budgeted deterministic
      admission/inspection only (plus existing `MemoryBudget`)
- [ ] UAIM Stage 3 (conditional GO, scoped to cold-tier/long-context
      execution efficiency; see `results/v10-uaim-stage2-report.md` §6):
      synchronous cold-block reread cost measured in Stage 2 is the next
      target (e.g. explicitly scoped cold I/O overlap, direct cold-attention
      work or hot/cache policy tuning), with controlled cold-conditioned HDD
      measurements; keep weight/recurrent/MoE/expert-cache/general scheduler
      expansion out of scope unless a measured need appears
- [ ] Blood control-plane surface over the native ABI
- [ ] Controlled cold-conditioned long-context HDD measurements and further
      cold-tier I/O tuning on the actual 5400 RPM HDD; do not assume NVMe
      or GPU performance from reference projects

Interface contracts for Milestone 8 are declared in
`include/mmx_resource_v08.h` (future callbacks), `include/mmx_resource_v09.h`
(UAIM Stage 1 KV-first plane) and `include/mmx_resource_v10.h` (UAIM Stage 2
adaptive KV backend selection and session admission).
Architecture notes and the context-128 KV bottleneck gate are in
`docs/v08-resource-architecture.md` and
`docs/v09-uaim-resource-plane.md`.
