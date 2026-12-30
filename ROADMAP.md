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
