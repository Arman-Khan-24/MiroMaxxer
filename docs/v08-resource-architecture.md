# MicroMaxxer v0.8 — KV memory plane and resource architecture

## Scope

v0.8 delivers the first production piece of a future unified memory plane: a
native, bounded, transactional KV-cache abstraction with exact, INT8, INT4 and
isolated shared cross-layer backends. It does **not** implement the full
four-manager architecture below, does not change the dense Qwen3.5 2B model,
and does not claim a 17B / 5–10 tok/s result on this laptop.

Blood remains the planned high-level control plane. Native C++ remains the
inference and memory-execution layer.

## Planned managers

| Subsystem | Responsibility | v0.8 status |
|---|---|---|
| `WeightResidencyManager` | Model weight and future expert placement, residency, prefetch, eviction, HDD/RAM coordination | Not implemented. Dense Qwen3.5 2B has no routed-expert placement problem; existing `TileStream` + `MemoryBudget` remain the weight path. |
| `KVMemoryManager` | Exact active KV, compressed history, hot/cold tiers, block retrieval, attention-aware prefetch, optional shared cross-layer representation | Core implemented in `include/mmx_kv_cache.h` / `src/kv_cache*.cpp`. All backends are resident in accounted RAM; no cold tier is wired yet. |
| `RecurrentStateManager` | Recurrent/convolution state storage and separate state-compression policy | Not implemented. Recurrent states remain separate from the KV cache (`kRecurrentConvState`), preserving all v0.5–v0.7 behavior. |
| `ResourceScheduler` | Physical budgets, I/O scheduling, prefetch decisions, telemetry, cross-manager coordination | Seed exists as `MemoryBudget` (nine categories) and the inspection counters. Future contracts are defined in `include/mmx_resource_v08.h`; no scheduler is registered by v0.8. |

### Update after v0.9 Stage 2B2 and UAIM Stage 1

- The KV cold tier is now implemented natively: Stage 2A adds a synchronous
  file-backed INT8 cold-block store, Stage 2B1 adds streaming cold attention,
  and Stage 2B2 wires an opt-in hot/cold session (`mmx_session_v09_*`) where
  `SessionImpl` owns the bounded hot INT8 cache and the coordinator owns the
  cold store, cold-attention context and lazy undo records. See
  `results/v09-stage2b2-report.md`.
- UAIM Stage 1 adds the KV-first unified resource plane contract, deterministic
  fixed/automatic admission planner, opt-in admitted create path and unified
  inspection in `include/mmx_resource_v09.h`; it wraps the existing Stage 2B2
  coordinator without duplicating eviction, cold-store or attention logic.
  See [docs/v09-uaim-resource-plane.md](v09-uaim-resource-plane.md) and
  `results/v10-uaim-stage1-report.md`.
- `WeightResidencyManager`, recurrent-state management/compression, MoE/expert
  caching, asynchronous I/O/prefetch, a general scheduler and Blood integration
  remain unimplemented. Recurrent and weight resource types are declared-only
  in the UAIM contract (`implemented == 0`).

## External architecture references and licensing

Only architecture ideas were studied; no external source files, kernels, or
dependencies were copied into MicroMaxxer.

| Project | License (observed upstream) | Mechanisms studied | Adapted in v0.8 |
|---|---|---|---|
| [Magnitude](https://github.com/magnitudedev/magnitude) | Apache-2.0 | Multi-tier weight/expert residency, RAM/SSD streaming, per-chip kernel tuning, KV memory shrinking for concurrent sessions | Architecture direction only: a dedicated future `WeightResidencyManager` and explicit resource classes in `mmx_resource_v08.h`. Not a v0.8 execution dependency. |
| [HorizonKV](https://github.com/ashhart/HKV) | MIT | Bounded hot working set, compressed cold history, block indexing and retrieval, asynchronous prefetch, direct scoring over compressed representations, hybrid recurrent/attention compatibility | Hot exact window + sink tokens, compressed historical blocks, direct code-space shared attention, and cold-tier block/fetch callbacks. No NVMe/CUDA/Metal path and no HorizonKV results imported as MicroMaxxer expectations. |
| [KVBits](https://github.com/hashgrid-labs/kvbits) | MIT + NO CLAUDE (MITNC-1.0) | Shared cross-layer token code, RoPE key-mean handling, quantized code with learned decoder, direct attention over compressed codes, exact recent/sink attention | MicroMaxxer-owned C++ simplified “mse” variant: frozen model weights, 6 attention layers share one INT4 token code, codec training prototype, direct code/value aggregation. No KVBits source copied; not full KVBits parity. |

## Decision gate: is KV the current bottleneck?

The model has 6 full-attention layers, 2 KV heads, head dimension 256, and an
exact K/V width of 512 floats per layer. Exact persistent KV is therefore:

`6 layers × 2 (K and V) × 512 × 4 B = 24,576 B/token` (24 KiB/token).

| Context | Exact KV bytes | Notes |
|---:|---:|---|
| 128 | 3,145,728 B (3.0 MiB) | 128 × 24,576 B |
| 512 | 12,582,912 B (12.0 MiB) | |
| 1,024 | 25,165,824 B (24.0 MiB) | |
| 4,096 | 100,663,296 B (96.0 MiB) | Exceeds the v0.6 engine budget peak and approaches the 1.25 GiB residency operating point when combined with recurrent state and model page cache. |

At context 128 the exact KV cache is about 6.2% of the recorded v0.6 managed
budget peak (50.5 MB) and about 4.4% of recorded process RSS (~70.6 MiB).
Weights (1.2 GB read-only file) and OS page-cache behavior dominate physical
memory and wall time. Measured v0.8 confirm this:

- Real autoregressive runs at 1.25 GiB after page-cache conditioning produced
  0.468 tok/s (EXACT), 0.480 (INT8), 0.473 (INT4 group-32), and 0.483
  (SHARED) on the same 8-token greedy sequence — the same band as the v0.7
  Stage 0.2 baseline (~0.45 tok/s). v0.8 does **not** claim an immediate
  inference speed improvement from KV compression on this laptop.
- At context 128 the persistent cache is 3,145,728 B EXACT, 798,720 B INT8,
  491,520 B INT4 group-32, and ~2.53 MB for the m=64 SHARED prototype
  (32 B/token codes plus fixed exact window/sink/undo rows and a 1.64 MB
  codec). Only at larger contexts does the shared layout drop below exact
  memory; its fixed costs are amortized, not a flat per-token rate.
- Compression is justified by making larger contexts practical in the fixed
  `MemoryBudget`, and as the data model for future hot/cold tiering.
  At 4,096 tokens EXACT KV alone is 100.7 MB, roughly twice the recorded
  v0.6 engine budget peak; INT8 needs 25.6 MB and INT4 15.7 MB.
- Memory-compression benchmarks are reported separately from autoregressive
  generation-speed benchmarks. The real-model errors are documented in
  `DEVELOPMENT.md`: INT8 continuation `rel_rms=0.0078`, INT4 group-32
  `0.0363`, shared codec `0.0026` (all vs exact logits, greedy matched).

## v0.8 implementation boundaries

- `include/mmx_kv_cache.h` — cache lifecycle, exact/INT8/INT4/shared kinds,
  transactional append/attention/rollback, inspection, codec training entry.
- `include/mmx_attention_v08.h` — attention layer runner backed by the cache.
- `include/mmx_session_v08.h` — session creation, inspection, rollback and
  frozen-weight K/V capture for codec training.
- `include/mmx_resource_v08.h` — future cold-tier and scheduler callback
  contracts. These are compile-time interface definitions, not implemented
  managers; no v0.8 code path registers or calls them.
- Every persistent cache allocation and scratch buffer is reserved through
  `MemoryBudget`; the exact v0.7 session path remains available unchanged.

## Explicit non-goals

- Magnitude-style expert scheduler for a dense model.
- HorizonKV clone, NVMe throughput model, CUDA/Metal kernels, encrypted cold
  storage, or radix session store.
- Claiming full KVBits training parity. The CPU prototype trains only codec
  parameters on captured K/V and never updates original model weights.
- Claiming the 17B / 5–10 tok/s objective is solved.
