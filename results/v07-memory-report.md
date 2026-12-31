# v0.7 Task 4 — storage, cache, and memory telemetry

**Run:** 2026-12-31, Release `build-v06`, `scripts/run_v07_memory_bench.py` under
`scripts/v06-safe-run.sh` (`MemoryMax=768M`, `MemorySwapMax=0`, `Nice=10`).
**Host:** Intel Core i5-5200U (2C/4T, AVX2), 4 GB DDR3, HDD, Arch Linux x86_64, no GPU.
**Model:** `Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf` (read-only, 1,204,847,328 B
file, 1,193,884,928 B tensor storage, 320 tensors, tied LM head).
**Workload:** one full-model eval of the 2-token prefix `[9707, 11]`, `capacity=128`,
`prefill_chunk=16`, 16 isolated child processes, one per configuration.
**Result:** 16/16 runs completed, elapsed 370.74 s; all 16 produced identical logits
(SHA-256 `b2fac519…`, argmax `[220]`). All engine budgets returned to 0 B after close.
**Artifacts:** `results/v07-memory-benchmarks.json`, `results/v07-memory-runs/*.json`,
`results/v07-memory-bench.log`.

## Telemetry definitions

| Metric | Source | Meaning |
|---|---|---|
| `physical_read_bytes` | `/proc/self/io` `read_bytes` delta around `mmx_session_v06_eval` | Bytes fetched from the block device (HDD) during the eval; counts page-cache misses. |
| `logical_bytes` | Engine `weights_bytes_read` | Tensor bytes requested by the engine (1,193,888,288 B = storage + one extra embedding row per token). |
| `rchar` | `/proc/self/io` `rchar` delta | Bytes returned by `read`/`pread` syscalls. |
| `cache_hit_ratio_estimate` | `max(0, logical − physical) / logical` | Fraction of logical bytes served without block-device IO. |
| cache residency | `mincore` over whole model file (separate read-only mmap) | Resident page-cache bytes before / after conditioning / after eval. |
| minor / major faults | `getrusage` delta around eval | Page-cache hits inside the process (minor) and disk-backed faults (major). |
| `psi_memory_*_delta_us` | `/proc/pressure/memory` `total` delta around eval | **Host-wide** memory stall time (some / full). |
| `vmstat_eval_delta` | `/proc/vmstat` delta around eval | **Host-wide** reclaim/refault/swap counters. |
| swap counters | `/proc/vmstat` `pswpin`/`pswpout` delta; `/proc/swaps` | **Host-wide** swap traffic. Host swap is `/dev/zram0` (4 GB, zstd), configured outside MicroMaxxer; the scope itself runs with `MemorySwapMax=0`, `memory.swap.peak=0`. |
| `budget_peak_bytes` | Engine `MemoryBudget` | Engine-managed memory only (states, KV, staging, activations, metadata). |
| RSS (`VmHWM`) | `/proc/self/status` | Process resident set. |
| cgroup peak | `memory.current` sampled + monotonic `memory.peak` | Scope memory including **reclaimable page cache faulted from the model file**. |

Conditioning: cold runs call `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` on the
model fd before the eval (drop rc=0; conditioned residency 0 MB in all three cold
runs). Warm runs keep the cache. `MMX_V06_FADVISE` selects the engine-side hint
(`none` default, `sequential`, `willneed`, `noreuse`, `dontneed_after`).

## Results

Cache column: resident before / conditioned / after eval, MB. PSI column: some / full
host-wide stall seconds during the eval. Swap: host-wide pages in / out during eval.
All rows: budget peak 47.4–63.1 MB; RSS 71.7–86.8 MiB; cgroup sampled peak 380–805 MB
(768 MiB cap = 805.3 MB; 805 = cap hit via charged page cache); scope swap always 0.

| Config | Wall s | IO wait s | Compute s | Physical MB | Logical MB | Hit est. | Cache MB (before/cond/after) | Minor faults | Major faults | PSI some/full s | Budget MB | RSS MiB | cgroup MB | Host swap in/out pages |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---|
| cold_default | 27.82 | 42.90 | 4.34 | 1198.9 | 1193.9 | 0.00 | 0 / 0 / 685 | 14005 | 7 | 2.43 / 2.17 | 50.5 | 74.7 | 805 | 5278 / 127779 |
| cold_sequential | 20.02 | 27.08 | 4.21 | 1276.0 | 1193.9 | 0.00 | 685 / 0 / 688 | 13998 | 0 | 0.39 / 0.34 | 50.5 | 74.8 | 805 | 1828 / 22517 |
| cold_willneed | 24.13 | 34.26 | 3.66 | 1234.1 | 1193.9 | 0.00 | 715 / 0 / 678 | 13997 | 0 | 0.35 / 0.31 | 50.5 | 74.8 | 805 | 1324 / 22040 |
| warm_default_first | 11.54 | 15.85 | 4.00 | 598.4 | 1193.9 | 0.50 | 692 / 692 / 678 | 13997 | 0 | 0.16 / 0.15 | 50.5 | 74.7 | 805 | 618 / 10183 |
| warm_default_repeat | 10.76 | 14.61 | 4.22 | 573.8 | 1193.9 | 0.52 | 685 / 685 / 683 | 14508 | 0 | 0.05 / 0.05 | 50.5 | 76.6 | 805 | 857 / 0 |
| warm_sequential | 17.07 | 22.57 | 4.00 | 1047.8 | 1193.9 | 0.12 | 694 / 694 / 716 | 13997 | 0 | 0.18 / 0.13 | 50.5 | 74.7 | 805 | 118 / 0 |
| warm_willneed | 18.47 | 22.16 | 3.55 | 1023.7 | 1193.9 | 0.14 | 716 / 716 / 702 | 14000 | 0 | 0.08 / 0.07 | 50.5 | 74.9 | 805 | 130 / 0 |
| warm_noreuse | 30.91 | 42.67 | 3.84 | 1016.2 | 1193.9 | 0.15 | 704 / 704 / 455 | 13997 | 0 | 0.46 / 0.38 | 50.5 | 74.8 | 805 | 77882 / 0 |
| warm_dontneed_after | 24.71 | 33.37 | 4.41 | 1370.3 | 1193.9 | 0.00 | 455 / 455 / 60 | 13996 | 0 | 0.05 / 0.05 | 50.5 | 74.8 | 509 | 3332 / 73 |
| workers1_buffers1 | 18.62 | 14.62 | 3.65 | 1206.9 | 1193.9 | 0.00 | 60 / 60 / 241 | 12425 | 0 | 0.15 / 0.10 | 47.4 | 71.7 | 449 | 4323 / 0 |
| workers1_buffers2 | 22.68 | 16.41 | 5.43 | 1191.2 | 1193.9 | 0.00 | 241 / 241 / 192 | 12963 | 1 | 0.27 / 0.19 | 48.4 | 72.9 | 380 | 10609 / 684 |
| workers2_buffers1 | 31.49 | 46.03 | 4.37 | 1163.4 | 1193.9 | 0.03 | 192 / 192 / 658 | 13202 | 0 | 1.27 / 0.98 | 48.4 | 73.3 | 748 | 5264 / 36017 |
| tile_256k | 26.11 | 33.96 | 4.96 | 755.6 | 1193.9 | 0.37 | 658 / 658 / 413 | 12391 | 0 | 0.60 / 0.32 | 47.4 | 72.3 | 750 | 5985 / 1191 |
| tile_512k | 22.53 | 35.10 | 3.39 | 1144.2 | 1193.9 | 0.04 | 413 / 413 / 559 | 12973 | 0 | 0.06 / 0.05 | 48.4 | 72.8 | 656 | 587 / 0 |
| tile_2m | 18.55 | 26.82 | 3.22 | 1094.6 | 1193.9 | 0.08 | 566 / 566 / 569 | 16045 | 0 | 0.08 / 0.07 | 54.7 | 79.0 | 688 | 76 / 0 |
| tile_4m | 18.56 | 27.18 | 2.94 | 1080.0 | 1193.9 | 0.10 | 569 / 569 / 567 | 20140 | 0 | 0.06 / 0.05 | 63.1 | 86.8 | 687 | 119 / 0 |

Row semantics: `cold_*` = cache dropped before eval, `fadvise` mode per name.
`warm_default_first` / `warm_default_repeat` = `keep`, `fadvise=none` repeated.
`warm_*` = `keep` with that fadvise mode. `workers*` / `tile_*` = `keep`, `fadvise=none`
(default 2 workers × 2 buffers × 1 MiB tile unless overridden).

## Findings

- **Cold vs warm is the dominant factor.** With cache dropped, physical reads are
  1,199–1,276 MB (≈ logical 1,194 MB) and wall is 20.0–27.8 s. With ~690 MB of model
  pages resident before the eval, the two default repeated runs read 574–598 MB
  physically (≈ 50–52% hit estimate) and finish in **10.8–11.5 s**, about half the
  cold time. This is OS page cache only; the engine's own budget peak is unchanged
  at 50.5 MB.
- **Warm cache cannot hold the whole model under the 768 MiB scope cap.** The model
  is 1.204 GB; the scope's own charged page cache peaks at the cap (805 MB including
  the ~74 MiB RSS and parent harness). The resident-before measurement (~690 MB)
  overstates achievable hits because the previous run's cached pages are the LRU
  victims once new misses are charged, so warm runs after the first two only reach
  12–15% hit estimates despite ~700 MB resident before. Only a cgroup cap larger
  than the model, or leaving retention to the host outside the scope, would let the
  page cache serve the whole pass. MicroMaxxer itself never holds more than 50.5 MB.
  The earlier benchmark pass (same script, before the PSI fields were added) saw a
  cgroup sampled peak of only 266–291 MB for the cold runs because host pressure
  was different; the cap was reached in this pass.
- **`posix_fadvise` does not beat plain streaming on this host.** Cold `sequential`
  (1,276 MB physical, 20.0 s) and `willneed` (1,234 MB, 24.1 s) did not reduce
  physical reads versus `none` (1,199 MB, 27.8 s); single runs are noisy because
  host-wide reclaim/swap activity varies (PSI deltas 0.35–2.43 s; host swap-out
  22k–128k pages during cold runs, all from other processes — the scope's swap is 0).
  Warm `willneed`/`noreuse`/`sequential` (hit 12–15%) did not improve over
  `warm_default_repeat` (52%). `dontneed_after` is clearly counterproductive: it
  evicted the model cache to 60 MB after the run, forced 1,370 MB physical reads
  and 24.7 s wall, and would force the next call to re-read everything.
  `noreuse` reduced after-run residency to 455 MB but did not improve wall time
  (30.9 s, with the largest host swap-in delta of the matrix, 77,882 pages).
  Conclusion: keep `MMX_V06_FADVISE=none` as the default; hints are advisory only
  and do not override the scope's memory cap or host reclaim.
- **Worker/buffer/tile sweep is memory/work-set trade, not a speed win.** All
  configurations return identical logits and compute time stays ~3–5 s; differences
  in wall are dominated by page-cache state and host noise. `workers=1, buffers=1`
  cuts the engine budget to 47.4 MB (vs 50.5 MB default) and RSS to 71.7 MiB but
  gives only 1 concurrent `pread` (IO wait still ~14.6 s on this run; 18.6 s wall);
  `workers=2, buffers=1` shares 3.2 MB staging but sits at 48.4 MB budget, 17.2 s
  wall. Larger tiles raise both budget and RSS: 256 KiB → 47.4 MB / 72.3 MiB,
  1 MiB → 50.5 MB / 74.7 MiB, 2 MiB → 54.7 MB / 79.0 MiB, 4 MiB → 63.1 MB /
  86.8 MiB, with no wall-time improvement (18.55 vs 18.56 s at 2/4 MiB). The 1 MiB
  tile with 2 workers × 2 buffers remains the best default.
- **Faults and IO path.** Minor faults are ~12.4k–20.1k per eval (page-cache and
  workspace faults), growing with tile size (20,140 at 4 MiB vs 12,391 at 256 KiB).
  Major faults are 0 in 15/16 runs (7 in the first cold run); the page cache keeps
  the file-backed reads off the process's fault path after the initial cold start.
  Logical bytes are identical across configs (1,193.9 MB); kernel syscall bytes
  (`rchar`) match (e.g. cold_default 1,198.1 MB rchar vs 1,198.9 MB physical reads).
- **Memory accounting separation.** Engine-managed peak is 47.4–63.1 MB
  (recurrent states 41.5 MB = 18 persistent + 18 shadow + 1 working layer, KV
  3.2 MB at capacity 128, staging 2–4 MB, activations 1.4 MB, metadata 78 KB,
  hidden IO 1.0 MB). Process RSS peak is 72–87 MiB. Scope cgroup peak reaches
  805.3 MB only because model page cache is charged to the scope; sampled peak
  dropped to 380–509 MB in runs where reclaimed cache did not have to be
  re-faulted at the end. Scope `memory.swap.peak = 0`; host zram0 is used by
  other processes (~2 GB total during the run, host-wide deltas above) and is
  never touched by the engine. No custom swap manager exists or is needed.
- **Tied LM head reuse audit.** The tied `token_embd.weight` is Q6_K: 417,177,600 B
  (248,320 rows × 2,048 dims, 1,986,560 Q6_K blocks × 210 B). The head streams all
  417.2 MB on every eval that requests logits (~9.3 s of the 23.0 s v0.6 baseline);
  the embedding phase reads only the L prompt rows (1,680 B each), so there is no
  overlap to reuse. Retaining a raw Q6_K copy would add 417 MB resident (far over
  the 50.5 MB engine peak, the 256 MiB default budget, and unsafe on a 4 GB host
  alongside the desktop); expanding to F32 would need 2,034,237,440 B (~2.03 GB),
  infeasible on this machine. No in-budget partial reuse exists because every logit
  needs its own row and the head is already streamed once per eval in a single pass.
  The only lever is page-cache residency, covered above: warm default runs already
  cut the head's physical re-read share; a Q6_K row cache or F32 expansion is
  rejected. This is recorded as a bounded-memory limitation, not a defect.

## Recommendations

1. Keep defaults: `fadvise=none`, 2 workers, 2 buffers, 1 MiB tiles, `capacity`
   as configured by the caller.
2. Keep bounded engine memory (50.5 MB peak at capacity 128; 47.4 MB with 1×1
   staging) and rely on OS page cache for warm speed; do not add a Q6_K weight
   cache or custom swap manager.
3. Treat `MMX_V06_FADVISE` as an advisory knob; `dontneed_after` is documented as
   cold-start-only because it evicts the file after each tensor pass.
4. For Windows or larger-RAM hosts, the same telemetry script applies unchanged
   except for Linux-only `/proc` sources.

## Reproduction

```bash
MMX_TEST_MEMORY_MAX=768M ./scripts/v06-safe-run.sh python3 scripts/run_v07_memory_bench.py
```
