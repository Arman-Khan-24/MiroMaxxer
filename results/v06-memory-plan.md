# MicroMaxxer v0.6 Stage 0 — Memory Plan

**Host constraints:** i5-5200U (2 cores / 4 threads, AVX2/FMA/F16C, no usable external GPU), 4 GB DDR3, HDD, Arch Linux. No swap for tests; serialized model backend; no RAM/GPU upgrade assumed.
**Status:** all full-model figures below are **calculated allocation sizes from verified tensor/state dimensions**, not measured full-model RSS. The only measured numbers are quoted v0.5 four-block results.

## 1. Accounting rules used in this plan

1. **Engine-owned memory** = allocated by MicroMaxxer (`MemoryBudget` categories, tokenizer state, logits, recurrent/KV state, working activations). Reported as bytes with formulas and, later, measured RSS/cgroup peak.
2. **File-backed weight pages** = kernel page cache holding the read-only GGUF. This is reclaimable by the kernel, is **not** free memory, is **not** engine-owned, and is charged to cgroup memory when a cgroup limit is used. It is reported separately from engine-owned bytes.
3. **Caller-owned memory** (input/output buffers outside the engine) is reported separately, as in v0.5.
4. **Measured vs calculated:** v0.5 managed budget peak and RSS are measurements with method/config stated. Full-model totals here are calculations. No full-model speed or RSS claim is made.

## 2. Measured v0.5 anchors (four blocks only)

| Measurement | Value | Context |
|---|---:|---|
| Managed `MemoryBudget` peak, pipeline blocks 0→3, P=4, KV cap 4 | 13,174,987 B (12.56 MiB) | Measured, 9-category accounting |
| Fresh-process RSS peak median | 61,888 KiB (60.44 MiB) | Measured, Python+ctypes child, includes interpreter/libs/thread stack |
| Budget vs RSS gap | ~47.6 MiB over managed peak (plus caller-owned ~3.4 MiB) | Shows process overhead is not in `MemoryBudget` |
| Minimum `MemAvailable` sampled during v0.5 runs | 1,638,508 KiB (1.56 GiB) | Measured on this 4 GB host while the desktop/other processes were running |
| Cgroup limit run, 128M cap, swap 0 | Completed blocks 0→3; `memory.peak` reached 128M cap | Charged file page cache contributed; managed runtime peak stayed 13.2 MB |
| Weights read per blocks 0→3 call | 131,415,936 B (53 tensors) | Full model tensor bytes are 9.08× this |

The `MemAvailable` observation is important: the 1.20 GB file fits in 4 GB in isolation, but the host was already using memory. Full-model validation must test both warm-page-cache and streaming regimes under an explicit memory cap, not assume the entire file stays cached.

## 3. Weight storage (calculated from GGUF)

| Region | Tensors | Bytes | MiB |
|---|---:|---:|---:|
| `token_embd.weight` Q6_K (embedding **and** tied LM head) | 1 | 417,177,600 | 397.85 |
| 18 recurrent blocks (3 at 33,968,768 B + 15 at 33,182,336 B) | 252 | 599,641,344 | 571.86 |
| 6 full-attention blocks (6 × 29,509,632 B) | 66 | 177,057,792 | 168.85 |
| `output_norm.weight` F32 | 1 | 8,192 | 0.008 |
| **Tensor storage total** | **320** | **1,193,884,928** | **1,138.58** |
| Metadata + descriptors + header padding | — | 10,962,400 | 10.45 |
| **File size** | — | **1,204,847,328** | **1,149.03** |

- No separate LM-head tensor exists; tied head costs **0 additional weight bytes**. The only extra head working buffer is logits: **993,280 B** per position (`248,320 × 4 B`).
- Engine does not copy weights into anonymous heap in the recommended design: weight storage is **file-backed read-only** via bounded `pread`.

## 4. Persistent sequence state (calculated)

Per recurrent layer: conv state `3 × 6144 × 4 = 73,728 B`; DeltaNet state `16 × 128 × 128 × 4 = 1,048,576 B`; total **1,122,304 B**.
18 recurrent layers: **20,201,472 B (19.27 MiB)** independent of context length.

Per full-attention layer: K cache `N × 2 × 256 × 4 = N × 2,048 B`; V cache same; total `N × 4,096 B`.
6 attention layers: **N × 24,576 B** (24 KiB per token).

| Context N | KV bytes (6 layers) | KV MiB | Recurrent state bytes | Total state bytes | Total state MiB |
|---:|---:|---:|---:|---:|---:|
| 128 | 3,145,728 | 3.00 | 20,201,472 | 23,347,200 | 22.27 |
| 256 | 6,291,456 | 6.00 | 20,201,472 | 26,492,928 | 25.27 |
| 512 | 12,582,912 | 12.00 | 20,201,472 | 32,784,384 | 31.27 |
| 1,024 | 25,165,824 | 24.00 | 20,201,472 | 45,367,296 | 43.27 |
| 2,048 | 50,331,648 | 48.00 | 20,201,472 | 70,533,120 | 67.27 |
| 4,096 | 100,663,296 | 96.00 | 20,201,472 | 120,864,768 | 115.27 |
| 32,768 | 805,306,368 | 768.00 | 20,201,472 | 825,507,840 | 787.27 |
| 262,144 (metadata max) | 6,442,450,944 | 6,144.00 | 20,201,472 | 6,462,652,416 | 6,163.27 |

**Capacity finding:** the metadata context limit 262,144 is not deployable with unquantized F32 KV caches on a 4 GB machine (6 GiB KV alone). v0.6 must expose an explicit configurable context capacity (recommended default/max test range 128–4096) and fail closed when `past + P > capacity`. KV quantization/eviction is out of scope for v0.6 Stage 0–first full inference.

## 5. Working memory for prefill/decode (calculated)

Baseline allocation formulas derived from v0.5 per-block layouts, applied one active block at a time in the sequential layer loop:

- Recurrent block activation workspace: `55,328 floats × P × 4 = 221,312 B/position`.
- Full-attention block activation workspace: `204,800 B/position` (21 F32 activation buffers per position, no trace scores; scores/probs only if trace requested — excluded from baseline).
- Hidden ping-pong: `2 × 2048 × P × 4 = 16,384 B/position`.
- Small weights cache (one active block): `115,328 B`.
- Logits row: `993,280 B` (one position).
- Metadata/model descriptors reserve: `1,048,576 B` (design reserve, not measured).
- Active-block maximum per position = 221,312 B; total per position including hidden ping-pong = **237,696 B**.

| Batch P | Active-block activations | Hidden double buffer | Small cache | Logits | Metadata reserve | Total working | MiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 221,312 | 16,384 | 115,328 | 993,280 | 1,048,576 | 2,394,880 | 2.284 |
| 4 | 885,248 | 65,536 | 115,328 | 993,280 | 1,048,576 | 3,107,968 | 2.964 |
| 16 | 3,540,992 | 262,144 | 115,328 | 993,280 | 1,048,576 | 5,960,320 | 5.684 |
| 64 (extension needed) | 14,163,968 | 1,048,576 | 115,328 | 993,280 | 1,048,576 | 17,369,728 | 16.565 |
| 128 (extension needed) | 28,327,936 | 2,097,152 | 115,328 | 993,280 | 1,048,576 | 32,582,272 | 31.073 |

**Current v0.5 hard cap is P ≤ 16.** P=64/128 rows show what an extended batch would cost; the v0.6 baseline should instead chunk prefill into sequential calls of at most 16 positions. That keeps working memory ≤ ~5.7 MiB plus state while preserving exact causal semantics.

For reference, module-level cached small weights: recurrent per-block small F32 cache 115,328 B; attention small F32 cache 18,432 B (`ssm_*`/norm weights). The v0.5 attention implementation also allocates a private KV staging copy (`N × 512 × 8 B = N × 4,096 B`); the v0.6 design should avoid duplicating the six KV caches by reading/updating per-layer cache in place or with single-layer staging only.

## 6. Tokenizer memory (calculated)

| Item | Bytes |
|---|---:|
| Token strings UTF-8 | 2,866,798 |
| Merge strings UTF-8 | 3,105,672 |
| Token type bytes (248,320 × 1) | 248,320 |
| NUL terminators (248,320 + 247,587) | 495,907 |
| **Raw arrays with NUL** | **6,716,697 (6.41 MiB)** |
| Proposed complete tokenizer state budget | **16,777,216 (16 MiB)** |

The 16 MiB design budget includes a contiguous string arena, token→id lookup structure, merge-rank lookup structure and scratch. A naïve `unordered_map<string,…>` with per-entry allocations can exceed 30–50 MiB; that is rejected in the design. Tokenizer state is loaded once at session creation and accounted separately (or in a new tokenizer budget category).

## 7. Combined engine-owned working set and page-cache scenarios (calculated)

Persistent + working engine-owned (no in-flight transaction) = tokenizer reserve (16 MiB) + state (recurrent 20,201,472 B + KV) + working (from §5, P=1/16/64). During an `eval` transaction, the shadow copy of all 18 recurrent states adds **20,201,472 B** until commit. The eval peak column below includes that shadow state; this is the number the session budget must admit.

| N | P | Engine-owned bytes (no shadow) | MiB | Eval peak bytes (+20,201,472 shadow) | Eval peak MiB | Plus full file page cache (charged, reclaimable) | Eval peak + file GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 42,519,296 | 40.55 | 62,720,768 | 59.82 | 1,247,366,624 B (1.162 GiB) | 1.181 |
| 128 | 16 | 46,084,736 | 43.95 | 66,286,208 | 63.22 | 1,250,932,064 B (1.165 GiB) | 1.184 |
| 512 | 16 | 55,521,920 | 52.95 | 75,723,392 | 72.22 | 1,260,369,248 B (1.174 GiB) | 1.193 |
| 1,024 | 16 | 68,104,832 | 64.95 | 88,306,304 | 84.22 | 1,272,952,160 B (1.186 GiB) | 1.204 |
| 2,048 | 16 | 93,270,656 | 88.95 | 113,472,128 | 108.22 | 1,298,117,984 B (1.209 GiB) | 1.228 |
| 4,096 | 1 | 140,036,864 | 133.55 | 160,238,336 | 152.82 | 1,344,884,192 B (1.253 GiB) | 1.271 |
| 4,096 | 16 | 143,602,304 | 136.95 | 163,803,776 | 156.22 | 1,348,449,632 B (1.256 GiB) | 1.275 |
| 4,096 | 64 | 155,011,712 | 147.83 | 175,213,184 | 167.10 | 1,359,859,040 B (1.266 GiB) | 1.285 |

Interpretation:
- At N=1024, P=16 the in-flight eval peak is calculated at **84.22 MiB** (64.95 MiB persistent+working + 19.27 MiB shadow); even if the entire 1.205 GB file were charged as cached pages, the combined ~1.204 GiB leaves room in a 4 GB address space in isolation. This does **not** guarantee residency because the OS/desktop and other processes also consume RAM; v0.5 measured min `MemAvailable` of 1.56 GiB on this host during benchmarks.
- At N=4096, P=16 the eval peak is **156.22 MiB**; with the full file cached it is ~1.279 GiB. When native v0.6 is implemented, process RSS should be **measured**, not inferred from these calculations; v0.5 RSS (61.9 MiB for the 4-block pipeline) includes the Python+ctypes harness, which a native CLI should avoid but exact native overhead is unmeasured.
- The 16 MiB tokenizer reserve is an allocation design cap, not a measured tokenizer footprint; actual usage must be measured in Stage 3.
- The full file is 1.205 GB; page cache does not add to process RSS for `pread`, but it is kernel memory. Under cgroup v2, cached pages are charged to `memory.current`/`memory.peak` and reclaimable under pressure. A low `MemoryMax` may cause repeated eviction/HDD reads rather than OOM, as v0.5's 128M cgroup test demonstrated.

## 8. Storage/access strategy comparison and recommendation

| Strategy | Engine-owned weight memory | Page cache / disk behavior | Assessment on this host |
|---|---|---|---|
| **Bounded streaming `pread` + OS page cache (recommended default)** | ~0 for weights; only tile buffers (4 MiB at 2 workers × 2 buffers × 1 MiB) | First pass reads from HDD into reclaimable page cache; warm passes hit cache; kernel evicts under pressure | Fits file in 4 GB in isolation, keeps engine RSS low, reuses existing `TileStream` bounded machinery; does not guarantee cache residency |
| Bounded streaming with eviction/no-resident behavior (fallback / cgroup-constrained) | ~0 weights; tile buffers | Every token re-reads ~1.194 GB from HDD | Correct, bounded memory, but ~37 s/token arithmetic floor at 32.3 MB/s sustained read; usable only as fallback/verification |
| Anonymous resident weights (malloc + full copy, or `mlock`) | ~1.194 GB anonymous + tokenizer/state | No HDD after load; no OS reclaim of weights | **Rejected** for 4 GB host: raises engine-owned RSS by ~1.14 GiB, competes with 1.56 GiB observed available, risks OOM; duplicates file pages |
| `mmap` file-backed weights | Mapped pages count toward RSS when touched and cgroup charges page cache | Similar page-cache behavior to `pread`; process can fault on pages; SIGBUS/error handling complexity | Not preferred over `pread`; `pread` keeps page cache out of process RSS accounting and matches existing TileStream design |
| `mlock`/pinning | Locks ~1.2 GB | Prevents reclaim, worsens memory pressure | **Rejected** |

**Recommended v0.6 storage plan:**
1. Keep weights as read-only file ranges; access via bounded `pread` chunk streaming with 2 workers × 2 buffers × 1 MiB (existing `TileStream`), allowing Linux page cache to serve repeated reads. Do not copy the full file into engine heap and do not mlock.
2. Add optional sequential read-ahead hints (`posix_fadvise(..., POSIX_FADV_WILLNEED)` on the next layer's tensor ranges) behind an option; do not treat hints as guarantees. `DONTNEED` remains test-only for cold-ish measurements.
3. Report metrics that separate regimes: wall time, `/proc/self/io` `read_bytes` delta, cgroup `memory.current`/`memory.peak`, `RssAnon` vs `RssFile`, and `MemAvailable`. Distinguish "page-cache-warm" from "cold HDD" runs; warm numbers are not cold storage claims and page cache is never reported as free RAM.
4. Keep streaming fallback exact: if pages are evicted, results are unchanged, only latency rises. A session must never fail merely because page cache was reclaimed (unless a memory budget explicitly rejects an allocation).

## 9. HDD streaming lower-bound arithmetic (not a full-model measurement)

Per decode token with no weight pages cached, layers read 776,699,136 B and tied LM head reads 417,177,600 B (plus 1,680 B embedding row) = **1,193,884,928 B tensor bytes** (header/metadata normally cached; ignore for lower bound). Arithmetic time = `bytes / effective bandwidth`, excludes compute, tokenizer, allocation, OS overhead and total latency.

| Assumed sustained effective read bandwidth | Seconds per token (arithmetic floor) | 10 tokens |
|---:|---:|---:|
| 32.3 MB/s | 36.96 s | 6.16 min |
| 50 MB/s | 23.88 s | 3.98 min |
| 63.6 MB/s (reference: v0.5 cold-ish 131,415,936 B / 2.069 s; not full-model) | 18.77 s | 3.13 min |
| 100 MB/s | 11.94 s | 1.99 min |
| 200 MB/s | 5.97 s | 0.99 min |

The 32.3 MB/s row reproduces the ~37 s/token HDD lower bound for cold full-file streaming. If page cache holds the weights, disk time disappears, but reading/decompressing 1.194 GB from RAM per token still costs memory bandwidth and compute; no full-model warm timing exists in Stage 0. Prefill over `P` tokens reuses weights across positions, so its cold read is also ~1.194 GB once per full model pass rather than per token position; decode remains 1.194 GB/token under streaming.

## 10. Recommended budget categories and test guardrails

- Extend accounting without hiding any new allocation: keep 9 v0.5 categories, add explicit lines (or new categories) for tokenizer tables, logits/head scratch, per-layer KV (`6 × capacity × 4,096 B`), and all 18 recurrent states (`18 × 1,122,304 B`). Hidden ping-pong/working activations stay under hidden/activations categories; staging stays under staging.
- Default test capacity: contexts 128/512/1024/4096 (formulas scale linearly; 4096 = 96 MiB KV + 19.3 MiB recurrent = 115.3 MiB state). Refuse larger capacity until a separate memory test proves headroom; 262,144 is rejected as infeasible.
- Every full-model run is serialized through the safe harness: no concurrent model backend, `MemorySwapMax=0`, limited threads (`workers ≤ 2`), process memory cap (`MemoryMax`) appropriate to the test, and parent sampling of `MemAvailable`. v0.5 used 768M for the 4-block suite and 128M nested for a cold cgroup check; full-model gates should include at least one streaming-capped run (engine-only fit) and one warm-page-cache run (cap above engine + file cache) with measured values recorded.
- If `MemoryBudget` rejects an allocation or the kernel cgroup OOM-kills, treat as failure and reduce P/context or weights paging strategy, not as a reason to disable cgroup limits.
