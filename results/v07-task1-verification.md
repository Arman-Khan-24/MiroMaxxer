# v0.7 Task 1 — full-graph numerical verification

**Run:** 2026-12-31, Release `build-v06` (`-O3`), `tests/test_fullgraph_v07.py` under
`scripts/v06-safe-run.sh` (`MemoryMax=384M`, `MemorySwapMax=0`, `Nice=10`).
**Host:** Intel Core i5-5200U (2C/4T, AVX2), 4 GB DDR3, HDD, Arch x86_64, no GPU.
**Model:** `Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf`, read-only, 1,204,847,328 B,
320 tensors, 1,193,884,928 B storage, 24 blocks (18 recurrent + 6 attention).
**Run result:** 5/5 tests passed in 791.55 s (oracle stream build 332.54 s);
budget returned to 0 B after every case; cgroup swap 0 B.
**Artifacts:** `results/v07-task1-verification.json`, `results/v07-task1-test.log`.

## Oracle

Independent double-precision C++ oracles (`libmmx-oracle-recurrent-v05.so`,
`libmmx-oracle-attention-v05.so`, `libmmx-oracle-v06.so`) run an incremental
16-token session, persisting 18 recurrent states and 6 placed KV caches across
every position and snapshotting all 248,320 logits at each position 1, 2, 4, 8,
16. No engine code is used for reference values. Oracle output per position is
finite; all 6 KV caches end with 16 rows × 512 width K/V; all 18 recurrent
states are finite with 18,432 conv + 262,144 recurrent floats each.

## Tolerances (unchanged from v0.6)

| Check | atol | rtol |
|---|---:|---:|
| Full-model logits vs oracle | `1e-2` | `5e-3` |
| Production path equivalence / reset | `1e-4` | `1e-4` |
| Chunked (4/8) vs sequential 16 | `5e-4` | `5e-4` |
| Forced scalar vs AVX2 parity | `1e-6` | `1e-5` |

Relative error is reported with denominator `max(|ref|, 1e-6)` (near-zero
logits can therefore show large `max_rel` while remaining within the absolute
tolerance); a second `max_rel` restricted to `|ref| >= 0.01` is recorded.

## 1. Fresh prefills — all 248,320 logits vs oracle

| Tokens | Eval wall | Weights logical bytes | Budget peak B | max abs | worst index | worst ref / got | max rel (`|ref|>=0.01`) |
|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | 15.739 s | 1,193,886,608 | 47,538,070 | `4.530e-06` | 89936 | -2.041124 / -2.041120 | `2.37e-04` |
| 2 | 15.090 s | 1,193,888,288 | 47,775,766 | `2.980e-06` | 77748 | 1.468523 / 1.468520 | `1.54e-04` |
| 4 | 18.268 s | 1,193,891,648 | 48,251,158 | `3.099e-06` | 2235 | 3.563359 / 3.563362 | `1.31e-04` |
| 8 | 18.107 s | 1,193,898,368 | 49,201,942 | `2.861e-06` | 3250 | 5.728000 / 5.728003 | `1.79e-04` |
| 16 | 22.384 s | 1,193,911,808 | 51,103,510 | `3.338e-06` | 46424 | 3.998039 / 3.998035 | `1.60e-04` |

Logical bytes = 1,193,884,928 B tensor storage + one 1,680 B embedding row per
token (tied Q6_K head re-streams `token_embd.weight`; no F32 expansion). Budget
peak grows with chunk activation workspace (16 tokens: 51.1 MB).

## 2. Persistent continuation, determinism, reset

One session evaluated prefixes in chunks `1 + 1 + 2 + 4 + 8 = 16`, checking all
248,320 logits against the oracle after each call: max abs `4.530e-06`,
`2.980e-06`, `3.099e-06`, `2.861e-06`, `3.338e-06` for prefixes 1, 2, 4, 8, 16.
A fresh 1-token session gave the same `4.530e-06` error against the oracle.
Two identical fresh 2-token sessions produced bit-identical logits
(`max_abs_diff = 0.0`). Reset after rollback and re-evaluation of prefix 2 was
bit-identical to the initial prefix-2 logits (`0.0`), and matched the oracle at
`2.980e-06`. Because the continuation crosses all 24 blocks, matching each
prefix validates recurrent-state continuity and all six attention KV caches in
the production session (their values are not exposed through the v0.6 ABI; the
oracle maintains the corresponding explicit states).

## 3. Chunked vs sequential prefill

16-token sequence with `prefill_chunk` 16, 8 and 4:

| Config | Chunks | Wall | vs sequential 16 (max abs) | vs oracle (max abs) |
|---|---:|---:|---:|---:|
| chunk 16 | 1 | 18.785 s | baseline (`3.338e-06` vs oracle) | `3.338e-06` |
| chunk 8 | 2 | 28.693 s | `0.0` | `3.338e-06` |
| chunk 4 | 4 | 57.214 s | `0.0` | `3.338e-06` |

Chunked and sequential paths agree bit-for-bit in this run. Smaller chunks
repeat the 1.19 GB weight pass per chunk: 16 tokens in one pass is ~3× faster
than 4-token chunks.

## 4. Transactional rollback, retry, cancellation

Base committed state: prefix 2 (context length 2, budget current 20,467,787 B =
session persistent state + metadata). Every following failure left context
length, session state, budget current, and caller logits untouched (sentinel
`12345.0` verified at every one of 248,320 positions; stats
`tokens_evaluated = 0`):

| Injected condition | rc | Context after | Budget current after | Notes |
|---|---:|---:|---:|---|
| IO error mode 3, count 1 | -4 (`MMX_E_IO`) | 2 | 20,467,787 B | first weight read; 48.3 ms |
| IO error mode 3, count 200 | -4 | 2 | same | mid-graph tile read; 47.9 ms |
| IO error mode 3, count 1000 | -4 | 2 | same | late-graph tile read; 47.5 ms |
| Truncated read mode 4, count 1 | -5 (`MMX_E_EOF`) | 2 | same | EOF at first read |
| Pre-cancelled flag | -6 (`MMX_E_CANCELLED`) | 2 | same | rejected before mutation |
| Helper thread sets cancel after 0.1 s | -6 | 2 | same | during eval; 137.5 ms |

Retry after all IO faults committed prefix 3 and matched oracle at max abs
`3.815e-06`. After cancels, retry committed prefix 4 and matched oracle at
`3.099e-06`.

## 5. AVX2 vs forced scalar

Runtime dispatch verified: AVX2 available and selected by default for row
kernels and Q6_K; with `MMX_FORCE_SCALAR=1`, both selectors report scalar.
Full-graph 2-token eval:

| Build path | Wall | vs oracle max abs | vs AVX2 max abs |
|---|---:|---:|---:|
| AVX2 | 18.385 s | `2.980e-06` | — |
| Forced scalar | 19.441 s | `2.980e-06` | `0.0` |

The scalar and AVX2 paths produced bit-identical full-graph logits in this run.

**Note on the scalar parity tolerance:** `tests/test_fullgraph_v07.py` was
tightened to the v0.6 forced-scalar bound (`1e-6 / 1e-5`) while this run was in
flight. The recorded JSON shows the earlier `1e-4 / 1e-4` header for that check;
the observed scalar-vs-AVX2 difference was `0.0`, which satisfies the stricter
bound, and all subsequent runs use `1e-6 / 1e-5`.

## Reproduction

```bash
./scripts/v06-safe-run.sh python3 tests/test_fullgraph_v07.py
# or through CTest:
ctest --test-dir build-v06 -R v07-fullgraph-correctness --output-on-failure
```
