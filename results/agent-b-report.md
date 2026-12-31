# Agent B report — block-3 full attention + KV cache

## Scope delivered

Standalone MicroMaxxer-owned execution of Qwen3.5 2B block 3 (the first
full-attention layer) with explicit initial/final separate K/V caches, causal
multi-position updates, transactionality and MemoryBudget accounting. No full
model inference, generation, model modification or downloads.

Files delivered in the main v0.5 working tree (agent worktree baseline remains
at commit `68b3464`; the lead copied sources into the main tree and integrated):

- `include/mmx_attention_v05.h` — public C ABI, trace layout, validation and
  ownership contract.
- `src/attention_v05.cpp` — validated 11-tensor graph, RMSNorm/RoPE, causal GQA,
  sigmoid output gate, SwiGLU FFN, separate K/V cache handling, staging and
  transactional commit.
- `tests/oracle_attention_v05.cpp` — independent double-precision block-3
  oracle reading GGUF rows directly; no engine code or ggml.
- `python/attention_v05.py` — descriptor reader (`blk.3.*` by name) and ctypes
  harness for engine + oracle.
- `tests/test_attention_v05.py` — 8 block-3 tests.
- `results/v05-attention-architecture.md` — verified graph, layouts, formulas,
  tensor inventory, validation and memory semantics.
- `CMakeLists.txt` additions were made by the lead (`src/attention_v05.cpp`,
  oracle target `mmx-oracle-attention-v05`, CTest `v05-attention-correctness`).

## Verified graph summary

Full details in `results/v05-attention-architecture.md`; key points:

- 11 tensors, 29,509,632 bytes total; 7 large Q4_0 matrices, 4 small F32
  vectors; `ffn_down.weight` is Q4_0 (not Q4_1 as in blocks 0–2).
- `attn_q` is a joint 2048→4096 projection with per-head interleaved
  `[query 256, gate 256]`. Split into Q `[P,8,256]` and gate `[P,8,256]`.
- K and V projections are 2048→512 (2 KV heads × 256). Q and K each get
  per-head RMSNorm `q_norm`/`k_norm`; V is unnormalized.
- MRoPE sections `[11,11,10,0]`, `freq_base=1e7`, `dimension_count=64`.
  Equal text t/h/w positions reduce to partial split-half NEOX rotation on
  `(j, j+32)` for `j=0..31` in the first 64 dims of each head at absolute
  position `past_length + i`; dims 64..255 pass through.
- K cache stores post-norm/post-RoPE K; V cache stores unnormalized V; layouts
  are token-major `[N,2,256]` each in separate buffers. GQA uses
  `kv_head = head/4`; score scale `0.0625`; causal limit `past_length+i`;
  softmax subtracts row max.
- Sigmoid gate `sigmoid(gate) * attn_context` before `attn_output` projection;
  residual; post-attention RMSNorm; SwiGLU `silu(ffn_gate)*ffn_up`; Q4_0 FFN
  down; final residual. No metadata clamp on this layer.

## API contract

`mmx_qwen35_attention_run(params, inputs, outputs, trace, budget, stats)`:

- `block_index` must be 3, `n_positions` 1..16 (tests target 1/2/4),
  `workers`/`buffer_count` 1..2, `rms_eps=1e-6f`,
  `rope_freq_base=1e7f`, `rope_dimensions=64`,
  `cache_capacity` 1..262144 and `>= past_length + n_positions`.
- Tensor schema validated by fixed position: exact type, `ne0`, `ne1`, byte
  count, reserved=0 and offset overflow. Unsupported GGUF type returns
  `MMX_E_UNSUPPORTED`; wrong supported schema/type returns `MMX_E_INVALID`.
- Outputs: `block_out [P,2048]`, separate `k_cache`/`v_cache`
  `[cache_capacity,2,256]`, `length_out = past_length + P`. Inputs may alias
  outputs exactly (including in-place KV continuation). Writable destinations
  must be pairwise disjoint; `trace.block_out` may alias `out.block_out`.
- All 22 trace pointers are optional (`scores`/`probabilities`
  `[P,8,past_length+P]`, masked score = `-INFINITY`, masked prob = 0).
- Failure/cancel/budget/IO leaves outputs, length and trace untouched (tests use
  sentinels); commit has no fallible operations after the final cancel poll.
- Budget reservations before allocation: activations, fixed 18,432 B small
  weight cache, KV working/staging `N*512*8`, path metadata; matvec staging
  comes from the shared `MemoryBudget`. Caller-owned input/output/initial
  state/final state/length/trace bytes are reported separately.

## Validation evidence

Release suite:
`python3 tests/test_attention_v05.py build-v05/libmmx-tensor.so build-v05/libmmx-oracle-attention-v05.so`
under `scripts/v05-safe-run.sh`: **8/8 tests pass**.

| Test | Coverage |
|---|---|
| `test_positions_and_past_vs_oracle_all_trace` | `(P,past)` = `(1,0),(2,0),(4,0),(1,1),(2,1),(2,2)`: all 23 trace fields, output, K/V cache prefix, length, stats bytes/counters vs oracle |
| `test_multiposition_sequential_cache_equals_full_run` | P=1 prefill then P=2 continuation from cache matches independent 3-position full oracle; deterministic repeat |
| `test_cache_capacity_tail_untouched` | Capacity > N: tail stays sentinel untouched |
| `test_inplace_cache_and_all_alias` | Exact input/output alias including in-place K/V and block_out; matches oracle |
| `test_trace_block_out_may_alias_output` | `trace.block_out == out.block_out` accepted and matches |
| `test_rejections_leave_outputs_untouched` | Bad index/capacity/RoPE/eps/n_positions, shape/type/unsupported errors, overlapping outputs: error codes and untouched sentinels/length |
| `test_cancel_io_and_budget_are_transactional` | Pre-set cancel, fault-injected IO during projection, tiny budget: outputs/trace/length untouched, budget current=0 |
| `test_determinism_and_stats_trace_accounting` | Bitwise repeatability of output/cache/trace; caller trace byte count, phase sums, IO counters, matvec_calls=7, rows_processed=P*21504 |

Measured maximum absolute deviation vs independent double oracle across all
trace fields + caches (Release): **1.907e-06**. Per-element tolerance:
`atol=3e-5` or `rtol=1e-3` (`atol + rtol*abs(ref)`).

ASan+UBSan Debug build (`-fsanitize=address,undefined`, UBSan `halt_on_error=1`)
passes all 8 tests with zero sanitizer log lines. Release and forced-scalar
(`MMX_FORCE_SCALAR=1`) CTest both pass.

## Benchmark (standalone owned block 3, real GGUF, 2w/2b/1MiB)

From `results/v05-benchmarks.json` (fresh subprocess per sample, warm, 5
repeats; per-call latency, not tokens/s):

| Case | Median wall | RSS median | Managed budget peak |
|---|---:|---:|---:|
| P=4, past=0 | 96.64 ms (min 90.23, max 104.48) | 54,372 KiB | 5,057,627 B |
| P=1, past=4 | 60.76 ms (58.57–67.21) | 54,368 KiB | 4,447,327 B |
| P=4, past=4 | 101.37 ms (89.31–108.50) | 54,476 KiB | 5,074,027 B |
| P=4, past=0, forced scalar | 175.67 ms (3 repeats) | — | — |

At P=4/past=0 the budget peak breaks down as staging 4,194,304 + cache 18,432
+ scheduler_metadata 8,267 + kernel_workspace 1,024 + activations 819,216 +
attention_kv 16,384 = 5,057,627 B; `hidden_io`/`recurrent_conv_state` are 0
for the standalone block. Caller-owned bytes: input 32,768, output 32,768,
initial KV 0, final KV 16,392 (capacity 4 × 512 × 8 + 8 length), trace 0.
Runtime-dispatched AVX2 is ~1.82× faster than forced scalar on this standalone
block/config.

## Notes and limitations

- Lead fixed the Q4_1 source-block byte validation in `src/attention_v05.cpp`
  (`type == 3` uses a 20-byte block) discovered during review; block 3 itself
  uses Q4_0 but validation covers F32/Q4_0/Q4_1 descriptors consistently.
- Target is fixed Qwen3.5 2B block 3; no multimodal positions, packing, cache
  eviction, sliding window, or generic model support.
- `P <= 16` from shared `kMaxPositions`; cache capacity is validated to
  262,144 tokens but only small past/capacity cases were tested and measured.
- Managed budget excludes Python/interpreter/page cache/caller buffers;
  cancellation is cooperative between syscalls; commit itself is not
  interruptible.
- Worktree branch `codex/v05-attention` remains at baseline `68b3464`; no
  separate agent commit was merged.
