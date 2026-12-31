# Agent A report — multi-block recurrent executor (blocks 0–2)

## Scope delivered

Generalized the v0.4 block-0 executor so it executes real Qwen3.5 2B recurrent
blocks 0, 1 and 2, plus a transactional three-block chain. No full-model
inference, token generation, model modification or downloads are involved.

Files delivered in the main v0.5 working tree (the agent worktree baseline
remains at commit `68b3464`; the lead copied the agent sources into the main
tree and finished integration there):

- `include/mmx_recurrent_v05.h` — public C ABI for standalone recurrent blocks
  and the chain.
- `src/block.cpp` — generalized executor: dynamic 14-tensor descriptor schema
  read from the caller, payload determined by `block_index`; original v0.4
  `mmx_qwen35_block_run` keeps block-0-only behavior and rejects `block_index != 0`.
- `src/recurrent_v05.cpp` — `mmx_qwen35_recurrent_run` (accepts index 0–2) and
  `mmx_qwen35_recurrent_chain_run` (blocks 0 → 1 → 2 with independent states).
- `tests/oracle_recurrent_v05.cpp` — wrapper exposing the v0.4 independent
  double-precision oracle for any recurrent block descriptor set.
- `python/recurrent_v05.py` — ctypes harness and GGUF descriptor helper.
- `tests/test_recurrent_v05.py` — 8 Agent A tests.
- `CMakeLists.txt` additions were made by the lead (new sources, oracle library
  `mmx-oracle-recurrent-v05`, CTest entry `v05-recurrent-correctness`).

## API and execution contract

`mmx_qwen35_recurrent_run(params, inputs, outputs, trace, budget, stats)`:
same v0.4 layouts (`mmx_qwen35_block_params`, 14 ordered tensor descriptors for
`blk.<i>.*`), accepts `block_index` 0, 1 or 2; `P = 1..16`; tensor shapes,
types, byte counts, offsets, alignment and writable-buffer overlap are validated
before reads or allocation. Outputs, optional trace and states commit only after
the final cancel poll; any validation/cancel/IO/budget failure leaves caller
outputs untouched. Legacy `mmx_qwen35_block_run` still requires index 0.

`mmx_qwen35_recurrent_chain_run`:
- `blocks[0..2]` must have `block_index == i` and equal `n_positions`.
- Each block has its own explicit optional initial conv/recurrent state; `NULL`
  means zero state. Each block writes its own final conv `[3,6144]` and
  recurrent `[16,128,128]` state; states never alias across blocks.
- Hidden loop is sequential `x → block 0 → block 1 → block 2 → block_out`.
- Runtime stages hidden ping-pong (`2 × P × 2048 × 4`) and final states
  (`3 × (3*6144 + 16*128*128) × 4`) as runtime-owned buffers reserved in
  `kHiddenIo` and `kRecurrentConvState` (3,366,912 B state staging at P=4).
  Each nested block reserves its own working state/activations/cache from the
  same shared nine-category budget.
- All seven outputs (`block_out`, six state buffers) are committed together
  only after all three blocks succeed and a final cancel poll. No chain trace.
- Top-level caller-owned fields report input/output/final state bytes; nested
  block stats remain available per block. Stats are diagnostic on failure.

Block 0–2 weight metadata from the local GGUF (same 14 tensor names per block,
`blk.<i>.` prefix stripped): 33,968,768 bytes per block; `ffn_down.weight` is
Q4_1 for blocks 0/1/2, other large matrices Q4_0, small vectors F32. Conv layout
remains `weight[c*4+k]`, state `[3,6144]`; recurrent layout remains
`index(h,j,i)=h*16384+j*128+i`, `M[j][i]=S[i][j]`.

## Validation evidence

Release suite: `python3 tests/test_recurrent_v05.py build-v05/libmmx-tensor.so build-v05/libmmx-oracle-recurrent-v05.so`
(under `scripts/v05-safe-run.sh`): **8/8 tests pass**.

| Test | Coverage |
|---|---|
| `test_blocks_0_1_2_standalone_vs_oracle` | Each block index 0/1/2 standalone, P=4/nonzero explicit states, all intermediates + final state vs independent double oracle |
| `test_zero_state_oracle_parity` | NULL initial states = zero; block 0 intermediates/output vs oracle |
| `test_chain_matches_sequential_oracle` | Chain 0→1→2 vs sequential independent double oracle, P=1/2/4, nonzero initial states, final hidden and all six states |
| `test_chain_equals_standalone_blocks` | Chain output/state bitwise/close equality with separately invoked owned blocks |
| `test_legacy_api_rejects_nonzero_and_matches_block0` | `mmx_qwen35_block_run` rejects index 1/2 and matches index 0 |
| `test_invalid_index_and_chain_validation` | Index >2, mismatched positions/index, bad descriptors and overlapping outputs rejected before writes |
| `test_chain_failure_is_transactional` | Faulted later block leaves all seven caller outputs untouched; completed-block count correct |
| `test_chain_cancel_and_budget_are_transactional` | Cancel flag and tiny budget leave outputs untouched, budget reservation count returns to zero |

Direct oracle deviations measured in the main tree (P=2, nonzero initial
states, all intermediates via trace): block 0/1/2 `block_out` max abs
2.384e-07, conv state max abs 4.768e-07, recurrent state max abs ≤5.960e-08,
all trace buffers max abs ≤9.537e-07. Test tolerances are
`atol=3e-5, rtol=1e-3` per element (`atol + rtol*abs(ref)`), matching the v0.4
method and appropriate for near-zero state elements.

ASan+UBSan (`build-asan`) runs the same 8 tests and passes with zero sanitizer
log lines (`results/v05-tests.log`). Release CTest and forced-scalar
(`MMX_FORCE_SCALAR=1`) CTest both pass.

## Benchmarks (owned chain, P=4 warm, real GGUF, 2w/2b/1MiB)

From `results/v05-benchmarks.json` (fresh subprocess per sample, 5 repeats):

- Chain P=4 warm: median **370.84 ms** (min 341.56, max 449.69), process RSS
  median 61,944 KiB, managed budget peak 9,758,923 B:
  `staging 4,194,304 + cache 115,328 + scheduler_metadata 8,267 +
  kernel_workspace 1,024 + activations 885,248 + recurrent_conv_state
  4,489,216 + hidden_io 65,536`.
- Chain P=2 warm: 275.36 ms; P=1 warm: 245.60 ms.
- Forced scalar (`MMX_FORCE_SCALAR=1`), P=4 warm, 3 repeats: median
  **627.68 ms** (so the runtime-dispatched AVX2 path is ~1.69× faster on the
  same chain API/config).
- These are fixed-position per-call latencies for three blocks, not tokens/s
  and not full-model inference. Weight reads in warm mode come from page cache.

## Notes and limitations

- Target is fixed Qwen3.5 2B blocks 0–2; no generic model support or MoE.
- Chain hidden/state staging increases the `kRecurrentConvState` category peak
  to 7,856,128 B when used inside the integrated pipeline (pipeline stage +
  chain stage + one working block).
- Cancellation is cooperative between syscalls; commit is not interruptible.
- Managed budget does not bound Python/interpreter/page-cache/caller buffers.
- The lead fixed `python/recurrent_v05.py`'s `run_oracle` trace/`block_out`
  field overwrite and tightened the test tolerance helper to per-element
  `atol + rtol*abs(ref)` (near-zero states otherwise fail a pure max-rel
  check); the native implementation was unchanged by those harness fixes.
