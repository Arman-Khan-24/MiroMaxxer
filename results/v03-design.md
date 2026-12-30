# MicroMaxxer v0.3 design — unified adaptive tensor streaming

Date: 2026-12-30
Scope: integrate the v0.1 bounded disk-streaming scheduler with the v0.2 GGUF TensorReader and scalar kernels. Engineering milestone, not full inference.

## 1. Audited baseline

### v0.1 synthetic pipeline (`src/main.cpp`)
- `mmx-streambench <file> [block_mib] [workers] [passes]`
- One producer thread performs `pread_fully()` into slots; each slot is a fixed `block_mib` buffer.
- Slot count = `workers + 1`. `Shared` holds a mutex, condition variable, slot states (`Empty/Reading/Ready/Processing`), a ready FIFO, producer-done/failed flags, counters and checksum.
- Workers consume slots in FIFO order, run synthetic signed-8-bit dot product, `posix_fadvise(DONTNEED)` after each block, then return the slot to `Empty`.
- Payload memory is bounded by `block_mib * (workers + 1)`, capped at 256 MiB. Thread-startup failure paths were repaired in v0.1; tests absent in v0.1.
- No tensor metadata, no GGUF awareness, no row semantics, no cancellation API, no telemetry for I/O vs compute.

### v0.2 TensorReader and C ABI (`src/tensor.cpp`, `include/mmx_tensor.h`)
- `Reader { fd, size, budget, atomic cancel }`, RAII fd close.
- `mmx_reader_open(path, budget)`: budget 1 B..16 MiB, regular file required.
- `mmx_reader_read(off, out, n)`: single bounded pread loop; EINTR retried; short reads looped; EOF/error -> exception -> `-1`. Cancellation checked between preads.
- `mmx_reader_stream(off, n, callback, user)`: internal `std::vector<uint8_t>` of min(budget, n); calls callback per chunk; `posix_fadvise(DONTNEED)` after each chunk; callback must not retain buffer.
- `mmx_decode(type, in, out, n)`: F32 copy; Q4_0 scalar decode (18-byte blocks, fp16 scale + 16 nibble bytes). Other formats deliberately unsupported natively.
- `mmx_matvec(reader, off, type, cols, rows, x, y)`: synchronous row-by-row; allocates encoded row + decoded row (`encoded + cols*4`) internally; reads each row, decodes, double-accumulates dot product; caller owns x/y. Only F32/Q4_0.
- `mmx_reader_cancel` is cooperative; a blocked `pread` is not interrupted.
- Errors collapse to `-1`; budget bounds reader workspace but not caller-owned outputs.

### Python side (`python/mmx_gguf.py`, `python/tensor_reader.py`)
- `GGUF` bounded parser: little-endian v2/v3 only; caps metadata (64 MiB serialized, 1 MiB string, 20k tensors, 10k keys, 2M array entries), validates alignment/shape/overlap/truncation, records `absolute = data_offset + offset`, `bytes`, `dims`, `type`. Unknown types fail closed.
- `TensorReader` wraps the C ABI; `GGMLDecoder` is an explicitly third-party ctypes adapter for ggml scalar dequantizers (Q4_1/Q6_K/etc.), never used for MicroMaxxer-owned kernels.

### Existing tests (`tests/test_v02.py`)
- Parser accepts valid GGUF, rejects bad magic/truncation/version/count.
- Reader bounds/cancel, Q4_0 decode exact match against local ggml `dequantize_row_q4_0`, F32/Q4_0 matvec known answers.
- Real-tensor validation script (`scripts/validate-real-tensors.py`) checks one 2.25 MiB Q4_0 tensor chunked through the reader and one row against ggml.

## 2. Integration gaps

1. No tensor-aware streaming scheduler: v0.1 streams opaque file blocks, v0.2 reads synchronous rows directly; neither joins metadata -> tile plan -> kernel.
2. `mmx_matvec` must read one full row and decode it into a separate float buffer. It cannot process a tile stream, split a row across chunks, or overlap I/O with compute.
3. No cancellation surface on the v0.1 scheduler; v0.2 cancel only flags between reads.
4. No double-buffered prefetch with backpressure for tensor tiles; no ownership tokens preventing use-after-release.
5. No explicit memory budget across categories; no telemetry for compute vs I/O wait vs pread time, occupancy, or managed bytes.
6. Error codes are coarse (`-1`), hard to fault-test.
7. No automated tests for shutdown, fault injection, worker failure, budget rejection, or deterministic ordering across concurrency configs.

## 3. v0.3 architecture

Keep `src/main.cpp` (v0.1) and existing `src/tensor.cpp` exports unchanged. Add a native streaming engine layer and high-level matvec executor, all MicroMaxxer-owned:

```
GGUF descriptor (Python parser / caller)
        |  tensor_offset, tensor_bytes, type, cols, rows
        v
mmx_stream_matvec()  -- validates range, splits rows across 1-2 workers
        |
        +--> worker 0..W-1: TileStream (own fd via O_RDONLY|O_CLOEXEC, RAII)
        |        producer thread: pread_fully into free staging slot (short-read/EINTR/EOF/EIO,
        |        cancel-aware, fault-injectable in tests) -> publish Ready with token
        |        consumer (worker thread): next() waits for in-order tile, gets lease,
        |              kernel.feed(tile.data, tile.size) directly (no payload copy),
        |              release(token) -> slot Free (backpressure when both occupied)
        v
   names::RowKernel (F32, Q4_0) — consumes bytes incrementally, carries partial block,
   accumulates dot in double, writes y[row] at row completion
```

### Public interfaces

- `include/mmx_engine.hpp` — C++ classes: `MemoryBudget`, `TileStream`, `RowKernel` factory, `run_stream_matvec`; C ABI identical to below.
- `include/mmx_tensor.h` — preserved v0.2 C ABI plus v0.3 C ABI: budget (`mmx_budget_create/destroy/reserve/release/get_stats`), tile stream (`mmx_stream_open/next/release/cancel/close/get_stats`), unified executor (`mmx_stream_matvec`), kernel capability query (`mmx_kernel_supported/row_bytes`), and test-only fault hooks (`mmx_fault_*`).
- Error codes: `MMX_OK=0`; negative `MMX_E_INVALID, MMX_E_RANGE, MMX_E_BUDGET, MMX_E_IO, MMX_E_EOF, MMX_E_CANCELLED, MMX_E_BAD_LEASE, MMX_E_THREAD, MMX_E_UNSUPPORTED, MMX_E_SHORT, MMX_E_BUSY`.

### Tile stream semantics

- Inputs: file path, `tensor_offset`, `tensor_bytes` (validated against file size), requested tensor byte range `{offset, length}` (validated inside tensor), `tile_size > 0`, `buffer_count ∈ {1,2}`, shared `MemoryBudget`.
- Total tiles = `ceil(length / tile_size)`; tile i covers `[offset + i*tile_size, min(...))` in deterministic order.
- Slots: `{state Free|Reading|Ready|Held, offset, length, tile_index, token}`; each tile gets monotonically increasing `token`.
- Producer: waits until a slot is Free; marks Reading (occupancy++); preads tile into slot; marks Ready with token. When all slots are occupied it blocks -> backpressure. Errors mark the stream failed with the exact negative code and wake all waiters.
- Consumer: `next()` returns `MMX_E_BUSY` while a lease is held; otherwise waits for the slot whose `tile_index == next_index`; returns tile view (payload pointer valid only until `release`). End returns `1`. `release(token)` validates held state and token, transitions slot Free, increments `next_index`, wakes producer. Wrong/double/stale token -> `MMX_E_BAD_LEASE`. No access before Ready publication; no access after release (token invalid, buffer reusable).
- `cancel()` sets atomic flag, notifies; pread loop and injected-delay path check it between syscalls; `next()` returns `MMX_E_CANCELLED`; `close()` cancels, joins producer, closes fd, releases budget, returns first stream error or 0. `close()` with an active lease returns `MMX_E_BUSY` and frees nothing.
- Bounds validation is overflow-safe and rejects zero-length ranges, zero tile size, buffer counts outside 1..2, ranges outside tensor/file, non-regular files, budget shortfall.

### Kernel ownership and streaming

- `RowKernel::feed(data,len)` consumes each tile's bytes in order; only a carry buffer (max 18 bytes Q4_0 / 4 bytes F32) lives across calls. No full row decode buffer, no payload copy, no whole-tensor allocation.
- Q4_0 kernel decodes each 18-byte block using the same scalar arithmetic as v0.2 `mmx_decode`; F32 reads little-endian floats via memcpy. Dot products accumulate in double per row; row finalized when its bytes complete, so rows may span arbitrary tile boundaries.
- Registry (`KernelDescriptor`) lists `{type, name, block_elements, type_size, native}`; only type 0 (F32) and 2 (Q4_0) are native. Unknown/unsupported types return `MMX_E_UNSUPPORTED` (never routed to ggml). Descriptor table leaves future Q4_K/Q6_K/etc. entries for later implementation; ggml is only imported by tests as numerical reference.
- `mmx_stream_matvec()`: requires `tensor_bytes == rows * row_bytes`, range aligned to whole rows, splits selected rows into contiguous deterministic worker chunks, runs each chunk with its own `TileStream` + kernel, cancels all workers on any failure, returns aggregated stats. Unsupported formats rejected before any I/O.

### Memory governance

- `MemoryBudget` is an explicit, thread-safe accountant with 5 categories: `STAGING`, `READER_WORKSPACE`, `CACHE`, `SCHEDULER_METADATA`, `KERNEL_WORKSPACE`, each with a configured limit plus a global `total_limit`. Reserve fails atomically with `MMX_E_BUDGET` and increments `rejected_reservations`; stats report current and peak per category.
- v0.3 reservations: staging = `buffer_count * tile_size` per worker stream; scheduler metadata = 4096 B fixed estimate per stream; kernel workspace = 512 B per worker (carry + state). Reader workspace = 0 (pread writes straight into staging; no temp buffer). Cache = 0 (no weight cache in v0.3; category remains for future cache). Caller-owned `x`/`y` and Python objects are outside the budget and reported separately.
- Managed memory is never claimed to bound total process RSS: tests/benchmarks measure `/proc/self/io` read_bytes, `/proc/<pid>/status` VmHWM/RSS, system MemAvailable samples, and cgroup `memory.peak` where available, and report both.

### Testing and third-party boundary

- `tests/test_v03.py`: C ABI tests via ctypes. Clearly separates `MicroMaxxer-owned` tests (parser, stream lifecycle, kernels, C ABI, budget, faults) from `Third-party reference` checks (local ggml `dequantize_row_*` used only as oracle).
- Fault injection hooks (process-global atomics): I/O modes `SHORT_READS`, `EINTR`, `EIO`, `EOF`, `DELAY_MS` with a count and delay; thread-start failure count for producer vs executor worker. Hooks are reset by tests between cases; never used by production paths.
- ASan/UBSan build run alongside Release; original v0.1/v0.2 tests preserved.

### Benchmark design (Phase 6)

- Real Q4_0 tensor `blk.0.attn_qkv.weight` [2048 cols × 6144 rows, 7,077,888 bytes] from the existing 2B GGUF, full tensor range through `mmx_stream_matvec`.
- Matrix: workers {1,2} × buffers {1,2} × tile {64 KiB, 256 KiB, 1 MiB} × cache condition {warm, cold-ish via advisory `posix_fadvise(DONTNEED)`}, 5 repeats each.
- Each run measured in a fresh subprocess: wall, `compute_ns` (kernel feed time), `io_wait_ns` (consumer blocked on tile), `io_ns` (producer pread time), tiles, bytes, peak occupied staging slots/bytes, managed budget peaks, `read_bytes` delta from `/proc/self/io`, peak RSS via `ru_maxrss`, minimum MemAvailable sampled by parent, cgroup peak when run under a memory-limited systemd user scope.
- Report median and [min,max]; no claim of true cold cache from advisory DONTNEED; no privileged cache-drop commands; no llama.cpp inference in benchmarks.

## 4. Non-goals / preserved limits

- No GPU backend, no Blood dependency, no model downloads or modification, no 9B execution, no full inference claim, no llama.cpp execution engine for MicroMaxxer operations.
- v0.1 `mmx-streambench` behavior and v0.2 `mmx_reader_*`/`mmx_decode`/`mmx_matvec` semantics unchanged.
- `mmx_matvec` still exists as the simple synchronous API; streaming callers use `mmx_stream_matvec`.
