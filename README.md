# MicroMaxxer v0.1 — streaming engine prototype

This is the first implementation slice: a bounded-memory, disk-to-compute pipeline.
It tests the core engineering idea before introducing GGUF parsing or a real model.

## What it does

- Reads a regular file sequentially with `pread()` on a dedicated I/O thread.
- Uses a bounded staging ring with one buffer per compute worker plus one I/O-prefetch buffer.
- Runs a configurable number of CPU worker threads.
- Performs a deterministic synthetic signed-8-bit dot-product workload on each block.
- Reports end-to-end throughput, bytes read/processed, elapsed time and a checksum.

**This is not an LLM and its throughput is not tokens/second.** It is a controlled test of the I/O/compute overlap and bounded-buffer scheduler.

## Build on Arch Linux

```bash
sudo pacman -S --needed base-devel cmake
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
```

## Make a test file

The script creates a new file and refuses to overwrite an existing one:

```bash
./scripts/make-test-file.sh "$HOME/.cache/micromaxxer-test-512m.bin" 512
```

This writes 512 MiB to your HDD. Make sure you have enough free disk space.

## Run on the current 4GB laptop

Start with a 4 MiB block, two workers, one compute pass:

```bash
./build/mmx-streambench "$HOME/.cache/micromaxxer-test-512m.bin" 4 2 1
```

Then compare worker counts without changing block size or compute passes:

```bash
./build/mmx-streambench "$HOME/.cache/micromaxxer-test-512m.bin" 4 1 1
./build/mmx-streambench "$HOME/.cache/micromaxxer-test-512m.bin" 4 2 1
```

Try more compute work to see when CPU execution becomes the bottleneck:

```bash
./build/mmx-streambench "$HOME/.cache/micromaxxer-test-512m.bin" 4 2 4
```

On this machine, keep the buffers small initially. With two workers, three 4 MiB buffers consume 12 MiB of payload memory, excluding executable/runtime overhead. Do not start with 64 or 128 MiB blocks while desktop applications are open.

## What this prototype does not do yet

- No GGUF parser or tensor-aware scheduling.
- No real quantization decoder or matrix multiplication kernel.
- No model routing, MoE expert cache, KV cache or tokenizer.
- No GPU backend.
- No Blood control plane yet.

## Architecture decision

Keep the hot data path in a small native core first. Blood is intended to become the runtime/control plane (hardware governor, scheduler, memory policy, telemetry and APIs), with a narrow native FFI boundary to the measured kernels. Blood is early pre-alpha, so keep that boundary replaceable and don't make the core dependent on unstable language APIs before the streaming prototype is measured.

Official references:
- Blood: https://github.com/anomalyco/blood
- Blood FFI guide: https://github.com/anomalyco/blood/blob/dev/docs/guide/ffi.md
- GGUF format reference: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

## Reproducible input
The helper requires Python 3.9+ and writes deterministic pseudorandom bytes in 1 MiB chunks (default seed 20261230; optional third argument). It uses exclusive creation, refuses existing paths, writes exactly the requested integer MiB size, and fsyncs before returning. It verifies size, over 99% nonzero bytes, both signed-byte polarities, and prints SHA256. This is synthetic input, not model weights.

Fresh audited build: `cmake -S . -B build-codex -DCMAKE_BUILD_TYPE=Release`, then `cmake --build build-codex -j2`. See results/benchmark-report.md for measurements and limitations.

## v0.2 experimental components
See DEVELOPMENT.md and results/v0.2-report.md. `build-codex/mmx-gguf-inspect MODEL.gguf` performs bounded metadata inspection. `libmmx-tensor.so` provides read-only bounded tensor reads, F32/Q4_0 scalar operations and a C ABI. `python/tensor_reader.py` provides an optional adapter to existing ggml decoders. These additions do not implement a full transformer or replace the original streaming scheduler. The earlier “does not do yet” list describes v0.1; GGUF descriptors and limited tensor operations now exist, but full inference remains external.

## v0.3 unified adaptive tensor streaming
`libmmx-tensor.so` now also provides bounded tensor tile streaming with async `pread` prefetch, double buffering, leases/backpressure, cancellation, explicit `MemoryBudget` accounting and native incremental F32/Q4_0 streamed matvec over a selected row/byte range. Unsupported tensor formats fail closed and are never routed to ggml. No full inference, GPU backend or Blood dependency is implemented; the v0.1 `mmx-streambench` and v0.2 reader/decode APIs remain intact.

Build and test:

```bash
cmake -S . -B build-codex -DCMAKE_BUILD_TYPE=Release
cmake --build build-codex -j2
ctest --test-dir build-codex --output-on-failure
```

Interfaces: `include/mmx_tensor.h` (preserved v0.2 C ABI plus v0.3 C ABI) and `include/mmx_engine.hpp` (C++ interfaces). Tests: `tests/test_v02.py`, `tests/test_v03.py`. Benchmark (real 2B Q4_0 tensor; no llama.cpp inference): `python3 scripts/run_v03_bench.py`. See `results/v03-design.md`, `results/v03-report.md`, `results/v03-benchmarks.json`, `results/v03-memory-report.json` and `results/v03-tests.log`.

## v0.4 first native Qwen3.5 model block

`libmmx-tensor.so` now executes one complete real Qwen3.5 2B block — block 0,
a linear-attention gated delta net followed by a SwiGLU FFN — through
MicroMaxxer-owned GGUF descriptor handling, `TileStream`, `MemoryBudget`,
native F32/Q4_0/Q4_1 kernels and a C++ block runtime. It reads the 14 real
`blk.0.*` tensors (33,968,768 bytes total) from the existing local GGUF, runs
`P = 4` deterministic positions with explicit nonzero initial conv and
recurrent state, and returns `block_out` activations plus both final states.
Optional trace buffers expose every intermediate for validation.

This is **one block**, not token generation or full-model inference; its timing
is never a tokens/s claim. Block 3 would be the first full-attention block and
is outside v0.4. Unsupported tensor formats fail closed with
`MMX_E_UNSUPPORTED`; llama.cpp/ggml are architecture references only and are
never called by the engine or benchmark. The v0.1 `mmx-streambench`, v0.2
reader/decode APIs and v0.3 stream/API remain intact.

What was added:

- Native Q4_1 (`q*d + m`) decode/row kernel and a multi-position streamed
  matvec batch (`mmx_stream_matvec_batch`) for F32/Q4_0/Q4_1 with 1–2 workers
  and 1–2 staging buffers.
- Native RMSNorm, causal depthwise conv + state update, per-head L2 norm,
  gated delta net recurrence, gated RMSNorm, SwiGLU and residual operators.
- v0.4 C ABI (`mmx_qwen35_block_run`, block descriptors/params/inputs/outputs/
  trace/stats) and C++ interfaces; legacy v0.2/v0.3 signatures unchanged.
- 9-category `MemoryBudget` (the five v0.3 categories plus activations,
  recurrent/conv state, attention/KV and hidden I/O), with caller-owned vs
  runtime-owned bytes reported separately and all-or-nothing output/state commit.
- Independent double-precision test oracle (`tests/oracle_v04.cpp`), 15 v0.4
  tests (`tests/test_v04.py`), benchmark/memory harness
  (`scripts/run_v04_bench.py`) and architecture/report artifacts.

Build and test:

```bash
cmake -S . -B build-codex -DCMAKE_BUILD_TYPE=Release
cmake --build build-codex -j2
ctest --test-dir build-codex --output-on-failure
# Benchmark one real block-0 execution across tiles/workers/buffers/cache modes:
python3 scripts/run_v04_bench.py
```

See `results/v04-architecture.md` for the verified graph, layouts, state
formulas and tensor inventory; `results/v04-report.md` for validation, measured
tolerances, benchmarks, memory/process telemetry and caveats; and
`results/v04-benchmarks.json`, `results/v04-memory-report.json`,
`results/v04-tests.log` for raw evidence.
