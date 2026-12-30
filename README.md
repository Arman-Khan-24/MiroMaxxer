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
