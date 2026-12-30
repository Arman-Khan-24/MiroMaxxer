# MicroMaxxer v0.2 development

The v0.1 C++ producer/consumer executable remains intact. It distributes independent synthetic blocks; it is not a transformer runtime. The new C++ TensorReader is synchronous and bounded, suitable for calling from a reserved v0.1 producer slot. Tensor execution has not yet been wired into that scheduler: dependencies between transformer tensors require a graph-aware scheduler first.

Build: `cmake -S . -B build-codex -DCMAKE_BUILD_TYPE=Release && cmake --build build-codex -j2`. Test: `ctest --test-dir build-codex --output-on-failure`.

`build-codex/mmx-gguf-inspect MODEL.gguf` prints JSON descriptors without mapping weights. Python parser supports little-endian GGUF v2/v3, scalar metadata and flat arrays (summarized without retaining tokenizer arrays). Caps: 64 MiB serialized metadata, 1 MiB string, 20,000 tensors, 10,000 keys, 2 million array entries. Unknown tensor formats fail closed. It verifies shape, alignment, overflow-sized dimensions, overlap and file bounds. This validates structure, not whole-file integrity or model semantics. TensorReader uses O_RDONLY, pread, EINTR/short-read handling, RAII descriptors and cooperative cancellation between syscalls. Blocking pread cannot be interrupted by the cancellation flag alone. Callers must keep handles and buffers alive.

Native operations: F32 and Q4_0 scalar decode/matvec. Optional Python adapter calls locally installed ggml scalar decoders for Q4_1/Q6_K and the discovered 9B formats; these are third-party implementations, not MicroMaxxer kernels. Workspace checks precede allocation; streaming output must not be accumulated without a caller budget. No AVX2 optimization until correctness coverage is expanded. Model-wide inference belongs to llama.cpp. mmap is OS demand paging, not MicroMaxxer tensor scheduling or a hard resident-weight budget.

C interface in include/mmx_tensor.h is language-neutral groundwork for a future Blood FFI. No Blood APIs or integration are claimed. Future governor supplies budget; storage supplies reader handles; scheduler owns ordering/cancellation; cache must explicitly account for retained buffers; orchestration owns activation/KV/model lifetimes. Current parser/control prototype uses Python; hot storage/scalar code is C++.

References checked: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md ; local ~/Projects/llama.cpp/ggml/src/ggml-quants.c and ggml/include/ggml.h. Numerical reference library: ~/opt/local-9b/runtime/llama-b13759/libggml-base.so.1.3.0. Reference test currently requires that local library. No external implementation copied wholesale.

## Reproduce the bounded backend probe
First stop any existing model backend explicitly. On this host, with at least 2000 MiB available:

```bash
systemd-run --user --wait --pipe --unit=mmx-v02-probe \
  -p MemoryMax=1536M -p MemorySwapMax=0 -p Nice=10 -p RuntimeMaxSec=200 \
  python "$PWD/scripts/inference-probe.py"
```

This host-specific probe overwrites its inference telemetry files; archive them before another run. It refuses an unrestricted cgroup. It uses the existing 2B file only. No 9B launch path is provided. Real-tensor validation: `python scripts/validate-real-tensors.py`. It reads one complete small tensor and selected rows, never complete model weights.
