# v0.5 parallel contract

Baseline: snapshot of the existing user-provided v0.4 working tree. Preserve all earlier APIs, tests, reports and model files. No inference, downloads, model writes, sudo installs or 9B execution.

## Ownership
A owns src/block.cpp (minimal generalization), new src/recurrent_v05.cpp, include/mmx_recurrent_v05.h, tests/oracle_recurrent_v05.cpp, tests/test_recurrent_v05.py, python/recurrent_v05.py, results/agent-a-report.md. Existing v04 entry point must still reject nonzero index; expose a new recurrent entry point for 0/1/2. New multi-block API must commit all three states/output only after success. Agent A may generalize tests/oracle_v04.cpp with a new symbol while preserving old symbol.
B owns new src/attention_v05.cpp, include/mmx_attention_v05.h, tests/oracle_attention_v05.cpp, tests/test_attention_v05.py, python/attention_v05.py, results/agent-b-report.md and results/v05-attention-architecture.md. Reuse existing batch matvec and MemoryBudget. No edits to block.cpp or kernels.cpp.
C owns src/kernels.cpp (small dispatch hook), new src/kernels_avx2.cpp, include/mmx_kernels_v05.hpp, tests/test_kernels_v05.py, scripts/bench_kernels_v05.py, results/agent-c-report.md. Do not edit graph operators. Keep scalar fallback and force-scalar control for reference comparisons; no global mandatory AVX2 flags. Preserve legacy behavior and numerical tolerances.
Lead owns existing public headers, CMakeLists.txt, README, DEVELOPMENT, final integration API/tests/benchmarks/reports. Agents must provide requested CMake lines in their reports, not edit CMake. New headers include existing mmx_tensor.h/mmx_engine.hpp rather than independently editing shared headers. Agent A may add a forward declaration of its new C++ generalized function in its own header.

## Shared semantics
Use existing nine MemoryBudget categories and MMX_E_* codes. Existing mmx_tensor_desc field layout, batch params, stats and opaque budget objects remain unchanged. All runtime allocation requires budget reservation before allocation; caller-owned buffers reported separately. All states are explicit caller-owned inputs/outputs, no globals. New entry points catch exceptions. Failure/cancel must leave externally committed outputs/states untouched. Fixed target qwen35 2B, P=1/2/4 first; no unsupported-model generalization.
B exposes a standalone block-3 API with explicit initial/final separate K/V, cache capacity, past length, cancellation and stats. A exposes standalone recurrent index 0..2 plus a three-block chain. Lead connects chain output to block3 and stages all final states for whole-pipeline transactionality. Read real tensor descriptors by names in Python harness; native APIs validate shapes/types/bytes/indices. Never trust guessed block3 graph; inspect local llama.cpp.

## Execution gate
Agents may develop/read in parallel ONLY. Do not compile, run real-model tests, sanitizers, or benchmarks until the lead grants a serial execution slot. No full model processes. Lead runs integrated builds with -j2 or -j1, checks MemAvailable >=1 GiB and active backends before heavy work, uses systemd user MemoryMax and MemorySwapMax=0. Agents request a test slot with exact command or let lead execute. Keep numerical oracle independent of engine; no ggml in execution path. Reports distinguish unexecuted tests from verified results.

Commit only owned changes in your assigned worktree, report commit hash and integration instructions. You are not alone in this codebase; never revert other work. Coordinate interface needs through lead.
