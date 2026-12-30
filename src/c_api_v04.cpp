// MicroMaxxer v0.4 C ABI wrappers (thin, exception-safe, MicroMaxxer-owned).
#include "mmx_engine.hpp"

#include <new>

using mmx::MemoryBudget;

extern "C" {

int mmx_stream_matvec_batch(const char* path, uint64_t tensor_offset, uint64_t tensor_bytes,
                            void* budget, const mmx_stream_batch_params* params,
                            mmx_exec_stats* out_stats) {
    if (out_stats) *out_stats = mmx_exec_stats{};
    if (!path || !budget || !params) {
        if (out_stats) out_stats->error = MMX_E_INVALID;
        return MMX_E_INVALID;
    }
    try {
        return mmx::run_stream_matvec_batch(std::string(path), tensor_offset, tensor_bytes,
                                            *params, *static_cast<MemoryBudget*>(budget),
                                            out_stats);
    } catch (const std::bad_alloc&) {
        if (out_stats) {
            *out_stats = mmx_exec_stats{};
            out_stats->error = MMX_E_BUDGET;
        }
        return MMX_E_BUDGET;
    } catch (...) {
        if (out_stats) {
            *out_stats = mmx_exec_stats{};
            out_stats->error = MMX_E_INVALID;
        }
        return MMX_E_INVALID;
    }
}

int mmx_qwen35_block_run(const mmx_qwen35_block_params* params,
                         const mmx_qwen35_inputs* inputs,
                         const mmx_qwen35_outputs* outputs,
                         const mmx_qwen35_trace* trace,
                         void* budget,
                         mmx_qwen35_block_stats* out_stats) {
    if (out_stats) *out_stats = mmx_qwen35_block_stats{};
    if (!params || !inputs || !outputs || !budget) {
        if (out_stats) out_stats->error = MMX_E_INVALID;
        return MMX_E_INVALID;
    }
    try {
        return mmx::run_qwen35_block(*params, *inputs, *outputs, trace,
                                     *static_cast<MemoryBudget*>(budget), out_stats);
    } catch (const std::bad_alloc&) {
        if (out_stats) {
            *out_stats = mmx_qwen35_block_stats{};
            out_stats->error = MMX_E_BUDGET;
        }
        return MMX_E_BUDGET;
    } catch (...) {
        if (out_stats) {
            *out_stats = mmx_qwen35_block_stats{};
            out_stats->error = MMX_E_INVALID;
        }
        return MMX_E_INVALID;
    }
}

} // extern "C"
