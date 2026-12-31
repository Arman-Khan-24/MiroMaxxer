// Native recurrent C ABI and transactional block 0 -> 1 -> 2 orchestration.
#include "mmx_recurrent_v05.h"
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace {
constexpr uint64_t kConv = 18432;
constexpr uint64_t kRec = 262144;
constexpr uint64_t kState = kConv + kRec;

// Validate output ranges before any computation. Input/output aliasing is safe
// because every input is consumed before the first external output write.
bool disjoint_outputs(const mmx_recurrent_chain_outputs& out, uint64_t hidden) {
    const float* ptrs[7] = {out.block_out, out.conv_state_out[0], out.rec_state_out[0],
        out.conv_state_out[1], out.rec_state_out[1], out.conv_state_out[2], out.rec_state_out[2]};
    const uint64_t sizes[7] = {hidden * 4, kConv * 4, kRec * 4, kConv * 4,
        kRec * 4, kConv * 4, kRec * 4};
    uintptr_t starts[7]{}, ends[7]{};
    for (int i = 0; i < 7; ++i) {
        starts[i] = reinterpret_cast<uintptr_t>(ptrs[i]);
        if (!ptrs[i] || starts[i] % alignof(float) ||
            starts[i] > std::numeric_limits<uintptr_t>::max() - sizes[i]) return false;
        ends[i] = starts[i] + sizes[i];
        for (int j = 0; j < i; ++j) {
            if (starts[i] < ends[j] && starts[j] < ends[i]) return false;
        }
    }
    return true;
}
bool cancelled(const mmx_recurrent_chain_params& p) {
    for (const auto& b : p.blocks) {
        if (mmx::cancel_requested(b.cancel_flag)) return true;
    }
    return false;
}
} // namespace

extern "C" int mmx_qwen35_recurrent_run(const mmx_qwen35_block_params* params,
    const mmx_qwen35_inputs* inputs, const mmx_qwen35_outputs* outputs,
    const mmx_qwen35_trace* trace, void* budget, mmx_qwen35_block_stats* stats) {
    if (stats) *stats = mmx_qwen35_block_stats{};
    int rc = MMX_E_INVALID;
    if (params && inputs && outputs && budget) {
        try {
            return mmx::run_qwen35_recurrent(*params, *inputs, *outputs, trace,
                *static_cast<mmx::MemoryBudget*>(budget), stats);
        } catch (const std::bad_alloc&) {
            rc = MMX_E_BUDGET;
        } catch (...) {
            rc = MMX_E_INVALID;
        }
    }
    if (stats) stats->error = rc;
    return rc;
}

extern "C" int mmx_qwen35_recurrent_chain_run(const mmx_recurrent_chain_params* params,
    const mmx_recurrent_chain_inputs* inputs, const mmx_recurrent_chain_outputs* outputs,
    void* opaque_budget, mmx_recurrent_chain_stats* stats) {
    mmx_recurrent_chain_stats st{};
    if (stats) *stats = st;
    const uint64_t start = mmx::now_ns();
    auto* budget = static_cast<mmx::MemoryBudget*>(opaque_budget);
    uint64_t rejected_before = 0;
    auto finish = [&](int rc) {
        st.error = rc;
        st.wall_ns = mmx::now_ns() - start;
        if (stats) *stats = st;
        return rc;
    };
    if (!params || !inputs || !outputs || !budget) return finish(MMX_E_INVALID);
    try {
        rejected_before = budget->stats_v04().rejected_reservations;
        auto snapshot = [&]() {
            const auto bs = budget->stats_v04();
            st.runtime_total_peak_bytes = bs.total_peak;
            st.runtime_budget_rejected = bs.rejected_reservations - rejected_before;
        };
        // Validate every block before any reads, allocations or cancel polling.
        for (uint32_t i = 0; i < 3; ++i) {
            const auto& b = params->blocks[i];
            if (b.block_index != i || b.n_positions != params->blocks[0].n_positions)
                return finish(MMX_E_INVALID);
            const int rc = mmx::validate_qwen35_recurrent(b);
            if (rc != MMX_OK) return finish(rc);
        }
        const uint64_t hidden = params->blocks[0].n_positions * uint64_t{2048};
        if (!inputs->x || !disjoint_outputs(*outputs, hidden)) return finish(MMX_E_INVALID);
        if (cancelled(*params)) return finish(MMX_E_CANCELLED);
        st.caller_owned_input_bytes = hidden * 4;
        st.caller_owned_output_bytes = hidden * 4;
        st.caller_owned_final_state_bytes = 3 * kState * 4;
        for (int i = 0; i < 3; ++i) {
            st.caller_owned_initial_state_bytes +=
                (inputs->conv_state_init[i] ? kConv * 4 : 0) +
                (inputs->rec_state_init[i] ? kRec * 4 : 0);
        }
        mmx::BudgetHold hidden_hold, state_hold;
        int rc = hidden_hold.acquire(budget, mmx::kHiddenIo, 2 * hidden * 4);
        if (rc != MMX_OK) { snapshot(); return finish(rc); }
        rc = state_hold.acquire(budget, mmx::kRecurrentConvState, 3 * kState * 4);
        if (rc != MMX_OK) { snapshot(); return finish(rc); }
        std::vector<float> hidden_work(2 * hidden);
        std::vector<float> state_work(3 * kState);
        st.runtime_owned_hidden_bytes = 2 * hidden * 4;
        st.runtime_owned_state_bytes = 3 * kState * 4;
        const float* x = inputs->x;
        float* final_hidden = nullptr;
        for (int i = 0; i < 3; ++i) {
            if (cancelled(*params)) { snapshot(); return finish(MMX_E_CANCELLED); }
            float* next = hidden_work.data() + (i % 2) * hidden;
            float* state = state_work.data() + i * kState;
            const mmx_qwen35_inputs in{x, inputs->conv_state_init[i], inputs->rec_state_init[i]};
            const mmx_qwen35_outputs out{next, state, state + kConv};
            rc = mmx_qwen35_recurrent_run(&params->blocks[i], &in, &out, nullptr, budget, &st.blocks[i]);
            snapshot();
            if (rc != MMX_OK) return finish(rc);
            ++st.blocks_completed;
            x = next;
            final_hidden = next;
        }
        // No fallible operations after this point. Stats snapshot precedes commit.
        snapshot();
        if (cancelled(*params)) return finish(MMX_E_CANCELLED);
        std::memcpy(outputs->block_out, final_hidden, hidden * 4);
        for (int i = 0; i < 3; ++i) {
            const float* state = state_work.data() + i * kState;
            std::memcpy(outputs->conv_state_out[i], state, kConv * 4);
            std::memcpy(outputs->rec_state_out[i], state + kConv, kRec * 4);
        }
        return finish(MMX_OK);
    } catch (const std::bad_alloc&) {
        st.error = MMX_E_BUDGET;
    } catch (...) {
        st.error = MMX_E_INVALID;
    }
    // Best-effort accounting on exception; never let an exception cross C ABI.
    try {
        const auto bs = budget->stats_v04();
        st.runtime_total_peak_bytes = bs.total_peak;
        st.runtime_budget_rejected = bs.rejected_reservations - rejected_before;
    } catch (...) {}
    return finish(st.error);
}
