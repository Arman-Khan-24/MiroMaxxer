// MicroMaxxer v0.5 transactional blocks 0 -> 1 -> 2 -> 3 pipeline.
#include "mmx_pipeline_v05.h"
#include "mmx_engine.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace {
constexpr uint64_t kHidden = 2048;
constexpr uint64_t kKv = 512;
constexpr uint64_t kConv = 18432;
constexpr uint64_t kRec = 262144;
constexpr uint64_t kState = kConv + kRec;

struct Range { uintptr_t begin, end; };

bool range_of(const void* ptr, uint64_t bytes, uintptr_t align, Range& out) {
    if (!ptr) return false;
    const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
    if (start % align || bytes > std::numeric_limits<uintptr_t>::max() - start) return false;
    out = {start, start + bytes};
    return true;
}

bool disjoint_outputs(const mmx_pipeline_v05_outputs& out, uint64_t hidden,
                      uint64_t capacity) {
    const void* ptrs[10] = {
        out.block_out,
        out.conv_state_out[0], out.rec_state_out[0],
        out.conv_state_out[1], out.rec_state_out[1],
        out.conv_state_out[2], out.rec_state_out[2],
        out.k_cache, out.v_cache, out.length_out
    };
    const uint64_t sizes[10] = {
        hidden * 4,
        kConv * 4, kRec * 4,
        kConv * 4, kRec * 4,
        kConv * 4, kRec * 4,
        capacity * kKv * 4, capacity * kKv * 4, sizeof(uint64_t)
    };
    const uintptr_t aligns[10] = {
        alignof(float), alignof(float), alignof(float), alignof(float),
        alignof(float), alignof(float), alignof(float), alignof(float),
        alignof(float), alignof(uint64_t)
    };
    Range ranges[10]{};
    for (int i = 0; i < 10; ++i) {
        if (!range_of(ptrs[i], sizes[i], aligns[i], ranges[i])) return false;
        for (int j = 0; j < i; ++j) {
            if (ranges[i].begin < ranges[j].end && ranges[j].begin < ranges[i].end)
                return false;
        }
    }
    return true;
}

bool any_cancelled(const mmx_pipeline_v05_params& p) {
    for (const auto& b : p.blocks) {
        if (mmx::cancel_requested(b.cancel_flag)) return true;
    }
    return mmx::cancel_requested(p.attention.cancel_flag);
}
} // namespace

extern "C" int mmx_pipeline_v05_run(const mmx_pipeline_v05_params* params,
                                    const mmx_pipeline_v05_inputs* inputs,
                                    const mmx_pipeline_v05_outputs* outputs,
                                    void* opaque_budget,
                                    mmx_pipeline_v05_stats* stats) {
    mmx_pipeline_v05_stats st{};
    const uint64_t start = mmx::now_ns();
    auto* budget = static_cast<mmx::MemoryBudget*>(opaque_budget);
    uint64_t rejected_before = 0;
    auto finish = [&](int rc) {
        st.error = rc;
        st.wall_ns = mmx::now_ns() - start;
        if (stats) *stats = st;
        return rc;
    };
    if (stats) *stats = st;
    if (!params || !inputs || !outputs || !budget) return finish(MMX_E_INVALID);
    try {
        rejected_before = budget->stats_v04().rejected_reservations;
        auto account = [&]() {
            const auto bs = budget->stats_v04();
            st.runtime_total_peak_bytes = bs.total_peak;
            st.runtime_budget_rejected = bs.rejected_reservations - rejected_before;
        };
        const mmx_qwen35_attention_params& ap = params->attention;
        const uint64_t p = params->blocks[0].n_positions;
        if (!p || p > mmx::kMaxPositions) return finish(MMX_E_INVALID);
        if (!ap.path || !*ap.path || ap.block_index != 3 || ap.n_positions != p ||
            ap.tile_size == 0 || ap.workers < 1 || ap.workers > 2 ||
            ap.buffer_count < 1 || ap.buffer_count > 2 ||
            ap.rms_eps != 1.0e-6f || ap.rope_freq_base != 10000000.0f ||
            ap.rope_dimensions != 64 || !ap.cache_capacity ||
            ap.cache_capacity > 262144 || ap.past_length > ap.cache_capacity ||
            p > ap.cache_capacity - ap.past_length ||
            (ap.cancel_flag && reinterpret_cast<uintptr_t>(ap.cancel_flag) %
                                   alignof(int32_t) != 0)) {
            return finish(MMX_E_INVALID);
        }
        for (uint32_t i = 0; i < 3; ++i) {
            const auto& b = params->blocks[i];
            if (b.block_index != i || b.n_positions != p) return finish(MMX_E_INVALID);
            const int rc = mmx::validate_qwen35_recurrent(b);
            if (rc != MMX_OK) return finish(rc);
        }
        Range xr{};
        if (!range_of(inputs->x, p * kHidden * 4, alignof(float), xr))
            return finish(MMX_E_INVALID);
        const uint64_t hidden = p * kHidden;
        if (!disjoint_outputs(*outputs, hidden, ap.cache_capacity))
            return finish(MMX_E_INVALID);
        if (any_cancelled(*params)) return finish(MMX_E_CANCELLED);

        st.caller_owned_input_bytes = hidden * 4;
        st.caller_owned_output_bytes = hidden * 4;
        st.caller_owned_initial_state_bytes = ap.past_length * kKv * 8;
        for (int i = 0; i < 3; ++i) {
            st.caller_owned_initial_state_bytes +=
                (inputs->conv_state_init[i] ? kConv * 4 : 0) +
                (inputs->rec_state_init[i] ? kRec * 4 : 0);
        }
        st.caller_owned_final_state_bytes =
            3 * kState * 4 + ap.cache_capacity * kKv * 8 + sizeof(uint64_t);

        const uint64_t hidden_bytes = hidden * 4;
        const uint64_t state_bytes = 3 * kState * 4;
        const uint64_t kv_bytes = 2 * ap.cache_capacity * kKv * 4;
        mmx::BudgetHold hidden_hold, state_hold, kv_hold;
        int rc = hidden_hold.acquire(budget, mmx::kHiddenIo, hidden_bytes);
        if (rc != MMX_OK) { account(); return finish(rc); }
        rc = state_hold.acquire(budget, mmx::kRecurrentConvState, state_bytes);
        if (rc != MMX_OK) { account(); return finish(rc); }
        rc = kv_hold.acquire(budget, mmx::kAttentionKv, kv_bytes);
        if (rc != MMX_OK) { account(); return finish(rc); }
        st.runtime_owned_staged_hidden_bytes = hidden_bytes;
        st.runtime_owned_staged_state_bytes = state_bytes;
        st.runtime_owned_staged_kv_bytes = kv_bytes;

        std::vector<float> stage_hidden(hidden);
        std::vector<float> stage_states(3 * kState);
        std::vector<float> stage_kv(2 * ap.cache_capacity * kKv);

        mmx_recurrent_chain_params cp{};
        for (uint32_t i = 0; i < 3; ++i) cp.blocks[i] = params->blocks[i];
        mmx_recurrent_chain_inputs ci{};
        ci.x = inputs->x;
        for (int i = 0; i < 3; ++i) {
            ci.conv_state_init[i] = inputs->conv_state_init[i];
            ci.rec_state_init[i] = inputs->rec_state_init[i];
        }
        mmx_recurrent_chain_outputs co{};
        co.block_out = stage_hidden.data();
        for (int i = 0; i < 3; ++i) {
            co.conv_state_out[i] = stage_states.data() + i * kState;
            co.rec_state_out[i] = stage_states.data() + i * kState + kConv;
        }
        rc = mmx_qwen35_recurrent_chain_run(&cp, &ci, &co, budget, &st.chain);
        account();
        st.blocks_completed = st.chain.blocks_completed;
        if (rc != MMX_OK) return finish(rc);
        if (any_cancelled(*params)) return finish(MMX_E_CANCELLED);

        const uint64_t n = ap.past_length + p;
        float* stage_k = stage_kv.data();
        float* stage_v = stage_kv.data() + static_cast<size_t>(ap.cache_capacity * kKv);
        mmx_qwen35_attention_params run_ap = ap;
        const mmx_qwen35_attention_inputs ai{
            stage_hidden.data(), inputs->k_cache, inputs->v_cache};
        uint64_t staged_length = 0;
        const mmx_qwen35_attention_outputs ao{
            stage_hidden.data(), stage_k, stage_v, &staged_length};
        rc = mmx_qwen35_attention_run(&run_ap, &ai, &ao, nullptr, budget, &st.block3);
        account();
        if (rc != MMX_OK) return finish(rc);
        if (any_cancelled(*params)) return finish(MMX_E_CANCELLED);
        st.blocks_completed = 4;
        account();
        const uint64_t kv_prefix = n * kKv * 4;
        std::memcpy(outputs->block_out, stage_hidden.data(), hidden_bytes);
        for (int i = 0; i < 3; ++i) {
            const float* state = stage_states.data() + i * kState;
            std::memcpy(outputs->conv_state_out[i], state, kConv * 4);
            std::memcpy(outputs->rec_state_out[i], state + kConv, kRec * 4);
        }
        std::memcpy(outputs->k_cache, stage_k, kv_prefix);
        std::memcpy(outputs->v_cache, stage_v, kv_prefix);
        *outputs->length_out = staged_length;
        return finish(MMX_OK);
    } catch (const std::bad_alloc&) {
        if (budget) {
            const auto bs = budget->stats_v04();
            st.runtime_total_peak_bytes = bs.total_peak;
            st.runtime_budget_rejected =
                bs.rejected_reservations > rejected_before
                    ? bs.rejected_reservations - rejected_before : 0;
        }
        return finish(MMX_E_BUDGET);
    } catch (...) {
        return finish(MMX_E_INVALID);
    }
}
