// MicroMaxxer v0.6 layer-general recurrent block executor (all 18 recurrent
// Qwen3.5 2B blocks; Q4_1 ffn_down on blocks 0-2, Q4_0 on recurrent 4-22).
// Shares RMSNorm/conv/DeltaNet/SwiGLU math with v0.5 via mmx_qwen35_math_v05.hpp.
#include "mmx_recurrent_v06.h"
#include "mmx_qwen35_math_v05.hpp"
#include "mmx_v06_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace mmx {
namespace {

using namespace qwen35;

constexpr uint64_t kActFloatsPerPos = 55328;
constexpr uint64_t kSmallTotalFloats = 28832;
constexpr uint64_t kSmallTotalBytes = kSmallTotalFloats * sizeof(float);

constexpr uint64_t kSmallOffAttnNorm = 0;
constexpr uint64_t kSmallOffPostAttnNorm = 2048;
constexpr uint64_t kSmallOffConv = 4096;
constexpr uint64_t kSmallOffDt = 28672;
constexpr uint64_t kSmallOffSsmA = 28688;
constexpr uint64_t kSmallOffSsmNorm = 28704;

struct TensorSpec {
    int32_t type;
    uint64_t ne0;
    uint64_t ne1;
    uint64_t bytes;
};

constexpr TensorSpec kSpec[MMX_QWEN35_TENSOR_COUNT] = {
    {0, 2048, 1, 8192},        // attn_norm.weight
    {2, 2048, 6144, 7077888},  // attn_qkv.weight
    {2, 2048, 2048, 2359296},  // attn_gate.weight
    {2, 2048, 16, 18432},      // ssm_beta.weight
    {2, 2048, 16, 18432},      // ssm_alpha.weight
    {0, 4, 6144, 98304},       // ssm_conv1d.weight
    {0, 16, 1, 64},            // ssm_dt.bias
    {0, 16, 1, 64},            // ssm_a
    {0, 128, 1, 512},          // ssm_norm.weight
    {2, 2048, 2048, 2359296},  // ssm_out.weight
    {0, 2048, 1, 8192},        // post_attention_norm.weight
    {2, 2048, 6144, 7077888},  // ffn_gate.weight
    {2, 2048, 6144, 7077888},  // ffn_up.weight
    {3, 6144, 2048, 7864320},  // ffn_down.weight (Q4_1 on blocks 0-2)
};

constexpr TensorSpec kFfnDownQ4_0{2, 6144, 2048, 7077888};

struct SmallLoadPlan {
    int tensor_id;
    uint64_t cache_float_offset;
    uint64_t floats;
};

constexpr SmallLoadPlan kSmallLoads[] = {
    {MMX_Q35_T_ATTN_NORM, kSmallOffAttnNorm, 2048},
    {MMX_Q35_T_POST_ATTN_NORM, kSmallOffPostAttnNorm, 2048},
    {MMX_Q35_T_SSM_CONV1D, kSmallOffConv, 24576},
    {MMX_Q35_T_SSM_DT, kSmallOffDt, 16},
    {MMX_Q35_T_SSM_A, kSmallOffSsmA, 16},
    {MMX_Q35_T_SSM_NORM, kSmallOffSsmNorm, 128},
};

uint64_t trace_bytes(const mmx_qwen35_trace* trace, uint64_t p) {
    if (!trace) return 0;
    const uint64_t d = p * kHidden * sizeof(float);
    const uint64_t f = p * kFfn * sizeof(float);
    const uint64_t tiny = p * kHeads * sizeof(float);
    uint64_t total = 0;
    if (trace->attn_norm) total += d;
    if (trace->qkv) total += f;
    if (trace->z) total += d;
    if (trace->beta) total += tiny;
    if (trace->gate) total += tiny;
    if (trace->conv_out) total += f;
    if (trace->q_norm) total += d;
    if (trace->k_norm) total += d;
    if (trace->v) total += d;
    if (trace->gdn_out) total += d;
    if (trace->gated_norm) total += d;
    if (trace->attn_out) total += d;
    if (trace->residual1) total += d;
    if (trace->post_norm) total += d;
    if (trace->ffn_gate) total += f;
    if (trace->ffn_up) total += f;
    if (trace->ffn_act) total += f;
    if (trace->ffn_down) total += d;
    if (trace->block_out) total += d;
    return total;
}

int validate_schema(const mmx_recurrent_v06_params& params) {
    if (!params.path || params.path[0] == '\0') return MMX_E_INVALID;
    if (params.block_index >= 24 || v06_is_attention_block(params.block_index)) {
        return MMX_E_INVALID;
    }
    if (params.n_positions < 1 || params.n_positions > kMaxPositions) return MMX_E_INVALID;
    if (params.buffer_count < 1 || params.buffer_count > 2) return MMX_E_INVALID;
    if (params.workers < 1 || params.workers > 2) return MMX_E_INVALID;
    if (params.tile_size == 0) return MMX_E_INVALID;
    if (!(params.rms_eps > 0.0f) || !std::isfinite(params.rms_eps)) return MMX_E_INVALID;
    if (params.cancel_flag &&
        (reinterpret_cast<uintptr_t>(params.cancel_flag) % alignof(int32_t)) != 0) {
        return MMX_E_INVALID;
    }
    for (int i = 0; i < MMX_QWEN35_TENSOR_COUNT; ++i) {
        const mmx_qwen35_tensor_desc& d = params.tensors[i];
        const TensorSpec& s =
            (i == MMX_Q35_T_FFN_DOWN && params.block_index >= 4)
                ? kFfnDownQ4_0 : kSpec[i];
        if (d.ne0 != s.ne0 || d.ne1 != s.ne1 || d.bytes != s.bytes) return MMX_E_INVALID;
        if (d.file_offset > std::numeric_limits<uint64_t>::max() - d.bytes) return MMX_E_INVALID;
        if (d.type != s.type) {
            const KernelDescriptor* kd = kernel_descriptor(d.type);
            return (kd && kd->native) ? MMX_E_INVALID : MMX_E_UNSUPPORTED;
        }
    }
    return MMX_OK;
}

} // namespace

bool v06_is_attention_block(uint32_t block_index) {
    return block_index < 24 && (block_index + 1) % 4 == 0;
}

int validate_qwen35_recurrent_v06(const mmx_recurrent_v06_params& params) {
    return validate_schema(params);
}

int run_qwen35_recurrent_v06(const mmx_recurrent_v06_params& params,
                             const mmx_qwen35_inputs& inputs,
                             const mmx_qwen35_outputs& outputs,
                             const mmx_qwen35_trace* trace,
                             MemoryBudget& budget,
                             mmx_qwen35_block_stats* out_stats) {
    const uint64_t wall_start = now_ns();
    const mmx_budget_stats_v04 budget_before = budget.stats_v04();
    mmx_qwen35_block_stats st{};
    auto finalize = [&](int code) -> int {
        const mmx_budget_stats_v04 bs = budget.stats_v04();
        st.error = code;
        st.wall_ns = now_ns() - wall_start;
        st.runtime_total_peak_bytes = bs.total_peak;
        st.runtime_budget_rejected = bs.rejected_reservations - budget_before.rejected_reservations;
        if (out_stats) *out_stats = st;
        return code;
    };

    const int schema_rc = validate_schema(params);
    if (schema_rc != MMX_OK) return finalize(schema_rc);
    if (!inputs.x || !outputs.block_out ||
        !outputs.conv_state_out || !outputs.rec_state_out) {
        return finalize(MMX_E_INVALID);
    }
    if (cancel_requested(params.cancel_flag)) {
        return finalize(MMX_E_CANCELLED);
    }

    const uint64_t p = params.n_positions;
    BudgetHold path_hold;
    const uint64_t path_bytes = std::strlen(params.path) + 1;
    int rc = path_hold.acquire(&budget, kSchedulerMetadata, path_bytes);
    if (rc != MMX_OK) return finalize(rc);
    const std::string path(params.path);
    st.n_positions = static_cast<uint32_t>(p);
    st.tile_size = params.tile_size;
    st.workers = params.workers;
    st.buffer_count = params.buffer_count;
    st.caller_owned_input_bytes = p * kHidden * sizeof(float);
    st.caller_owned_output_bytes = p * kHidden * sizeof(float);
    st.caller_owned_initial_state_bytes =
        (inputs.conv_state_init ? kConvStateFloats * sizeof(float) : 0) +
        (inputs.rec_state_init ? kRecStateFloats * sizeof(float) : 0);
    st.caller_owned_final_state_bytes =
        (kConvStateFloats + kRecStateFloats) * sizeof(float);
    st.caller_owned_trace_bytes = trace_bytes(trace, p);

    const uint64_t activation_bytes = p * kActFloatsPerPos * sizeof(float);
    const uint64_t state_bytes = (kConvStateFloats + kRecStateFloats) * sizeof(float);

    BudgetHold cache_hold;
    BudgetHold activation_hold;
    BudgetHold state_hold;
    rc = cache_hold.acquire(&budget, kCache, kSmallTotalBytes);
    if (rc != MMX_OK) return finalize(rc);
    rc = activation_hold.acquire(&budget, kActivations, activation_bytes);
    if (rc != MMX_OK) return finalize(rc);
    rc = state_hold.acquire(&budget, kRecurrentConvState, state_bytes);
    if (rc != MMX_OK) return finalize(rc);

    std::vector<float> cache;
    std::vector<float> activations;
    std::vector<float> state;
    try {
        cache.assign(static_cast<size_t>(kSmallTotalFloats), 0.0f);
        activations.assign(static_cast<size_t>(p * kActFloatsPerPos), 0.0f);
        state.assign(static_cast<size_t>(kConvStateFloats + kRecStateFloats), 0.0f);
    } catch (const std::bad_alloc&) {
        return finalize(MMX_E_BUDGET);
    } catch (...) {
        return finalize(MMX_E_BUDGET);
    }
    st.runtime_owned_small_weight_cache_bytes = kSmallTotalBytes;
    st.runtime_owned_activation_bytes = activation_bytes;
    st.runtime_owned_state_bytes = state_bytes;

    uint64_t cursor = 0;
    auto take_activation = [&](uint64_t width, uint64_t stride) -> float* {
        float* ptr = activations.data() + cursor;
        cursor += width * stride;
        return ptr;
    };
    float* attn_norm = take_activation(kHidden, p);
    float* z = take_activation(kHidden, p);
    float* q_norm = take_activation(kHidden, p);
    float* k_norm = take_activation(kHidden, p);
    float* v = take_activation(kHidden, p);
    float* gdn_out = take_activation(kHidden, p);
    float* gated_norm = take_activation(kHidden, p);
    float* attn_out = take_activation(kHidden, p);
    float* residual1 = take_activation(kHidden, p);
    float* post_norm = take_activation(kHidden, p);
    float* ffn_down = take_activation(kHidden, p);
    float* block_out = take_activation(kHidden, p);
    float* qkv = take_activation(kFfn, p);
    float* conv_out = take_activation(kFfn, p);
    float* ffn_gate = take_activation(kFfn, p);
    float* ffn_up = take_activation(kFfn, p);
    float* ffn_act = take_activation(kFfn, p);
    float* beta = take_activation(kHeads, p);
    float* gate = take_activation(kHeads, p);
    if (cursor != p * kActFloatsPerPos) return finalize(MMX_E_INVALID);

    float* conv_work = state.data();
    float* rec_work = state.data() + kConvStateFloats;
    if (inputs.conv_state_init) {
        std::memcpy(conv_work, inputs.conv_state_init, kConvStateFloats * sizeof(float));
    }
    if (inputs.rec_state_init) {
        std::memcpy(rec_work, inputs.rec_state_init, kRecStateFloats * sizeof(float));
    }

    const float* attn_norm_w = cache.data() + kSmallOffAttnNorm;
    const float* post_attn_norm_w = cache.data() + kSmallOffPostAttnNorm;
    const float* conv_weight = cache.data() + kSmallOffConv;
    const float* dt_bias = cache.data() + kSmallOffDt;
    const float* ssm_a = cache.data() + kSmallOffSsmA;
    const float* ssm_norm = cache.data() + kSmallOffSsmNorm;

    auto load_small = [&](int tensor_id, float* dst) -> int {
        SmallLoadStats ls;
        const int lrc = load_small_tensor_v06(path, params.tensors[tensor_id], dst,
                                               params.tile_size, params.buffer_count,
                                               params.cancel_flag, budget, &ls);
        if (ls.opened) ++st.stream_calls;
        st.tiles += ls.tiles;
        st.weight_bytes_read += ls.bytes;
        st.small_weight_bytes_read += ls.bytes;
        st.io_ns += ls.io_ns;
        st.io_wait_ns += ls.io_wait_ns;
        st.backpressure_ns += ls.backpressure_ns;
        if (ls.slots_peak > st.staging_slots_peak) st.staging_slots_peak = ls.slots_peak;
        if (ls.bytes_peak > st.staging_bytes_peak) st.staging_bytes_peak = ls.bytes_peak;
        return lrc;
    };

    auto run_matvec = [&](int tensor_id, const float* xin, float* yout) -> int {
        const mmx_qwen35_tensor_desc& d = params.tensors[tensor_id];
        mmx_stream_batch_params mp{};
        mp.type = d.type;
        mp.cols = d.ne0;
        mp.rows = d.ne1;
        mp.x = xin;
        mp.y = yout;
        mp.n_positions = static_cast<uint32_t>(p);
        mp.range_offset = 0;
        mp.range_length = d.bytes;
        mp.tile_size = params.tile_size;
        mp.buffer_count = params.buffer_count;
        mp.workers = params.workers;
        mp.cancel_flag = params.cancel_flag;
        mmx_exec_stats es{};
        ++st.matvec_calls;
        const int mrc = run_stream_matvec_batch(path, d.file_offset, d.bytes, mp,
                                                budget, &es);
        if (mrc == MMX_OK) st.stream_calls += params.workers;
        st.tiles += es.tiles;
        st.weight_bytes_read += es.bytes_read;
        st.matrix_bytes_read += es.bytes_read;
        st.rows_processed += es.rows_processed;
        st.io_ns += es.io_ns;
        st.io_wait_ns += es.io_wait_ns;
        st.compute_ns += es.compute_ns;
        st.backpressure_ns += es.backpressure_wait_ns;
        if (es.staging_slots_peak_sum > st.staging_slots_peak) {
            st.staging_slots_peak = es.staging_slots_peak_sum;
        }
        if (es.staging_bytes_peak_sum > st.staging_bytes_peak) {
            st.staging_bytes_peak = es.staging_bytes_peak_sum;
        }
        return mrc;
    };

    // Phase 0: small F32 vectors + input RMSNorm.
    {
        uint64_t t0 = now_ns();
        for (const auto& lp : kSmallLoads) {
            rc = load_small(lp.tensor_id, cache.data() + lp.cache_float_offset);
            if (rc != MMX_OK) break;
        }
        if (rc == MMX_OK) {
            for (uint64_t t = 0; t < p; ++t) {
                rms_norm_weighted(inputs.x + t * kHidden, attn_norm_w,
                                  attn_norm + t * kHidden, kHidden, params.rms_eps);
            }
        }
        st.phase_ns[MMX_Q35_PHASE_INPUT_NORM] = now_ns() - t0;
        if (rc != MMX_OK) return finalize(rc);
    }

    // Phase 1: input projections + gate parameters.
    {
        uint64_t t0 = now_ns();
        rc = run_matvec(MMX_Q35_T_ATTN_QKV, attn_norm, qkv);
        if (rc == MMX_OK) rc = run_matvec(MMX_Q35_T_ATTN_GATE, attn_norm, z);
        if (rc == MMX_OK) rc = run_matvec(MMX_Q35_T_SSM_BETA, attn_norm, beta);
        if (rc == MMX_OK) rc = run_matvec(MMX_Q35_T_SSM_ALPHA, attn_norm, gate);
        if (rc == MMX_OK) {
            const uint64_t tiny_total = p * kHeads;
            for (uint64_t i = 0; i < tiny_total; ++i) {
                const uint64_t h = i % kHeads;
                const float alpha_bias = gate[i] + dt_bias[h];
                gate[i] = op_softplus(alpha_bias) * ssm_a[h];
                beta[i] = op_sigmoid(beta[i]);
            }
        }
        st.phase_ns[MMX_Q35_PHASE_PROJECTIONS] = now_ns() - t0;
        if (rc != MMX_OK) return finalize(rc);
    }

    // Phase 2: causal conv + SiLU + conv state.
    {
        uint64_t t0 = now_ns();
        causal_conv_and_state(conv_work, qkv, conv_weight, conv_out, conv_work, p);
        st.phase_ns[MMX_Q35_PHASE_CONV] = now_ns() - t0;
    }

    // Phase 3: split/L2 norms, DeltaNet recurrence, gated RMSNorm.
    {
        uint64_t t0 = now_ns();
        split_and_l2_norm(conv_out, q_norm, k_norm, v, p, params.rms_eps);
        gated_delta_recurrence(q_norm, k_norm, v, gate, beta, rec_work, gdn_out, p);
        gated_norm_all(gdn_out, ssm_norm, z, gated_norm, p, params.rms_eps);
        st.phase_ns[MMX_Q35_PHASE_GDN] = now_ns() - t0;
        if (cancel_requested(params.cancel_flag)) return finalize(MMX_E_CANCELLED);
    }

    // Phase 4: output projection.
    {
        uint64_t t0 = now_ns();
        rc = run_matvec(MMX_Q35_T_SSM_OUT, gated_norm, attn_out);
        st.phase_ns[MMX_Q35_PHASE_OUT_PROJ] = now_ns() - t0;
        if (rc != MMX_OK) return finalize(rc);
    }

    // Phase 5: attention residual + post-attention RMSNorm.
    {
        uint64_t t0 = now_ns();
        const uint64_t d_total = p * kHidden;
        for (uint64_t i = 0; i < d_total; ++i) {
            residual1[i] = inputs.x[i] + attn_out[i];
        }
        for (uint64_t t = 0; t < p; ++t) {
            rms_norm_weighted(residual1 + t * kHidden, post_attn_norm_w,
                              post_norm + t * kHidden, kHidden, params.rms_eps);
        }
        st.phase_ns[MMX_Q35_PHASE_RESIDUAL_POSTNORM] = now_ns() - t0;
        if (cancel_requested(params.cancel_flag)) return finalize(MMX_E_CANCELLED);
    }

    // Phase 6: SwiGLU gate/up projections + activation.
    {
        uint64_t t0 = now_ns();
        rc = run_matvec(MMX_Q35_T_FFN_GATE, post_norm, ffn_gate);
        if (rc == MMX_OK) rc = run_matvec(MMX_Q35_T_FFN_UP, post_norm, ffn_up);
        if (rc == MMX_OK) {
            const uint64_t f_total = p * kFfn;
            for (uint64_t i = 0; i < f_total; ++i) {
                ffn_act[i] = op_silu(ffn_gate[i]) * ffn_up[i];
            }
        }
        st.phase_ns[MMX_Q35_PHASE_FFN_PROJ] = now_ns() - t0;
        if (rc != MMX_OK) return finalize(rc);
    }

    // Phase 7: ffn_down projection + final residual + all-or-nothing commit.
    {
        uint64_t t0 = now_ns();
        rc = run_matvec(MMX_Q35_T_FFN_DOWN, ffn_act, ffn_down);
        if (rc == MMX_OK) {
            const uint64_t d_total = p * kHidden;
            for (uint64_t i = 0; i < d_total; ++i) {
                block_out[i] = ffn_down[i] + residual1[i];
            }
            if (cancel_requested(params.cancel_flag)) {
                rc = MMX_E_CANCELLED;
            } else {
                std::memcpy(outputs.block_out, block_out, d_total * sizeof(float));
                std::memcpy(outputs.conv_state_out, conv_work,
                            kConvStateFloats * sizeof(float));
                std::memcpy(outputs.rec_state_out, rec_work,
                            kRecStateFloats * sizeof(float));
                if (trace) {
                    const uint64_t d = p * kHidden * sizeof(float);
                    const uint64_t f = p * kFfn * sizeof(float);
                    const uint64_t tiny = p * kHeads * sizeof(float);
                    if (trace->attn_norm) std::memcpy(trace->attn_norm, attn_norm, d);
                    if (trace->qkv) std::memcpy(trace->qkv, qkv, f);
                    if (trace->z) std::memcpy(trace->z, z, d);
                    if (trace->beta) std::memcpy(trace->beta, beta, tiny);
                    if (trace->gate) std::memcpy(trace->gate, gate, tiny);
                    if (trace->conv_out) std::memcpy(trace->conv_out, conv_out, f);
                    if (trace->q_norm) std::memcpy(trace->q_norm, q_norm, d);
                    if (trace->k_norm) std::memcpy(trace->k_norm, k_norm, d);
                    if (trace->v) std::memcpy(trace->v, v, d);
                    if (trace->gdn_out) std::memcpy(trace->gdn_out, gdn_out, d);
                    if (trace->gated_norm) std::memcpy(trace->gated_norm, gated_norm, d);
                    if (trace->attn_out) std::memcpy(trace->attn_out, attn_out, d);
                    if (trace->residual1) std::memcpy(trace->residual1, residual1, d);
                    if (trace->post_norm) std::memcpy(trace->post_norm, post_norm, d);
                    if (trace->ffn_gate) std::memcpy(trace->ffn_gate, ffn_gate, f);
                    if (trace->ffn_up) std::memcpy(trace->ffn_up, ffn_up, f);
                    if (trace->ffn_act) std::memcpy(trace->ffn_act, ffn_act, f);
                    if (trace->ffn_down) std::memcpy(trace->ffn_down, ffn_down, d);
                    if (trace->block_out) std::memcpy(trace->block_out, block_out, d);
                }
            }
        }
        st.phase_ns[MMX_Q35_PHASE_FFN_DOWN] = now_ns() - t0;
        if (rc != MMX_OK) return finalize(rc);
    }
    return finalize(MMX_OK);
}

} // namespace mmx

extern "C" int mmx_qwen35_recurrent_v06_run(const mmx_recurrent_v06_params* params,
    const mmx_qwen35_inputs* inputs, const mmx_qwen35_outputs* outputs,
    const mmx_qwen35_trace* trace, void* budget, mmx_qwen35_block_stats* stats) {
    if (stats) *stats = mmx_qwen35_block_stats{};
    int rc = MMX_E_INVALID;
    auto* b = static_cast<mmx::MemoryBudget*>(budget);
    if (params && inputs && outputs && b) {
        try {
            return mmx::run_qwen35_recurrent_v06(*params, *inputs, *outputs, trace,
                                                 *b, stats);
        } catch (const std::bad_alloc&) {
            rc = MMX_E_BUDGET;
        } catch (...) {
            rc = MMX_E_INVALID;
        }
    }
    if (stats) stats->error = rc;
    return rc;
}
