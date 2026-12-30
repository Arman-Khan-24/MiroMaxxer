// MicroMaxxer v0.4 Qwen3.5 2B block-0 executor (MicroMaxxer-owned).
// Linear-attention gated delta net + SwiGLU FFN, real GGUF weight tensors
// streamed once per block through TileStream and native F32/Q4_0/Q4_1 kernels.
// No ggml/llama.cpp call, no token generation, no full-model inference.
#include "mmx_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

namespace mmx {
namespace {

constexpr uint64_t kHidden = 2048;
constexpr uint64_t kFfn = 6144;
constexpr uint64_t kHeads = 16;
constexpr uint64_t kHeadDim = 128;
constexpr uint64_t kConvKernel = 4;
constexpr uint64_t kConvChannels = 6144;
constexpr uint64_t kConvStateCols = 3;
constexpr uint64_t kConvStateFloats = kConvStateCols * kConvChannels; // 18432
constexpr uint64_t kRecStateFloats = kHeads * kHeadDim * kHeadDim;     // 262144
constexpr uint64_t kActFloatsPerPos = 55328;
constexpr uint64_t kSmallTotalFloats = 28832;
constexpr uint64_t kSmallTotalBytes = kSmallTotalFloats * sizeof(float); // 115328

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
    {3, 6144, 2048, 7864320},  // ffn_down.weight (Q4_1)
};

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

struct SmallLoadStats {
    bool opened{false};
    uint64_t tiles{0};
    uint64_t bytes{0};
    uint64_t io_ns{0};
    uint64_t io_wait_ns{0};
    uint32_t slots_peak{0};
    uint64_t bytes_peak{0};
};

inline float op_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float op_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float op_softplus(float x) {
    return (x > 20.0f) ? x : std::log1p(std::exp(x));
}

// ggml-compatible RMSNorm: double sum of float squares, float scale, weight
// multiply after scaling.
void rms_norm_weighted(const float* x, const float* w, float* y, uint64_t n, float eps) {
    double sum = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        sum += static_cast<double>(x[i] * x[i]);
    }
    const float mean = static_cast<float>(sum / static_cast<double>(n));
    const float scale = 1.0f / std::sqrt(mean + eps);
    for (uint64_t i = 0; i < n; ++i) {
        const float v = x[i] * scale;
        y[i] = v * w[i];
    }
}

// build_gdn_l2_norm: scale(rms_norm(x, eps/n), 1/sqrt(n)), no learned weight.
void l2_norm_head(const float* x, float* y, uint64_t n, float eps) {
    double sum = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        sum += static_cast<double>(x[i] * x[i]);
    }
    const float mean = static_cast<float>(sum / static_cast<double>(n));
    const float eps_n = eps / static_cast<float>(n);
    const float scale = 1.0f / std::sqrt(mean + eps_n);
    const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
    for (uint64_t i = 0; i < n; ++i) {
        const float v = x[i] * scale;
        y[i] = v * inv_sqrt_n;
    }
}

void gated_rms_norm_head(const float* x, const float* w, const float* gate,
                         float* y, uint64_t n, float eps) {
    double sum = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        sum += static_cast<double>(x[i] * x[i]);
    }
    const float mean = static_cast<float>(sum / static_cast<double>(n));
    const float scale = 1.0f / std::sqrt(mean + eps);
    for (uint64_t i = 0; i < n; ++i) {
        const float normed = (x[i] * scale) * w[i];
        y[i] = normed * op_silu(gate[i]);
    }
}

int load_small_tensor(const std::string& path, const mmx_qwen35_tensor_desc& desc,
                      float* dst, uint64_t tile_size, uint32_t buffer_count,
                      const int32_t* cancel_flag, MemoryBudget& budget,
                      SmallLoadStats* out) {
    *out = SmallLoadStats{};
    const uint64_t eff_tile = std::min(tile_size, desc.bytes);
    if (eff_tile == 0) return MMX_E_INVALID;
    const StreamRange range{0, desc.bytes, eff_tile, buffer_count};
    int err = MMX_OK;
    auto stream = TileStream::open(path, desc.file_offset, desc.bytes, range, budget,
                                   &err, cancel_flag);
    if (!stream) return err != MMX_OK ? err : MMX_E_IO;
    out->opened = true;

    uint64_t copied = 0;
    int rc = MMX_OK;
    for (;;) {
        if (cancel_requested(cancel_flag)) {
            rc = MMX_E_CANCELLED;
            break;
        }
        TileView view{};
        const int nrc = stream->next(&view);
        if (nrc == 1) break;
        if (nrc < 0) {
            rc = nrc;
            break;
        }
        if (view.size == 0 || view.size > desc.bytes - copied) {
            rc = MMX_E_SHORT;
            break;
        }
        std::memcpy(reinterpret_cast<uint8_t*>(dst) + copied, view.data,
                    static_cast<size_t>(view.size));
        copied += view.size;
        const int rrc = stream->release(view.token);
        if (rrc != MMX_OK) {
            rc = rrc;
            break;
        }
    }
    if (rc == MMX_OK && copied != desc.bytes) rc = MMX_E_SHORT;
    if (rc != MMX_OK) stream->cancel();
    const mmx_stream_stats ss = stream->stats();
    const int close_rc = stream->close();
    if (rc == MMX_OK && close_rc != MMX_OK) rc = close_rc;
    if (rc == MMX_OK && ss.error != MMX_OK) rc = ss.error;

    out->tiles = ss.tiles_consumed;
    out->bytes = ss.bytes_consumed;
    out->io_ns = ss.io_ns;
    out->io_wait_ns = ss.io_wait_ns;
    out->slots_peak = ss.max_occupied_slots;
    out->bytes_peak = ss.max_occupied_bytes;
    return rc;
}

// conv_state and conv_new_state may alias: outputs are computed from the full
// input window first, then the state store reads each later timeline column
// before writing an earlier one.
void causal_conv_and_state(const float* conv_state, const float* qkv,
                           const float* conv_weight, float* conv_out,
                           float* conv_new_state, uint64_t n_positions) {
    for (uint64_t t = 0; t < n_positions; ++t) {
        for (uint64_t c = 0; c < kConvChannels; ++c) {
            float acc = 0.0f;
            for (uint64_t k = 0; k < kConvKernel; ++k) {
                const uint64_t w = t + k;
                const float xv = (w < kConvStateCols)
                                     ? conv_state[w * kConvChannels + c]
                                     : qkv[(w - kConvStateCols) * kConvChannels + c];
                acc += xv * conv_weight[c * kConvKernel + k];
            }
            conv_out[t * kConvChannels + c] = op_silu(acc);
        }
    }
    // Keep the last three raw qkv time columns (ascending time). The timeline
    // is [3 initial state columns, n_positions new columns].
    for (uint64_t s = 0; s < kConvStateCols; ++s) {
        const uint64_t timeline_col = n_positions + s;
        for (uint64_t c = 0; c < kConvChannels; ++c) {
            const float v = (timeline_col < kConvStateCols)
                                ? conv_state[timeline_col * kConvChannels + c]
                                : qkv[(timeline_col - kConvStateCols) * kConvChannels + c];
            conv_new_state[s * kConvChannels + c] = v;
        }
    }
}

void split_and_l2_norm(const float* conv_out, float* q_norm, float* k_norm,
                       float* v_out, uint64_t n_positions, float eps) {
    for (uint64_t t = 0; t < n_positions; ++t) {
        const float* row = conv_out + t * kConvChannels;
        for (uint64_t h = 0; h < kHeads; ++h) {
            const uint64_t hd = h * kHeadDim;
            l2_norm_head(row + hd, q_norm + t * kHidden + hd, kHeadDim, eps);
            l2_norm_head(row + kHidden + hd, k_norm + t * kHidden + hd, kHeadDim, eps);
            std::memcpy(v_out + t * kHidden + hd,
                        row + 2 * kHidden + hd,
                        kHeadDim * sizeof(float));
        }
    }
}

void gated_delta_recurrence(const float* q, const float* k, const float* v,
                            const float* gate, const float* beta,
                            float* rec_state, float* gdn_out, uint64_t n_positions) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    for (uint64_t t = 0; t < n_positions; ++t) {
        for (uint64_t h = 0; h < kHeads; ++h) {
            const float* qt = q + t * kHidden + h * kHeadDim;
            const float* kt = k + t * kHidden + h * kHeadDim;
            const float* vt = v + t * kHidden + h * kHeadDim;
            const float gamma = std::exp(gate[t * kHeads + h]);
            const float beta_val = beta[t * kHeads + h];
            float* M = rec_state + h * kHeadDim * kHeadDim;

            const uint64_t state_elems = kHeadDim * kHeadDim;
            for (uint64_t idx = 0; idx < state_elems; ++idx) {
                M[idx] *= gamma;
            }
            for (uint64_t j = 0; j < kHeadDim; ++j) {
                float* row = M + j * kHeadDim;
                double dot_k = 0.0;
                for (uint64_t i = 0; i < kHeadDim; ++i) {
                    dot_k += static_cast<double>(row[i]) * static_cast<double>(kt[i]);
                }
                const float sum_k = static_cast<float>(dot_k);
                const float delta = (vt[j] - sum_k) * beta_val;
                for (uint64_t i = 0; i < kHeadDim; ++i) {
                    row[i] = row[i] + kt[i] * delta;
                }
                double dot_q = 0.0;
                for (uint64_t i = 0; i < kHeadDim; ++i) {
                    dot_q += static_cast<double>(row[i]) * static_cast<double>(qt[i]);
                }
                gdn_out[t * kHidden + h * kHeadDim + j] =
                    static_cast<float>(dot_q) * scale;
            }
        }
    }
}

void gated_norm_all(const float* gdn_out, const float* norm_weight,
                    const float* z, float* gated_norm, uint64_t n_positions,
                    float eps) {
    for (uint64_t t = 0; t < n_positions; ++t) {
        for (uint64_t h = 0; h < kHeads; ++h) {
            const uint64_t hd = h * kHeadDim;
            gated_rms_norm_head(gdn_out + t * kHidden + hd, norm_weight,
                                z + t * kHidden + hd,
                                gated_norm + t * kHidden + hd, kHeadDim, eps);
        }
    }
}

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

int validate_schema(const mmx_qwen35_block_params& params) {
    if (!params.path || params.path[0] == '\0') return MMX_E_INVALID;
    if (params.block_index != 0) return MMX_E_INVALID;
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
        const TensorSpec& s = kSpec[i];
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

int run_qwen35_block(const mmx_qwen35_block_params& params,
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
    int rc = cache_hold.acquire(&budget, kCache, kSmallTotalBytes);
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
    // All per-position tensors are token-major with stride == width except
    // FFN matrices (width kFfn, stride kFfn*p) and tiny gates.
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
        const int lrc = load_small_tensor(path, params.tensors[tensor_id], dst,
                                          params.tile_size, params.buffer_count,
                                          params.cancel_flag, budget, &ls);
        if (ls.opened) ++st.stream_calls;
        st.tiles += ls.tiles;
        st.weight_bytes_read += ls.bytes;
        st.small_weight_bytes_read += ls.bytes;
        st.io_ns += ls.io_ns;
        st.io_wait_ns += ls.io_wait_ns;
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

    // Phase 0: stream small F32 vectors into the accounted cache + input norm.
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

    // Phase 1: input projections qkv, z, beta, alpha + beta/gate parameters.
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

    // Phase 2: causal depthwise conv + SiLU + conv state update.
    {
        uint64_t t0 = now_ns();
        causal_conv_and_state(conv_work, qkv, conv_weight, conv_out, conv_work, p);
        st.phase_ns[MMX_Q35_PHASE_CONV] = now_ns() - t0;
    }

    // Phase 3: split, per-head L2 norms, gated delta recurrence, gated RMSNorm.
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

    // Phase 7: Q4_1 down projection + final residual + all-or-nothing commit.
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
