// MicroMaxxer shared Qwen3.5 2B block math helpers (MicroMaxxer-owned).
// Extracted verbatim from src/block.cpp so v0.5 and v0.6 layer executors
// execute one implementation of RMSNorm, conv, DeltaNet and SwiGLU helpers.
#ifndef MMX_QWEN35_MATH_V05_HPP
#define MMX_QWEN35_MATH_V05_HPP

#include <cmath>
#include <cstdint>
#include <cstring>

namespace mmx {
namespace qwen35 {

constexpr uint64_t kHidden = 2048;
constexpr uint64_t kFfn = 6144;
constexpr uint64_t kHeads = 16;
constexpr uint64_t kHeadDim = 128;
constexpr uint64_t kConvKernel = 4;
constexpr uint64_t kConvChannels = 6144;
constexpr uint64_t kConvStateCols = 3;
constexpr uint64_t kConvStateFloats = kConvStateCols * kConvChannels; // 18432
constexpr uint64_t kRecStateFloats = kHeads * kHeadDim * kHeadDim;     // 262144
constexpr uint64_t kRecStateTotalFloats = kConvStateFloats + kRecStateFloats;

// Full-attention constants.
constexpr uint64_t kAttnHeads = 8;
constexpr uint64_t kAttnKvHeads = 2;
constexpr uint64_t kAttnHeadDim = 256;
constexpr uint64_t kAttnKvWidth = kAttnKvHeads * kAttnHeadDim; // 512
constexpr uint64_t kAttnQGateWidth = kAttnHeads * kAttnHeadDim * 2; // 4096
constexpr uint64_t kRopeDims = 64;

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
inline void rms_norm_weighted(const float* x, const float* w, float* y, uint64_t n, float eps) {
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
inline void l2_norm_head(const float* x, float* y, uint64_t n, float eps) {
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

inline void gated_rms_norm_head(const float* x, const float* w, const float* gate,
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

// conv_state and conv_new_state may alias: outputs are computed from the full
// input window first, then the state store reads each later timeline column
// before writing an earlier one.
inline void causal_conv_and_state(const float* conv_state, const float* qkv,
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

inline void split_and_l2_norm(const float* conv_out, float* q_norm, float* k_norm,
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

inline void gated_delta_recurrence(const float* q, const float* k, const float* v,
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

inline void gated_norm_all(const float* gdn_out, const float* norm_weight,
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

// Partial split-half RoPE over the first 64 dims of each 256-wide head.
inline void rope_partial(const float* x, float* y, uint64_t heads, uint64_t head_dim,
                         uint64_t rotary_dim, uint64_t pos, float freq_base) {
    std::memcpy(y, x, heads * head_dim * sizeof(float));
    const float step = std::pow(freq_base, -2.0f / static_cast<float>(rotary_dim));
    const uint64_t half = rotary_dim / 2;
    for (uint64_t h = 0; h < heads; ++h) {
        float theta = static_cast<float>(pos);
        for (uint64_t j = 0; j < half; ++j) {
            const float c = std::cos(theta);
            const float s = std::sin(theta);
            const float a = x[h * head_dim + j];
            const float b = x[h * head_dim + j + half];
            y[h * head_dim + j] = a * c - b * s;
            y[h * head_dim + j + half] = a * s + b * c;
            theta *= step;
        }
    }
}

} // namespace qwen35
} // namespace mmx

#endif
