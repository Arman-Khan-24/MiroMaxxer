// MicroMaxxer v0.8 shared cross-layer int4 codec runtime: loader, incremental
// encoding, direct code-space attention with exact sinks/recent window,
// transaction undo and rollback fill. Native C++, no CUDA, no ggml.
#include "kv_cache_internal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

static std::atomic<int32_t> g_encode_fault_countdown{-1};

extern "C" int mmx_kv_codec_inject_encode_error(int32_t countdown) {
    g_encode_fault_countdown.store(countdown, std::memory_order_release);
    return 0;
}

static bool consume_encode_fault() {
    int32_t cd = g_encode_fault_countdown.load(std::memory_order_acquire);
    if (cd < 0) return false;
    while (true) {
        if (cd == 0) {
            g_encode_fault_countdown.store(-1, std::memory_order_release);
            return true;
        }
        if (g_encode_fault_countdown.compare_exchange_weak(
                cd, cd - 1, std::memory_order_acq_rel,
                std::memory_order_acquire)) {
            return false;
        }
        if (cd < 0) return false;
    }
}

namespace mmx {
namespace kv {

void rope_rotate_vec(const float* x, float* y, uint64_t heads, uint64_t head_dim,
                     uint64_t rotary_dim, uint64_t pos, float freq_base,
                     bool inverse) {
    std::memcpy(y, x, heads * head_dim * sizeof(float));
    const float step = std::pow(freq_base, -2.0f / static_cast<float>(rotary_dim));
    const uint64_t half = rotary_dim / 2;
    for (uint64_t h = 0; h < heads; ++h) {
        float theta = static_cast<float>(pos);
        for (uint64_t j = 0; j < half; ++j) {
            const float c = std::cos(theta);
            const float s = inverse ? -std::sin(theta) : std::sin(theta);
            const float a = x[h * head_dim + j];
            const float b = x[h * head_dim + j + half];
            y[h * head_dim + j] = a * c - b * s;
            y[h * head_dim + j + half] = a * s + b * c;
            theta *= step;
        }
    }
}

namespace {

constexpr char kMagic[8] = {'M', 'M', 'X', 'K', 'V', 'B', 'C', '1'};

inline double unpack_code_value(uint8_t packed, uint32_t j, uint32_t top) {
    const uint8_t nib = (j & 1) ? uint8_t(packed >> 4) : uint8_t(packed & 0x0F);
    return 2.0 * double(nib) - double(top);
}

inline void pack_code(const double* z, uint32_t m, uint32_t top, uint8_t* out) {
    for (uint32_t j = 0; j < m; j += 2) {
        const long i0 = std::lrint((z[j] + double(top)) / 2.0);
        const long i1 = std::lrint((z[j + 1] + double(top)) / 2.0);
        long a = std::clamp(i0, long(0), long(top));
        long b = std::clamp(i1, long(0), long(top));
        if (top == 1) { a = std::clamp(a, long(0), long(1)); b = std::clamp(b, long(0), long(1)); }
        out[j / 2] = uint8_t((a & 0x0F) | ((b & 0x0F) << 4));
    }
}


void exact_hist_ptr(mmx_kv_cache* c, uint32_t layer, uint64_t kh, uint64_t j,
                    const float** kp, const float** vp) {
    if (j < c->sinks) {
        const uint64_t off = (j * kLayers + layer) * kW + kh * kD;
        *kp = c->sink_k + off;
        *vp = c->sink_v + off;
    } else {
        const uint64_t slot = j % c->window;
        const uint64_t off = (slot * kLayers + layer) * kW + kh * kD;
        *kp = c->win_k + off;
        *vp = c->win_v + off;
    }
}

double rope_mu_dot(const float* q, const float* mu, uint64_t pos) {
    float off[kD];
    rope_rotate_vec(mu, off, 1, kD, kRopeDims, pos, kRopeBase, false);
    double s = 0.0;
    for (uint64_t d = 0; d < kD; ++d) s += double(q[d]) * double(off[d]);
    return s;
}

void restore_touched(mmx_kv_cache* c) {
    const uint64_t row_floats = kLayers * kW;
    for (uint64_t slot = 0; slot < c->window; ++slot) {
        if (!c->undo_saved[slot]) continue;
        const int64_t old = c->undo_pos[slot];
        c->win_pos[slot] = old;
        if (old >= 0) {
            std::memcpy(c->win_k + slot * row_floats, c->undo_k + slot * row_floats,
                        row_floats * sizeof(float));
            std::memcpy(c->win_v + slot * row_floats, c->undo_v + slot * row_floats,
                        row_floats * sizeof(float));
        }
        c->undo_saved[slot] = 0;
    }
}

void clear_undo(mmx_kv_cache* c) {
    for (uint64_t slot = 0; slot < c->window; ++slot) {
        c->undo_saved[slot] = 0;
        c->undo_pos[slot] = -1;
    }
}

int encode_token(mmx_kv_cache* c, const float* const* k_layers,
                 const float* const* v_layers, uint64_t idx, uint64_t pos,
                 const int32_t* cancel) {
    if (consume_encode_fault()) return MMX_E_IO;
    const Codec& co = c->codec;
    const uint32_t m = co.m;
    const uint32_t top = c->top;
    float* h = c->enc_h;
    float* yb = c->enc_y;
    std::memset(h, 0, m * sizeof(float));
    for (uint64_t l = 0; l < kLayers; ++l) {
        const float* k = k_layers[l] + idx * kW;
        const float* v = v_layers[l] + idx * kW;
        // Normalize keys (RoPE mean removed) and values into the shared target.
        for (uint64_t kh = 0; kh < kHeads; ++kh) {
            float off[kD];
            rope_rotate_vec(co.mu.data() + (l * kHeads + kh) * kD, off, 1, kD,
                            kRopeDims, pos, kRopeBase, false);
            const float inv = 1.0f / co.kscale[l];
            for (uint64_t d = 0; d < kD; ++d) {
                yb[kh * kD + d] = (k[kh * kD + d] - off[d]) * inv;
            }
        }
        const float invv = 1.0f / co.vscale[l];
        for (uint64_t d = 0; d < kW; ++d) yb[kW + d] = v[d] * invv;
        const uint64_t col0 = l * 1024;
        for (uint64_t d = 0; d < 1024; ++d) {
            const float yd = yb[d] - co.c[col0 + d];
            const float* wrow = co.Wt.data() + (col0 + d) * m;
            for (uint32_t j = 0; j < m; ++j) h[j] += yd * wrow[j];
        }
    }
    if (cancel_requested(cancel)) return MMX_E_CANCELLED;
    // Seed z = quantize(h Gk) on the odd level grid [-top, top] step 2.
    double* z = c->attn_g;
    double* g = c->attn_zbar;
    for (uint32_t j = 0; j < m; ++j) {
        double acc = 0.0;
        for (uint32_t k = 0; k < m; ++k) acc += double(h[k]) * double(co.Gk[k * m + j]);
        long idxv = std::lrint((acc + double(top)) / 2.0);
        idxv = std::clamp(idxv, long(0), long(top));
        z[j] = 2.0 * double(idxv) - double(top);
    }
    // Two greedy sweeps under the fixed decoder.
    for (int sweep = 0; sweep < 2; ++sweep) {
        for (uint32_t k = 0; k < m; ++k) {
            double acc = 0.0;
            for (uint32_t j = 0; j < m; ++j) acc += double(co.G[k * m + j]) * z[j];
            g[k] = acc;
        }
        for (uint32_t j = 0; j < m; ++j) {
            if ((j & 63) == 0 && cancel_requested(cancel)) return MMX_E_CANCELLED;
            const double gjj = double(co.G[j * m + j]);
            const double base = 2.0 * g[j] - 2.0 * double(h[j]);
            double best_delta = 0.0;
            double best_cost = 0.0;
            if (z[j] + 2.0 <= double(top) + 0.5) {
                const double cost = base * 2.0 + 4.0 * gjj;
                if (cost < best_cost) { best_cost = cost; best_delta = 2.0; }
            }
            if (z[j] - 2.0 >= -double(top) - 0.5) {
                const double cost = base * (-2.0) + 4.0 * gjj;
                if (cost < best_cost) { best_cost = cost; best_delta = -2.0; }
            }
            if (best_delta != 0.0) {
                z[j] += best_delta;
                for (uint32_t k = 0; k < m; ++k) {
                    g[k] += best_delta * double(co.G[k * m + j]);
                }
            }
        }
    }
    pack_code(z, m, top, c->codes + pos * (m / 2));
    return MMX_OK;
}

void decode_token_layers(mmx_kv_cache* c, uint64_t pos, uint64_t slot) {
    const Codec& co = c->codec;
    const uint32_t m = co.m;
    const double* z = c->attn_g;
    // Unpack to double z (reuse attn_g copy; called outside attention).
    for (uint32_t j = 0; j < m; ++j) {
        const uint8_t* code = c->codes + pos * (m / 2);
        const uint8_t packed = code[j / 2];
        const uint8_t nib = (j & 1) ? uint8_t(packed >> 4) : uint8_t(packed & 0x0F);
        c->attn_g[j] = 2.0 * double(nib) - double(c->top);
    }
    for (uint64_t l = 0; l < kLayers; ++l) {
        const uint64_t col0 = l * 1024;
        for (uint64_t kh = 0; kh < kHeads; ++kh) {
            float off[kD];
            rope_rotate_vec(co.mu.data() + (l * kHeads + kh) * kD, off, 1, kD,
                            kRopeDims, pos, kRopeBase, false);
            const float sk = co.kscale[l];
            for (uint64_t e = 0; e < kD; ++e) {
                const uint64_t col = col0 + kh * kD + e;
                double y = double(co.c[col]);
                for (uint32_t j = 0; j < m; ++j)
                    y += z[j] * double(co.Wt[col * m + j]);
                c->win_k[(slot * kLayers + l) * kW + kh * kD + e] =
                    float(double(off[e]) + double(sk) * y);
            }
        }
        const float sv = co.vscale[l];
        for (uint64_t e = 0; e < kW; ++e) {
            const uint64_t col = col0 + kW + e;
            double y = double(co.c[col]);
            for (uint32_t j = 0; j < m; ++j)
                y += z[j] * double(co.Wt[col * m + j]);
            c->win_v[(slot * kLayers + l) * kW + e] = float(double(sv) * y);
        }
    }
}

} // namespace

int codec_load(const char* path, Codec* out, int* err) {
    if (err) *err = MMX_E_IO;
    if (!path || !out) return MMX_E_INVALID;
    FILE* f = std::fopen(path, "rb");
    if (!f) return MMX_E_IO;
    char magic[8];
    uint32_t hdr[8]{};
    uint64_t D = 0;
    bool ok = std::fread(magic, 1, 8, f) == 8 &&
              std::memcmp(magic, kMagic, 8) == 0 &&
              std::fread(hdr, sizeof(uint32_t), 8, f) == 8 &&
              std::fread(&D, sizeof(uint64_t), 1, f) == 1;
    const uint32_t version = hdr[0], m = hdr[1], levels = hdr[2];
    const uint32_t layers = hdr[3], heads = hdr[4], hd = hdr[5];
    if (!ok || version != 1 || layers != kLayers || heads != kHeads ||
        hd != kD || D != kLayersD || m == 0 || (m & 1) || m > 2048 ||
        levels < 2 || levels > 16) {
        std::fclose(f);
        return MMX_E_IO;
    }
    Codec co;
    co.m = m;
    co.levels = levels;
    const uint64_t mu_n = uint64_t(kLayers) * kHeads * kD;
    std::vector<float> mu(mu_n), ks(kLayers), vs(kLayers), c(D),
        Wt(uint64_t(D) * m), Gk(uint64_t(m) * m);
    ok = std::fread(mu.data(), sizeof(float), mu_n, f) == mu_n &&
         std::fread(ks.data(), sizeof(float), kLayers, f) == kLayers &&
         std::fread(vs.data(), sizeof(float), kLayers, f) == kLayers &&
         std::fread(c.data(), sizeof(float), D, f) == D &&
         std::fread(Wt.data(), sizeof(float), uint64_t(D) * m, f) == uint64_t(D) * m &&
         std::fread(Gk.data(), sizeof(float), uint64_t(m) * m, f) == uint64_t(m) * m;
    std::fclose(f);
    if (!ok) return MMX_E_IO;
    co.mu = std::move(mu);
    co.kscale = std::move(ks);
    co.vscale = std::move(vs);
    co.c = std::move(c);
    co.Wt = std::move(Wt);
    co.Gk = std::move(Gk);
    co.G.assign(uint64_t(m) * m, 0.0f);
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < m; ++j) {
            double acc = 0.0;
            for (uint64_t d = 0; d < D; ++d)
                acc += double(co.Wt[d * m + i]) * double(co.Wt[d * m + j]);
            co.G[uint64_t(i) * m + j] = float(acc);
        }
    }
    co.bytes = mu_n * 4 + kLayers * 8 + D * 4 +
               (uint64_t(D) * m + 2ull * uint64_t(m) * m) * 4 + 40;
    co.loaded = true;
    *out = std::move(co);
    if (err) *err = MMX_OK;
    return MMX_OK;
}

void shared_reset(mmx_kv_cache* c) {
    if (c->win_pos) {
        for (uint64_t i = 0; i < c->window; ++i) c->win_pos[i] = -1;
    }
    if (c->undo_saved) clear_undo(c);
}

int shared_begin_tx(mmx_kv_cache* c) {
    if (!c->undo_saved) return MMX_E_INVALID;
    clear_undo(c);
    return MMX_OK;
}

void shared_commit_tx(mmx_kv_cache* c) {
    if (c->undo_saved) clear_undo(c);
}

int shared_rollback_tx(mmx_kv_cache* c) {
    if (!c->undo_saved) return MMX_E_INVALID;
    restore_touched(c);
    return MMX_OK;
}

int shared_append(mmx_kv_cache* c, uint64_t past, uint64_t n_positions,
                  const float* const* k_layers, const float* const* v_layers,
                  const int32_t* cancel) {
    const uint64_t t0 = now_ns();
    const uint64_t row_floats = kLayers * kW;
    if (!c->tx_active) clear_undo(c);
    if (past != c->length) return MMX_E_STATE;
    if (n_positions > c->capacity - c->length) return MMX_E_RANGE;
    // Phase 1: encode all tokens into the code array at positions >= length;
    // these rows are not logically visible until length advances. Any cancel
    // or encode failure returns here without touching exact sink/window rows
    // or transaction undo state.
    for (uint64_t i = 0; i < n_positions; ++i) {
        if (cancel_requested(cancel)) return MMX_E_CANCELLED;
        const int rc = encode_token(c, k_layers, v_layers, i, past + i, cancel);
        if (rc != MMX_OK) return rc;
    }
    if (cancel_requested(cancel)) return MMX_E_CANCELLED;
    // Phase 2: infallible commit of exact rows and transaction-scoped undo.
    // Undo snapshots the first pre-transaction value of each touched slot, so
    // rollback_tx can restore all successful appends in this transaction.
    for (uint64_t i = 0; i < n_positions; ++i) {
        const uint64_t pos = past + i;
        if (pos < c->sinks) {
            for (uint64_t l = 0; l < kLayers; ++l) {
                std::memcpy(c->sink_k + (pos * kLayers + l) * kW,
                            k_layers[l] + i * kW, kW * sizeof(float));
                std::memcpy(c->sink_v + (pos * kLayers + l) * kW,
                            v_layers[l] + i * kW, kW * sizeof(float));
            }
        } else {
            const uint64_t slot = pos % c->window;
            if (!c->undo_saved[slot]) {
                c->undo_saved[slot] = 1;
                c->undo_pos[slot] = c->win_pos[slot];
                if (c->win_pos[slot] >= 0) {
                    std::memcpy(c->undo_k + slot * row_floats,
                                c->win_k + slot * row_floats, row_floats * sizeof(float));
                    std::memcpy(c->undo_v + slot * row_floats,
                                c->win_v + slot * row_floats, row_floats * sizeof(float));
                }
            }
            for (uint64_t l = 0; l < kLayers; ++l) {
                std::memcpy(c->win_k + (slot * kLayers + l) * kW,
                            k_layers[l] + i * kW, kW * sizeof(float));
                std::memcpy(c->win_v + (slot * kLayers + l) * kW,
                            v_layers[l] + i * kW, kW * sizeof(float));
            }
            c->win_pos[slot] = int64_t(pos);
        }
    }
    c->length = past + n_positions;
    ++c->append_count;
    c->quantize_ns += now_ns() - t0;
    c->encode_ops += n_positions * (uint64_t(c->m_vars) * kLayersD +
                                    uint64_t(c->m_vars) * uint64_t(c->m_vars) * 4);
    if (!c->tx_active) clear_undo(c);
    return MMX_OK;
}

void shared_rollback_fill(mmx_kv_cache* c, uint64_t new_length) {
    if (!c->codec.loaded || !c->win_pos) return;
    clear_undo(c);
    const uint64_t start = new_length > c->window ? new_length - c->window : 0;
    const uint64_t first = std::max<uint64_t>(c->sinks, start);
    for (uint64_t p = first; p < new_length; ++p) {
        const uint64_t slot = p % c->window;
        if (c->win_pos[slot] == int64_t(p)) continue;
        decode_token_layers(c, p, slot);
        c->win_pos[slot] = int64_t(p);
    }
}

int shared_attention(mmx_kv_cache* c, uint32_t layer, const float* q_rope,
                     uint64_t past, const float* local_k, const float* local_v,
                     uint64_t P, float* context_out, const int32_t* cancel) {
    const Codec& co = c->codec;
    const uint32_t m = co.m;
    const float sk = co.kscale[layer];
    const float sv = co.vscale[layer];
    const uint64_t col_k = layer * 1024;
    const uint64_t col_v = layer * 1024 + kW;
    const uint64_t sink_end = std::min<uint64_t>(c->sinks, past);
    const uint64_t code_end = past > c->window
        ? std::max<uint64_t>(sink_end, past - c->window)
        : sink_end;
    const uint64_t win_start = code_end;
    float* scratch = c->scores;
    for (uint64_t i = 0; i < P; ++i) {
        for (uint64_t h = 0; h < kQHeads; ++h) {
            if (cancel_requested(cancel)) return MMX_E_CANCELLED;
            const uint64_t kh = h / 4;
            const uint64_t hcol = col_k + kh * kD;
            const float* q = q_rope + i * kHidden + h * kD;
            double* g = c->attn_g;
            for (uint32_t j = 0; j < m; ++j) g[j] = 0.0;
            for (uint64_t e = 0; e < kD; ++e) {
                const double qe = double(q[e]) * double(sk);
                const float* wrow = co.Wt.data() + (hcol + e) * m;
                for (uint32_t j = 0; j < m; ++j) g[j] += qe * double(wrow[j]);
            }
            double const_c = 0.0;
            for (uint64_t e = 0; e < kD; ++e)
                const_c += double(q[e]) * double(co.c[hcol + e]) * double(sk);
            const float* mu = co.mu.data() + (layer * kHeads + kh) * kD;
            float maximum = -std::numeric_limits<float>::infinity();
            // Sinks (exact).
            for (uint64_t j = 0; j < sink_end; ++j) {
                const float* kp;
                const float* vp;
                exact_hist_ptr(c, layer, kh, j, &kp, &vp);
                double dot = 0.0;
                for (uint64_t d = 0; d < kD; ++d) dot += double(q[d]) * double(kp[d]);
                scratch[j] = float(dot) * kAttnScale;
                maximum = std::max(maximum, scratch[j]);
            }
            // Shared-code tokens (direct code-space scoring, no reconstruction).
            for (uint64_t j = sink_end; j < code_end; ++j) {
                if (((j - sink_end) & 255) == 0 && cancel_requested(cancel))
                    return MMX_E_CANCELLED;
                const uint8_t* code = c->codes + j * (m / 2);
                double zdot = 0.0;
                for (uint32_t k = 0; k < m; ++k) {
                    zdot += unpack_code_value(code[k / 2], k, c->top) * g[k];
                }
                const double off = rope_mu_dot(q, mu, j);
                scratch[j] = float(const_c + off + zdot) * kAttnScale;
                maximum = std::max(maximum, scratch[j]);
            }
            // Exact recent window.
            for (uint64_t j = win_start; j < past; ++j) {
                const uint64_t slot = j % c->window;
                if (c->win_pos[slot] != int64_t(j)) return MMX_E_INVALID;
                const uint64_t off = (slot * kLayers + layer) * kW + kh * kD;
                const float* kp = c->win_k + off;
                double dot = 0.0;
                for (uint64_t d = 0; d < kD; ++d) dot += double(q[d]) * double(kp[d]);
                scratch[j] = float(dot) * kAttnScale;
                maximum = std::max(maximum, scratch[j]);
            }
            // Local new rows (exact, causal).
            for (uint64_t j = 0; j < i + 1; ++j) {
                const float* kp = local_k + j * kW + kh * kD;
                double dot = 0.0;
                for (uint64_t d = 0; d < kD; ++d) dot += double(q[d]) * double(kp[d]);
                scratch[past + j] = float(dot) * kAttnScale;
                maximum = std::max(maximum, scratch[past + j]);
            }
            const uint64_t valid = past + i + 1;
            double denominator = 0.0;
            for (uint64_t j = 0; j < valid; ++j) {
                scratch[j] = std::exp(scratch[j] - maximum);
                denominator += scratch[j];
            }
            const float inv = 1.0f / float(denominator);
            for (uint64_t j = 0; j < valid; ++j) scratch[j] *= inv;

            double acc[256];
            for (uint64_t d = 0; d < kD; ++d) acc[d] = 0.0;
            // Exact sinks values.
            for (uint64_t j = 0; j < sink_end; ++j) {
                const float* kp;
                const float* vp;
                exact_hist_ptr(c, layer, kh, j, &kp, &vp);
                const double prob = double(scratch[j]);
                for (uint64_t d = 0; d < kD; ++d) acc[d] += prob * double(vp[d]);
            }
            // Shared-code value aggregation in code space: zbar = sum p_j z_j.
            double* zbar = c->attn_zbar;
            for (uint32_t k = 0; k < m; ++k) zbar[k] = 0.0;
            double code_prob = 0.0;
            for (uint64_t j = sink_end; j < code_end; ++j) {
                const double prob = double(scratch[j]);
                if (prob == 0.0) continue;
                code_prob += prob;
                const uint8_t* code = c->codes + j * (m / 2);
                for (uint32_t k = 0; k < m; ++k) {
                    zbar[k] += prob * unpack_code_value(code[k / 2], k, c->top);
                }
            }
            if (code_prob != 0.0) {
                const uint64_t vcol = col_v + kh * kD;
                for (uint64_t e = 0; e < kD; ++e) {
                    double val = double(co.c[vcol + e]) * code_prob;
                    const float* wrow = co.Wt.data() + (vcol + e) * m;
                    for (uint32_t k = 0; k < m; ++k) val += zbar[k] * double(wrow[k]);
                    acc[e] += double(sv) * val;
                }
            }
            // Exact recent window values.
            for (uint64_t j = win_start; j < past; ++j) {
                const uint64_t slot = j % c->window;
                const uint64_t off = (slot * kLayers + layer) * kW + kh * kD;
                const float* vp = c->win_v + off;
                const double prob = double(scratch[j]);
                for (uint64_t d = 0; d < kD; ++d) acc[d] += prob * double(vp[d]);
            }
            // Local values.
            for (uint64_t j = 0; j < i + 1; ++j) {
                const float* vp = local_v + j * kW + kh * kD;
                const double prob = double(scratch[past + j]);
                for (uint64_t d = 0; d < kD; ++d) acc[d] += prob * double(vp[d]);
            }
            float* dst = context_out + i * kHidden + h * kD;
            for (uint64_t d = 0; d < kD; ++d) dst[d] = float(acc[d]);
        }
    }
    return MMX_OK;
}

} // namespace kv
} // namespace mmx
