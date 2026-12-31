// Independent test-only double-precision oracle for the Qwen3.5 2B block 3
// full-attention layer (no engine code, no ggml). Reads GGUF payload rows
// directly, stores dataflow intermediates as float32 and evaluates each
// operator in double precision. Test oracle only.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr int kTensorCount = 11;
constexpr uint64_t H = 2048, D = 256, KV = 512, F = 6144;
constexpr uint64_t kHeads = 8, kKvHeads = 2, kRopeDim = 64;
constexpr double kFreqBase = 10000000.0;

enum {
    T_NORM = 0, T_Q, T_K, T_V, T_Q_NORM, T_K_NORM, T_OUT,
    T_POST_NORM, T_FFN_GATE, T_FFN_UP, T_FFN_DOWN
};

struct Desc {
    uint64_t file_offset, bytes, ne0, ne1;
    int32_t type, reserved;
};

struct Params {
    const char* path;
    Desc tensors[kTensorCount];
    uint32_t n_positions;
    uint32_t past_length;
    float rms_eps;
};

struct Io {
    const float* x;
    const float* k_cache_in;
    const float* v_cache_in;
    float* k_cache_out;
    float* v_cache_out;
    float* attn_norm;
    float* q_gate;
    float* q;
    float* gate;
    float* k;
    float* v;
    float* q_norm;
    float* k_norm;
    float* q_rope;
    float* k_rope;
    float* scores;
    float* probabilities;
    float* attn_context;
    float* gate_sigmoid;
    float* attn_gated;
    float* attn_out;
    float* residual1;
    float* post_norm;
    float* ffn_gate;
    float* ffn_up;
    float* ffn_act;
    float* ffn_down;
    float* block_out;
};

double half_to_double(uint16_t h) {
    const int exp = (h >> 10) & 31;
    double v;
    if (exp == 0) v = std::ldexp(static_cast<double>(h & 1023), -24);
    else if (exp == 31) v = (h & 1023) ? NAN : INFINITY;
    else v = std::ldexp(static_cast<double>(1024 + (h & 1023)), exp - 25);
    return (h & 32768) ? -v : v;
}

float f32(double v) { return static_cast<float>(v); }

bool pread_exact(int fd, void* dst, size_t n, uint64_t off) {
    size_t done = 0;
    auto* p = static_cast<uint8_t*>(dst);
    while (done < n) {
        const ssize_t k = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (k <= 0) return false;
        done += static_cast<size_t>(k);
    }
    return true;
}

uint64_t row_bytes(const Desc& d) {
    if (d.type == 0) return d.ne0 * 4;
    if (d.type == 2) return (d.ne0 / 32) * 18;
    if (d.type == 3) return (d.ne0 / 32) * 20;
    return 0;
}

bool decode_row(const Desc& d, const uint8_t* raw, std::vector<double>& out) {
    const uint64_t cols = d.ne0;
    out.resize(static_cast<size_t>(cols));
    if (d.type == 0) {
        for (uint64_t i = 0; i < cols; ++i) {
            float v;
            std::memcpy(&v, raw + i * 4, 4);
            out[static_cast<size_t>(i)] = static_cast<double>(v);
        }
        return true;
    }
    if (d.type == 2) {
        for (uint64_t b = 0; b < cols / 32; ++b) {
            const uint8_t* p = raw + b * 18;
            uint16_t h;
            std::memcpy(&h, p, 2);
            const double dd = half_to_double(h);
            for (int j = 0; j < 16; ++j) {
                const int lo = static_cast<int>(p[2 + j] & 15) - 8;
                const int hi = static_cast<int>(p[2 + j] >> 4) - 8;
                out[static_cast<size_t>(b * 32 + j)] = dd * static_cast<double>(lo);
                out[static_cast<size_t>(b * 32 + 16 + j)] = dd * static_cast<double>(hi);
            }
        }
        return true;
    }
    if (d.type == 3) {
        for (uint64_t b = 0; b < cols / 32; ++b) {
            const uint8_t* p = raw + b * 20;
            uint16_t hd, hm;
            std::memcpy(&hd, p, 2);
            std::memcpy(&hm, p + 2, 2);
            const double dd = half_to_double(hd), mm = half_to_double(hm);
            for (int j = 0; j < 16; ++j) {
                const int lo = static_cast<int>(p[4 + j] & 15);
                const int hi = static_cast<int>(p[4 + j] >> 4);
                out[static_cast<size_t>(b * 32 + j)] = dd * lo + mm;
                out[static_cast<size_t>(b * 32 + 16 + j)] = dd * hi + mm;
            }
        }
        return true;
    }
    return false;
}

void rms_norm(const float* x, const float* w, float* y, uint64_t n, double eps) {
    double sum = 0.0;
    for (uint64_t i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
    const double scale = 1.0 / std::sqrt(sum / static_cast<double>(n) + eps);
    for (uint64_t i = 0; i < n; ++i) {
        y[i] = f32(static_cast<double>(x[i]) * scale * static_cast<double>(w[i]));
    }
}

void rope_apply(const float* x, float* y, uint64_t heads, uint64_t pos) {
    std::memcpy(y, x, heads * D * sizeof(float));
    const double step = std::pow(kFreqBase, -2.0 / 64.0);
    for (uint64_t h = 0; h < heads; ++h) {
        double theta = static_cast<double>(pos);
        for (uint64_t j = 0; j < kRopeDim / 2; ++j) {
            const double c = std::cos(theta), s = std::sin(theta);
            const double a = x[h * D + j], b = x[h * D + j + kRopeDim / 2];
            y[h * D + j] = f32(a * c - b * s);
            y[h * D + j + kRopeDim / 2] = f32(a * s + b * c);
            theta *= step;
        }
    }
}

} // namespace

extern "C" int oracle_qwen35_attention(const Params* p, const Io* io) {
    if (!p || !io || !p->path || !io->x || !io->block_out ||
        p->n_positions < 1 || p->n_positions > 16) return -1;
    const uint64_t P = p->n_positions, past = p->past_length, N = past + P;
    const int fd = ::open(p->path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -2;
    bool ok = true;

    auto read_vector = [&](int id, uint64_t expected, std::vector<float>& dst) {
        const Desc& d = p->tensors[id];
        if (d.type != 0 || d.ne0 != expected || d.ne1 != 1 ||
            d.bytes != expected * 4) { ok = false; return; }
        dst.resize(static_cast<size_t>(expected));
        if (!pread_exact(fd, dst.data(), static_cast<size_t>(d.bytes), d.file_offset))
            ok = false;
    };
    std::vector<float> w_norm, w_post, w_qnorm, w_knorm;
    read_vector(T_NORM, H, w_norm);
    read_vector(T_POST_NORM, H, w_post);
    read_vector(T_Q_NORM, D, w_qnorm);
    read_vector(T_K_NORM, D, w_knorm);
    if (!ok) { ::close(fd); return -3; }

    auto matvec = [&](int id, const std::vector<float>& x, std::vector<float>& y) {
        const Desc& d = p->tensors[id];
        const uint64_t cols = d.ne0, rows = d.ne1, rb = row_bytes(d);
        if (rb == 0 || cols == 0 || rows == 0) { ok = false; return; }
        y.assign(static_cast<size_t>(P * rows), 0.0f);
        std::vector<uint8_t> raw(static_cast<size_t>(rb));
        std::vector<double> w;
        for (uint64_t r = 0; r < rows; ++r) {
            if (!pread_exact(fd, raw.data(), static_cast<size_t>(rb),
                             d.file_offset + r * rb) ||
                !decode_row(d, raw.data(), w)) { ok = false; return; }
            for (uint64_t t = 0; t < P; ++t) {
                const float* xp = x.data() + t * cols;
                double acc = 0.0;
                for (uint64_t c = 0; c < cols; ++c)
                    acc += w[static_cast<size_t>(c)] * static_cast<double>(xp[c]);
                y[static_cast<size_t>(t * rows + r)] = f32(acc);
            }
        }
    };

    std::vector<float> attn_norm(P * H);
    for (uint64_t t = 0; t < P; ++t)
        rms_norm(io->x + t * H, w_norm.data(), attn_norm.data() + t * H, H, p->rms_eps);

    std::vector<float> q_gate, k_raw, v_raw;
    matvec(T_Q, attn_norm, q_gate);
    matvec(T_K, attn_norm, k_raw);
    matvec(T_V, attn_norm, v_raw);
    if (!ok) { ::close(fd); return -4; }

    std::vector<float> q_raw(P * H), gate(P * H), q(P * H), k(P * KV), v(P * KV);
    for (uint64_t t = 0; t < P; ++t) {
        for (uint64_t h = 0; h < kHeads; ++h) {
            std::memcpy(q_raw.data() + t * H + h * D,
                        q_gate.data() + t * 4096 + h * 512, D * 4);
            std::memcpy(gate.data() + t * H + h * D,
                        q_gate.data() + t * 4096 + h * 512 + D, D * 4);
        }
        std::memcpy(k.data() + t * KV, k_raw.data() + t * KV, KV * 4);
        std::memcpy(v.data() + t * KV, v_raw.data() + t * KV, KV * 4);
    }
    std::vector<float> q_norm(P * H), k_norm(P * KV);
    for (uint64_t t = 0; t < P; ++t) {
        for (uint64_t h = 0; h < kHeads; ++h)
            rms_norm(q_raw.data() + t * H + h * D, w_qnorm.data(),
                     q_norm.data() + t * H + h * D, D, p->rms_eps);
        for (uint64_t h = 0; h < kKvHeads; ++h)
            rms_norm(k.data() + t * KV + h * D, w_knorm.data(),
                     k_norm.data() + t * KV + h * D, D, p->rms_eps);
    }
    std::vector<float> q_rope(P * H), k_rope(P * KV);
    for (uint64_t t = 0; t < P; ++t) {
        rope_apply(q_norm.data() + t * H, q_rope.data() + t * H, kHeads, past + t);
        rope_apply(k_norm.data() + t * KV, k_rope.data() + t * KV, kKvHeads, past + t);
    }

    std::vector<float> k_cache(N * KV), v_cache(N * KV);
    if (past) {
        std::memcpy(k_cache.data(), io->k_cache_in, past * KV * 4);
        std::memcpy(v_cache.data(), io->v_cache_in, past * KV * 4);
    }
    for (uint64_t t = 0; t < P; ++t) {
        std::memcpy(k_cache.data() + (past + t) * KV, k_rope.data() + t * KV, KV * 4);
        std::memcpy(v_cache.data() + (past + t) * KV, v.data() + t * KV, KV * 4);
    }

    const uint64_t score_count = P * kHeads * N;
    std::vector<float> scores(score_count, -std::numeric_limits<float>::infinity());
    std::vector<float> probabilities(score_count, 0.0f);
    std::vector<float> attn_context(P * H), gate_sigmoid(P * H), attn_gated(P * H);
    for (uint64_t t = 0; t < P; ++t) {
        for (uint64_t h = 0; h < kHeads; ++h) {
            const uint64_t kh = h / (kHeads / kKvHeads);
            const uint64_t base = (t * kHeads + h) * N;
            const uint64_t valid = past + t + 1;
            float maximum = -std::numeric_limits<float>::infinity();
            for (uint64_t j = 0; j < valid; ++j) {
                double dot = 0.0;
                for (uint64_t d = 0; d < D; ++d)
                    dot += static_cast<double>(q_rope[t * H + h * D + d]) *
                           static_cast<double>(k_cache[j * KV + kh * D + d]);
                const float s = f32(static_cast<double>(f32(dot)) * 0.0625);
                scores[base + j] = s;
                if (s > maximum) maximum = s;
            }
            double denominator = 0.0;
            for (uint64_t j = 0; j < valid; ++j) {
                probabilities[base + j] = f32(std::exp(static_cast<double>(scores[base + j]) -
                                                       static_cast<double>(maximum)));
                denominator += static_cast<double>(probabilities[base + j]);
            }
            const double inv = 1.0 / denominator;
            for (uint64_t j = 0; j < valid; ++j)
                probabilities[base + j] = f32(static_cast<double>(probabilities[base + j]) * inv);
            for (uint64_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (uint64_t j = 0; j < valid; ++j)
                    acc += static_cast<double>(probabilities[base + j]) *
                           static_cast<double>(v_cache[j * KV + kh * D + d]);
                const uint64_t idx = t * H + h * D + d;
                attn_context[idx] = f32(acc);
                gate_sigmoid[idx] = f32(1.0 / (1.0 + std::exp(-static_cast<double>(gate[idx]))));
                attn_gated[idx] = f32(static_cast<double>(attn_context[idx]) *
                                      static_cast<double>(gate_sigmoid[idx]));
            }
        }
    }

    std::vector<float> attn_out, residual1(P * H), post_norm(P * H);
    matvec(T_OUT, attn_gated, attn_out);
    if (!ok) { ::close(fd); return -5; }
    for (uint64_t i = 0; i < P * H; ++i)
        residual1[i] = f32(static_cast<double>(io->x[i]) + static_cast<double>(attn_out[i]));
    for (uint64_t t = 0; t < P; ++t)
        rms_norm(residual1.data() + t * H, w_post.data(), post_norm.data() + t * H, H,
                 p->rms_eps);

    std::vector<float> ffn_gate, ffn_up, ffn_act(P * F), ffn_down, block_out(P * H);
    matvec(T_FFN_GATE, post_norm, ffn_gate);
    matvec(T_FFN_UP, post_norm, ffn_up);
    if (!ok) { ::close(fd); return -6; }
    for (uint64_t i = 0; i < P * F; ++i) {
        const double g = static_cast<double>(ffn_gate[i]);
        const double silu = g / (1.0 + std::exp(-g));
        ffn_act[i] = f32(silu * static_cast<double>(ffn_up[i]));
    }
    matvec(T_FFN_DOWN, ffn_act, ffn_down);
    if (!ok) { ::close(fd); return -7; }
    for (uint64_t i = 0; i < P * H; ++i)
        block_out[i] = f32(static_cast<double>(ffn_down[i]) +
                           static_cast<double>(residual1[i]));
    ::close(fd);

    auto copy = [](float* dst, const std::vector<float>& src) {
        if (dst) std::memcpy(dst, src.data(), src.size() * 4);
    };
    if (io->k_cache_out) std::memcpy(io->k_cache_out, k_cache.data(), N * KV * 4);
    if (io->v_cache_out) std::memcpy(io->v_cache_out, v_cache.data(), N * KV * 4);
    copy(io->attn_norm, attn_norm);
    copy(io->q_gate, q_gate);
    copy(io->q, q_raw);
    copy(io->gate, gate);
    copy(io->k, k_raw);
    copy(io->v, v_raw);
    copy(io->q_norm, q_norm);
    copy(io->k_norm, k_norm);
    copy(io->q_rope, q_rope);
    copy(io->k_rope, k_rope);
    copy(io->scores, scores);
    copy(io->probabilities, probabilities);
    copy(io->attn_context, attn_context);
    copy(io->gate_sigmoid, gate_sigmoid);
    copy(io->attn_gated, attn_gated);
    copy(io->attn_out, attn_out);
    copy(io->residual1, residual1);
    copy(io->post_norm, post_norm);
    copy(io->ffn_gate, ffn_gate);
    copy(io->ffn_up, ffn_up);
    copy(io->ffn_act, ffn_act);
    copy(io->ffn_down, ffn_down);
    copy(io->block_out, block_out);
    return 0;
}
