// Independent test-only double-precision oracle for the Qwen3.5 2B block 0.
// NOT part of libmmx-tensor; links no engine code and no ggml. Reads GGUF
// tensor payloads directly, decodes rows on demand, stores every intermediate
// as float32 (matching the production dataflow) while computing each operator
// in double precision. Test oracle only.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr int kTensorCount = 14;
constexpr uint64_t kHidden = 2048;
constexpr uint64_t kFfn = 6144;
constexpr uint64_t kHeads = 16;
constexpr uint64_t kHeadDim = 128;
constexpr uint64_t kConvChannels = 6144;
constexpr uint64_t kConvCols = 3;
constexpr uint64_t kConvStateFloats = kConvCols * kConvChannels;
constexpr uint64_t kRecStateFloats = kHeads * kHeadDim * kHeadDim;

enum {
    T_ATTN_NORM = 0,
    T_ATTN_QKV = 1,
    T_ATTN_GATE = 2,
    T_SSM_BETA = 3,
    T_SSM_ALPHA = 4,
    T_SSM_CONV1D = 5,
    T_SSM_DT = 6,
    T_SSM_A = 7,
    T_SSM_NORM = 8,
    T_SSM_OUT = 9,
    T_POST_ATTN_NORM = 10,
    T_FFN_GATE = 11,
    T_FFN_UP = 12,
    T_FFN_DOWN = 13
};

struct TensorDesc {
    uint64_t file_offset;
    uint64_t bytes;
    uint64_t ne0;
    uint64_t ne1;
    int32_t type;
    int32_t reserved;
};

struct BlockParams {
    const char* path;
    TensorDesc tensors[kTensorCount];
    uint32_t n_positions;
    float rms_eps;
};

struct BlockIo {
    const float* x;
    const float* conv_state_init;
    const float* rec_state_init;
    float* conv_state_out;
    float* rec_state_out;
    float* attn_norm;
    float* qkv;
    float* z;
    float* beta;
    float* gate;
    float* conv_out;
    float* q_norm;
    float* k_norm;
    float* v;
    float* gdn_out;
    float* gated_norm;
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
    if (exp == 0) {
        v = std::ldexp(static_cast<double>(h & 1023), -24);
    } else if (exp == 31) {
        v = (h & 1023) ? NAN : INFINITY;
    } else {
        v = std::ldexp(static_cast<double>(1024 + (h & 1023)), exp - 25);
    }
    return (h & 32768) ? -v : v;
}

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

uint64_t row_bytes(const TensorDesc& d) {
    if (d.type == 0) return d.ne0 * 4;
    if (d.type == 2) return (d.ne0 / 32) * 18;
    if (d.type == 3) return (d.ne0 / 32) * 20;
    return 0;
}

bool decode_row(const TensorDesc& d, const uint8_t* raw, std::vector<double>& out) {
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
            const double dd = half_to_double(hd);
            const double mm = half_to_double(hm);
            for (int j = 0; j < 16; ++j) {
                const int lo = static_cast<int>(p[4 + j] & 15);
                const int hi = static_cast<int>(p[4 + j] >> 4);
                out[static_cast<size_t>(b * 32 + j)] = dd * static_cast<double>(lo) + mm;
                out[static_cast<size_t>(b * 32 + 16 + j)] = dd * static_cast<double>(hi) + mm;
            }
        }
        return true;
    }
    return false;
}

float f32(double v) { return static_cast<float>(v); }

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x / (1.0 + std::exp(-x)); }
double softplus(double x) { return (x > 20.0) ? x : std::log1p(std::exp(x)); }

} // namespace

extern "C" {

int oracle_qwen35_block(const BlockParams* p, const BlockIo* io) {
    if (!p || !io || !p->path || !io->x || !io->conv_state_out || !io->rec_state_out ||
        !io->block_out || p->n_positions < 1 || p->n_positions > 16) {
        return -1;
    }
    const uint64_t P = p->n_positions;
    const int fd = ::open(p->path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -2;
    bool ok = true;
    auto read_f32_tensor = [&](int id, size_t expected_floats, std::vector<float>& dst) {
        const TensorDesc& d = p->tensors[id];
        if (d.type != 0 || d.bytes != expected_floats * 4) {
            ok = false;
            return;
        }
        dst.resize(expected_floats);
        if (!pread_exact(fd, dst.data(), static_cast<size_t>(d.bytes), d.file_offset)) ok = false;
    };

    std::vector<float> w_attn_norm, w_post_norm, w_conv, dt_bias, ssm_a, ssm_norm;
    read_f32_tensor(T_ATTN_NORM, kHidden, w_attn_norm);
    read_f32_tensor(T_POST_ATTN_NORM, kHidden, w_post_norm);
    read_f32_tensor(T_SSM_CONV1D, kConvChannels * 4, w_conv);
    read_f32_tensor(T_SSM_DT, kHeads, dt_bias);
    read_f32_tensor(T_SSM_A, kHeads, ssm_a);
    read_f32_tensor(T_SSM_NORM, kHeadDim, ssm_norm);
    if (!ok) {
        ::close(fd);
        return -3;
    }

    auto matvec = [&](int id, const std::vector<float>& x, std::vector<float>& y) {
        const TensorDesc& d = p->tensors[id];
        const uint64_t cols = d.ne0;
        const uint64_t rows = d.ne1;
        const uint64_t rb = row_bytes(d);
        if (rb == 0 || cols == 0 || rows == 0) {
            ok = false;
            return;
        }
        y.assign(static_cast<size_t>(P * rows), 0.0f);
        std::vector<uint8_t> raw(static_cast<size_t>(rb));
        std::vector<double> w;
        for (uint64_t r = 0; r < rows; ++r) {
            if (!pread_exact(fd, raw.data(), static_cast<size_t>(rb),
                             d.file_offset + r * rb) ||
                !decode_row(d, raw.data(), w)) {
                ok = false;
                return;
            }
            for (uint64_t k = 0; k < P; ++k) {
                const float* xp = x.data() + k * cols;
                double acc = 0.0;
                for (uint64_t c = 0; c < cols; ++c) {
                    acc += w[static_cast<size_t>(c)] * static_cast<double>(xp[c]);
                }
                y[static_cast<size_t>(k * rows + r)] = f32(acc);
            }
        }
    };

    std::vector<float> attn_norm(P * kHidden);
    for (uint64_t t = 0; t < P; ++t) {
        const float* xp = io->x + t * kHidden;
        double sum = 0.0;
        for (uint64_t i = 0; i < kHidden; ++i) sum += static_cast<double>(xp[i]) * xp[i];
        const double mean = sum / static_cast<double>(kHidden);
        const double scale = 1.0 / std::sqrt(mean + static_cast<double>(p->rms_eps));
        for (uint64_t i = 0; i < kHidden; ++i) {
            attn_norm[t * kHidden + i] =
                f32(static_cast<double>(xp[i]) * scale * static_cast<double>(w_attn_norm[i]));
        }
    }

    std::vector<float> qkv, z, beta_raw, alpha_raw;
    matvec(T_ATTN_QKV, attn_norm, qkv);
    matvec(T_ATTN_GATE, attn_norm, z);
    matvec(T_SSM_BETA, attn_norm, beta_raw);
    matvec(T_SSM_ALPHA, attn_norm, alpha_raw);
    if (!ok) { ::close(fd); return -4; }

    std::vector<float> beta(P * kHeads), gate(P * kHeads);
    for (uint64_t t = 0; t < P; ++t) {
        for (uint64_t h = 0; h < kHeads; ++h) {
            const size_t i = static_cast<size_t>(t * kHeads + h);
            beta[i] = f32(sigmoid(static_cast<double>(beta_raw[i])));
            gate[i] = f32(softplus(static_cast<double>(alpha_raw[i]) +
                                   static_cast<double>(dt_bias[h])) *
                          static_cast<double>(ssm_a[h]));
        }
    }

    std::vector<float> conv_work(kConvStateFloats, 0.0f);
    if (io->conv_state_init) {
        std::memcpy(conv_work.data(), io->conv_state_init, kConvStateFloats * 4);
    }
    std::vector<float> conv_out(P * kConvChannels);
    for (uint64_t t = 0; t < P; ++t) {
        for (uint64_t c = 0; c < kConvChannels; ++c) {
            double acc = 0.0;
            for (uint64_t k = 0; k < 4; ++k) {
                const uint64_t w = t + k;
                const double xv = (w < kConvCols)
                                      ? static_cast<double>(conv_work[w * kConvChannels + c])
                                      : static_cast<double>(qkv[(w - kConvCols) * kConvChannels + c]);
                acc += xv * static_cast<double>(w_conv[c * 4 + k]);
            }
            conv_out[t * kConvChannels + c] = f32(silu(acc));
        }
    }
    // New conv state = last 3 columns of [old state columns, new qkv tokens].
    for (uint64_t s = 0; s < kConvCols; ++s) {
        const uint64_t col = P + s;
        for (uint64_t c = 0; c < kConvChannels; ++c) {
            float v;
            if (col < kConvCols) v = conv_work[col * kConvChannels + c];
            else v = qkv[(col - kConvCols) * kConvChannels + c];
            conv_work[s * kConvChannels + c] = v;
        }
    }

    std::vector<float> q_norm(P * kHidden), k_norm(P * kHidden), v_buf(P * kHidden);
    const double eps_n = static_cast<double>(p->rms_eps) / 128.0;
    const double inv_sqrt_n = 1.0 / std::sqrt(128.0);
    auto l2_norm = [&](const float* src, float* dst) {
        double sum = 0.0;
        for (uint64_t i = 0; i < kHeadDim; ++i) sum += static_cast<double>(src[i]) * src[i];
        const double scale = 1.0 / std::sqrt(sum / 128.0 + eps_n);
        for (uint64_t i = 0; i < kHeadDim; ++i) {
            dst[i] = f32(static_cast<double>(src[i]) * scale * inv_sqrt_n);
        }
    };
    for (uint64_t t = 0; t < P; ++t) {
        const float* row = conv_out.data() + t * kConvChannels;
        for (uint64_t h = 0; h < kHeads; ++h) {
            const uint64_t hd = h * kHeadDim;
            l2_norm(row + hd, q_norm.data() + t * kHidden + hd);
            l2_norm(row + kHidden + hd, k_norm.data() + t * kHidden + hd);
            std::memcpy(v_buf.data() + t * kHidden + hd, row + 2 * kHidden + hd, kHeadDim * 4);
        }
    }

    std::vector<float> rec_work(kRecStateFloats, 0.0f);
    if (io->rec_state_init) {
        std::memcpy(rec_work.data(), io->rec_state_init, kRecStateFloats * 4);
    }
    std::vector<float> gdn_out(P * kHidden);
    const double gdn_scale = 1.0 / std::sqrt(128.0);
    for (uint64_t t = 0; t < P; ++t) {
        for (uint64_t h = 0; h < kHeads; ++h) {
            const float* qh = q_norm.data() + t * kHidden + h * 128;
            const float* kh = k_norm.data() + t * kHidden + h * 128;
            const float* vh = v_buf.data() + t * kHidden + h * 128;
            const double gamma = std::exp(static_cast<double>(gate[t * kHeads + h]));
            const double bv = static_cast<double>(beta[t * kHeads + h]);
            float* M = rec_work.data() + h * 128 * 128;
            for (uint64_t j = 0; j < 128; ++j) {
                for (uint64_t i = 0; i < 128; ++i) {
                    M[j * 128 + i] = f32(static_cast<double>(M[j * 128 + i]) * gamma);
                }
            }
            for (uint64_t j = 0; j < 128; ++j) {
                double dotk = 0.0;
                for (uint64_t i = 0; i < 128; ++i) {
                    dotk += static_cast<double>(M[j * 128 + i]) * static_cast<double>(kh[i]);
                }
                const double delta = (static_cast<double>(vh[j]) - dotk) * bv;
                double dotq = 0.0;
                for (uint64_t i = 0; i < 128; ++i) {
                    const double updated = static_cast<double>(M[j * 128 + i]) +
                                           static_cast<double>(kh[i]) * delta;
                    M[j * 128 + i] = f32(updated);
                    dotq += static_cast<double>(M[j * 128 + i]) * static_cast<double>(qh[i]);
                }
                gdn_out[t * kHidden + h * 128 + j] = f32(dotq * gdn_scale);
            }
        }
    }

    std::vector<float> gated(P * kHidden);
    for (uint64_t t = 0; t < P; ++t) {
        for (uint64_t h = 0; h < kHeads; ++h) {
            const float* xp = gdn_out.data() + t * kHidden + h * 128;
            const float* gp = z.data() + t * kHidden + h * 128;
            double sum = 0.0;
            for (uint64_t i = 0; i < 128; ++i) sum += static_cast<double>(xp[i]) * xp[i];
            const double scale = 1.0 / std::sqrt(sum / 128.0 + static_cast<double>(p->rms_eps));
            for (uint64_t i = 0; i < 128; ++i) {
                gated[t * kHidden + h * 128 + i] =
                    f32(static_cast<double>(xp[i]) * scale * static_cast<double>(ssm_norm[i]) *
                        silu(static_cast<double>(gp[i])));
            }
        }
    }

    std::vector<float> attn_out, residual1(P * kHidden), post_norm(P * kHidden);
    matvec(T_SSM_OUT, gated, attn_out);
    if (!ok) { ::close(fd); return -5; }
    for (uint64_t i = 0; i < P * kHidden; ++i) {
        residual1[i] = f32(static_cast<double>(io->x[i]) + static_cast<double>(attn_out[i]));
    }
    for (uint64_t t = 0; t < P; ++t) {
        const float* xp = residual1.data() + t * kHidden;
        double sum = 0.0;
        for (uint64_t i = 0; i < kHidden; ++i) sum += static_cast<double>(xp[i]) * xp[i];
        const double scale = 1.0 / std::sqrt(sum / static_cast<double>(kHidden) +
                                             static_cast<double>(p->rms_eps));
        for (uint64_t i = 0; i < kHidden; ++i) {
            post_norm[t * kHidden + i] =
                f32(static_cast<double>(xp[i]) * scale * static_cast<double>(w_post_norm[i]));
        }
    }

    std::vector<float> ffn_gate, ffn_up, ffn_act(P * kFfn), ffn_down, block_out(P * kHidden);
    matvec(T_FFN_GATE, post_norm, ffn_gate);
    matvec(T_FFN_UP, post_norm, ffn_up);
    if (!ok) { ::close(fd); return -6; }
    for (uint64_t i = 0; i < P * kFfn; ++i) {
        ffn_act[i] = f32(silu(static_cast<double>(ffn_gate[i])) * static_cast<double>(ffn_up[i]));
    }
    matvec(T_FFN_DOWN, ffn_act, ffn_down);
    if (!ok) { ::close(fd); return -7; }
    for (uint64_t i = 0; i < P * kHidden; ++i) {
        block_out[i] = f32(static_cast<double>(ffn_down[i]) + static_cast<double>(residual1[i]));
    }
    ::close(fd);

    auto copy = [](float* dst, const std::vector<float>& src) {
        if (dst) std::memcpy(dst, src.data(), src.size() * 4);
    };
    copy(io->conv_state_out, conv_work);
    copy(io->rec_state_out, rec_work);
    copy(io->attn_norm, attn_norm);
    copy(io->qkv, qkv);
    copy(io->z, z);
    copy(io->beta, beta);
    copy(io->gate, gate);
    copy(io->conv_out, conv_out);
    copy(io->q_norm, q_norm);
    copy(io->k_norm, k_norm);
    copy(io->v, v_buf);
    copy(io->gdn_out, gdn_out);
    copy(io->gated_norm, gated);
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

} // extern "C"
