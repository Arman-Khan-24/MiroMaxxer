// MicroMaxxer v0.8 shared cross-layer codec training prototype (native CPU,
// no external framework). Freezes model weights: fits only RoPE key means,
// block scales, PCA subspace, shared int4 codes, least-squares decoder W,c and
// the seed map Gk from captured K/V. Implements a simplified KVBits "mse"
// variant without query/W_O weighted metrics.
#include "kv_cache_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>

namespace mmx {
namespace kv {

namespace {

constexpr double kRidge = 1e-5;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ull);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }
    double uniform() {
        return (double(next() >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
    }
};

double uniform_step(uint32_t levels) {
    switch (levels) {
        case 2: return 1.596;
        case 4: return 0.996;
        case 8: return 0.586;
        case 16: return 0.335;
        default: return 0.335;
    }
}

void orthonormalize(std::vector<double>& P, uint64_t D, uint32_t m, Rng& rng) {
    for (uint32_t j = 0; j < m; ++j) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            for (uint32_t i = 0; i < j; ++i) {
                double dot = 0.0;
                for (uint64_t d = 0; d < D; ++d) dot += P[d * m + i] * P[d * m + j];
                for (uint64_t d = 0; d < D; ++d) P[d * m + j] -= dot * P[d * m + i];
            }
            double norm = 0.0;
            for (uint64_t d = 0; d < D; ++d) norm += P[d * m + j] * P[d * m + j];
            norm = std::sqrt(norm);
            if (norm > 1e-8) {
                for (uint64_t d = 0; d < D; ++d) P[d * m + j] /= norm;
                break;
            }
            for (uint64_t d = 0; d < D; ++d) P[d * m + j] = rng.uniform();
        }
    }
}

// Gaussian elimination with partial pivoting on an M x (M + N) augmented
// matrix stored row-major. Solves A X = B for X into the right block.
bool solve_augmented(std::vector<double>& A, uint32_t M, uint64_t N) {
    const uint64_t W = M + N;
    for (uint32_t col = 0; col < M; ++col) {
        uint32_t piv = col;
        double best = std::fabs(A[uint64_t(col) * W + col]);
        for (uint32_t r = col + 1; r < M; ++r) {
            const double v = std::fabs(A[uint64_t(r) * W + col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-30) return false;
        if (piv != col) {
            for (uint64_t c = col; c < W; ++c)
                std::swap(A[uint64_t(col) * W + c], A[uint64_t(piv) * W + c]);
        }
        const double d = 1.0 / A[uint64_t(col) * W + col];
        for (uint64_t c = col; c < W; ++c) A[uint64_t(col) * W + c] *= d;
        for (uint32_t r = 0; r < M; ++r) {
            if (r == col) continue;
            const double f = A[uint64_t(r) * W + col];
            if (f == 0.0) continue;
            for (uint64_t c = col; c < W; ++c)
                A[uint64_t(r) * W + c] -= f * A[uint64_t(col) * W + c];
        }
    }
    return true;
}

void fit_decoder(const std::vector<double>& z, uint64_t n, uint32_t m,
                 const std::vector<double>& Y, uint64_t D,
                 std::vector<float>& Wt, std::vector<float>& c,
                 std::vector<float>& G, std::vector<float>& Gk) {
    const uint32_t M = m + 1;
    const uint64_t W = M + D;
    std::vector<double> A(uint64_t(M) * W, 0.0);
    // Accumulate normal equations: A top-left = X^T X, right = X^T Y.
    for (uint64_t t = 0; t < n; ++t) {
        const double* zr = z.data() + t * m;
        const double* yr = Y.data() + t * D;
        for (uint32_t i = 0; i < M; ++i) {
            const double xi = i < m ? zr[i] : 1.0;
            double* arow = A.data() + uint64_t(i) * W;
            for (uint32_t j = 0; j < M; ++j) {
                const double xj = j < m ? zr[j] : 1.0;
                arow[j] += xi * xj;
            }
            for (uint64_t d = 0; d < D; ++d) arow[M + d] += xi * yr[d];
        }
    }
    double mean_diag = 0.0;
    for (uint32_t i = 0; i < M; ++i) mean_diag += A[uint64_t(i) * W + i];
    mean_diag /= double(M);
    const double ridge = kRidge * mean_diag;
    for (uint32_t i = 0; i < M; ++i) A[uint64_t(i) * W + i] += ridge;
    if (!solve_augmented(A, M, D)) return;
    Wt.assign(D * m, 0.0f);
    c.assign(D, 0.0f);
    for (uint64_t d = 0; d < D; ++d) {
        for (uint32_t j = 0; j < m; ++j)
            Wt[d * m + j] = float(A[uint64_t(j) * W + M + d]);
        c[d] = float(A[uint64_t(m) * W + M + d]);
    }
    // G = W W^T and Gk = (G + ridge I)^-1.
    G.assign(uint64_t(m) * m, 0.0f);
    std::vector<double> Gd(uint64_t(m) * m, 0.0);
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = i; j < m; ++j) {
            double acc = 0.0;
            for (uint64_t d = 0; d < D; ++d)
                acc += double(Wt[d * m + i]) * double(Wt[d * m + j]);
            Gd[uint64_t(i) * m + j] = Gd[uint64_t(j) * m + i] = acc;
            G[uint64_t(i) * m + j] = G[uint64_t(j) * m + i] = float(acc);
        }
    }
    double diag_mean = 0.0;
    for (uint32_t i = 0; i < m; ++i) diag_mean += Gd[uint64_t(i) * m + i];
    diag_mean /= double(m);
    std::vector<double> Aug(uint64_t(m) * (2 * m), 0.0);
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < m; ++j) Aug[uint64_t(i) * (2 * m) + j] = Gd[uint64_t(i) * m + j];
        Aug[uint64_t(i) * (2 * m) + m + i] = 1.0;
        Aug[uint64_t(i) * (2 * m) + i] += kRidge * diag_mean;
    }
    if (!solve_augmented(Aug, m, m)) return;
    Gk.assign(uint64_t(m) * m, 0.0f);
    for (uint32_t i = 0; i < m; ++i)
        for (uint32_t j = 0; j < m; ++j)
            Gk[uint64_t(i) * m + j] = float(Aug[uint64_t(i) * (2 * m) + m + j]);
}

void compute_h(const std::vector<double>& Y, uint64_t n, uint64_t D,
               const std::vector<float>& Wt, const std::vector<float>& c,
               uint32_t m, std::vector<double>& h) {
    h.assign(n * m, 0.0);
    for (uint64_t t = 0; t < n; ++t) {
        double* hr = h.data() + t * m;
        const double* yr = Y.data() + t * D;
        for (uint64_t d = 0; d < D; ++d) {
            const double yd = yr[d] - double(c[d]);
            const float* wrow = Wt.data() + d * m;
            for (uint32_t j = 0; j < m; ++j) hr[j] += yd * double(wrow[j]);
        }
    }
}

void greedy_refine_one(double* z, const double* h, const float* G,
                       uint32_t m, uint32_t top, int sweeps) {
    std::vector<double> g(m, 0.0);
    for (uint32_t k = 0; k < m; ++k) {
        double acc = 0.0;
        for (uint32_t j = 0; j < m; ++j) acc += double(G[uint64_t(k) * m + j]) * z[j];
        g[k] = acc;
    }
    for (int s = 0; s < sweeps; ++s) {
        for (uint32_t j = 0; j < m; ++j) {
            const double gjj = double(G[uint64_t(j) * m + j]);
            const double base = 2.0 * g[j] - 2.0 * h[j];
            double bd = 0.0, bc = 0.0;
            if (z[j] + 2.0 <= double(top) + 0.5) {
                const double cost = base * 2.0 + 4.0 * gjj;
                if (cost < bc) { bc = cost; bd = 2.0; }
            }
            if (z[j] - 2.0 >= -double(top) - 0.5) {
                const double cost = -base * 2.0 + 4.0 * gjj;
                if (cost < bc) { bc = cost; bd = -2.0; }
            }
            if (bd != 0.0) {
                z[j] += bd;
                for (uint32_t k = 0; k < m; ++k)
                    g[k] += bd * double(G[uint64_t(k) * m + j]);
            }
        }
    }
}

void greedy_refine_all(std::vector<double>& z, const std::vector<double>& h,
                       const std::vector<float>& G, uint64_t n, uint32_t m,
                       uint32_t top, int sweeps) {
    for (uint64_t t = 0; t < n; ++t)
        greedy_refine_one(z.data() + t * m, h.data() + t * m, G.data(), m, top, sweeps);
}

void seed_and_refine(std::vector<double>& z, const std::vector<double>& h,
                     const std::vector<float>& Gk, const std::vector<float>& G,
                     uint64_t n, uint32_t m, uint32_t top, int sweeps) {
    z.assign(n * m, 0.0);
    for (uint64_t t = 0; t < n; ++t) {
        const double* hr = h.data() + t * m;
        double* zr = z.data() + t * m;
        for (uint32_t j = 0; j < m; ++j) {
            double acc = 0.0;
            for (uint32_t k = 0; k < m; ++k)
                acc += hr[k] * double(Gk[uint64_t(k) * m + j]);
            long idx = std::lrint((acc + double(top)) / 2.0);
            idx = std::clamp(idx, long(0), long(top));
            zr[j] = 2.0 * double(idx) - double(top);
        }
    }
    greedy_refine_all(z, h, G, n, m, top, sweeps);
}

} // namespace

int codec_train(const float* k_all, const float* v_all, uint64_t n_tokens,
                uint32_t m_vars, uint32_t levels, uint32_t pca_iters,
                uint32_t seed, const char* out_path,
                mmx_kv_codec_stats* stats) {
    mmx_kv_codec_stats st{};
    st.status = MMX_E_INVALID;
    if (stats) *stats = st;
    const uint64_t kDtotal = kLayersD;
    if (!k_all || !v_all || !out_path || !*out_path || n_tokens < 4 ||
        n_tokens > (UINT64_MAX / (kDtotal * sizeof(double))) ||
        m_vars < 2 || (m_vars & 1) || m_vars > 512 ||
        !(levels == 2 || levels == 4 || levels == 8 || levels == 16)) {
        return MMX_E_INVALID;
    }
    if (pca_iters == 0) pca_iters = 6;
    const uint64_t D = kLayersD;
    const uint64_t n = n_tokens;
    const uint32_t top = levels - 1;
    st.tokens = n;
    st.m_vars = m_vars;
    st.levels = levels;
    st.pca_iters = pca_iters;

    // 1. Pre-RoPE per-head key means.
    std::vector<float> mu(kLayers * kHeads * kD, 0.0f);
    for (uint64_t l = 0; l < kLayers; ++l) {
        for (uint64_t kh = 0; kh < kHeads; ++kh) {
            std::vector<double> acc(kD, 0.0);
            for (uint64_t t = 0; t < n; ++t) {
                const float* row = k_all + (l * n + t) * kW + kh * kD;
                float rot[kD];
                rope_rotate_vec(row, rot, 1, kD, kRopeDims, t, kRopeBase, true);
                for (uint64_t d = 0; d < kD; ++d) acc[d] += double(rot[d]);
            }
            for (uint64_t d = 0; d < kD; ++d)
                mu[(l * kHeads + kh) * kD + d] = float(acc[d] / double(n));
        }
    }

    // 2. Per-block RMS scales and normalized target Y [n][D].
    std::vector<float> kscale(kLayers, 1.0f), vscale(kLayers, 1.0f);
    std::vector<double> Y(n * D, 0.0);
    for (uint64_t l = 0; l < kLayers; ++l) {
        double sk2 = 0.0, sv2 = 0.0;
        for (uint64_t t = 0; t < n; ++t) {
            const float* krow = k_all + (l * n + t) * kW;
            const float* vrow = v_all + (l * n + t) * kW;
            for (uint64_t kh = 0; kh < kHeads; ++kh) {
                float off[kD];
                rope_rotate_vec(mu.data() + (l * kHeads + kh) * kD, off, 1, kD,
                                kRopeDims, t, kRopeBase, false);
                for (uint64_t d = 0; d < kD; ++d) {
                    const double r = double(krow[kh * kD + d]) - double(off[d]);
                    sk2 += r * r;
                }
            }
            for (uint64_t d = 0; d < kW; ++d) sv2 += double(vrow[d]) * double(vrow[d]);
        }
        const double kden = double(n) * double(kW);
        kscale[l] = float(std::sqrt(std::max(1e-24, sk2 / kden)));
        vscale[l] = float(std::sqrt(std::max(1e-24, sv2 / kden)));
        for (uint64_t t = 0; t < n; ++t) {
            const float* krow = k_all + (l * n + t) * kW;
            const float* vrow = v_all + (l * n + t) * kW;
            const uint64_t col0 = l * 1024;
            for (uint64_t kh = 0; kh < kHeads; ++kh) {
                float off[kD];
                rope_rotate_vec(mu.data() + (l * kHeads + kh) * kD, off, 1, kD,
                                kRopeDims, t, kRopeBase, false);
                for (uint64_t d = 0; d < kD; ++d) {
                    Y[t * D + col0 + kh * kD + d] =
                        (double(krow[kh * kD + d]) - double(off[d])) / double(kscale[l]);
                }
            }
            for (uint64_t d = 0; d < kW; ++d)
                Y[t * D + col0 + kW + d] = double(vrow[d]) / double(vscale[l]);
        }
    }
    std::vector<double> mean_y(D, 0.0);
    for (uint64_t t = 0; t < n; ++t)
        for (uint64_t d = 0; d < D; ++d) mean_y[d] += Y[t * D + d];
    for (uint64_t d = 0; d < D; ++d) mean_y[d] /= double(n);
    std::vector<double> Yc(n * D);
    for (uint64_t t = 0; t < n; ++t)
        for (uint64_t d = 0; d < D; ++d) Yc[t * D + d] = Y[t * D + d] - mean_y[d];

    // 3. PCA subspace via orthonormalized subspace iteration.
    Rng rng(uint64_t(seed) * 1000003ull + 17ull);
    const uint32_t m = m_vars;
    std::vector<double> P(D * m);
    for (uint64_t i = 0; i < D * m; ++i) P[i] = rng.uniform();
    orthonormalize(P, D, m, rng);
    std::vector<double> Q(n * m), Pn(D * m);
    for (uint32_t it = 0; it < pca_iters; ++it) {
        std::fill(Q.begin(), Q.end(), 0.0);
        for (uint64_t t = 0; t < n; ++t) {
            const double* yr = Yc.data() + t * D;
            double* qr = Q.data() + t * m;
            for (uint64_t d = 0; d < D; ++d) {
                const double yd = yr[d];
                const double* prow = P.data() + d * m;
                for (uint32_t j = 0; j < m; ++j) qr[j] += yd * prow[j];
            }
        }
        std::fill(Pn.begin(), Pn.end(), 0.0);
        for (uint64_t t = 0; t < n; ++t) {
            const double* yr = Yc.data() + t * D;
            const double* qr = Q.data() + t * m;
            for (uint64_t d = 0; d < D; ++d) {
                const double yd = yr[d];
                double* pr = Pn.data() + d * m;
                for (uint32_t j = 0; j < m; ++j) pr[j] += yd * qr[j];
            }
        }
        P.swap(Pn);
        orthonormalize(P, D, m, rng);
    }
    std::vector<double> u(n * m, 0.0);
    for (uint64_t t = 0; t < n; ++t) {
        const double* yr = Yc.data() + t * D;
        double* ur = u.data() + t * m;
        for (uint64_t d = 0; d < D; ++d) {
            const double yd = yr[d];
            const double* prow = P.data() + d * m;
            for (uint32_t j = 0; j < m; ++j) ur[j] += yd * prow[j];
        }
    }
    // Grid initialisation on the odd level grid.
    std::vector<double> z(n * m, 0.0);
    const double step_mul = uniform_step(levels);
    for (uint32_t j = 0; j < m; ++j) {
        double mean = 0.0;
        for (uint64_t t = 0; t < n; ++t) mean += u[t * m + j];
        mean /= double(n);
        double var = 0.0;
        for (uint64_t t = 0; t < n; ++t) {
            const double v = u[t * m + j] - mean;
            var += v * v;
        }
        const double sd = std::sqrt(std::max(1e-24, var / double(n)));
        const double step = step_mul * sd;
        for (uint64_t t = 0; t < n; ++t) {
            long k = long(std::floor(u[t * m + j] / step + double(levels) / 2.0));
            k = std::clamp(k, long(0), long(top));
            z[t * m + j] = 2.0 * double(k) - double(top);
        }
    }
    std::vector<float> Wt, cvec, G, Gk, G2, Gk2;
    fit_decoder(z, n, m, Y, D, Wt, cvec, G, Gk);
    if (Wt.empty()) { st.status = MMX_E_STATE; if (stats) *stats = st; return MMX_E_STATE; }
    // Alternating greedy code refinement and decoder refits.
    std::vector<double> h;
    for (int round = 0; round < 2; ++round) {
        compute_h(Y, n, D, Wt, cvec, m, h);
        greedy_refine_all(z, h, G, n, m, top, 2);
        fit_decoder(z, n, m, Y, D, Wt, cvec, G, Gk);
        if (Wt.empty()) { st.status = MMX_E_STATE; if (stats) *stats = st; return MMX_E_STATE; }
    }
    // Deployed codes: seed from h Gk then greedy sweeps under fixed decoder.
    compute_h(Y, n, D, Wt, cvec, m, h);
    seed_and_refine(z, h, Gk, G, n, m, top, 2);
    fit_decoder(z, n, m, Y, D, Wt, cvec, G, Gk);
    if (Wt.empty()) { st.status = MMX_E_STATE; if (stats) *stats = st; return MMX_E_STATE; }
    // Errors on training tokens under final decoder.
    double err2 = 0.0, base2 = 0.0, den = 0.0;
    for (uint64_t t = 0; t < n; ++t) {
        for (uint64_t d = 0; d < D; ++d) {
            double pred = double(cvec[d]);
            for (uint32_t j = 0; j < m; ++j)
                pred += z[t * m + j] * double(Wt[d * m + j]);
            const double e = Y[t * D + d] - pred;
            const double e0 = Y[t * D + d] - double(cvec[d]);
            const double e1 = Y[t * D + d] - mean_y[d];
            err2 += e * e;
            base2 += e0 * e0;
            den += e1 * e1;
        }
    }
    const double rel = std::sqrt(err2 / std::max(1e-30, den));
    const double baseline = std::sqrt(base2 / std::max(1e-30, den));
    // Save codec file.
    FILE* f = std::fopen(out_path, "wb");
    if (!f) { st.status = MMX_E_IO; if (stats) *stats = st; return MMX_E_IO; }
    const char magic[8] = {'M', 'M', 'X', 'K', 'V', 'B', 'C', '1'};
    uint32_t hdr[8] = {1u, m, levels, uint32_t(kLayers), uint32_t(kHeads),
                       uint32_t(kD), 1u, 0u};
    uint64_t D64 = D;
    const uint64_t mu_n = uint64_t(kLayers) * kHeads * kD;
    bool ok = std::fwrite(magic, 1, 8, f) == 8 &&
              std::fwrite(hdr, sizeof(uint32_t), 8, f) == 8 &&
              std::fwrite(&D64, sizeof(uint64_t), 1, f) == 1 &&
              std::fwrite(mu.data(), sizeof(float), mu_n, f) == mu_n &&
              std::fwrite(kscale.data(), sizeof(float), kLayers, f) == kLayers &&
              std::fwrite(vscale.data(), sizeof(float), kLayers, f) == kLayers &&
              std::fwrite(cvec.data(), sizeof(float), D, f) == D &&
              std::fwrite(Wt.data(), sizeof(float), uint64_t(D) * m, f) == uint64_t(D) * m &&
              std::fwrite(Gk.data(), sizeof(float), uint64_t(m) * m, f) == uint64_t(m) * m;
    std::fclose(f);
    if (!ok) { st.status = MMX_E_IO; if (stats) *stats = st; return MMX_E_IO; }
    st.codec_bytes = mu_n * 4 + kLayers * 8 + D * 4 +
                     (uint64_t(D) * m + 2ull * uint64_t(m) * m) * 4 + 40;
    st.relative_error = rel;
    st.baseline_error = baseline;
    st.status = MMX_OK;
    if (stats) *stats = st;
    return MMX_OK;
}

} // namespace kv
} // namespace mmx

extern "C" int mmx_kv_codec_train(const float* k_all, const float* v_all,
                                  uint64_t n_tokens, uint32_t m_vars,
                                  uint32_t levels, uint32_t pca_iters,
                                  uint32_t seed, const char* out_path,
                                  mmx_kv_codec_stats* stats) {
    try {
        return mmx::kv::codec_train(k_all, v_all, n_tokens, m_vars, levels,
                                    pca_iters, seed, out_path, stats);
    } catch (const std::bad_alloc&) {
        if (stats) {
            *stats = mmx_kv_codec_stats{};
            stats->status = MMX_E_BUDGET;
        }
        return MMX_E_BUDGET;
    }
}
