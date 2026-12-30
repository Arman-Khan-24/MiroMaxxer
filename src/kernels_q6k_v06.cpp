// MicroMaxxer v0.6 native Q6_K block decode and row kernels (MicroMaxxer-owned, no ggml).
// Scalar reference and AVX2 kernels use software fp16 decode and double
// accumulation; no heap buffers, no full-row F32 expansion in stream paths.
#include "mmx_q6k_v06.h"
#include "mmx_q6k_internal_v06.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define MMX_Q6K_HAS_AVX2 1
#include <immintrin.h>
#define MMX_Q6K_AVX2 __attribute__((target("avx2,no-fma")))
#else
#define MMX_Q6K_HAS_AVX2 0
#define MMX_Q6K_AVX2
#endif

namespace {

float half_to_float(uint16_t h) {
    const int exp = (h >> 10) & 31;
    float v;
    if (exp == 0) {
        v = std::ldexp(static_cast<float>(h & 1023), -24);
    } else if (exp == 31) {
        v = (h & 1023) ? NAN : INFINITY;
    } else {
        v = std::ldexp(static_cast<float>(1024 + (h & 1023)), exp - 25);
    }
    return (h & 32768) ? -v : v;
}

void q6k_decode_block_scalar(const uint8_t* p, float* out) {
    uint16_t h = 0;
    std::memcpy(&h, p + 208, sizeof(h));
    const float d = half_to_float(h);
    const uint8_t* ql = p;
    const uint8_t* qh = p + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
    for (int half = 0; half < 2; ++half) {
        const uint8_t* qlh = ql + half * 64;
        const uint8_t* qhh = qh + half * 32;
        const int8_t* sch = sc + half * 8;
        float* o = out + half * 128;
        for (int l = 0; l < 32; ++l) {
            const int is = l >> 4;
            const int q1 = ((qlh[l] & 0xF) | ((qhh[l] & 3) << 4)) - 32;
            const int q2 = ((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = ((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = ((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
            o[l] = static_cast<float>(q1) * (d * static_cast<float>(sch[is + 0]));
            o[l + 32] = static_cast<float>(q2) * (d * static_cast<float>(sch[is + 2]));
            o[l + 64] = static_cast<float>(q3) * (d * static_cast<float>(sch[is + 4]));
            o[l + 96] = static_cast<float>(q4) * (d * static_cast<float>(sch[is + 6]));
        }
    }
}

double q6k_dot_block_scalar(const float* w, const float* x) {
    double acc = 0.0;
    for (int j = 0; j < 256; ++j) {
        acc += static_cast<double>(w[j]) * static_cast<double>(x[j]);
    }
    return acc;
}

#if MMX_Q6K_HAS_AVX2
MMX_Q6K_AVX2 __m256 q6k_decode_8(const uint8_t* ql, const uint8_t* qh,
                                 bool high_nibble, int pair_shift, __m256 factor) {
    const __m128i qlb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql));
    const __m128i qhb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh));
    const __m256i ql32 = _mm256_cvtepu8_epi32(qlb);
    const __m256i qh32 = _mm256_cvtepu8_epi32(qhb);
    const __m256i lowmask = _mm256_set1_epi32(15);
    __m256i qln = high_nibble ? _mm256_srli_epi32(ql32, 4) : ql32;
    qln = _mm256_and_si256(qln, lowmask);
    const __m256i shift = _mm256_set1_epi32(pair_shift);
    __m256i qhh = _mm256_srlv_epi32(qh32, shift);
    qhh = _mm256_and_si256(qhh, _mm256_set1_epi32(3));
    qhh = _mm256_slli_epi32(qhh, 4);
    __m256i q = _mm256_or_si256(qln, qhh);
    q = _mm256_sub_epi32(q, _mm256_set1_epi32(32));
    return _mm256_mul_ps(_mm256_cvtepi32_ps(q), factor);
}

MMX_Q6K_AVX2 void q6k_decode_block_avx2(const uint8_t* p, float* out) {
    uint16_t h = 0;
    std::memcpy(&h, p + 208, sizeof(h));
    const float d = half_to_float(h);
    const uint8_t* ql = p;
    const uint8_t* qh = p + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(p + 192);
    for (int half = 0; half < 2; ++half) {
        for (int pair = 0; pair < 4; ++pair) {
            const bool high_nibble = pair >= 2;
            const int pair_shift = pair * 2;
            const uint8_t* qlb = ql + half * 64 + ((pair & 1) ? 32 : 0);
            const uint8_t* qhb = qh + half * 32;
            for (int is = 0; is < 2; ++is) {
                const int group = half * 8 + pair * 2 + is;
                const float factor = d * static_cast<float>(sc[group]);
                const __m256 f = _mm256_set1_ps(factor);
                for (int j = 0; j < 16; j += 8) {
                    const int l = is * 16 + j;
                    const __m256 w = q6k_decode_8(qlb + l, qhb + l, high_nibble,
                                                  pair_shift, f);
                    _mm256_storeu_ps(out + group * 16 + j, w);
                }
            }
        }
    }
}

MMX_Q6K_AVX2 double q6k_dot_block_avx2(const float* w, const float* x) {
    __m256d a0 = _mm256_setzero_pd();
    __m256d a1 = _mm256_setzero_pd();
    for (int j = 0; j < 256; j += 8) {
        const __m256 wf = _mm256_loadu_ps(w + j);
        const __m256 xf = _mm256_loadu_ps(x + j);
        const __m128 wlo = _mm256_castps256_ps128(wf);
        const __m128 whi = _mm256_extractf128_ps(wf, 1);
        const __m128 xlo = _mm256_castps256_ps128(xf);
        const __m128 xhi = _mm256_extractf128_ps(xf, 1);
        a0 = _mm256_add_pd(a0, _mm256_mul_pd(_mm256_cvtps_pd(wlo), _mm256_cvtps_pd(xlo)));
        a1 = _mm256_add_pd(a1, _mm256_mul_pd(_mm256_cvtps_pd(whi), _mm256_cvtps_pd(xhi)));
    }
    const __m256d s = _mm256_add_pd(a0, a1);
    double lanes[4];
    _mm256_storeu_pd(lanes, s);
    return (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
}
#else
void q6k_decode_block_avx2(const uint8_t*, float*) {}
double q6k_dot_block_avx2(const float*, const float*) { return 0.0; }
#endif

int validate_blocks(const uint8_t* src, uint64_t n_blocks, const float* out,
                    uint64_t out_capacity) {
    if (!src || !out) return MMX_E_INVALID;
    if (n_blocks == 0) return MMX_E_INVALID;
    if (n_blocks > std::numeric_limits<uint64_t>::max() / MMX_Q6K_BLOCK_ELEMENTS ||
        n_blocks > std::numeric_limits<uint64_t>::max() / MMX_Q6K_BLOCK_BYTES) {
        return MMX_E_RANGE;
    }
    if (out_capacity < n_blocks * MMX_Q6K_BLOCK_ELEMENTS) return MMX_E_RANGE;
    return MMX_OK;
}

int validate_row(const uint8_t* row, uint64_t cols, const float* out,
                 uint64_t out_capacity) {
    if (!row || !out) return MMX_E_INVALID;
    if (cols == 0 || cols % MMX_Q6K_BLOCK_ELEMENTS != 0) return MMX_E_INVALID;
    const uint64_t blocks = cols / MMX_Q6K_BLOCK_ELEMENTS;
    if (blocks > std::numeric_limits<uint64_t>::max() / MMX_Q6K_BLOCK_BYTES) {
        return MMX_E_RANGE;
    }
    if (out_capacity < cols) return MMX_E_RANGE;
    return MMX_OK;
}

int validate_dot(const uint8_t* row, uint64_t cols, const float* x, const float* out) {
    if (!row || !x || !out) return MMX_E_INVALID;
    if (cols == 0 || cols % MMX_Q6K_BLOCK_ELEMENTS != 0) return MMX_E_INVALID;
    const uint64_t blocks = cols / MMX_Q6K_BLOCK_ELEMENTS;
    if (blocks > std::numeric_limits<uint64_t>::max() / MMX_Q6K_BLOCK_BYTES) {
        return MMX_E_RANGE;
    }
    return MMX_OK;
}

// Q6_K streaming batch row kernel. Object stays within the existing v0.4/v0.5
// kKernelWorkspaceReserve (512 B): 210 B block carry + 16 double accumulators.
template <bool UseAvx2>
class Q6KBatchKernel final : public mmx::RowKernel {
public:
    Q6KBatchKernel(uint64_t cols, uint64_t total_rows, uint64_t row_offset,
                   uint64_t row_count, uint32_t n_positions,
                   const float* x, float* y)
        : cols_(cols), total_rows_(total_rows), row_offset_(row_offset),
          row_count_(row_count), blocks_per_row_(cols / MMX_Q6K_BLOCK_ELEMENTS),
          n_positions_(n_positions), x_(x), y_(y) {}

    int feed(const uint8_t* data, size_t len) override {
        if (!data && len > 0) return MMX_E_INVALID;
        size_t pos = 0;
        while (pos < len) {
            if (row_ >= row_count_) return MMX_E_RANGE;
            if (carry_len_ > 0) {
                const size_t take = std::min<size_t>(MMX_Q6K_BLOCK_BYTES - carry_len_,
                                                     len - pos);
                std::memcpy(carry_ + carry_len_, data + pos, take);
                carry_len_ += take;
                pos += take;
                if (carry_len_ == MMX_Q6K_BLOCK_BYTES) {
                    const int rc = consume_block(carry_);
                    carry_len_ = 0;
                    if (rc != MMX_OK) return rc;
                }
            } else if (len - pos >= MMX_Q6K_BLOCK_BYTES) {
                const int rc = consume_block(data + pos);
                pos += MMX_Q6K_BLOCK_BYTES;
                if (rc != MMX_OK) return rc;
            } else {
                const size_t take = len - pos;
                std::memcpy(carry_, data + pos, take);
                carry_len_ = take;
                pos = len;
            }
        }
        return MMX_OK;
    }

    int finish() override {
        if (carry_len_ != 0 || blocks_in_row_ != 0 || row_ != row_count_) {
            return MMX_E_SHORT;
        }
        return MMX_OK;
    }

    uint64_t rows_done() const override { return row_; }

private:
    int consume_block(const uint8_t* p) {
        if (row_ >= row_count_) return MMX_E_RANGE;
        alignas(32) float vals[MMX_Q6K_BLOCK_ELEMENTS];
        if constexpr (UseAvx2) {
            q6k_decode_block_avx2(p, vals);
        } else {
            q6k_decode_block_scalar(p, vals);
        }
        const uint64_t col = blocks_in_row_ * MMX_Q6K_BLOCK_ELEMENTS;
        for (uint32_t k = 0; k < n_positions_; ++k) {
            const float* xp = x_ + static_cast<size_t>(k) * cols_ + col;
            double a = acc_[k];
            if constexpr (UseAvx2) {
                a += q6k_dot_block_avx2(vals, xp);
            } else {
                a += q6k_dot_block_scalar(vals, xp);
            }
            acc_[k] = a;
        }
        if (++blocks_in_row_ == blocks_per_row_) {
            for (uint32_t k = 0; k < n_positions_; ++k) {
                y_[static_cast<size_t>(k) * total_rows_ + row_offset_ + row_] =
                    static_cast<float>(acc_[k]);
                acc_[k] = 0.0;
            }
            blocks_in_row_ = 0;
            ++row_;
        }
        return MMX_OK;
    }

    uint64_t cols_;
    uint64_t total_rows_;
    uint64_t row_offset_;
    uint64_t row_count_;
    uint64_t blocks_per_row_;
    uint32_t n_positions_;
    const float* x_;
    float* y_;
    uint64_t row_{0};
    uint64_t blocks_in_row_{0};
    double acc_[mmx::kMaxPositions]{};
    uint8_t carry_[MMX_Q6K_BLOCK_BYTES]{};
    size_t carry_len_{0};
};

static_assert(sizeof(Q6KBatchKernel<false>) <= mmx::kKernelWorkspaceReserve,
              "Q6_K scalar kernel must fit the existing kernel workspace reserve");
static_assert(sizeof(Q6KBatchKernel<true>) <= mmx::kKernelWorkspaceReserve,
              "Q6_K AVX2 kernel must fit the existing kernel workspace reserve");

} // namespace

extern "C" {

int mmx_q6k_avx2_available(void) {
#if MMX_Q6K_HAS_AVX2
    return __builtin_cpu_supports("avx2") != 0;
#else
    return 0;
#endif
}

int mmx_q6k_avx2_selected(void) {
    const char* force = std::getenv("MMX_FORCE_SCALAR");
    return !(force && std::strcmp(force, "1") == 0) && mmx_q6k_avx2_available();
}

int mmx_q6k_supported(int gguf_type) {
    return gguf_type == MMX_Q6K_GGUF_TYPE ? 1 : 0;
}

int mmx_q6k_layout(int gguf_type, uint64_t cols,
                   uint64_t* out_blocks_per_row, uint64_t* out_row_bytes) {
    if (gguf_type != MMX_Q6K_GGUF_TYPE) return MMX_E_UNSUPPORTED;
    if (cols == 0 || cols % MMX_Q6K_BLOCK_ELEMENTS != 0) return MMX_E_INVALID;
    const uint64_t blocks = cols / MMX_Q6K_BLOCK_ELEMENTS;
    if (blocks > std::numeric_limits<uint64_t>::max() / MMX_Q6K_BLOCK_BYTES) {
        return MMX_E_RANGE;
    }
    if (out_blocks_per_row) *out_blocks_per_row = blocks;
    if (out_row_bytes) *out_row_bytes = blocks * MMX_Q6K_BLOCK_BYTES;
    return MMX_OK;
}

int mmx_q6k_decode_blocks_scalar(const uint8_t* src, uint64_t n_blocks,
                                 float* out, uint64_t out_capacity) {
    const int rc = validate_blocks(src, n_blocks, out, out_capacity);
    if (rc != MMX_OK) return rc;
    for (uint64_t b = 0; b < n_blocks; ++b) {
        q6k_decode_block_scalar(src + b * MMX_Q6K_BLOCK_BYTES,
                                out + b * MMX_Q6K_BLOCK_ELEMENTS);
    }
    return MMX_OK;
}

int mmx_q6k_decode_blocks_avx2(const uint8_t* src, uint64_t n_blocks,
                               float* out, uint64_t out_capacity) {
#if MMX_Q6K_HAS_AVX2
    if (!mmx_q6k_avx2_available()) return MMX_E_UNSUPPORTED;
    const int rc = validate_blocks(src, n_blocks, out, out_capacity);
    if (rc != MMX_OK) return rc;
    for (uint64_t b = 0; b < n_blocks; ++b) {
        q6k_decode_block_avx2(src + b * MMX_Q6K_BLOCK_BYTES,
                              out + b * MMX_Q6K_BLOCK_ELEMENTS);
    }
    return MMX_OK;
#else
    (void)src; (void)n_blocks; (void)out; (void)out_capacity;
    return MMX_E_UNSUPPORTED;
#endif
}

int mmx_q6k_decode_blocks(const uint8_t* src, uint64_t n_blocks,
                          float* out, uint64_t out_capacity) {
    if (mmx_q6k_avx2_selected()) {
        return mmx_q6k_decode_blocks_avx2(src, n_blocks, out, out_capacity);
    }
    return mmx_q6k_decode_blocks_scalar(src, n_blocks, out, out_capacity);
}

int mmx_q6k_decode_row_scalar(const uint8_t* row, uint64_t cols,
                              float* out, uint64_t out_capacity) {
    const int rc = validate_row(row, cols, out, out_capacity);
    if (rc != MMX_OK) return rc;
    return mmx_q6k_decode_blocks_scalar(row, cols / MMX_Q6K_BLOCK_ELEMENTS,
                                        out, out_capacity);
}

int mmx_q6k_decode_row_avx2(const uint8_t* row, uint64_t cols,
                            float* out, uint64_t out_capacity) {
#if MMX_Q6K_HAS_AVX2
    if (!mmx_q6k_avx2_available()) return MMX_E_UNSUPPORTED;
    const int rc = validate_row(row, cols, out, out_capacity);
    if (rc != MMX_OK) return rc;
    return mmx_q6k_decode_blocks_avx2(row, cols / MMX_Q6K_BLOCK_ELEMENTS,
                                      out, out_capacity);
#else
    (void)row; (void)cols; (void)out; (void)out_capacity;
    return MMX_E_UNSUPPORTED;
#endif
}

int mmx_q6k_decode_row(const uint8_t* row, uint64_t cols,
                       float* out, uint64_t out_capacity) {
    if (mmx_q6k_avx2_selected()) {
        return mmx_q6k_decode_row_avx2(row, cols, out, out_capacity);
    }
    return mmx_q6k_decode_row_scalar(row, cols, out, out_capacity);
}

int mmx_q6k_row_dot_scalar(const uint8_t* row, uint64_t cols,
                           const float* x, float* out) {
    const int rc = validate_dot(row, cols, x, out);
    if (rc != MMX_OK) return rc;
    const uint64_t blocks = cols / MMX_Q6K_BLOCK_ELEMENTS;
    alignas(32) float vals[MMX_Q6K_BLOCK_ELEMENTS];
    double acc = 0.0;
    for (uint64_t b = 0; b < blocks; ++b) {
        q6k_decode_block_scalar(row + b * MMX_Q6K_BLOCK_BYTES, vals);
        acc += q6k_dot_block_scalar(vals, x + b * MMX_Q6K_BLOCK_ELEMENTS);
    }
    *out = static_cast<float>(acc);
    return MMX_OK;
}

int mmx_q6k_row_dot_avx2(const uint8_t* row, uint64_t cols,
                         const float* x, float* out) {
#if MMX_Q6K_HAS_AVX2
    if (!mmx_q6k_avx2_available()) return MMX_E_UNSUPPORTED;
    const int rc = validate_dot(row, cols, x, out);
    if (rc != MMX_OK) return rc;
    const uint64_t blocks = cols / MMX_Q6K_BLOCK_ELEMENTS;
    alignas(32) float vals[MMX_Q6K_BLOCK_ELEMENTS];
    double acc = 0.0;
    for (uint64_t b = 0; b < blocks; ++b) {
        q6k_decode_block_avx2(row + b * MMX_Q6K_BLOCK_BYTES, vals);
        acc += q6k_dot_block_avx2(vals, x + b * MMX_Q6K_BLOCK_ELEMENTS);
    }
    *out = static_cast<float>(acc);
    return MMX_OK;
#else
    (void)row; (void)cols; (void)x; (void)out;
    return MMX_E_UNSUPPORTED;
#endif
}

int mmx_q6k_row_dot(const uint8_t* row, uint64_t cols,
                    const float* x, float* out) {
    if (mmx_q6k_avx2_selected()) {
        return mmx_q6k_row_dot_avx2(row, cols, x, out);
    }
    return mmx_q6k_row_dot_scalar(row, cols, x, out);
}

} // extern "C"

namespace mmx {

bool q6k_avx2_available_v06() { return mmx_q6k_avx2_available() != 0; }
bool q6k_avx2_selected_v06() { return mmx_q6k_avx2_selected() != 0; }

std::unique_ptr<RowKernel> make_q6k_batch_kernel_v06(
    uint64_t cols, uint64_t total_rows, uint64_t row_offset, uint64_t row_count,
    uint32_t n_positions, const float* x, float* y) {
#if MMX_Q6K_HAS_AVX2
    if (q6k_avx2_selected_v06()) {
        return std::make_unique<Q6KBatchKernel<true>>(
            cols, total_rows, row_offset, row_count, n_positions, x, y);
    }
#endif
    return std::make_unique<Q6KBatchKernel<false>>(
        cols, total_rows, row_offset, row_count, n_positions, x, y);
}

} // namespace mmx
