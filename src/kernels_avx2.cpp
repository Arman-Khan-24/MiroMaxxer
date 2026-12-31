// MicroMaxxer native streaming SIMD. No heap decode buffers or ggml.
#include "mmx_kernels_v05.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define MMX_HAS_AVX2 1
#include <immintrin.h>
#define MMX_AVX2 __attribute__((target("avx2,no-fma")))
#else
#define MMX_HAS_AVX2 0
#endif
extern "C" int mmx_kernel_avx2_available_v05() {
#if MMX_HAS_AVX2
    // Compiler runtime includes OS support for saving YMM state.
    return __builtin_cpu_supports("avx2") != 0;
#else
    return 0;
#endif
}
extern "C" int mmx_kernel_avx2_selected_v05() {
    const char* force = std::getenv("MMX_FORCE_SCALAR");
    return !(force && std::strcmp(force, "1") == 0) && mmx_kernel_avx2_available_v05();
}
namespace mmx {
#if MMX_HAS_AVX2
namespace {
float decode_half(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    const int e = (h >> 10) & 31;
    const float v = e == 0 ? std::ldexp(float(h & 1023), -24) :
        e == 31 ? ((h & 1023) ? NAN : INFINITY) :
        std::ldexp(float(1024 + (h & 1023)), e - 25);
    return h & 32768 ? -v : v;
}
// Float decode matches scalar rounding; no FMA or F16C dependency.
MMX_AVX2 void decode_q4(const uint8_t* p, int type, float* values) {
    const __m256 d = _mm256_set1_ps(decode_half(p));
    const __m256 m = _mm256_set1_ps(type == 3 ? decode_half(p + 2) : 0.0f);
    const uint8_t* q = p + (type == 2 ? 2 : 4);
    for (int j = 0; j < 16; j += 8) {
        const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + j));
        const __m256i ints = _mm256_cvtepu8_epi32(bytes);
        __m256i lo = _mm256_and_si256(ints, _mm256_set1_epi32(15));
        __m256i hi = _mm256_srli_epi32(ints, 4);
        if (type == 2) {
            lo = _mm256_sub_epi32(lo, _mm256_set1_epi32(8));
            hi = _mm256_sub_epi32(hi, _mm256_set1_epi32(8));
        }
        __m256 a = _mm256_mul_ps(_mm256_cvtepi32_ps(lo), d);
        __m256 b = _mm256_mul_ps(_mm256_cvtepi32_ps(hi), d);
        if (type == 3) { a = _mm256_add_ps(a, m); b = _mm256_add_ps(b, m); }
        _mm256_storeu_ps(values + j, a);
        _mm256_storeu_ps(values + 16 + j, b);
    }
}
MMX_AVX2 double dot(const float* w, const float* x, size_t n) {
    __m256d a = _mm256_setzero_pd(), b = _mm256_setzero_pd();
    size_t j = 0;
    for (; j + 8 <= n; j += 8) {
        a = _mm256_add_pd(a, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(w + j)),
                                         _mm256_cvtps_pd(_mm_loadu_ps(x + j))));
        b = _mm256_add_pd(b, _mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(w + j + 4)),
                                         _mm256_cvtps_pd(_mm_loadu_ps(x + j + 4))));
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, _mm256_add_pd(a, b));
    double sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; j < n; ++j) sum += double(w[j]) * double(x[j]);
    return sum;
}
class Avx2RowKernel final : public RowKernel {
public:
    Avx2RowKernel(int type, uint64_t cols, uint64_t total_rows, uint64_t offset,
                  uint64_t count, uint32_t positions, const float* x, float* y)
        : type_(type), cols_(cols), total_rows_(total_rows), offset_(offset),
          count_(count), positions_(positions), x_(x), y_(y) {}
    int feed(const uint8_t* data, size_t len) override {
        if (!data && len) return MMX_E_INVALID;
        const size_t unit = type_ == 0 ? 4 : type_ == 2 ? 18 : 20;
        while (len) {
            if (row_ >= count_) return MMX_E_RANGE;
            if (carry_len_ || len < unit) {
                const size_t take = std::min(unit - carry_len_, len);
                std::memcpy(carry_ + carry_len_, data, take);
                carry_len_ += take; data += take; len -= take;
                if (carry_len_ == unit) { consume(carry_, 1); carry_len_ = 0; }
            } else {
                // Bulk F32 never crosses a row; copy avoids float aliasing.
                const size_t n = type_ == 0 ?
                    std::min<uint64_t>({32, len / 4, cols_ - col_}) : 1;
                consume(data, n);
                data += unit * n; len -= unit * n;
            }
        }
        return MMX_OK;
    }
    int finish() override {
        return carry_len_ || col_ || row_ != count_ ? MMX_E_SHORT : MMX_OK;
    }
    uint64_t rows_done() const override { return row_; }
private:
    void consume(const uint8_t* p, size_t n) {
        float values[32];
        if (type_ == 0) std::memcpy(values, p, n * 4);
        else { decode_q4(p, type_, values); n = 32; }
        for (uint32_t k = 0; k < positions_; ++k)
            acc_[k] += dot(values, x_ + size_t(k) * cols_ + col_, n);
        col_ += n;
        if (col_ == cols_) {
            for (uint32_t k = 0; k < positions_; ++k) {
                y_[size_t(k) * total_rows_ + offset_ + row_] = float(acc_[k]);
                acc_[k] = 0;
            }
            col_ = 0; ++row_;
        }
    }
    int type_;
    uint64_t cols_, total_rows_, offset_, count_;
    uint32_t positions_;
    const float* x_;
    float* y_;
    uint64_t row_{0}, col_{0};
    double acc_[kMaxPositions]{};
    uint8_t carry_[20]{};
    size_t carry_len_{0};
};
static_assert(sizeof(Avx2RowKernel) <= kKernelWorkspaceReserve,
              "SIMD kernel must fit the existing workspace reservation");
} // namespace
#endif
std::unique_ptr<RowKernel> make_avx2_row_kernel_v05(
    int type, uint64_t cols, uint64_t total_rows, uint64_t offset,
    uint64_t count, uint32_t positions, const float* x, float* y) {
#if MMX_HAS_AVX2
    return std::make_unique<Avx2RowKernel>(type, cols, total_rows, offset, count, positions, x, y);
#else
    (void)type; (void)cols; (void)total_rows; (void)offset;
    (void)count; (void)positions; (void)x; (void)y;
    return nullptr;
#endif
}
} // namespace mmx
