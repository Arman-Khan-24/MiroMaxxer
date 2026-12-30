// Test-only kernel timing helper for the v0.6 Q6_K benchmark script.
// Calls only the public C ABI in include/mmx_q6k_v06.h.
#include "mmx_q6k_v06.h"

#include <chrono>
#include <cstdint>

namespace {

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

} // namespace

extern "C" {

int bench_q6k_decode(const uint8_t* src, uint64_t n_blocks, float* out,
                     int use_avx2, int repeats, uint64_t* out_ns) {
    if (!src || !out || !out_ns || n_blocks == 0 || repeats <= 0) return -1;
    const uint64_t t0 = now_ns();
    for (int r = 0; r < repeats; ++r) {
        const int rc = use_avx2
                           ? mmx_q6k_decode_blocks_avx2(src, n_blocks, out,
                                                        n_blocks * 256)
                           : mmx_q6k_decode_blocks_scalar(src, n_blocks, out,
                                                          n_blocks * 256);
        if (rc != MMX_OK) return -2;
    }
    *out_ns = now_ns() - t0;
    return 0;
}

int bench_q6k_row_dot(const uint8_t* rows, uint64_t n_rows, uint64_t cols,
                      const float* x, int use_avx2, int repeats,
                      uint64_t* out_ns, double* out_checksum) {
    if (!rows || !x || !out_ns || n_rows == 0 || cols == 0 ||
        cols % 256 != 0 || repeats <= 0) {
        return -1;
    }
    const uint64_t row_bytes = (cols / 256) * 210;
    double checksum = 0.0;
    const uint64_t t0 = now_ns();
    for (int r = 0; r < repeats; ++r) {
        for (uint64_t i = 0; i < n_rows; ++i) {
            float y = 0.0f;
            const int rc = use_avx2
                               ? mmx_q6k_row_dot_avx2(rows + i * row_bytes, cols, x, &y)
                               : mmx_q6k_row_dot_scalar(rows + i * row_bytes, cols, x,
                                                        &y);
            if (rc != MMX_OK) return -2;
            checksum += static_cast<double>(y);
        }
    }
    *out_ns = now_ns() - t0;
    if (out_checksum) *out_checksum = checksum;
    return 0;
}

} // extern "C"
