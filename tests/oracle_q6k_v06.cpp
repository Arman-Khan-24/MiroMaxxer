// Independent test-only double-precision Q6_K oracle (no engine headers, no
// ggml). Reads packed block bytes directly from the documented layout:
//   ql[128], qh[64], int8 scales[16], fp16 d.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

constexpr uint64_t kBlockElements = 256;
constexpr uint64_t kBlockBytes = 210;

double half_to_double(uint16_t h) {
    const int exp = (h >> 10) & 31;
    double v;
    if (exp == 0) {
        v = std::ldexp(static_cast<double>(h & 1023), -24);
    } else if (exp == 31) {
        v = (h & 1023) ? static_cast<double>(NAN)
                       : static_cast<double>(INFINITY);
    } else {
        v = std::ldexp(static_cast<double>(1024 + (h & 1023)), exp - 25);
    }
    return (h & 32768) ? -v : v;
}

void decode_block_double(const uint8_t* block, double* out) {
    uint16_t h = 0;
    std::memcpy(&h, block + 208, sizeof(h));
    const double d = half_to_double(h);
    const uint8_t* ql = block;
    const uint8_t* qh = block + 128;
    const int8_t* scales = reinterpret_cast<const int8_t*>(block + 192);
    for (int half = 0; half < 2; ++half) {
        const uint8_t* qlh = ql + half * 64;
        const uint8_t* qhh = qh + half * 32;
        const int8_t* sch = scales + half * 8;
        double* o = out + half * 128;
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = ((qlh[l] & 0xF) | ((qhh[l] & 3) << 4)) - 32;
            const int q2 = ((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = ((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = ((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
            o[l] = d * static_cast<double>(sch[is + 0]) * static_cast<double>(q1);
            o[l + 32] = d * static_cast<double>(sch[is + 2]) * static_cast<double>(q2);
            o[l + 64] = d * static_cast<double>(sch[is + 4]) * static_cast<double>(q3);
            o[l + 96] = d * static_cast<double>(sch[is + 6]) * static_cast<double>(q4);
        }
    }
}

} // namespace

extern "C" {

int oracle_q6k_decode_blocks(const uint8_t* src, uint64_t n_blocks, double* out,
                             uint64_t out_capacity) {
    if (!src || !out || n_blocks == 0) return -1;
    if (n_blocks > std::numeric_limits<uint64_t>::max() / kBlockElements ||
        n_blocks > std::numeric_limits<uint64_t>::max() / kBlockBytes) {
        return -2;
    }
    if (out_capacity < n_blocks * kBlockElements) return -3;
    for (uint64_t b = 0; b < n_blocks; ++b) {
        decode_block_double(src + b * kBlockBytes, out + b * kBlockElements);
    }
    return 0;
}

int oracle_q6k_decode_row(const uint8_t* row, uint64_t cols, double* out,
                          uint64_t out_capacity) {
    if (!row || !out || cols == 0 || cols % kBlockElements != 0) return -1;
    const uint64_t blocks = cols / kBlockElements;
    if (blocks > std::numeric_limits<uint64_t>::max() / kBlockBytes) return -2;
    if (out_capacity < cols) return -3;
    for (uint64_t b = 0; b < blocks; ++b) {
        decode_block_double(row + b * kBlockBytes, out + b * kBlockElements);
    }
    return 0;
}

int oracle_q6k_blocks_dot(const uint8_t* src, uint64_t n_blocks, const float* x,
                          double* out) {
    if (!src || !x || !out || n_blocks == 0) return -1;
    if (n_blocks > std::numeric_limits<uint64_t>::max() / kBlockElements ||
        n_blocks > std::numeric_limits<uint64_t>::max() / kBlockBytes) {
        return -2;
    }
    double vals[kBlockElements];
    double sum = 0.0;
    for (uint64_t b = 0; b < n_blocks; ++b) {
        decode_block_double(src + b * kBlockBytes, vals);
        const float* xp = x + b * kBlockElements;
        for (uint64_t j = 0; j < kBlockElements; ++j) {
            sum += vals[j] * static_cast<double>(xp[j]);
        }
    }
    *out = sum;
    return 0;
}

int oracle_q6k_row_dot(const uint8_t* row, uint64_t cols, const float* x,
                       double* out) {
    if (!row || !x || !out || cols == 0 || cols % kBlockElements != 0) return -1;
    const uint64_t blocks = cols / kBlockElements;
    if (blocks > std::numeric_limits<uint64_t>::max() / kBlockBytes) return -2;
    return oracle_q6k_blocks_dot(row, blocks, x, out);
}

} // extern "C"
