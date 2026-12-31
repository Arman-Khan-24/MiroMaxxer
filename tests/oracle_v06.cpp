// Independent test-only double-precision oracle for v0.6 Stage 2 graph edges:
// Q6_K embedding-row lookup, final output RMSNorm, and full-vocabulary tied
// LM-head projection. No engine code, no ggml; reads GGUF payloads directly
// through pread and decodes the documented Q6_K block layout independently.
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <unistd.h>
#include <vector>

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

bool pread_exact(int fd, void* dst, size_t n, uint64_t off) {
    size_t done = 0;
    auto* p = static_cast<uint8_t*>(dst);
    while (done < n) {
        const ssize_t k = ::pread(fd, p + done, n - done, static_cast<off_t>(off + done));
        if (k < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (k == 0) return false;
        done += static_cast<size_t>(k);
    }
    return true;
}

bool decode_row_to_double(const uint8_t* raw, uint64_t cols, double* out) {
    if (cols == 0 || cols % kBlockElements != 0) return false;
    const uint64_t blocks = cols / kBlockElements;
    for (uint64_t b = 0; b < blocks; ++b) {
        decode_block_double(raw + b * kBlockBytes, out + b * kBlockElements);
    }
    return true;
}

} // namespace

extern "C" {

int oracle_v06_embed_row(const char* path, uint64_t file_offset,
                         uint64_t tensor_bytes, uint64_t cols, uint64_t rows,
                         uint64_t token_id, float* out) {
    if (!path || !out || cols == 0 || cols % kBlockElements != 0 || rows == 0 ||
        token_id >= rows) {
        return -1;
    }
    if (cols / kBlockElements > std::numeric_limits<uint64_t>::max() / kBlockBytes) {
        return -2;
    }
    const uint64_t row_bytes = (cols / kBlockElements) * kBlockBytes;
    if (rows > std::numeric_limits<uint64_t>::max() / row_bytes) return -2;
    if (tensor_bytes != rows * row_bytes) return -3;
    if (file_offset > std::numeric_limits<uint64_t>::max() - token_id * row_bytes) {
        return -2;
    }
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -4;
    std::vector<uint8_t> raw(static_cast<size_t>(row_bytes));
    std::vector<double> vals(static_cast<size_t>(cols));
    bool ok = pread_exact(fd, raw.data(), raw.size(),
                          file_offset + token_id * row_bytes) &&
              decode_row_to_double(raw.data(), cols, vals.data());
    ::close(fd);
    if (!ok) return -5;
    for (uint64_t i = 0; i < cols; ++i) {
        out[i] = static_cast<float>(vals[static_cast<size_t>(i)]);
    }
    return 0;
}

int oracle_v06_final_norm(const float* hidden, const float* weight,
                          uint64_t n, float eps, float* out) {
    if (!hidden || !weight || !out || n == 0) return -1;
    double sum = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(hidden[i]);
        sum += v * v;
    }
    const double scale = 1.0 / std::sqrt(sum / static_cast<double>(n) +
                                         static_cast<double>(eps));
    for (uint64_t i = 0; i < n; ++i) {
        out[i] = static_cast<float>(static_cast<double>(hidden[i]) * scale *
                                    static_cast<double>(weight[i]));
    }
    return 0;
}

int oracle_v06_lm_head(const char* path, uint64_t file_offset,
                       uint64_t tensor_bytes, uint64_t cols, uint64_t rows,
                       const float* hidden, float* logits) {
    if (!path || !hidden || !logits || cols == 0 ||
        cols % kBlockElements != 0 || rows == 0) {
        return -1;
    }
    if (cols / kBlockElements > std::numeric_limits<uint64_t>::max() / kBlockBytes) {
        return -2;
    }
    const uint64_t row_bytes = (cols / kBlockElements) * kBlockBytes;
    if (rows > std::numeric_limits<uint64_t>::max() / row_bytes) return -2;
    if (tensor_bytes != rows * row_bytes) return -3;
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -4;

    // Bounded streaming buffer: whole rows only, ~1.7 MiB at 2048 columns.
    const uint64_t rows_per_chunk = 1024;
    std::vector<uint8_t> raw(static_cast<size_t>(
        std::min<uint64_t>(rows, rows_per_chunk) * row_bytes));
    double block_vals[kBlockElements];
    bool ok = true;
    for (uint64_t r0 = 0; r0 < rows && ok; r0 += rows_per_chunk) {
        const uint64_t chunk_rows = std::min<uint64_t>(rows_per_chunk, rows - r0);
        const size_t chunk_bytes = static_cast<size_t>(chunk_rows * row_bytes);
        if (!pread_exact(fd, raw.data(), chunk_bytes, file_offset + r0 * row_bytes)) {
            ok = false;
            break;
        }
        for (uint64_t dr = 0; dr < chunk_rows; ++dr) {
            const uint8_t* row = raw.data() + dr * row_bytes;
            double acc = 0.0;
            const uint64_t blocks = cols / kBlockElements;
            for (uint64_t b = 0; b < blocks; ++b) {
                decode_block_double(row + b * kBlockBytes, block_vals);
                const float* xp = hidden + b * kBlockElements;
                for (uint64_t j = 0; j < kBlockElements; ++j) {
                    acc += block_vals[j] * static_cast<double>(xp[j]);
                }
            }
            logits[r0 + dr] = static_cast<float>(acc);
        }
    }
    ::close(fd);
    return ok ? 0 : -5;
}

} // extern "C"
