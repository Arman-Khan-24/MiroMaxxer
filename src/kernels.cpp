// MicroMaxxer v0.4 streamed row kernels (MicroMaxxer-owned, no ggml).
// F32, Q4_0 and Q4_1 consume encoded bytes incrementally; only a partial block
// or element carry lives across feed() calls. No full-row decode buffer and no
// payload copy. v0.4 adds Q4_1 and 1..16 position accumulation into one pass.
#include "mmx_engine.hpp"
#include "mmx_kernels_v05.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace mmx {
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

class F32RowKernel final : public RowKernel {
public:
    F32RowKernel(uint64_t cols, uint64_t rows, const float* x, float* y)
        : cols_(cols), rows_(rows), x_(x), y_(y) {}

    int feed(const uint8_t* data, size_t len) override {
        if (!data && len > 0) return MMX_E_INVALID;
        size_t pos = 0;
        while (pos < len) {
            if (carry_len_ > 0) {
                const size_t take = std::min<size_t>(4 - carry_len_, len - pos);
                std::memcpy(carry_ + carry_len_, data + pos, take);
                carry_len_ += take;
                pos += take;
                if (carry_len_ == 4) {
                    const int rc = consume_value(carry_);
                    carry_len_ = 0;
                    if (rc != MMX_OK) return rc;
                }
            } else if (len - pos >= 4) {
                const int rc = consume_value(data + pos);
                pos += 4;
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
        if (carry_len_ != 0 || elems_in_row_ != 0 || row_ != rows_) return MMX_E_SHORT;
        return MMX_OK;
    }

    uint64_t rows_done() const override { return row_; }

private:
    int consume_value(const uint8_t* p) {
        if (row_ >= rows_) return MMX_E_RANGE;
        float v = 0.0f;
        std::memcpy(&v, p, sizeof(v));
        acc_ += static_cast<double>(v) * static_cast<double>(x_[elems_in_row_]);
        if (++elems_in_row_ == cols_) {
            y_[row_] = static_cast<float>(acc_);
            acc_ = 0.0;
            elems_in_row_ = 0;
            ++row_;
        }
        return MMX_OK;
    }

    uint64_t cols_;
    uint64_t rows_;
    const float* x_;
    float* y_;
    uint64_t row_{0};
    uint64_t elems_in_row_{0};
    double acc_{0.0};
    uint8_t carry_[4]{};
    size_t carry_len_{0};
};

class Q4_0RowKernel final : public RowKernel {
public:
    Q4_0RowKernel(uint64_t cols, uint64_t rows, const float* x, float* y)
        : cols_(cols), rows_(rows), blocks_per_row_(cols / 32), x_(x), y_(y) {}

    int feed(const uint8_t* data, size_t len) override {
        if (!data && len > 0) return MMX_E_INVALID;
        size_t pos = 0;
        while (pos < len) {
            if (carry_len_ > 0) {
                const size_t take = std::min<size_t>(18 - carry_len_, len - pos);
                std::memcpy(carry_ + carry_len_, data + pos, take);
                carry_len_ += take;
                pos += take;
                if (carry_len_ == 18) {
                    const int rc = consume_block(carry_);
                    carry_len_ = 0;
                    if (rc != MMX_OK) return rc;
                }
            } else if (len - pos >= 18) {
                const int rc = consume_block(data + pos);
                pos += 18;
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
        if (carry_len_ != 0 || blocks_in_row_ != 0 || row_ != rows_) return MMX_E_SHORT;
        return MMX_OK;
    }

    uint64_t rows_done() const override { return row_; }

private:
    int consume_block(const uint8_t* p) {
        if (row_ >= rows_) return MMX_E_RANGE;
        uint16_t h = 0;
        std::memcpy(&h, p, sizeof(h));
        const float d = half_to_float(h);
        const uint64_t col = blocks_in_row_ * 32;
        for (int j = 0; j < 16; ++j) {
            const int lo = static_cast<int>(p[2 + j] & 15) - 8;
            const int hi = static_cast<int>(p[2 + j] >> 4) - 8;
            acc_ += static_cast<double>(static_cast<float>(lo) * d) * static_cast<double>(x_[col + j]);
            acc_ += static_cast<double>(static_cast<float>(hi) * d) * static_cast<double>(x_[col + 16 + j]);
        }
        if (++blocks_in_row_ == blocks_per_row_) {
            y_[row_] = static_cast<float>(acc_);
            acc_ = 0.0;
            blocks_in_row_ = 0;
            ++row_;
        }
        return MMX_OK;
    }

    uint64_t cols_;
    uint64_t rows_;
    uint64_t blocks_per_row_;
    const float* x_;
    float* y_;
    uint64_t row_{0};
    uint64_t blocks_in_row_{0};
    double acc_{0.0};
    uint8_t carry_[18]{};
    size_t carry_len_{0};
};

// ---------------------------------------------------------------------------
// v0.4 batch row kernels: x is [n_positions, cols], y is
// [n_positions, total_rows]. Each worker owns rows [row_offset, +row_count)
// in every position plane and writes only those rows.
// ---------------------------------------------------------------------------

class F32BatchKernel final : public RowKernel {
public:
    F32BatchKernel(uint64_t cols, uint64_t total_rows, uint64_t row_offset,
                   uint64_t row_count, uint32_t n_positions, const float* x, float* y)
        : cols_(cols), total_rows_(total_rows), row_offset_(row_offset),
          row_count_(row_count), n_positions_(n_positions), x_(x), y_(y) {}

    int feed(const uint8_t* data, size_t len) override {
        if (!data && len > 0) return MMX_E_INVALID;
        size_t pos = 0;
        while (pos < len) {
            if (carry_len_ > 0) {
                const size_t take = std::min<size_t>(4 - carry_len_, len - pos);
                std::memcpy(carry_ + carry_len_, data + pos, take);
                carry_len_ += take;
                pos += take;
                if (carry_len_ == 4) {
                    const int rc = consume_value(carry_);
                    carry_len_ = 0;
                    if (rc != MMX_OK) return rc;
                }
            } else if (len - pos >= 4) {
                const int rc = consume_value(data + pos);
                pos += 4;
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
        if (carry_len_ != 0 || elems_in_row_ != 0 || row_ != row_count_) return MMX_E_SHORT;
        return MMX_OK;
    }

    uint64_t rows_done() const override { return row_; }

private:
    int consume_value(const uint8_t* p) {
        if (row_ >= row_count_) return MMX_E_RANGE;
        float v = 0.0f;
        std::memcpy(&v, p, sizeof(v));
        for (uint32_t k = 0; k < n_positions_; ++k) {
            const size_t xi = static_cast<size_t>(k) * cols_ + elems_in_row_;
            acc_[k] += static_cast<double>(v) * static_cast<double>(x_[xi]);
        }
        if (++elems_in_row_ == cols_) {
            for (uint32_t k = 0; k < n_positions_; ++k) {
                y_[static_cast<size_t>(k) * total_rows_ + row_offset_ + row_] =
                    static_cast<float>(acc_[k]);
                acc_[k] = 0.0;
            }
            elems_in_row_ = 0;
            ++row_;
        }
        return MMX_OK;
    }

    uint64_t cols_;
    uint64_t total_rows_;
    uint64_t row_offset_;
    uint64_t row_count_;
    uint32_t n_positions_;
    const float* x_;
    float* y_;
    uint64_t row_{0};
    uint64_t elems_in_row_{0};
    double acc_[kMaxPositions]{};
    uint8_t carry_[4]{};
    size_t carry_len_{0};
};

class Q4_0BatchKernel final : public RowKernel {
public:
    Q4_0BatchKernel(uint64_t cols, uint64_t total_rows, uint64_t row_offset,
                    uint64_t row_count, uint32_t n_positions, const float* x, float* y)
        : cols_(cols), total_rows_(total_rows), row_offset_(row_offset),
          row_count_(row_count), blocks_per_row_(cols / 32), n_positions_(n_positions),
          x_(x), y_(y) {}

    int feed(const uint8_t* data, size_t len) override {
        if (!data && len > 0) return MMX_E_INVALID;
        size_t pos = 0;
        while (pos < len) {
            if (carry_len_ > 0) {
                const size_t take = std::min<size_t>(18 - carry_len_, len - pos);
                std::memcpy(carry_ + carry_len_, data + pos, take);
                carry_len_ += take;
                pos += take;
                if (carry_len_ == 18) {
                    const int rc = consume_block(carry_);
                    carry_len_ = 0;
                    if (rc != MMX_OK) return rc;
                }
            } else if (len - pos >= 18) {
                const int rc = consume_block(data + pos);
                pos += 18;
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
        if (carry_len_ != 0 || blocks_in_row_ != 0 || row_ != row_count_) return MMX_E_SHORT;
        return MMX_OK;
    }

    uint64_t rows_done() const override { return row_; }

private:
    int consume_block(const uint8_t* p) {
        if (row_ >= row_count_) return MMX_E_RANGE;
        uint16_t h = 0;
        std::memcpy(&h, p, sizeof(h));
        const float d = half_to_float(h);
        float vals[32];
        for (int j = 0; j < 16; ++j) {
            const int lo = static_cast<int>(p[2 + j] & 15) - 8;
            const int hi = static_cast<int>(p[2 + j] >> 4) - 8;
            vals[j] = static_cast<float>(lo) * d;
            vals[16 + j] = static_cast<float>(hi) * d;
        }
        const uint64_t col = blocks_in_row_ * 32;
        for (uint32_t k = 0; k < n_positions_; ++k) {
            const float* xp = x_ + static_cast<size_t>(k) * cols_ + col;
            double a = acc_[k];
            for (int j = 0; j < 32; ++j) {
                a += static_cast<double>(vals[j]) * static_cast<double>(xp[j]);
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
    double acc_[kMaxPositions]{};
    uint8_t carry_[18]{};
    size_t carry_len_{0};
};

class Q4_1BatchKernel final : public RowKernel {
public:
    Q4_1BatchKernel(uint64_t cols, uint64_t total_rows, uint64_t row_offset,
                    uint64_t row_count, uint32_t n_positions, const float* x, float* y)
        : cols_(cols), total_rows_(total_rows), row_offset_(row_offset),
          row_count_(row_count), blocks_per_row_(cols / 32), n_positions_(n_positions),
          x_(x), y_(y) {}

    int feed(const uint8_t* data, size_t len) override {
        if (!data && len > 0) return MMX_E_INVALID;
        size_t pos = 0;
        while (pos < len) {
            if (carry_len_ > 0) {
                const size_t take = std::min<size_t>(20 - carry_len_, len - pos);
                std::memcpy(carry_ + carry_len_, data + pos, take);
                carry_len_ += take;
                pos += take;
                if (carry_len_ == 20) {
                    const int rc = consume_block(carry_);
                    carry_len_ = 0;
                    if (rc != MMX_OK) return rc;
                }
            } else if (len - pos >= 20) {
                const int rc = consume_block(data + pos);
                pos += 20;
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
        if (carry_len_ != 0 || blocks_in_row_ != 0 || row_ != row_count_) return MMX_E_SHORT;
        return MMX_OK;
    }

    uint64_t rows_done() const override { return row_; }

private:
    int consume_block(const uint8_t* p) {
        if (row_ >= row_count_) return MMX_E_RANGE;
        uint16_t hd = 0;
        uint16_t hm = 0;
        std::memcpy(&hd, p, sizeof(hd));
        std::memcpy(&hm, p + 2, sizeof(hm));
        const float d = half_to_float(hd);
        const float m = half_to_float(hm);
        float vals[32];
        for (int j = 0; j < 16; ++j) {
            const int lo = static_cast<int>(p[4 + j] & 15);
            const int hi = static_cast<int>(p[4 + j] >> 4);
            vals[j] = d * static_cast<float>(lo) + m;
            vals[16 + j] = d * static_cast<float>(hi) + m;
        }
        const uint64_t col = blocks_in_row_ * 32;
        for (uint32_t k = 0; k < n_positions_; ++k) {
            const float* xp = x_ + static_cast<size_t>(k) * cols_ + col;
            double a = acc_[k];
            for (int j = 0; j < 32; ++j) {
                a += static_cast<double>(vals[j]) * static_cast<double>(xp[j]);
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
    double acc_[kMaxPositions]{};
    uint8_t carry_[20]{};
    size_t carry_len_{0};
};

const KernelDescriptor kDescriptors[] = {
    {0, "F32", 1, 4, true},
    {2, "Q4_0", 32, 18, true},
    {3, "Q4_1", 32, 20, true},
    // Known GGUF formats with reserved interface slots; not implemented natively
    // in v0.4 and never routed through ggml by this engine.
    {1, "F16", 1, 2, false},
    {10, "Q2_K", 256, 84, false},
    {12, "Q4_K", 256, 144, false},
    {13, "Q5_K", 256, 176, false},
    {14, "Q6_K", 256, 210, false},
    {16, "IQ2_XXS", 256, 66, false},
};

bool is_legacy_native_type(int gguf_type) {
    return gguf_type == 0 || gguf_type == 2;
}

int row_bytes_impl(int gguf_type, uint64_t cols, uint64_t* out_row_bytes, bool legacy_only) {
    if (!out_row_bytes) return MMX_E_INVALID;
    if (legacy_only && !is_legacy_native_type(gguf_type)) return MMX_E_UNSUPPORTED;
    const KernelDescriptor* d = kernel_descriptor(gguf_type);
    if (!d || !d->native) return MMX_E_UNSUPPORTED;
    if (cols == 0 || cols % d->block_elements != 0) return MMX_E_INVALID;
    const uint64_t blocks = cols / d->block_elements;
    if (blocks > std::numeric_limits<uint64_t>::max() / d->type_size) return MMX_E_INVALID;
    *out_row_bytes = blocks * d->type_size;
    return MMX_OK;
}

} // namespace

const KernelDescriptor* kernel_descriptor(int gguf_type) {
    for (const auto& d : kDescriptors) {
        if (d.gguf_type == gguf_type) return &d;
    }
    return nullptr;
}

int kernel_row_bytes(int gguf_type, uint64_t cols, uint64_t* out_row_bytes) {
    return row_bytes_impl(gguf_type, cols, out_row_bytes, true);
}

int kernel_row_bytes_v04(int gguf_type, uint64_t cols, uint64_t* out_row_bytes) {
    return row_bytes_impl(gguf_type, cols, out_row_bytes, false);
}

std::unique_ptr<RowKernel> make_row_kernel(int gguf_type, uint64_t cols, uint64_t rows,
                                           const float* x, float* y, int* err) {
    if (err) *err = MMX_OK;
    if (!x || !y || rows == 0) {
        if (err) *err = MMX_E_INVALID;
        return nullptr;
    }
    uint64_t row_bytes = 0;
    const int rc = kernel_row_bytes(gguf_type, cols, &row_bytes);
    if (rc != MMX_OK) {
        if (err) *err = rc;
        return nullptr;
    }
    try {
        if (mmx_kernel_avx2_selected_v05())
            return make_avx2_row_kernel_v05(gguf_type, cols, rows, 0, rows, 1, x, y);
        if (gguf_type == 0) return std::make_unique<F32RowKernel>(cols, rows, x, y);
        if (gguf_type == 2) return std::make_unique<Q4_0RowKernel>(cols, rows, x, y);
    } catch (...) {
        if (err) *err = MMX_E_BUDGET;
        return nullptr;
    }
    if (err) *err = MMX_E_UNSUPPORTED;
    return nullptr;
}

std::unique_ptr<RowKernel> make_batch_row_kernel(int gguf_type, uint64_t cols,
                                                 uint64_t total_rows, uint64_t row_offset,
                                                 uint64_t row_count, uint32_t n_positions,
                                                 const float* x, float* y, int* err) {
    if (err) *err = MMX_OK;
    if (!x || !y || cols == 0 || total_rows == 0 || row_count == 0 ||
        row_offset > total_rows || row_count > total_rows - row_offset ||
        n_positions < 1 || n_positions > kMaxPositions) {
        if (err) *err = MMX_E_INVALID;
        return nullptr;
    }
    uint64_t row_bytes = 0;
    const int rc = kernel_row_bytes_v04(gguf_type, cols, &row_bytes);
    if (rc != MMX_OK) {
        if (err) *err = rc;
        return nullptr;
    }
    (void)row_bytes;
    try {
        if (mmx_kernel_avx2_selected_v05())
            return make_avx2_row_kernel_v05(gguf_type, cols, total_rows, row_offset,
                                             row_count, n_positions, x, y);
        if (gguf_type == 0) {
            return std::make_unique<F32BatchKernel>(cols, total_rows, row_offset, row_count,
                                                    n_positions, x, y);
        }
        if (gguf_type == 2) {
            return std::make_unique<Q4_0BatchKernel>(cols, total_rows, row_offset, row_count,
                                                     n_positions, x, y);
        }
        if (gguf_type == 3) {
            return std::make_unique<Q4_1BatchKernel>(cols, total_rows, row_offset, row_count,
                                                     n_positions, x, y);
        }
    } catch (...) {
        if (err) *err = MMX_E_BUDGET;
        return nullptr;
    }
    if (err) *err = MMX_E_UNSUPPORTED;
    return nullptr;
}

} // namespace mmx

extern "C" {

int mmx_kernel_supported(int type) {
    return (type == 0 || type == 2) ? 1 : 0;
}

int mmx_kernel_row_bytes(int type, uint64_t cols, uint64_t* out_row_bytes) {
    if (!out_row_bytes) return MMX_E_INVALID;
    try {
        return mmx::kernel_row_bytes(type, cols, out_row_bytes);
    } catch (...) {
        return MMX_E_INVALID;
    }
}

int mmx_kernel_supported_v04(int type) {
    const mmx::KernelDescriptor* d = mmx::kernel_descriptor(type);
    return (d && d->native) ? 1 : 0;
}

int mmx_kernel_row_bytes_v04(int type, uint64_t cols, uint64_t* out_row_bytes) {
    if (!out_row_bytes) return MMX_E_INVALID;
    try {
        return mmx::kernel_row_bytes_v04(type, cols, out_row_bytes);
    } catch (...) {
        return MMX_E_INVALID;
    }
}

} // extern "C"
