// MicroMaxxer v0.6 model open: bounded GGUF metadata/tensor validation and
// metadata-driven 24-block plan construction for Qwen3.5 2B. Read-only file
// access; no tensor payload is copied; no ggml/llama.cpp code.
#include "mmx_model_v06.h"
#include "mmx_attention_v05.h"
#include "mmx_engine.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

constexpr uint64_t kMetaScanCap = 64ull << 20;
constexpr uint64_t kMaxStringBytes = 1ull << 20;
constexpr uint64_t kMaxArrayCount = 2000000ull;
constexpr uint64_t kMaxTensors = 20000ull;
constexpr uint64_t kMaxMetadata = 10000ull;
constexpr uint64_t kModelMetaReserve = 64ull << 10;

enum GgufType : uint32_t {
    T_U8 = 0, T_I8 = 1, T_U16 = 2, T_I16 = 3, T_U32 = 4, T_I32 = 5,
    T_F32 = 6, T_BOOL = 7, T_STR = 8, T_ARR = 9, T_U64 = 10, T_I64 = 11,
    T_F64 = 12
};

size_t scalar_size(uint32_t t) {
    switch (t) {
        case T_U8: case T_I8: case T_BOOL: return 1;
        case T_U16: case T_I16: return 2;
        case T_U32: case T_I32: case T_F32: return 4;
        case T_U64: case T_I64: case T_F64: return 8;
        default: return 0;
    }
}

class BufReader {
public:
    BufReader() = default;
    ~BufReader() { if (fd_ >= 0) ::close(fd_); }
    BufReader(const BufReader&) = delete;
    BufReader& operator=(const BufReader&) = delete;

    int open(const char* path, uint64_t* out_size) {
        fd_ = ::open(path, O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) return MMX_E_IO;
        struct stat st {};
        if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
            return MMX_E_INVALID;
        }
        file_size_ = static_cast<uint64_t>(st.st_size);
        *out_size = file_size_;
        return MMX_OK;
    }

    uint64_t pos() const { return pos_; }
    uint64_t file_size() const { return file_size_; }

    int read(void* dst, size_t n) {
        if (n == 0) return MMX_OK;
        if (n > kMetaScanCap || pos_ > kMetaScanCap - n) return MMX_E_INVALID;
        if (pos_ > file_size_ || n > file_size_ - pos_) return MMX_E_EOF;
        auto* out = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < n) {
            if (pos_ < buf_base_ || pos_ >= buf_base_ + buf_len_) {
                const int rc = refill();
                if (rc != MMX_OK) return rc;
            }
            const uint64_t in_buf = pos_ - buf_base_;
            const size_t avail = buf_len_ - static_cast<size_t>(in_buf);
            const size_t take = std::min(avail, n - done);
            std::memcpy(out + done, buf_ + in_buf, take);
            done += take;
            pos_ += take;
        }
        return MMX_OK;
    }

    int skip(uint64_t n) {
        if (n > kMetaScanCap || pos_ > kMetaScanCap - n) return MMX_E_INVALID;
        if (pos_ > file_size_ || n > file_size_ - pos_) return MMX_E_EOF;
        pos_ += n;
        return MMX_OK;
    }

    int u8(uint8_t* v) { return read(v, 1); }
    int u32(uint32_t* v) {
        uint8_t b[4];
        const int rc = read(b, 4);
        if (rc != MMX_OK) return rc;
        *v = uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) |
             (uint32_t(b[3]) << 24);
        return MMX_OK;
    }
    int u64(uint64_t* v) {
        uint8_t b[8];
        const int rc = read(b, 8);
        if (rc != MMX_OK) return rc;
        uint64_t x = 0;
        for (int i = 7; i >= 0; --i) x = (x << 8) | b[i];
        *v = x;
        return MMX_OK;
    }

private:
    int refill() {
        buf_base_ = pos_;
        const uint64_t remain = file_size_ - pos_;
        const size_t want = static_cast<size_t>(std::min<uint64_t>(sizeof(buf_), remain));
        if (want == 0) return MMX_E_EOF;
        size_t done = 0;
        while (done < want) {
            const ssize_t k = ::pread(fd_, buf_ + done, want - done,
                                      static_cast<off_t>(buf_base_ + done));
            if (k < 0) {
                if (errno == EINTR) continue;
                return MMX_E_IO;
            }
            if (k == 0) return MMX_E_EOF;
            done += static_cast<size_t>(k);
        }
        buf_len_ = done;
        return MMX_OK;
    }

    int fd_{-1};
    uint64_t file_size_{0};
    uint64_t pos_{0};
    uint8_t buf_[65536]{};
    uint64_t buf_base_{0};
    size_t buf_len_{0};
};

struct MetaVal {
    uint32_t type{T_U8};
    bool is_str{false};
    bool is_arr{false};
    bool is_signed{false};
    int64_t i{0};
    uint64_t u{0};
    double d{0.0};
    std::string s;
    uint32_t arr_type{0};
    uint64_t arr_count{0};
    std::vector<int64_t> arr_int;
};

int read_string(BufReader& r, std::string* out) {
    uint64_t len = 0;
    int rc = r.u64(&len);
    if (rc != MMX_OK) return rc;
    if (len > kMaxStringBytes) return MMX_E_INVALID;
    if (out) {
        out->resize(static_cast<size_t>(len));
        if (len) {
            rc = r.read(out->data(), static_cast<size_t>(len));
            if (rc != MMX_OK) return rc;
        }
        return MMX_OK;
    }
    return r.skip(len);
}

int read_array(BufReader& r, MetaVal& v, const std::string& key) {
    uint32_t subtype = 0;
    uint64_t count = 0;
    int rc = r.u32(&subtype);
    if (rc != MMX_OK) return rc;
    rc = r.u64(&count);
    if (rc != MMX_OK) return rc;
    if (count > kMaxArrayCount) return MMX_E_INVALID;
    if (subtype == T_ARR || subtype == T_STR) {
        if (subtype == T_ARR) return MMX_E_INVALID;
        // Array of strings: walk each length to validate bounds; no content load.
        for (uint64_t k = 0; k < count; ++k) {
            rc = read_string(r, nullptr);
            if (rc != MMX_OK) return rc;
        }
    } else {
        const size_t es = scalar_size(subtype);
        if (es == 0) return MMX_E_INVALID;
        if (count > kMetaScanCap / es) return MMX_E_INVALID;
        const uint64_t bytes = count * es;
        if (key == "qwen35.rope.dimension_sections") {
            if (count > 64) return MMX_E_INVALID;
            v.arr_int.resize(static_cast<size_t>(count));
            for (uint64_t k = 0; k < count; ++k) {
                uint64_t raw = 0;
                const int brc = r.read(&raw, es);
                if (brc != MMX_OK) return brc;
                if (es < 8) {
                    const uint64_t mask = (1ull << (es * 8)) - 1;
                    raw &= mask;
                }
                if (subtype == T_I32 && es == 4) {
                    v.arr_int[static_cast<size_t>(k)] =
                        static_cast<int32_t>(static_cast<uint32_t>(raw));
                } else if (subtype == T_U32 && es == 4) {
                    v.arr_int[static_cast<size_t>(k)] = static_cast<int64_t>(raw);
                } else {
                    return MMX_E_INVALID;
                }
            }
        } else {
            rc = r.skip(bytes);
            if (rc != MMX_OK) return rc;
        }
    }
    v.is_arr = true;
    v.arr_type = subtype;
    v.arr_count = count;
    return MMX_OK;
}

int read_meta_value(BufReader& r, uint32_t type, MetaVal& v, const std::string& key) {
    v = MetaVal{};
    v.type = type;
    uint64_t raw = 0;
    int rc = MMX_OK;
    switch (type) {
        case T_U8: case T_U16: case T_U32: case T_U64:
            rc = r.read(&raw, scalar_size(type));
            if (rc == MMX_OK) {
                const size_t es = scalar_size(type);
                if (es < 8) raw &= (1ull << (es * 8)) - 1;
                v.u = raw;
                v.i = static_cast<int64_t>(raw);
                v.d = static_cast<double>(raw);
            }
            return rc;
        case T_I8: case T_I16: case T_I32: case T_I64: {
            rc = r.read(&raw, scalar_size(type));
            if (rc != MMX_OK) return rc;
            const size_t es = scalar_size(type);
            if (es == 1) v.i = static_cast<int8_t>(raw);
            else if (es == 2) v.i = static_cast<int16_t>(raw);
            else if (es == 4) v.i = static_cast<int32_t>(raw);
            else v.i = static_cast<int64_t>(raw);
            v.u = static_cast<uint64_t>(v.i);
            v.d = static_cast<double>(v.i);
            v.is_signed = true;
            return MMX_OK;
        }
        case T_BOOL:
            rc = r.u8(reinterpret_cast<uint8_t*>(&raw));
            if (rc != MMX_OK) return rc;
            v.u = raw ? 1 : 0;
            v.i = static_cast<int64_t>(v.u);
            v.d = static_cast<double>(v.u);
            return MMX_OK;
        case T_F32: {
            uint32_t bits = 0;
            rc = r.u32(&bits);
            if (rc != MMX_OK) return rc;
            float f = 0.0f;
            std::memcpy(&f, &bits, 4);
            v.d = static_cast<double>(f);
            v.u = bits;
            return MMX_OK;
        }
        case T_F64: {
            uint64_t bits = 0;
            rc = r.u64(&bits);
            if (rc != MMX_OK) return rc;
            std::memcpy(&v.d, &bits, 8);
            v.u = bits;
            return MMX_OK;
        }
        case T_STR:
            v.is_str = true;
            return read_string(r, &v.s);
        case T_ARR:
            return read_array(r, v, key);
        default:
            return MMX_E_INVALID;
    }
}

struct RawTensor {
    std::string name;
    uint64_t dims[4]{0, 0, 0, 0};
    uint32_t ndim{0};
    uint32_t type{0};
    uint64_t offset{0};
    uint64_t bytes{0};
};

int type_geometry(uint32_t type, uint64_t* block_elems, uint64_t* block_bytes) {
    switch (type) {
        case 0: *block_elems = 1; *block_bytes = 4; return MMX_OK;
        case 2: *block_elems = 32; *block_bytes = 18; return MMX_OK;
        case 3: *block_elems = 32; *block_bytes = 20; return MMX_OK;
        case 14: *block_elems = 256; *block_bytes = 210; return MMX_OK;
        default: return MMX_E_UNSUPPORTED;
    }
}

bool mul_overflow(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return true;
    *out = a * b;
    return false;
}

bool get_u64(const std::unordered_map<std::string, MetaVal>& meta, const char* key,
             uint64_t* out) {
    const auto it = meta.find(key);
    if (it == meta.end() || it->second.is_str || it->second.is_arr) return false;
    if (it->second.type == T_F32 || it->second.type == T_F64) return false;
    if (it->second.is_signed && it->second.i < 0) return false;
    *out = it->second.u;
    return true;
}

bool get_f32(const std::unordered_map<std::string, MetaVal>& meta, const char* key,
             float* out) {
    const auto it = meta.find(key);
    if (it == meta.end() || it->second.is_str || it->second.is_arr) return false;
    if (it->second.type != T_F32 && it->second.type != T_F64) return false;
    *out = static_cast<float>(it->second.d);
    return true;
}

bool get_str(const std::unordered_map<std::string, MetaVal>& meta, const char* key,
             std::string* out) {
    const auto it = meta.find(key);
    if (it == meta.end() || !it->second.is_str) return false;
    *out = it->second.s;
    return true;
}

struct Expected {
    const char* name;
    uint32_t type;
    uint64_t ne0;
    uint64_t ne1;
    uint32_t ndim;
};

int build_plan(BufReader& r, const char* path, const mmx_model_v06_params& params,
               mmx::ModelPlan& plan, uint64_t* out_file_size, uint64_t* out_storage,
               const int32_t* cancel) {
    uint64_t file_size = 0;
    int rc = r.open(path, &file_size);
    if (rc != MMX_OK) return rc;

    char magic[4];
    rc = r.read(magic, 4);
    if (rc != MMX_OK) return rc;
    if (std::memcmp(magic, "GGUF", 4) != 0) return MMX_E_INVALID;
    uint32_t version = 0, u32 = 0;
    rc = r.u32(&version);
    if (rc != MMX_OK) return rc;
    if (version != 2 && version != 3) return MMX_E_UNSUPPORTED;
    uint64_t tensor_count = 0, metadata_count = 0;
    rc = r.u64(&tensor_count);
    if (rc != MMX_OK) return rc;
    rc = r.u64(&metadata_count);
    if (rc != MMX_OK) return rc;
    if (tensor_count > kMaxTensors || metadata_count > kMaxMetadata) return MMX_E_INVALID;
    if (tensor_count == 0 || metadata_count == 0) return MMX_E_INVALID;

    std::unordered_map<std::string, MetaVal> meta;
    for (uint64_t i = 0; i < metadata_count; ++i) {
        if ((i & 63) == 0 && mmx::cancel_requested(cancel)) return MMX_E_CANCELLED;
        std::string key;
        rc = read_string(r, &key);
        if (rc != MMX_OK) return rc;
        if (key.empty() || key.size() > 512) return MMX_E_INVALID;
        if (meta.find(key) != meta.end()) return MMX_E_INVALID;
        rc = r.u32(&u32);
        if (rc != MMX_OK) return rc;
        if (u32 > T_F64) return MMX_E_INVALID;
        MetaVal val;
        rc = read_meta_value(r, u32, val, key);
        if (rc != MMX_OK) return rc;
        meta.emplace(std::move(key), std::move(val));
    }

    // ---- metadata constant validation (fail closed) ----
    std::string arch;
    if (!get_str(meta, "general.architecture", &arch)) return MMX_E_INVALID;
    if (arch != "qwen35") return MMX_E_UNSUPPORTED;

    auto want_u64 = [&](const char* key, uint64_t want) -> int {
        uint64_t got = 0;
        if (!get_u64(meta, key, &got)) return MMX_E_INVALID;
        return got == want ? MMX_OK : MMX_E_INVALID;
    };
    auto want_f32 = [&](const char* key, float want) -> int {
        float got = 0.0f;
        if (!get_f32(meta, key, &got)) return MMX_E_INVALID;
        return got == want ? MMX_OK : MMX_E_INVALID;
    };
    int check = MMX_OK;
    check = want_u64("qwen35.block_count", 24); if (check) return check;
    check = want_u64("qwen35.embedding_length", 2048); if (check) return check;
    check = want_u64("qwen35.feed_forward_length", 6144); if (check) return check;
    check = want_u64("qwen35.attention.head_count", 8); if (check) return check;
    check = want_u64("qwen35.attention.head_count_kv", 2); if (check) return check;
    check = want_u64("qwen35.attention.key_length", 256); if (check) return check;
    check = want_u64("qwen35.attention.value_length", 256); if (check) return check;
    check = want_u64("qwen35.rope.dimension_count", 64); if (check) return check;
    check = want_u64("qwen35.full_attention_interval", 4); if (check) return check;
    check = want_u64("qwen35.ssm.conv_kernel", 4); if (check) return check;
    check = want_u64("qwen35.ssm.state_size", 128); if (check) return check;
    check = want_u64("qwen35.ssm.group_count", 16); if (check) return check;
    check = want_u64("qwen35.ssm.time_step_rank", 16); if (check) return check;
    check = want_u64("qwen35.ssm.inner_size", 2048); if (check) return check;
    check = want_f32("qwen35.attention.layer_norm_rms_epsilon", 1.0e-6f); if (check) return check;
    check = want_f32("qwen35.rope.freq_base", 10000000.0f); if (check) return check;

    const auto sec_it = meta.find("qwen35.rope.dimension_sections");
    if (sec_it == meta.end() || !sec_it->second.is_arr ||
        sec_it->second.arr_count != 4 || sec_it->second.arr_int.size() != 4) {
        return MMX_E_INVALID;
    }
    const auto& sec = sec_it->second.arr_int;
    if (sec[0] != 11 || sec[1] != 11 || sec[2] != 10 || sec[3] != 0) return MMX_E_INVALID;

    // Tokenizer metadata: arrays present with expected sizes (content decoding
    // is Stage 3; open does not load the token strings).
    std::string tok_model, tok_pre;
    if (!get_str(meta, "tokenizer.ggml.model", &tok_model) || tok_model != "gpt2") {
        return MMX_E_INVALID;
    }
    if (!get_str(meta, "tokenizer.ggml.pre", &tok_pre) || tok_pre != "qwen35") {
        return MMX_E_INVALID;
    }
    auto check_arr = [&](const char* key, uint64_t want_count) -> int {
        const auto it = meta.find(key);
        if (it == meta.end() || !it->second.is_arr) return MMX_E_INVALID;
        if (it->second.arr_count != want_count) return MMX_E_INVALID;
        return MMX_OK;
    };
    check = check_arr("tokenizer.ggml.tokens", 248320); if (check) return check;
    check = check_arr("tokenizer.ggml.token_type", 248320); if (check) return check;
    check = check_arr("tokenizer.ggml.merges", 247587); if (check) return check;

    uint64_t alignment = 32;
    const auto al_it = meta.find("general.alignment");
    if (al_it != meta.end()) {
        uint64_t v = 0;
        if (!get_u64(meta, "general.alignment", &v)) return MMX_E_INVALID;
        if (v == 0 || v > 65536 || (v & (v - 1)) != 0) return MMX_E_INVALID;
        alignment = v;
    }

    // ---- tensor descriptors ----
    if (tensor_count != MMX_V06_TENSOR_COUNT) return MMX_E_INVALID;
    std::vector<RawTensor> tensors;
    tensors.reserve(static_cast<size_t>(tensor_count));
    std::unordered_map<std::string, size_t> by_name;
    by_name.reserve(static_cast<size_t>(tensor_count * 2));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        if ((i & 31) == 0 && mmx::cancel_requested(cancel)) return MMX_E_CANCELLED;
        RawTensor t;
        rc = read_string(r, &t.name);
        if (rc != MMX_OK) return rc;
        if (t.name.empty() || t.name.size() > 256) return MMX_E_INVALID;
        if (by_name.find(t.name) != by_name.end()) return MMX_E_INVALID;
        rc = r.u32(&t.ndim);
        if (rc != MMX_OK) return rc;
        if (t.ndim < 1 || t.ndim > 4) return MMX_E_INVALID;
        uint64_t elems = 1;
        for (uint32_t d = 0; d < t.ndim; ++d) {
            rc = r.u64(&t.dims[d]);
            if (rc != MMX_OK) return rc;
            if (t.dims[d] == 0) return MMX_E_INVALID;
            if (mul_overflow(elems, t.dims[d], &elems) || elems > (1ull << 60)) {
                return MMX_E_INVALID;
            }
        }
        rc = r.u32(&t.type);
        if (rc != MMX_OK) return rc;
        rc = r.u64(&t.offset);
        if (rc != MMX_OK) return rc;
        uint64_t block_elems = 0, block_bytes = 0;
        rc = type_geometry(t.type, &block_elems, &block_bytes);
        if (rc != MMX_OK) return rc;
        if (t.dims[0] % block_elems != 0) return MMX_E_INVALID;
        if (mul_overflow(elems / block_elems, block_bytes, &t.bytes)) return MMX_E_INVALID;
        by_name.emplace(t.name, tensors.size());
        tensors.push_back(std::move(t));
    }

    const uint64_t header_pos = r.pos();
    if (header_pos > kMetaScanCap) return MMX_E_INVALID;
    const uint64_t add = alignment - 1;
    if (header_pos > std::numeric_limits<uint64_t>::max() - add) return MMX_E_INVALID;
    const uint64_t data_offset = (header_pos + add) / alignment * alignment;
    if (data_offset > file_size) return MMX_E_INVALID;

    // Contiguous, aligned, non-overlapping file layout ending exactly at EOF.
    std::vector<uint64_t> order(tensors.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint64_t a, uint64_t b) {
        return tensors[a].offset < tensors[b].offset;
    });
    uint64_t rel = 0;
    uint64_t storage = 0;
    for (uint64_t idx : order) {
        const RawTensor& t = tensors[idx];
        if (t.offset != rel) return MMX_E_INVALID;
        if (t.offset % alignment != 0) return MMX_E_INVALID;
        if (t.offset > file_size - data_offset) return MMX_E_INVALID;
        if (t.bytes > file_size - data_offset - t.offset) return MMX_E_INVALID;
        if (rel > std::numeric_limits<uint64_t>::max() - t.bytes) return MMX_E_INVALID;
        rel += t.bytes;
        if (storage > std::numeric_limits<uint64_t>::max() - t.bytes) return MMX_E_INVALID;
        storage += t.bytes;
    }
    if (rel != file_size - data_offset) return MMX_E_INVALID;
    if (storage != 1193884928ull) return MMX_E_INVALID;

    plan = mmx::ModelPlan{};
    plan.path = path;
    plan.file_size = file_size;
    plan.workers = params.workers ? params.workers : 2;
    plan.buffer_count = params.buffer_count ? params.buffer_count : 2;
    plan.tile_size = params.tile_size ? params.tile_size : MMX_V06_DEFAULT_TILE_SIZE;
    plan.rms_eps = 1.0e-6f;
    plan.rope_freq_base = 10000000.0f;
    plan.rope_dimensions = 64;

    struct Matcher {
        const std::unordered_map<std::string, size_t>& by_name;
        const std::vector<RawTensor>& tensors;
        uint64_t data_offset;
        mmx_qwen35_tensor_desc desc;
        // Match one expected tensor; errors distinguish invalid vs unsupported.
        int match(const std::string& name, uint32_t type, uint64_t ne0, uint64_t ne1,
                  uint32_t ndim) {
            const auto it = by_name.find(name);
            if (it == by_name.end()) return MMX_E_INVALID;
            const RawTensor& t = tensors[it->second];
            if (t.type != type) {
                return (t.type == 0 || t.type == 2 || t.type == 3 || t.type == 14)
                           ? MMX_E_INVALID
                           : MMX_E_UNSUPPORTED;
            }
            if (t.ndim != ndim || t.dims[0] != ne0) return MMX_E_INVALID;
            if (ndim == 2 ? t.dims[1] != ne1 : ne1 != 1) return MMX_E_INVALID;
            if (t.offset > std::numeric_limits<uint64_t>::max() - data_offset) {
                return MMX_E_INVALID;
            }
            desc = mmx_qwen35_tensor_desc{data_offset + t.offset, t.bytes, ne0, ne1, 0, 0};
            desc.type = static_cast<int32_t>(type);
            return MMX_OK;
        }
    };

    std::unordered_set<std::string> expected_names;
    auto add_expected = [&](const std::string& name) -> int {
        if (!expected_names.insert(name).second) return MMX_E_INVALID;
        if (by_name.find(name) == by_name.end()) return MMX_E_INVALID;
        return MMX_OK;
    };

    Matcher m{by_name, tensors, data_offset, {}};
    rc = m.match("token_embd.weight", 14, 2048, 248320, 2);
    if (rc != MMX_OK) return rc;
    plan.token_embd = m.desc;
    rc = add_expected("token_embd.weight"); if (rc) return rc;

    rc = m.match("output_norm.weight", 0, 2048, 1, 1);
    if (rc != MMX_OK) return rc;
    plan.output_norm = m.desc;
    rc = add_expected("output_norm.weight"); if (rc) return rc;

    static const char* kRecNames[MMX_QWEN35_TENSOR_COUNT] = {
        "attn_norm.weight", "attn_qkv.weight", "attn_gate.weight",
        "ssm_beta.weight", "ssm_alpha.weight", "ssm_conv1d.weight",
        "ssm_dt.bias", "ssm_a", "ssm_norm.weight", "ssm_out.weight",
        "post_attention_norm.weight", "ffn_gate.weight", "ffn_up.weight",
        "ffn_down.weight"
    };
    static const Expected kRecSpec[MMX_QWEN35_TENSOR_COUNT] = {
        {nullptr, 0, 2048, 1, 1},     {nullptr, 2, 2048, 6144, 2},
        {nullptr, 2, 2048, 2048, 2},  {nullptr, 2, 2048, 16, 2},
        {nullptr, 2, 2048, 16, 2},    {nullptr, 0, 4, 6144, 2},
        {nullptr, 0, 16, 1, 1},       {nullptr, 0, 16, 1, 1},
        {nullptr, 0, 128, 1, 1},      {nullptr, 2, 2048, 2048, 2},
        {nullptr, 0, 2048, 1, 1},     {nullptr, 2, 2048, 6144, 2},
        {nullptr, 2, 2048, 6144, 2},  {nullptr, 3, 6144, 2048, 2}
    };
    static const char* kAttNames[MMX_Q35_ATTN_TENSOR_COUNT] = {
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
        "attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight",
        "post_attention_norm.weight", "ffn_gate.weight", "ffn_up.weight",
        "ffn_down.weight"
    };
    static const Expected kAttSpec[MMX_Q35_ATTN_TENSOR_COUNT] = {
        {nullptr, 0, 2048, 1, 1},    {nullptr, 2, 2048, 4096, 2},
        {nullptr, 2, 2048, 512, 2},  {nullptr, 2, 2048, 512, 2},
        {nullptr, 0, 256, 1, 1},     {nullptr, 0, 256, 1, 1},
        {nullptr, 2, 2048, 2048, 2}, {nullptr, 0, 2048, 1, 1},
        {nullptr, 2, 2048, 6144, 2}, {nullptr, 2, 2048, 6144, 2},
        {nullptr, 2, 6144, 2048, 2}
    };

    for (uint32_t b = 0; b < MMX_V06_BLOCK_COUNT; ++b) {
        if ((b & 3) == 0 && mmx::cancel_requested(cancel)) return MMX_E_CANCELLED;
        const std::string prefix = "blk." + std::to_string(b) + ".";
        mmx::ModelPlanBlock& pb = plan.blocks[b];
        pb.block_index = b;
        pb.is_attention = ((b + 1) % 4 == 0);
        if (pb.is_attention) {
            pb.tensor_count = MMX_Q35_ATTN_TENSOR_COUNT;
            for (int i = 0; i < MMX_Q35_ATTN_TENSOR_COUNT; ++i) {
                const std::string name = prefix + kAttNames[i];
                rc = add_expected(name); if (rc) return rc;
                const Expected& e = kAttSpec[i];
                rc = m.match(name, e.type, e.ne0, e.ne1, e.ndim);
                if (rc != MMX_OK) return rc;
                pb.tensors[i] = m.desc;
            }
        } else {
            pb.tensor_count = MMX_QWEN35_TENSOR_COUNT;
            for (int i = 0; i < MMX_QWEN35_TENSOR_COUNT; ++i) {
                const std::string name = prefix + kRecNames[i];
                rc = add_expected(name); if (rc) return rc;
                Expected e = kRecSpec[i];
                if (i == MMX_Q35_T_FFN_DOWN && b >= 4) {
                    // Q4_0 ffn_down on recurrent blocks 4..22.
                    e.type = 2;
                }
                rc = m.match(name, e.type, e.ne0, e.ne1, e.ndim);
                if (rc != MMX_OK) return rc;
                pb.tensors[i] = m.desc;
            }
        }
    }
    if (expected_names.size() != MMX_V06_TENSOR_COUNT) return MMX_E_INVALID;
    if (by_name.size() != expected_names.size()) return MMX_E_INVALID;

    *out_file_size = file_size;
    *out_storage = storage;
    return MMX_OK;
}

} // namespace

extern "C" {

int mmx_model_v06_open(const mmx_model_v06_params* params, void* budget_ptr,
                       mmx_model_v06** out, int* err) {
    if (err) *err = MMX_E_INVALID;
    if (out) *out = nullptr;
    if (!params || !budget_ptr || !out) return MMX_E_INVALID;
    auto* budget = static_cast<mmx::MemoryBudget*>(budget_ptr);
    try {
        if (!params->gguf_path || params->gguf_path[0] == '\0' ||
            params->context_capacity == 0 ||
            params->context_capacity > MMX_V06_MAX_CONTEXT_CAPACITY ||
            (params->workers != 0 && (params->workers < 1 || params->workers > 2)) ||
            (params->buffer_count != 0 &&
             (params->buffer_count < 1 || params->buffer_count > 2))) {
            return MMX_E_INVALID;
        }
        if (params->cancel_flag &&
            (reinterpret_cast<uintptr_t>(params->cancel_flag) % alignof(int32_t)) != 0) {
            return MMX_E_INVALID;
        }
        if (mmx::cancel_requested(params->cancel_flag)) {
            if (err) *err = MMX_E_CANCELLED;
            return MMX_E_CANCELLED;
        }

        auto model = std::make_unique<mmx_model_v06>();
        int rc = model->meta_hold.acquire(budget, mmx::kSchedulerMetadata,
                                          kModelMetaReserve);
        if (rc != MMX_OK) {
            if (err) *err = rc;
            return rc;
        }

        auto plan = std::make_unique<mmx::ModelPlan>();
        uint64_t file_size = 0, storage = 0;
        {
            BufReader reader;
            rc = build_plan(reader, params->gguf_path, *params, *plan, &file_size,
                            &storage, params->cancel_flag);
        }
        if (rc != MMX_OK) {
            if (err) *err = rc;
            return rc;
        }
        if (mmx::cancel_requested(params->cancel_flag)) {
            if (err) *err = MMX_E_CANCELLED;
            return MMX_E_CANCELLED;
        }
        model->plan = std::move(*plan);
        model->budget = budget;
        model->context_capacity = params->context_capacity;
        model->tensor_storage_bytes = storage;
        model->meta_bytes_reserved = kModelMetaReserve;
        *out = model.release();
        if (err) *err = MMX_OK;
        return MMX_OK;
    } catch (const std::bad_alloc&) {
        if (err) *err = MMX_E_BUDGET;
        return MMX_E_BUDGET;
    } catch (...) {
        if (err) *err = MMX_E_INVALID;
        return MMX_E_INVALID;
    }
}

void mmx_model_v06_close(mmx_model_v06* model) {
    delete model;
}

int mmx_model_v06_info_get(const mmx_model_v06* model, mmx_model_v06_info* info) {
    if (!model || !info) return MMX_E_INVALID;
    try {
        info->block_count = MMX_V06_BLOCK_COUNT;
        info->recurrent_count = MMX_V06_RECURRENT_COUNT;
        info->attention_count = MMX_V06_ATTENTION_COUNT;
        info->vocab_size = MMX_V06_VOCAB_SIZE;
        info->embedding_length = MMX_V06_HIDDEN;
        info->feed_forward_length = MMX_V06_FFN;
        info->context_capacity = model->context_capacity;
        info->weight_file_bytes = model->plan.file_size;
        info->tensor_storage_bytes = model->tensor_storage_bytes;
        info->tensor_count = MMX_V06_TENSOR_COUNT;
        info->tied_lm_head = 1;
        info->has_tokenizer = 1;
    } catch (...) {
        return MMX_E_INVALID;
    }
    return MMX_OK;
}

} // extern "C"
