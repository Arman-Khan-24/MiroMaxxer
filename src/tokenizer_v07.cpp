// MicroMaxxer v0.7 tokenizer: actual GGUF tokenizer metadata -> GPT-2
// byte-level BPE with the qwen35 pre-tokenizer (Unicode L/M/N + contractions),
// special-token atomic matching, incremental-safe decode, clean C ABI.
#include "mmx_tokenizer_v07.h"
#include "mmx_model_v06.h"
#include "mmx_unicode_v07.hpp"
#include "mmx_engine.hpp"
#include "mmx_tensor.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint64_t kMetaScanCap = 64ull << 20;
constexpr uint64_t kMaxStringBytes = 1ull << 20;
constexpr uint64_t kMaxArenaBytes = 8ull << 20;
constexpr uint64_t kMaxArrayCount = 2000000ull;
constexpr uint64_t kMaxEncodeBytes = 16ull << 20;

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
    ~BufReader() { if (fd_ >= 0) ::close(fd_); }
    BufReader() = default;
    BufReader(const BufReader&) = delete;
    BufReader& operator=(const BufReader&) = delete;

    int open(const char* path) {
        fd_ = ::open(path, O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) return MMX_E_IO;
        struct stat st {};
        if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
            return MMX_E_INVALID;
        }
        file_size_ = static_cast<uint64_t>(st.st_size);
        return MMX_OK;
    }
    uint64_t pos() const { return pos_; }
    int seek(uint64_t off) {
        if (off > file_size_ || off > kMetaScanCap) return MMX_E_INVALID;
        pos_ = off;
        buf_len_ = 0;
        buf_base_ = off;
        return MMX_OK;
    }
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

int skip_value(BufReader& r, uint32_t type, int depth = 0) {
    const size_t es = scalar_size(type);
    if (es) return r.skip(es);
    if (type == T_STR) return read_string(r, nullptr);
    if (type == T_ARR) {
        if (depth) return MMX_E_INVALID;
        uint32_t sub = 0;
        uint64_t count = 0;
        int rc = r.u32(&sub);
        if (rc != MMX_OK) return rc;
        rc = r.u64(&count);
        if (rc != MMX_OK) return rc;
        if (sub == T_ARR || count > kMaxArrayCount) return MMX_E_INVALID;
        if (sub == T_STR) {
            for (uint64_t i = 0; i < count; ++i) {
                rc = read_string(r, nullptr);
                if (rc != MMX_OK) return rc;
            }
            return MMX_OK;
        }
        const size_t ses = scalar_size(sub);
        if (!ses || count > kMetaScanCap / ses) return MMX_E_INVALID;
        return r.skip(count * ses);
    }
    return MMX_E_INVALID;
}

uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

uint64_t hash_bytes(const uint8_t* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return mix64(h);
}

uint32_t next_pow2(uint64_t v) {
    uint64_t p = 1;
    while (p < v && p < (1ull << 31)) p <<= 1;
    return static_cast<uint32_t>(p);
}

// GPT-2 bytes_to_unicode and its inverse.
void build_byte_unicode(uint32_t cp_of_byte[256]) {
    bool used[256] = {};
    uint32_t cp = 0;
    for (int b = 33; b <= 126; ++b) { used[b] = true; cp_of_byte[b] = static_cast<uint32_t>(b); }
    for (int b = 161; b <= 172; ++b) { used[b] = true; cp_of_byte[b] = static_cast<uint32_t>(b); }
    for (int b = 174; b <= 255; ++b) { used[b] = true; cp_of_byte[b] = static_cast<uint32_t>(b); }
    cp = 256;
    for (int b = 0; b < 256; ++b) {
        if (!used[b]) cp_of_byte[b] = cp++;
    }
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool utf8_decode_one(const uint8_t* s, size_t n, size_t i, uint32_t* cp,
                     size_t* len) {
    const uint8_t b0 = s[i];
    if (b0 < 0x80) { *cp = b0; *len = 1; return true; }
    size_t need = 0;
    uint32_t min_cp = 0;
    uint32_t v = 0;
    if (b0 >= 0xC2 && b0 <= 0xDF) { need = 2; v = b0 & 0x1F; min_cp = 0x80; }
    else if (b0 >= 0xE0 && b0 <= 0xEF) { need = 3; v = b0 & 0x0F; min_cp = 0x800; }
    else if (b0 >= 0xF0 && b0 <= 0xF4) { need = 4; v = b0 & 0x07; min_cp = 0x10000; }
    else return false;
    if (i + need > n) return false;
    for (size_t k = 1; k < need; ++k) {
        const uint8_t b = s[i + k];
        if ((b & 0xC0) != 0x80) return false;
        v = (v << 6) | (b & 0x3F);
    }
    if (v < min_cp || v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF)) return false;
    *cp = v;
    *len = need;
    return true;
}

struct Cp {
    uint32_t cp;
    uint32_t off;
    uint32_t blen;
    uint8_t cls;
};

} // namespace

struct mmx_tokenizer_v07 {
    std::vector<uint8_t> arena;
    std::vector<uint32_t> offsets;   // size vocab+1
    std::vector<uint8_t> types;      // size vocab
    std::vector<uint32_t> vocab_slots;
    std::vector<uint64_t> merge_keys;
    std::vector<uint64_t> merge_vals;
    uint32_t vocab_slots_mask{0};
    uint32_t merge_slots_mask{0};
    uint32_t vocab_size{0};
    uint32_t merge_count{0};
    uint32_t base_id[256]{};
    int32_t eos_id{-1};
    int32_t pad_id{-1};
    struct Special {
        int32_t id;
        uint32_t off;
        uint32_t len;
        uint32_t type;
    };
    std::vector<Special> specials;
    std::vector<int16_t> byte_of_cp;  // indexed by Unicode codepoint (0..323)
    mmx::MemoryBudget* budget{nullptr};
    mmx::BudgetHold hold;
    uint64_t accounted{0};
    uint32_t unicode_version{0};

    bool token_bytes(uint32_t id, const uint8_t** p, size_t* n) const {
        if (id >= vocab_size) return false;
        const uint32_t a = offsets[id], b = offsets[id + 1];
        *p = arena.data() + a;
        *n = b - a;
        return true;
    }
    int32_t lookup(const uint8_t* p, size_t n) const {
        uint64_t h = hash_bytes(p, n);
        uint32_t idx = static_cast<uint32_t>(h) & vocab_slots_mask;
        for (;;) {
            const uint32_t v = vocab_slots[idx];
            if (v == 0) return -1;
            const uint32_t id = v - 1;
            const uint32_t a = offsets[id], b = offsets[id + 1];
            if (b - a == n && std::memcmp(arena.data() + a, p, n) == 0) {
                return static_cast<int32_t>(id);
            }
            idx = (idx + 1) & vocab_slots_mask;
        }
    }
    uint64_t merge_lookup(uint32_t a, uint32_t b) const {
        const uint64_t key = (static_cast<uint64_t>(a) << 32) | b;
        uint64_t h = mix64(key + 0x9e3779b97f4a7c15ull);
        uint32_t idx = static_cast<uint32_t>(h) & merge_slots_mask;
        for (;;) {
            const uint64_t v = merge_vals[idx];
            if (v == 0) return 0;
            if (merge_keys[idx] == key) return v;
            idx = (idx + 1) & merge_slots_mask;
        }
    }
};

namespace {

struct Reads {
    bool have_model{false}, have_pre{false};
    std::string model, pre;
    bool have_tokens{false}, have_types{false}, have_merges{false};
    bool have_eos{false}, have_pad{false}, have_add_bos{false};
    int64_t eos{-1}, pad{-1};
    uint64_t add_bos{0};
    uint64_t merge_payload_off{0};
    uint64_t merge_array_count{0};
};

int parse_metadata(const char* path, mmx_tokenizer_v07& t, Reads& rd,
                   std::vector<uint8_t>& raw_types) {
    BufReader r;
    int rc = r.open(path);
    if (rc != MMX_OK) return rc;
    char magic[4];
    rc = r.read(magic, 4);
    if (rc != MMX_OK) return rc;
    if (std::memcmp(magic, "GGUF", 4) != 0) return MMX_E_INVALID;
    uint32_t version = 0;
    rc = r.u32(&version);
    if (rc != MMX_OK) return rc;
    if (version != 2 && version != 3) return MMX_E_UNSUPPORTED;
    uint64_t tensor_count = 0, metadata_count = 0;
    rc = r.u64(&tensor_count);
    if (rc != MMX_OK) return rc;
    rc = r.u64(&metadata_count);
    if (rc != MMX_OK) return rc;
    if (tensor_count > 20000 || metadata_count > 10000 || metadata_count == 0) {
        return MMX_E_INVALID;
    }

    t.arena.reserve(3u << 20);
    raw_types.reserve(MMX_TOK_V07_VOCAB_SIZE);
    t.offsets.reserve(MMX_TOK_V07_VOCAB_SIZE + 1);

    for (uint64_t mi = 0; mi < metadata_count; ++mi) {
        std::string key;
        rc = read_string(r, &key);
        if (rc != MMX_OK) return rc;
        if (key.empty() || key.size() > 512) return MMX_E_INVALID;
        uint32_t type = 0;
        rc = r.u32(&type);
        if (rc != MMX_OK) return rc;
        if (type > T_F64) return MMX_E_INVALID;

        auto read_str = [&](std::string* out) -> int {
            if (type != T_STR) return MMX_E_INVALID;
            return read_string(r, out);
        };
        auto read_scalar_int = [&](int64_t* out) -> int {
            const size_t es = scalar_size(type);
            if (!es || type == T_F32 || type == T_F64 || type == T_BOOL ||
                type == T_STR || type == T_ARR) return MMX_E_INVALID;
            uint8_t b[8] = {};
            rc = r.read(b, es);
            if (rc != MMX_OK) return rc;
            uint64_t raw = 0;
            for (size_t k = es; k-- > 0;) raw = (raw << 8) | b[k];
            if (type == T_I8) *out = static_cast<int8_t>(raw);
            else if (type == T_I16) *out = static_cast<int16_t>(raw);
            else if (type == T_I32) *out = static_cast<int32_t>(raw);
            else if (type == T_I64) *out = static_cast<int64_t>(raw);
            else if (type == T_U8 || type == T_U16 || type == T_U32 || type == T_U64)
                *out = static_cast<int64_t>(raw);
            else return MMX_E_INVALID;
            return MMX_OK;
        };

        if (key == "tokenizer.ggml.model") {
            rc = read_str(&rd.model); if (rc != MMX_OK) return rc;
            rd.have_model = true;
        } else if (key == "tokenizer.ggml.pre") {
            rc = read_str(&rd.pre); if (rc != MMX_OK) return rc;
            rd.have_pre = true;
        } else if (key == "tokenizer.ggml.eos_token_id") {
            rc = read_scalar_int(&rd.eos); if (rc != MMX_OK) return rc;
            rd.have_eos = true;
        } else if (key == "tokenizer.ggml.padding_token_id") {
            rc = read_scalar_int(&rd.pad); if (rc != MMX_OK) return rc;
            rd.have_pad = true;
        } else if (key == "tokenizer.ggml.add_bos_token") {
            if (type != T_BOOL) return MMX_E_INVALID;
            uint8_t b = 0;
            rc = r.u8(&b); if (rc != MMX_OK) return rc;
            rd.add_bos = b;
            rd.have_add_bos = true;
        } else if (key == "tokenizer.ggml.tokens") {
            if (type != T_ARR) return MMX_E_INVALID;
            uint32_t sub = 0; uint64_t count = 0;
            rc = r.u32(&sub); if (rc != MMX_OK) return rc;
            rc = r.u64(&count); if (rc != MMX_OK) return rc;
            if (sub != T_STR || count != MMX_TOK_V07_VOCAB_SIZE) return MMX_E_INVALID;
            t.offsets.push_back(0);
            for (uint64_t k = 0; k < count; ++k) {
                uint64_t slen = 0;
                rc = r.u64(&slen); if (rc != MMX_OK) return rc;
                if (slen > kMaxStringBytes || t.arena.size() + slen > kMaxArenaBytes ||
                    t.arena.size() + slen > 0xFFFFFFFFull) return MMX_E_INVALID;
                const size_t old = t.arena.size();
                t.arena.resize(old + static_cast<size_t>(slen));
                if (slen) {
                    rc = r.read(t.arena.data() + old, static_cast<size_t>(slen));
                    if (rc != MMX_OK) return rc;
                }
                t.offsets.push_back(static_cast<uint32_t>(t.arena.size()));
            }
            rd.have_tokens = true;
        } else if (key == "tokenizer.ggml.token_type") {
            if (type != T_ARR) return MMX_E_INVALID;
            uint32_t sub = 0; uint64_t count = 0;
            rc = r.u32(&sub); if (rc != MMX_OK) return rc;
            rc = r.u64(&count); if (rc != MMX_OK) return rc;
            if ((sub != T_I32 && sub != T_U32) || count != MMX_TOK_V07_VOCAB_SIZE) {
                return MMX_E_INVALID;
            }
            raw_types.resize(static_cast<size_t>(count));
            for (uint64_t k = 0; k < count; ++k) {
                uint8_t b[4];
                rc = r.read(b, 4); if (rc != MMX_OK) return rc;
                const uint32_t v = uint32_t(b[0]) | (uint32_t(b[1]) << 8) |
                                   (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
                if (v > 7) return MMX_E_INVALID;
                raw_types[static_cast<size_t>(k)] = static_cast<uint8_t>(v);
            }
            rd.have_types = true;
        } else if (key == "tokenizer.ggml.merges") {
            if (type != T_ARR) return MMX_E_INVALID;
            uint32_t sub = 0; uint64_t count = 0;
            rc = r.u32(&sub); if (rc != MMX_OK) return rc;
            rc = r.u64(&count); if (rc != MMX_OK) return rc;
            if (sub != T_STR || count != MMX_TOK_V07_MERGE_COUNT) return MMX_E_INVALID;
            rd.merge_payload_off = r.pos();
            rd.merge_array_count = count;
            for (uint64_t k = 0; k < count; ++k) {
                rc = read_string(r, nullptr);
                if (rc != MMX_OK) return rc;
            }
            rd.have_merges = true;
        } else if (key == "tokenizer.ggml.add_eos_token") {
            if (skip_value(r, type) != MMX_OK) return MMX_E_INVALID;
        } else if (key == "tokenizer.ggml.bos_token_id") {
            if (skip_value(r, type) != MMX_OK) return MMX_E_INVALID;
        } else {
            rc = skip_value(r, type);
            if (rc != MMX_OK) return rc;
        }
    }
    if (!rd.have_model || !rd.have_pre || !rd.have_tokens || !rd.have_types ||
        !rd.have_merges || !rd.have_eos || !rd.have_pad) {
        return MMX_E_INVALID;
    }
    if (rd.model != "gpt2" || rd.pre != "qwen35") return MMX_E_UNSUPPORTED;
    if (rd.have_add_bos && rd.add_bos != 0) return MMX_E_UNSUPPORTED;
    if (rd.eos < 0 || rd.eos >= static_cast<int64_t>(MMX_TOK_V07_VOCAB_SIZE) ||
        rd.pad < 0 || rd.pad >= static_cast<int64_t>(MMX_TOK_V07_VOCAB_SIZE)) {
        return MMX_E_INVALID;
    }
    return MMX_OK;
}

} // namespace

extern "C" {

int mmx_tokenizer_v07_create(const char* gguf_path, void* budget_ptr,
                             mmx_tokenizer_v07** out, int* err) {
    if (err) *err = MMX_E_INVALID;
    if (out) *out = nullptr;
    if (!gguf_path || !*gguf_path || !budget_ptr || !out) return MMX_E_INVALID;
    try {
        auto t = std::make_unique<mmx_tokenizer_v07>();
        t->budget = static_cast<mmx::MemoryBudget*>(budget_ptr);
        t->eos_id = static_cast<int32_t>(MMX_TOK_V07_EOS_ID);
        t->pad_id = static_cast<int32_t>(MMX_TOK_V07_PAD_ID);
        Reads rd;
        std::vector<uint8_t> raw_types;
        int rc = parse_metadata(gguf_path, *t, rd, raw_types);
        if (rc != MMX_OK) { if (err) *err = rc;
            return rc; }

        t->vocab_size = MMX_TOK_V07_VOCAB_SIZE;
        t->merge_count = MMX_TOK_V07_MERGE_COUNT;
        t->types = std::move(raw_types);
        t->eos_id = static_cast<int32_t>(rd.eos);
        t->pad_id = static_cast<int32_t>(rd.pad);
        t->unicode_version = 0;

        t->arena.shrink_to_fit();
        t->offsets.shrink_to_fit();
        t->types.shrink_to_fit();

        // Accounted arrays: arena bytes + offsets + types + vocab slots +
        // merge keys/values + special descriptors + small fixed state.
        const uint32_t vslots = next_pow2(static_cast<uint64_t>(t->vocab_size) * 2);
        const uint32_t mslots = next_pow2(static_cast<uint64_t>(t->merge_count) * 2);
        const uint64_t accounted =
            t->arena.capacity() * sizeof(uint8_t) +
            t->offsets.capacity() * sizeof(uint32_t) +
            t->types.capacity() * sizeof(uint8_t) +
            static_cast<uint64_t>(vslots) * sizeof(uint32_t) +
            static_cast<uint64_t>(mslots) * (sizeof(uint64_t) + sizeof(uint64_t)) +
            33ull * sizeof(mmx_tokenizer_v07::Special) +
            sizeof(mmx_tokenizer_v07) + 256ull * sizeof(int16_t);
        if (accounted > (16ull << 20)) { if (err) *err = MMX_E_BUDGET;
            return MMX_E_BUDGET; }
        rc = t->hold.acquire(t->budget, mmx::kSchedulerMetadata, accounted);
        if (rc != MMX_OK) { if (err) *err = rc;
            return rc; }
        t->accounted = accounted;

        t->vocab_slots.assign(vslots, 0);
        t->vocab_slots_mask = vslots - 1;
        for (uint32_t id = 0; id < t->vocab_size; ++id) {
            const uint32_t a = t->offsets[id], b = t->offsets[id + 1];
            if (b < a || b > t->arena.size()) { if (err) *err = MMX_E_INVALID;
                return MMX_E_INVALID; }
            const uint8_t* p = t->arena.data() + a;
            const size_t n = b - a;
            const uint64_t h = hash_bytes(p, n);
            uint32_t idx = static_cast<uint32_t>(h) & t->vocab_slots_mask;
            bool inserted = false;
            for (uint32_t probe = 0; probe < vslots; ++probe) {
                const uint32_t v = t->vocab_slots[idx];
                if (v == 0) {
                    t->vocab_slots[idx] = id + 1;
                    inserted = true;
                    break;
                }
                const uint32_t other = v - 1;
                const uint32_t oa = t->offsets[other], ob = t->offsets[other + 1];
                if (ob - oa == n && std::memcmp(t->arena.data() + oa, p, n) == 0) {
                    break; // duplicate token
                }
                idx = (idx + 1) & t->vocab_slots_mask;
            }
            if (!inserted) { if (err) *err = MMX_E_INVALID;
                return MMX_E_INVALID; }
        }

        // Base byte alphabet and inverse map.
        uint32_t cp_of_byte[256];
        build_byte_unicode(cp_of_byte);
        t->byte_of_cp.assign(324, -1);
        for (int b = 0; b < 256; ++b) {
            std::string sym;
            append_utf8(sym, cp_of_byte[b]);
            const int32_t id = t->lookup(reinterpret_cast<const uint8_t*>(sym.data()), sym.size());
            if (id < 0) { if (err) *err = MMX_E_INVALID;
                return MMX_E_INVALID; }
            t->base_id[b] = static_cast<uint32_t>(id);
            if (cp_of_byte[b] < t->byte_of_cp.size()) {
                t->byte_of_cp[cp_of_byte[b]] = static_cast<int16_t>(b);
            } else {
                if (MMX_E_INVALID) *err = MMX_E_INVALID;
                return MMX_E_INVALID;
            }
        }

        // Specials: control (3) and user-defined (4) tokens.
        for (uint32_t id = 0; id < t->vocab_size; ++id) {
            const uint8_t ty = t->types[id];
            if (ty == 3 || ty == 4) {
                mmx_tokenizer_v07::Special sp{};
                sp.id = static_cast<int32_t>(id);
                sp.off = t->offsets[id];
                sp.len = t->offsets[id + 1] - t->offsets[id];
                sp.type = ty;
                t->specials.push_back(sp);
            }
        }
        std::sort(t->specials.begin(), t->specials.end(),
                  [](const mmx_tokenizer_v07::Special& a,
                     const mmx_tokenizer_v07::Special& b) {
                      if (a.len != b.len) return a.len > b.len;
                      return a.id < b.id;
                  });

        // Merge pairs -> (rank, merged token id).
        t->merge_keys.assign(mslots, 0);
        t->merge_vals.assign(mslots, 0);
        t->merge_slots_mask = mslots - 1;
        BufReader mr;
        rc = mr.open(gguf_path);
        if (rc != MMX_OK) { if (err) *err = rc;
            return rc; }
        rc = mr.seek(rd.merge_payload_off);
        if (rc != MMX_OK) { if (err) *err = rc;
            return rc; }
        std::string mstr, concat;
        for (uint64_t rank = 0; rank < rd.merge_array_count; ++rank) {
            rc = read_string(mr, &mstr);
            if (rc != MMX_OK) { if (err) *err = rc;
                return rc; }
            const size_t sp1 = mstr.find(' ');
            if (sp1 == std::string::npos || sp1 == 0 || sp1 + 1 >= mstr.size() ||
                mstr.find(' ', sp1 + 1) != std::string::npos) {
                if (MMX_E_INVALID) *err = MMX_E_INVALID;
                return MMX_E_INVALID;
            }
            const uint8_t* p1 = reinterpret_cast<const uint8_t*>(mstr.data());
            const int32_t a = t->lookup(p1, sp1);
            const int32_t b = t->lookup(p1 + sp1 + 1, mstr.size() - sp1 - 1);
            if (a < 0 || b < 0) { if (err) *err = MMX_E_INVALID;
                return MMX_E_INVALID; }
            concat.assign(mstr.data(), sp1);
            concat.append(mstr.data() + sp1 + 1, mstr.size() - sp1 - 1);
            const int32_t merged = t->lookup(
                reinterpret_cast<const uint8_t*>(concat.data()), concat.size());
            if (merged < 0) { if (err) *err = MMX_E_INVALID;
                return MMX_E_INVALID; }
            const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
                                 static_cast<uint32_t>(b);
            const uint64_t h = mix64(key + 0x9e3779b97f4a7c15ull);
            uint32_t idx = static_cast<uint32_t>(h) & t->merge_slots_mask;
            bool inserted = false;
            for (uint32_t probe = 0; probe < mslots; ++probe) {
                const uint64_t v = t->merge_vals[idx];
                if (v == 0) {
                    t->merge_keys[idx] = key;
                    // low 20 bits: rank+1; high bits: merged token id
                    t->merge_vals[idx] =
                        (static_cast<uint64_t>(static_cast<uint32_t>(merged)) << 20) |
                        (rank + 1);
                    inserted = true;
                    break;
                }
                if (t->merge_keys[idx] == key) break; // duplicate pair
                idx = (idx + 1) & t->merge_slots_mask;
            }
            if (!inserted) { if (err) *err = MMX_E_INVALID;
                return MMX_E_INVALID; }
        }

        *out = t.release();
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

void mmx_tokenizer_v07_destroy(mmx_tokenizer_v07* tok) { delete tok; }

int mmx_tokenizer_v07_encode(const mmx_tokenizer_v07* tok,
                             const char* data, size_t len,
                             int32_t* ids, size_t cap, size_t* n_out,
                             uint32_t flags) {
    if (n_out) *n_out = 0;
    if (!tok || !n_out || (len > 0 && !data)) return MMX_E_INVALID;
    if (flags & ~static_cast<uint32_t>(MMX_TOK_V07_PARSE_SPECIAL)) return MMX_E_INVALID;
    if (len > kMaxEncodeBytes) return MMX_E_RANGE;
    if (len == 0) return MMX_OK;
    const bool parse_special = (flags & MMX_TOK_V07_PARSE_SPECIAL) != 0;
    try {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(data);
        std::vector<Cp> cps;
        cps.reserve(len);
        size_t i = 0;
        while (i < len) {
            uint32_t cp = 0;
            size_t clen = 0;
            if (utf8_decode_one(src, len, i, &cp, &clen)) {
                uint8_t cls = mmx::uni_v07::classify(cp);
                // U+0085/U+2028 etc. classified as WS; CR/LF carry flags.
                cps.push_back({cp, static_cast<uint32_t>(i),
                               static_cast<uint32_t>(clen), cls});
                i += clen;
            } else {
                cps.push_back({0x200000u + src[i], static_cast<uint32_t>(i), 1, 0});
                i += 1;
            }
        }

        std::vector<int32_t> out_ids;
        out_ids.reserve(len + 16);

        auto emit_span = [&](uint32_t bstart, uint32_t bend) {
            if (bstart >= bend) return;
            const size_t nbytes = bend - bstart;
            std::vector<uint32_t> syms;
            syms.reserve(nbytes);
            for (size_t k = bstart; k < bend; ++k) syms.push_back(tok->base_id[src[k]]);
            while (syms.size() >= 2) {
                uint32_t best_rank = std::numeric_limits<uint32_t>::max();
                uint32_t best_i = 0;
                uint64_t best_val = 0;
                for (size_t k = 0; k + 1 < syms.size(); ++k) {
                    const uint64_t v = tok->merge_lookup(syms[k], syms[k + 1]);
                    if (v == 0) continue;
                    const uint32_t r = static_cast<uint32_t>(v & 0xFFFFFu) - 1;
                    if (r < best_rank) {
                        best_rank = r;
                        best_i = static_cast<uint32_t>(k);
                        best_val = v;
                    }
                }
                if (best_val == 0) break;
                const uint32_t a = syms[best_i], b = syms[best_i + 1];
                const uint32_t merged = static_cast<uint32_t>(best_val >> 20);
                std::vector<uint32_t> next;
                next.reserve(syms.size());
                for (size_t k = 0; k < syms.size();) {
                    if (k + 1 < syms.size() && syms[k] == a && syms[k + 1] == b) {
                        next.push_back(merged);
                        k += 2;
                    } else {
                        next.push_back(syms[k]);
                        k += 1;
                    }
                }
                syms.swap(next);
            }
            for (uint32_t id : syms) out_ids.push_back(static_cast<int32_t>(id));
        };

        auto match_special = [&](size_t cpi, uint32_t* out_len) -> int32_t {
            if (cpi >= cps.size()) return -1;
            const uint32_t off = cps[cpi].off;
            const size_t total = len;
            for (const auto& sp : tok->specials) {
                if (sp.off + sp.len > tok->arena.size()) continue;
                if (static_cast<size_t>(off) + sp.len > total) continue;
                if (std::memcmp(src + off, tok->arena.data() + sp.off, sp.len) == 0) {
                    // Count cps covering exactly sp.len bytes; all specials are
                    // ASCII, so a match must end on a cp boundary.
                    size_t k = cpi + 1;
                    while (k < cps.size() && cps[k].off < off + sp.len) ++k;
                    const bool boundary = (k == cps.size())
                                              ? (static_cast<size_t>(off) + sp.len == total)
                                              : (cps[k].off == off + sp.len);
                    if (boundary && k > cpi) {
                        *out_len = static_cast<uint32_t>(k - cpi);
                        return sp.id;
                    }
                }
            }
            return -1;
        };

        auto pretokenize_range = [&](size_t s, size_t e) {
            auto is_lm = [&](size_t k) {
                return (cps[k].cls & (mmx::uni_v07::kL | mmx::uni_v07::kM)) != 0;
            };
            auto is_n = [&](size_t k) { return (cps[k].cls & mmx::uni_v07::kN) != 0; };
            auto is_ws = [&](size_t k) { return (cps[k].cls & mmx::uni_v07::kWS) != 0; };
            auto is_crlf = [&](size_t k) {
                return (cps[k].cls & (mmx::uni_v07::kCR | mmx::uni_v07::kLF)) != 0;
            };
            auto is_punct = [&](size_t k) {
                const uint8_t c = cps[k].cls;
                return (c & (mmx::uni_v07::kWS | mmx::uni_v07::kL |
                             mmx::uni_v07::kM | mmx::uni_v07::kN)) == 0;
            };
            size_t i = s;
            while (i < e) {
                // Rule 1: contractions (?i:'s|'t|'re|'ve|'m|'ll|'d).
                if (cps[i].cp == '\'') {
                    static const char* kPat[] = {"s", "t", "re", "ve", "m", "ll", "d"};
                    static const uint32_t kPatLen[] = {1, 1, 2, 2, 1, 2, 1};
                    bool matched = false;
                    for (int p = 0; p < 7 && !matched; ++p) {
                        const size_t plen = kPatLen[p];
                        if (i + 1 + plen > e) continue;
                        bool ok = true;
                        for (size_t k = 0; k < plen; ++k) {
                            uint32_t c = cps[i + 1 + k].cp;
                            if (c >= 'A' && c <= 'Z') c += 32;
                            if (c != static_cast<uint32_t>(kPat[p][k])) { ok = false; break; }
                        }
                        if (ok) {
                            const size_t j = i + 1 + plen;
                            emit_span(cps[i].off, cps[j - 1].off + cps[j - 1].blen);
                            i = j;
                            matched = true;
                        }
                    }
                    if (matched) continue;
                }
                // Rule 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
                if (is_lm(i)) {
                    size_t j = i + 1;
                    while (j < e && is_lm(j)) ++j;
                    emit_span(cps[i].off, cps[j - 1].off + cps[j - 1].blen);
                    i = j;
                    continue;
                }
                {
                    const uint8_t c0 = cps[i].cls;
                    const bool prefix_ok = (c0 & (mmx::uni_v07::kCR |
                                                  mmx::uni_v07::kLF |
                                                  mmx::uni_v07::kL |
                                                  mmx::uni_v07::kN)) == 0;
                    if (prefix_ok && i + 1 < e && is_lm(i + 1)) {
                        size_t j = i + 2;
                        while (j < e && is_lm(j)) ++j;
                        emit_span(cps[i].off, cps[j - 1].off + cps[j - 1].blen);
                        i = j;
                        continue;
                    }
                }
                // Rule 3: \p{N} single
                if (is_n(i)) {
                    emit_span(cps[i].off, cps[i].off + cps[i].blen);
                    i += 1;
                    continue;
                }
                // Rule 4: " ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
                {
                    size_t start = i;
                    size_t run = i;
                    if (cps[i].cp == ' ' && i + 1 < e && is_punct(i + 1)) {
                        run = i + 1;
                    } else if (is_punct(i)) {
                        run = i;
                    } else {
                        run = e; // no match
                    }
                    if (run < e) {
                        size_t j = run + 1;
                        while (j < e && is_punct(j)) ++j;
                        while (j < e && is_crlf(j)) ++j;
                        (void)start;
                        emit_span(cps[i].off, cps[j - 1].off + cps[j - 1].blen);
                        i = j;
                        continue;
                    }
                }
                // Rule 5: \s*[\r\n]+
                if (is_ws(i)) {
                    size_t j = i + 1;
                    while (j < e && is_ws(j)) ++j;
                    size_t last_nl = j;
                    for (size_t k = j; k-- > i;) {
                        if (is_crlf(k)) { last_nl = k; break; }
                    }
                    if (last_nl < j) {
                        const size_t end = last_nl + 1;
                        emit_span(cps[i].off, cps[end - 1].off + cps[end - 1].blen);
                        i = end;
                        continue;
                    }
                    // Rule 6: \s+(?!\S)
                    size_t take = j - i;
                    if (j < e) {
                        if (take >= 2) take = take - 1;
                        else take = 0;
                    }
                    if (take > 0) {
                        const size_t end = i + take;
                        emit_span(cps[i].off, cps[end - 1].off + cps[end - 1].blen);
                        i = end;
                        continue;
                    }
                    // Rule 7: \s+
                    emit_span(cps[i].off, cps[j - 1].off + cps[j - 1].blen);
                    i = j;
                    continue;
                }
                // Fallback: single codepoint (should be unreachable).
                emit_span(cps[i].off, cps[i].off + cps[i].blen);
                i += 1;
            }
        };

        size_t seg_start = 0;
        size_t ci = 0;
        while (ci < cps.size()) {
            uint32_t adv = 0;
            const int32_t sid = parse_special ? match_special(ci, &adv) : -1;
            if (sid >= 0) {
                if (ci > seg_start) pretokenize_range(seg_start, ci);
                out_ids.push_back(sid);
                ci += adv;
                seg_start = ci;
            } else {
                ci += 1;
            }
        }
        if (seg_start < cps.size()) pretokenize_range(seg_start, cps.size());

        *n_out = out_ids.size();
        if (out_ids.size() > cap || (out_ids.size() > 0 && !ids)) return MMX_E_RANGE;
        if (!out_ids.empty()) std::memcpy(ids, out_ids.data(), out_ids.size() * sizeof(int32_t));
        return MMX_OK;
    } catch (const std::bad_alloc&) {
        return MMX_E_BUDGET;
    } catch (...) {
        return MMX_E_TOKENIZER;
    }
}

int mmx_tokenizer_v07_decode(const mmx_tokenizer_v07* tok,
                             const int32_t* ids, size_t n,
                             char* out, size_t cap, size_t* n_out,
                             uint32_t flags) {
    if (n_out) *n_out = 0;
    if (!tok || !n_out || (n > 0 && !ids)) return MMX_E_INVALID;
    if (flags & ~(static_cast<uint32_t>(MMX_TOK_V07_DECODE_RAW) |
                  static_cast<uint32_t>(MMX_TOK_V07_DECODE_INCLUDE_SPECIAL))) {
        return MMX_E_INVALID;
    }
    const bool raw_flag = (flags & MMX_TOK_V07_DECODE_RAW) != 0;
    const bool include_special =
        (flags & MMX_TOK_V07_DECODE_INCLUDE_SPECIAL) != 0;
    try {
        std::vector<uint8_t> raw;
        raw.reserve(n * 4 + 8);
        for (size_t k = 0; k < n; ++k) {
            const int32_t id = ids[k];
            if (id < 0 || static_cast<uint32_t>(id) >= tok->vocab_size) {
                return MMX_E_RANGE;
            }
            const uint32_t uid = static_cast<uint32_t>(id);
            const uint8_t ty = tok->types[uid];
            const uint32_t a = tok->offsets[uid], b = tok->offsets[uid + 1];
            if (ty == 1) {
                const uint8_t* s = tok->arena.data() + a;
                const size_t slen = b - a;
                size_t p = 0;
                while (p < slen) {
                    uint32_t cp = 0;
                    size_t clen = 0;
                    if (!utf8_decode_one(s, slen, p, &cp, &clen)) {
                        return MMX_E_TOKENIZER;
                    }
                    if (cp >= tok->byte_of_cp.size() || tok->byte_of_cp[cp] < 0) {
                        return MMX_E_TOKENIZER;
                    }
                    raw.push_back(static_cast<uint8_t>(tok->byte_of_cp[cp]));
                    p += clen;
                }
            } else {
                if (include_special) {
                    raw.insert(raw.end(), tok->arena.begin() + a, tok->arena.begin() + b);
                }
            }
        }
        std::vector<uint8_t> out_bytes;
        if (raw_flag) {
            out_bytes = std::move(raw);
        } else {
            out_bytes.reserve(raw.size() + 8);
            size_t p = 0;
            while (p < raw.size()) {
                const uint8_t b0 = raw[p];
                size_t need = 0;
                if (b0 < 0x80) need = 1;
                else if (b0 >= 0xC2 && b0 <= 0xDF) need = 2;
                else if (b0 >= 0xE0 && b0 <= 0xEF) need = 3;
                else if (b0 >= 0xF0 && b0 <= 0xF4) need = 4;
                if (need == 0) {
                    out_bytes.push_back(0xEF); out_bytes.push_back(0xBF);
                    out_bytes.push_back(0xBD);
                    p += 1;
                    continue;
                }
                if (p + need > raw.size()) {
                    // Incomplete trailing codepoint: withhold until more tokens.
                    break;
                }
                uint32_t cp = 0;
                size_t clen = 0;
                if (!utf8_decode_one(raw.data(), raw.size(), p, &cp, &clen)) {
                    out_bytes.push_back(0xEF); out_bytes.push_back(0xBF);
                    out_bytes.push_back(0xBD);
                    p += 1;
                    continue;
                }
                out_bytes.insert(out_bytes.end(), raw.begin() + p, raw.begin() + p + clen);
                p += clen;
            }
        }
        *n_out = out_bytes.size();
        if (out_bytes.size() > cap || (out_bytes.size() > 0 && !out)) return MMX_E_RANGE;
        if (!out_bytes.empty()) {
            std::memcpy(out, out_bytes.data(), out_bytes.size());
        }
        return MMX_OK;
    } catch (const std::bad_alloc&) {
        return MMX_E_BUDGET;
    } catch (...) {
        return MMX_E_TOKENIZER;
    }
}

int mmx_tokenizer_v07_token_text(const mmx_tokenizer_v07* tok, int32_t id,
                                 const char** data, size_t* len) {
    if (!tok || !data || !len) return MMX_E_INVALID;
    *data = nullptr;
    *len = 0;
    if (id < 0 || static_cast<uint32_t>(id) >= tok->vocab_size) return MMX_E_RANGE;
    const uint32_t uid = static_cast<uint32_t>(id);
    const uint32_t a = tok->offsets[uid], b = tok->offsets[uid + 1];
    *data = reinterpret_cast<const char*>(tok->arena.data() + a);
    *len = b - a;
    return MMX_OK;
}

int mmx_tokenizer_v07_token_type(const mmx_tokenizer_v07* tok, int32_t id,
                                 int32_t* type_out) {
    if (!tok || !type_out) return MMX_E_INVALID;
    if (id < 0 || static_cast<uint32_t>(id) >= tok->vocab_size) return MMX_E_RANGE;
    *type_out = static_cast<int32_t>(tok->types[static_cast<uint32_t>(id)]);
    return MMX_OK;
}

int mmx_tokenizer_v07_is_special(const mmx_tokenizer_v07* tok, int32_t id) {
    if (!tok || id < 0 || static_cast<uint32_t>(id) >= tok->vocab_size) return 0;
    const uint8_t ty = tok->types[static_cast<uint32_t>(id)];
    return (ty == 3 || ty == 4) ? 1 : 0;
}

int32_t mmx_tokenizer_v07_eos_id(const mmx_tokenizer_v07* tok) {
    return tok ? tok->eos_id : -1;
}
int32_t mmx_tokenizer_v07_pad_id(const mmx_tokenizer_v07* tok) {
    return tok ? tok->pad_id : -1;
}
uint32_t mmx_tokenizer_v07_vocab_size(const mmx_tokenizer_v07* tok) {
    return tok ? tok->vocab_size : 0;
}

int mmx_tokenizer_v07_info_get(const mmx_tokenizer_v07* tok,
                               mmx_tokenizer_v07_info* info) {
    if (!tok || !info) return MMX_E_INVALID;
    info->vocab_size = tok->vocab_size;
    info->merge_count = tok->merge_count;
    info->special_count = static_cast<uint32_t>(tok->specials.size());
    info->resident_bytes = tok->accounted;
    info->eos_id = tok->eos_id;
    info->pad_id = tok->pad_id;
    info->unicode_version = tok->unicode_version;
    return MMX_OK;
}

} // extern "C"
