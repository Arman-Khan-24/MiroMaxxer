// MicroMaxxer v0.8 KV-cache backends: lifecycle, exact/INT8/INT4 attention,
// quantized append, transaction dispatch. Shared cross-layer ops live in
// kv_codec.cpp. Every allocation is reserved against MemoryBudget.
#include "kv_cache_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <new>

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define MMX_KV_HAS_AVX2 1
#include <immintrin.h>
#define MMX_KV_AVX2 __attribute__((target("avx2,no-fma")))
#else
#define MMX_KV_HAS_AVX2 0
#endif

extern "C" int mmx_kernel_avx2_selected_v05();

namespace mmx {
namespace kv {

namespace {

inline float dot_exact(const float* a, const float* b, uint64_t n) {
    double s = 0.0;
    for (uint64_t i = 0; i < n; ++i) s += double(a[i]) * double(b[i]);
    return float(s);
}

float dot_q_i8_scalar(const float* q, const int8_t* x, uint64_t n) {
    float s = 0.0f;
    for (uint64_t i = 0; i < n; ++i) s += q[i] * float(x[i]);
    return s;
}

void axpy_i8_scalar(float* acc, const int8_t* x, float coef, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) acc[i] += coef * float(x[i]);
}

#if MMX_KV_HAS_AVX2
MMX_KV_AVX2 float dot_q_i8_avx2(const float* q, const int8_t* x, uint64_t n) {
    __m256 acc = _mm256_setzero_ps();
    for (uint64_t d = 0; d + 8 <= n; d += 8) {
        __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(x + d));
        __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
        __m256 qv = _mm256_loadu_ps(q + d);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(qv, f));
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

MMX_KV_AVX2 void axpy_i8_avx2(float* acc, const int8_t* x, float coef, uint64_t n) {
    const __m256 cv = _mm256_set1_ps(coef);
    for (uint64_t d = 0; d + 8 <= n; d += 8) {
        __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(x + d));
        __m256 f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
        __m256 a = _mm256_loadu_ps(acc + d);
        a = _mm256_add_ps(a, _mm256_mul_ps(cv, f));
        _mm256_storeu_ps(acc + d, a);
    }
}
#endif

inline bool use_avx2() {
    return mmx_kernel_avx2_selected_v05() != 0;
}

inline float dot_q_i8(const float* q, const int8_t* x, uint64_t n) {
#if MMX_KV_HAS_AVX2
    if (use_avx2()) return dot_q_i8_avx2(q, x, n);
#endif
    return dot_q_i8_scalar(q, x, n);
}

inline void axpy_i8(float* acc, const int8_t* x, float coef, uint64_t n) {
#if MMX_KV_HAS_AVX2
    if (use_avx2()) { axpy_i8_avx2(acc, x, coef, n); return; }
#endif
    axpy_i8_scalar(acc, x, coef, n);
}

inline int unpack_i4(uint8_t packed, uint64_t d) {
    const uint8_t nib = (d & 1) ? uint8_t(packed >> 4) : uint8_t(packed & 0x0F);
    return nib >= 8 ? int(nib) - 16 : int(nib);
}

inline int8_t quant_i4(float x, float scale) {
    if (scale == 0.0f) return 0;
    long q = std::lrintf(x / scale);
    if (q < -7) q = -7;
    if (q > 7) q = 7;
    return static_cast<int8_t>(q);
}

inline int8_t quant_i8(float x, float scale) {
    if (scale == 0.0f) return 0;
    long q = std::lrintf(x / scale);
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    return static_cast<int8_t>(q);
}

void quantize_int8_layer(const float* k, const float* v, uint64_t layer,
                         uint64_t pos, uint64_t capacity, int8_t* kq8,
                         int8_t* vq8, float* kscale, float* vscale) {
    for (int role = 0; role < 2; ++role) {
        const float* src = role == 0 ? k : v;
        int8_t* dst = (role == 0 ? kq8 : vq8) + (layer * capacity + pos) * kW;
        float* sc = (role == 0 ? kscale : vscale) + (layer * capacity + pos) * 2;
        for (uint64_t h = 0; h < kHeads; ++h) {
            const float* row = src + h * kD;
            float mx = 0.0f;
            for (uint64_t d = 0; d < kD; ++d) mx = std::max(mx, std::fabs(row[d]));
            const float scale = mx > 0.0f ? mx / 127.0f : 0.0f;
            sc[h] = scale;
            for (uint64_t d = 0; d < kD; ++d) {
                dst[h * kD + d] = quant_i8(row[d], scale);
            }
        }
    }
}

void quantize_int4_layer(const float* k, const float* v, uint64_t layer,
                         uint64_t pos, uint64_t capacity, uint32_t gsize,
                         uint64_t groups, uint8_t* kq4, uint8_t* vq4,
                         float* kscale, float* vscale) {
    const uint64_t scale_stride = 2 * groups;
    for (int role = 0; role < 2; ++role) {
        const float* src = role == 0 ? k : v;
        uint8_t* dst = (role == 0 ? kq4 : vq4) + (layer * capacity + pos) * (kW / 2);
        float* sc = (role == 0 ? kscale : vscale) + (layer * capacity + pos) * scale_stride;
        for (uint64_t h = 0; h < kHeads; ++h) {
            for (uint64_t g = 0; g < groups; ++g) {
                const uint64_t d0 = h * kD + g * gsize;
                float mx = 0.0f;
                for (uint64_t d = 0; d < gsize; ++d) {
                    mx = std::max(mx, std::fabs(src[d0 + d]));
                }
                const float scale = mx > 0.0f ? mx / 7.0f : 0.0f;
                sc[h * groups + g] = scale;
                for (uint64_t d = 0; d < gsize; d += 2) {
                    const int8_t q0 = quant_i4(src[d0 + d], scale);
                    const int8_t q1 = quant_i4(src[d0 + d + 1], scale);
                    dst[(d0 + d) / 2] = uint8_t((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
    }
}

void exact_attention(mmx_kv_cache* c, uint32_t layer, const float* q_rope,
                     uint64_t past, const float* local_k, const float* local_v,
                     uint64_t P, float* context_out, const int32_t* cancel) {
    const uint64_t cap = c->capacity;
    const float* kbase = c->kf + layer * cap * kW;
    const float* vbase = c->vf + layer * cap * kW;
    float* scratch = c->scores;
    for (uint64_t i = 0; i < P; ++i) {
        for (uint64_t h = 0; h < kQHeads; ++h) {
            if (cancel_requested(cancel)) return;
            const uint64_t valid = past + i + 1;
            const uint64_t kh = h / 4;
            const float* q = q_rope + i * kHidden + h * kD;
            float maximum = -std::numeric_limits<float>::infinity();
            for (uint64_t j = 0; j < valid; ++j) {
                if ((j & 255) == 0 && cancel_requested(cancel)) return;
                const float* krow = j < past
                    ? kbase + j * kW + kh * kD
                    : local_k + (j - past) * kW + kh * kD;
                double dot = 0.0;
                for (uint64_t d = 0; d < kD; ++d) {
                    dot += double(q[d]) * double(krow[d]);
                }
                scratch[j] = float(dot) * kAttnScale;
                maximum = std::max(maximum, scratch[j]);
            }
            double denominator = 0.0;
            for (uint64_t j = 0; j < valid; ++j) {
                scratch[j] = std::exp(scratch[j] - maximum);
                denominator += scratch[j];
            }
            const float inv = 1.0f / float(denominator);
            for (uint64_t j = 0; j < valid; ++j) scratch[j] *= inv;
            for (uint64_t d = 0; d < kD; ++d) {
                double acc = 0.0;
                for (uint64_t j = 0; j < valid; ++j) {
                    const float* vrow = j < past
                        ? vbase + j * kW + kh * kD
                        : local_v + (j - past) * kW + kh * kD;
                    acc += double(scratch[j]) * double(vrow[d]);
                }
                context_out[i * kHidden + h * kD + d] = float(acc);
            }
        }
    }
}

void int8_attention(mmx_kv_cache* c, uint32_t layer, const float* q_rope,
                    uint64_t past, const float* local_k, const float* local_v,
                    uint64_t P, float* context_out, const int32_t* cancel) {
    const uint64_t cap = c->capacity;
    const int8_t* kbase = c->kq8 + layer * cap * kW;
    const int8_t* vbase = c->vq8 + layer * cap * kW;
    const float* ksc = c->kscale + layer * cap * 2;
    const float* vsc = c->vscale + layer * cap * 2;
    float* scratch = c->scores;
    for (uint64_t i = 0; i < P; ++i) {
        for (uint64_t h = 0; h < kQHeads; ++h) {
            if (cancel_requested(cancel)) return;
            const uint64_t valid = past + i + 1;
            const uint64_t kh = h / 4;
            const float* q = q_rope + i * kHidden + h * kD;
            float maximum = -std::numeric_limits<float>::infinity();
            for (uint64_t j = 0; j < past; ++j) {
                if ((j & 255) == 0 && cancel_requested(cancel)) return;
                const float dot = dot_q_i8(q, kbase + j * kW + kh * kD, kD) *
                                  ksc[j * 2 + kh];
                scratch[j] = dot * kAttnScale;
                maximum = std::max(maximum, scratch[j]);
            }
            for (uint64_t j = 0; j < i + 1; ++j) {
                double dot = 0.0;
                const float* krow = local_k + j * kW + kh * kD;
                for (uint64_t d = 0; d < kD; ++d) dot += double(q[d]) * double(krow[d]);
                scratch[past + j] = float(dot) * kAttnScale;
                maximum = std::max(maximum, scratch[past + j]);
            }
            double denominator = 0.0;
            for (uint64_t j = 0; j < valid; ++j) {
                scratch[j] = std::exp(scratch[j] - maximum);
                denominator += scratch[j];
            }
            const float inv = 1.0f / float(denominator);
            for (uint64_t j = 0; j < valid; ++j) scratch[j] *= inv;
            float acc[256];
            std::memset(acc, 0, sizeof(acc));
            for (uint64_t j = 0; j < past; ++j) {
                const float prob = scratch[j];
                if (prob == 0.0f) continue;
                axpy_i8(acc, vbase + j * kW + kh * kD, prob * vsc[j * 2 + kh], kD);
            }
            double outd[256];
            for (uint64_t d = 0; d < kD; ++d) outd[d] = double(acc[d]);
            for (uint64_t j = 0; j < i + 1; ++j) {
                const double prob = double(scratch[past + j]);
                const float* vrow = local_v + j * kW + kh * kD;
                for (uint64_t d = 0; d < kD; ++d) outd[d] += prob * double(vrow[d]);
            }
            float* dst = context_out + i * kHidden + h * kD;
            for (uint64_t d = 0; d < kD; ++d) dst[d] = float(outd[d]);
        }
    }
}

void int4_attention(mmx_kv_cache* c, uint32_t layer, const float* q_rope,
                    uint64_t past, const float* local_k, const float* local_v,
                    uint64_t P, float* context_out, const int32_t* cancel) {
    const uint64_t cap = c->capacity;
    const uint64_t groups = c->int4_groups_per_head;
    const uint64_t gsize = kD / groups;
    const uint64_t scale_stride = 2 * groups;
    const uint8_t* kbase = c->kq4 + layer * cap * (kW / 2);
    const uint8_t* vbase = c->vq4 + layer * cap * (kW / 2);
    const float* ksc = c->kscale + layer * cap * scale_stride;
    const float* vsc = c->vscale + layer * cap * scale_stride;
    float* scratch = c->scores;
    for (uint64_t i = 0; i < P; ++i) {
        for (uint64_t h = 0; h < kQHeads; ++h) {
            if (cancel_requested(cancel)) return;
            const uint64_t valid = past + i + 1;
            const uint64_t kh = h / 4;
            const float* q = q_rope + i * kHidden + h * kD;
            float maximum = -std::numeric_limits<float>::infinity();
            for (uint64_t j = 0; j < past; ++j) {
                if ((j & 255) == 0 && cancel_requested(cancel)) return;
                const uint8_t* krow = kbase + j * (kW / 2) + kh * (kD / 2);
                const float* sc = ksc + j * scale_stride + kh * groups;
                double dot = 0.0;
                for (uint64_t g = 0; g < groups; ++g) {
                    double gd = 0.0;
                    const uint64_t d0 = g * gsize;
                    for (uint64_t d = 0; d < gsize; ++d) {
                        const uint64_t idx = d0 + d;
                        gd += double(q[idx]) * double(unpack_i4(krow[idx / 2], idx));
                    }
                    dot += gd * double(sc[g]);
                }
                scratch[j] = float(dot) * kAttnScale;
                maximum = std::max(maximum, scratch[j]);
            }
            for (uint64_t j = 0; j < i + 1; ++j) {
                double dot = 0.0;
                const float* krow = local_k + j * kW + kh * kD;
                for (uint64_t d = 0; d < kD; ++d) dot += double(q[d]) * double(krow[d]);
                scratch[past + j] = float(dot) * kAttnScale;
                maximum = std::max(maximum, scratch[past + j]);
            }
            double denominator = 0.0;
            for (uint64_t j = 0; j < valid; ++j) {
                scratch[j] = std::exp(scratch[j] - maximum);
                denominator += scratch[j];
            }
            const float inv = 1.0f / float(denominator);
            for (uint64_t j = 0; j < valid; ++j) scratch[j] *= inv;
            double outd[256];
            for (uint64_t d = 0; d < kD; ++d) outd[d] = 0.0;
            for (uint64_t j = 0; j < past; ++j) {
                const double prob = double(scratch[j]);
                if (prob == 0.0) continue;
                const uint8_t* vrow = vbase + j * (kW / 2) + kh * (kD / 2);
                const float* sc = vsc + j * scale_stride + kh * groups;
                for (uint64_t g = 0; g < groups; ++g) {
                    const double ws = prob * double(sc[g]);
                    const uint64_t d0 = g * gsize;
                    for (uint64_t d = 0; d < gsize; ++d) {
                        const uint64_t idx = d0 + d;
                        outd[idx] += ws * double(unpack_i4(vrow[idx / 2], idx));
                    }
                }
            }
            for (uint64_t j = 0; j < i + 1; ++j) {
                const double prob = double(scratch[past + j]);
                const float* vrow = local_v + j * kW + kh * kD;
                for (uint64_t d = 0; d < kD; ++d) outd[d] += prob * double(vrow[d]);
            }
            float* dst = context_out + i * kHidden + h * kD;
            for (uint64_t d = 0; d < kD; ++d) dst[d] = float(outd[d]);
        }
    }
}

void free_buffers(mmx_kv_cache* c) {
    delete[] c->data; c->data = nullptr;
    delete[] c->scratch; c->scratch = nullptr;
    delete[] c->win_pos; c->win_pos = nullptr;
    delete[] c->undo_pos; c->undo_pos = nullptr;
    delete[] c->undo_saved; c->undo_saved = nullptr;
    c->codec = Codec{};
}

} // namespace

bool int8_use_avx2() {
    return use_avx2();
}

float int8_key_dot_scalar(const float* q, const int8_t* x, uint64_t n) {
    return dot_q_i8_scalar(q, x, n);
}

float int8_key_dot_avx2(const float* q, const int8_t* x, uint64_t n) {
#if MMX_KV_HAS_AVX2
    return dot_q_i8_avx2(q, x, n);
#else
    return dot_q_i8_scalar(q, x, n);
#endif
}

int append_impl(mmx_kv_cache* cache, uint64_t past, uint64_t n_positions,
                const float* const* k_layers, const float* const* v_layers,
                const int32_t* cancel) {
    if (!cache || !k_layers || !v_layers || n_positions == 0) return MMX_E_INVALID;
    for (uint64_t l = 0; l < kLayers; ++l) {
        if (!k_layers[l] || !v_layers[l]) return MMX_E_INVALID;
    }
    if (past != cache->length) return MMX_E_STATE;
    if (n_positions > cache->capacity - cache->length) return MMX_E_RANGE;
    if (cache->cfg.kind == MMX_KV_KIND_SHARED) {
        return shared_append(cache, past, n_positions, k_layers, v_layers, cancel);
    }
    const uint64_t t0 = now_ns();
    for (uint64_t i = 0; i < n_positions; ++i) {
        if (cancel_requested(cancel)) return MMX_E_CANCELLED;
        const uint64_t pos = past + i;
        for (uint64_t l = 0; l < kLayers; ++l) {
            const float* k = k_layers[l] + i * kW;
            const float* v = v_layers[l] + i * kW;
            if (cache->cfg.kind == MMX_KV_KIND_EXACT) {
                std::memcpy(cache->kf + (l * cache->capacity + pos) * kW, k, kW * 4);
                std::memcpy(cache->vf + (l * cache->capacity + pos) * kW, v, kW * 4);
            } else if (cache->cfg.kind == MMX_KV_KIND_INT8) {
                quantize_int8_layer(k, v, l, pos, cache->capacity, cache->kq8,
                                    cache->vq8, cache->kscale, cache->vscale);
            } else if (cache->cfg.kind == MMX_KV_KIND_INT4) {
                const uint64_t groups = cache->int4_groups_per_head;
                const uint32_t gsize = uint32_t(kD / groups);
                quantize_int4_layer(k, v, l, pos, cache->capacity, gsize, groups,
                                    cache->kq4, cache->vq4, cache->kscale,
                                    cache->vscale);
            }
        }
    }
    cache->length = past + n_positions;
    ++cache->append_count;
    cache->quantize_ns += now_ns() - t0;
    cache->encode_ops += n_positions * kLayers * 2 * kW * 4;
    return MMX_OK;
}

int shared_append(mmx_kv_cache* cache, uint64_t past, uint64_t n_positions,
                  const float* const* k_layers, const float* const* v_layers,
                  const int32_t* cancel);

} // namespace kv
} // namespace mmx

extern "C" {

int mmx_kv_cache_create(void* budget_ptr, const mmx_kv_config* cfg_in,
                        uint64_t capacity, mmx_kv_cache** out, int* err) {
    if (err) *err = MMX_E_INVALID;
    if (out) *out = nullptr;
    if (!budget_ptr || !out || capacity == 0 || capacity > 262144) {
        return MMX_E_INVALID;
    }
    mmx_kv_config cfg = cfg_in ? *cfg_in : mmx_kv_config{};
    if (cfg.flags != 0 || cfg.kind > MMX_KV_KIND_SHARED) return MMX_E_INVALID;
    if (cfg.kind == MMX_KV_KIND_INT4) {
        if (cfg.int4_group == 0) cfg.int4_group = 32;
        if (cfg.int4_group != 32 && cfg.int4_group != 256) return MMX_E_INVALID;
    } else {
        cfg.int4_group = 32;
    }
    if (cfg.kind == MMX_KV_KIND_SHARED) {
        if (cfg.recent_window == 0) cfg.recent_window = MMX_KV_CFG_WINDOW;
        if (cfg.sinks == 0) cfg.sinks = MMX_KV_CFG_SINKS;
        if (!cfg.codec_path || !*cfg.codec_path) return MMX_E_INVALID;
        if (cfg.recent_window > 4096 || cfg.sinks > 4096) return MMX_E_INVALID;
    }
    auto* budget = static_cast<mmx::MemoryBudget*>(budget_ptr);
    struct Deleter {
        void operator()(mmx_kv_cache* p) const { mmx_kv_cache_destroy(p); }
    };
    std::unique_ptr<mmx_kv_cache, Deleter> guard(new (std::nothrow) mmx_kv_cache());
    if (!guard) { if (err) *err = MMX_E_BUDGET; return MMX_E_BUDGET; }
    mmx_kv_cache* c = guard.get();
    c->budget = budget;
    c->cfg = cfg;
    c->capacity = capacity;

    uint64_t data_alloc = 0;
    auto add_data = [&](uint64_t bytes) { data_alloc += mmx::kv::align64(bytes); };

    uint64_t m = 0, groups = 1;
    if (cfg.kind == MMX_KV_KIND_SHARED) {
        int lrc = MMX_E_IO;
        try {
            mmx::kv::codec_load(cfg.codec_path, &c->codec, &lrc);
        } catch (const std::bad_alloc&) {
            lrc = MMX_E_BUDGET;
        }
        if (lrc != MMX_OK) {
            if (err) *err = lrc;
            return lrc;
        }
        m = c->codec.m;
        c->m_vars = uint32_t(m);
        c->levels = c->codec.levels;
        c->top = c->codec.levels - 1;
        c->window = cfg.recent_window;
        c->sinks = cfg.sinks;
        c->codec_bytes = c->codec.bytes;
        if (m == 0 || (m & 1) || c->levels < 2 || c->levels > 16) return MMX_E_INVALID;
        add_data(capacity * (m / 2));
        add_data(c->window * mmx::kv::kLayers * mmx::kv::kW * 4);
        add_data(c->window * mmx::kv::kLayers * mmx::kv::kW * 4);
        add_data(c->sinks * mmx::kv::kLayers * mmx::kv::kW * 4);
        add_data(c->sinks * mmx::kv::kLayers * mmx::kv::kW * 4);
        add_data(c->window * mmx::kv::kLayers * mmx::kv::kW * 4);
        add_data(c->window * mmx::kv::kLayers * mmx::kv::kW * 4);
    } else if (cfg.kind == MMX_KV_KIND_EXACT) {
        const uint64_t elems = mmx::kv::kLayers * capacity * mmx::kv::kW;
        add_data(elems * sizeof(float));
        add_data(elems * sizeof(float));
    } else if (cfg.kind == MMX_KV_KIND_INT8) {
        const uint64_t elems = mmx::kv::kLayers * capacity * mmx::kv::kW;
        add_data(elems);
        add_data(elems);
        add_data(mmx::kv::kLayers * capacity * 2 * sizeof(float));
        add_data(mmx::kv::kLayers * capacity * 2 * sizeof(float));
    } else {
        groups = 256 / cfg.int4_group;
        c->int4_groups_per_head = uint32_t(groups);
        const uint64_t packed = mmx::kv::kLayers * capacity * (mmx::kv::kW / 2);
        add_data(packed);
        add_data(packed);
        const uint64_t scales = mmx::kv::kLayers * capacity * 2 * groups * sizeof(float);
        add_data(scales);
        add_data(scales);
    }

    // Metadata: cache struct + codec + per-slot bookkeeping.
    uint64_t meta_alloc = sizeof(mmx_kv_cache) + c->codec_bytes;
    if (cfg.kind == MMX_KV_KIND_SHARED) {
        meta_alloc += c->window * (sizeof(int64_t) + sizeof(int64_t) + sizeof(uint8_t));
    }
    uint64_t scratch_alloc = mmx::kv::align64(capacity * sizeof(float));
    if (cfg.kind == MMX_KV_KIND_SHARED) {
        scratch_alloc += mmx::kv::align64(m * sizeof(float));      // enc_h
        scratch_alloc += mmx::kv::align64(1024 * sizeof(float));   // enc_y
        scratch_alloc += mmx::kv::align64(m * sizeof(double));     // attn_g
        scratch_alloc += mmx::kv::align64(m * sizeof(double));     // attn_zbar
    }

    int rc = c->data_hold.acquire(budget, mmx::kAttentionKv, data_alloc);
    if (rc != MMX_OK) { if (err) *err = rc; return rc; }
    rc = c->meta_hold.acquire(budget, mmx::kSchedulerMetadata, meta_alloc);
    if (rc != MMX_OK) { if (err) *err = rc; return rc; }
    rc = c->scratch_hold.acquire(budget, mmx::kCache, scratch_alloc);
    if (rc != MMX_OK) { if (err) *err = rc; return rc; }
    c->data_bytes = data_alloc;
    c->meta_bytes = meta_alloc;
    c->scratch_bytes = scratch_alloc;

    c->data = new (std::nothrow) uint8_t[data_alloc]();
    c->scratch = new (std::nothrow) uint8_t[scratch_alloc]();
    if (!c->data || !c->scratch) { if (err) *err = MMX_E_BUDGET; return MMX_E_BUDGET; }
    if (cfg.kind == MMX_KV_KIND_SHARED) {
        c->win_pos = new (std::nothrow) int64_t[c->window];
        c->undo_pos = new (std::nothrow) int64_t[c->window];
        c->undo_saved = new (std::nothrow) uint8_t[c->window]();
        if (!c->win_pos || !c->undo_pos || !c->undo_saved) {
            if (err) *err = MMX_E_BUDGET;
            return MMX_E_BUDGET;
        }
        for (uint64_t i = 0; i < c->window; ++i) {
            c->win_pos[i] = -1;
            c->undo_pos[i] = -1;
        }
    }

    uint64_t off = 0;
    uint8_t* data = c->data;
    auto take_data = [&](uint64_t bytes) -> uint8_t* {
        uint8_t* p = data + off;
        off += mmx::kv::align64(bytes);
        return p;
    };
    const uint64_t kv_bytes = mmx::kv::kLayers * capacity * mmx::kv::kW * 4;
    if (cfg.kind == MMX_KV_KIND_EXACT) {
        c->kf = reinterpret_cast<float*>(take_data(kv_bytes));
        c->vf = reinterpret_cast<float*>(take_data(kv_bytes));
    } else if (cfg.kind == MMX_KV_KIND_INT8) {
        const uint64_t raw = mmx::kv::kLayers * capacity * mmx::kv::kW;
        c->kq8 = reinterpret_cast<int8_t*>(take_data(raw));
        c->vq8 = reinterpret_cast<int8_t*>(take_data(raw));
        const uint64_t scbytes = mmx::kv::kLayers * capacity * 2 * sizeof(float);
        c->kscale = reinterpret_cast<float*>(take_data(scbytes));
        c->vscale = reinterpret_cast<float*>(take_data(scbytes));
    } else if (cfg.kind == MMX_KV_KIND_INT4) {
        const uint64_t packed = mmx::kv::kLayers * capacity * (mmx::kv::kW / 2);
        c->kq4 = take_data(packed);
        c->vq4 = take_data(packed);
        const uint64_t scbytes = mmx::kv::kLayers * capacity * 2 * groups * sizeof(float);
        c->kscale = reinterpret_cast<float*>(take_data(scbytes));
        c->vscale = reinterpret_cast<float*>(take_data(scbytes));
    } else {
        c->codes = take_data(capacity * (m / 2));
        const uint64_t row_bytes = mmx::kv::kLayers * mmx::kv::kW * sizeof(float);
        c->win_k = reinterpret_cast<float*>(take_data(c->window * row_bytes));
        c->win_v = reinterpret_cast<float*>(take_data(c->window * row_bytes));
        c->sink_k = reinterpret_cast<float*>(take_data(c->sinks * row_bytes));
        c->sink_v = reinterpret_cast<float*>(take_data(c->sinks * row_bytes));
        c->undo_k = reinterpret_cast<float*>(take_data(c->window * row_bytes));
        c->undo_v = reinterpret_cast<float*>(take_data(c->window * row_bytes));
    }

    uint64_t soff = 0;
    uint8_t* scr = c->scratch;
    auto take_scratch = [&](uint64_t bytes) -> uint8_t* {
        uint8_t* p = scr + soff;
        soff += mmx::kv::align64(bytes);
        return p;
    };
    c->scores = reinterpret_cast<float*>(take_scratch(capacity * sizeof(float)));
    if (cfg.kind == MMX_KV_KIND_SHARED) {
        c->enc_h = reinterpret_cast<float*>(take_scratch(m * sizeof(float)));
        c->enc_y = reinterpret_cast<float*>(take_scratch(1024 * sizeof(float)));
        c->attn_g = reinterpret_cast<double*>(take_scratch(m * sizeof(double)));
        c->attn_zbar = reinterpret_cast<double*>(take_scratch(m * sizeof(double)));
    }
    c->length = 0;
    *out = guard.release();
    if (err) *err = MMX_OK;
    return MMX_OK;
}

void mmx_kv_cache_destroy(mmx_kv_cache* cache) {
    if (!cache) return;
    mmx::kv::free_buffers(cache);
    delete cache;
}

int mmx_kv_cache_reset(mmx_kv_cache* cache) {
    if (!cache) return MMX_E_INVALID;
    if (cache->data && cache->data_bytes) {
        std::memset(cache->data, 0, static_cast<size_t>(cache->data_bytes));
    }
    cache->length = 0;
    cache->tx_active = false;
    cache->tx_start_length = 0;
    if (cache->cfg.kind == MMX_KV_KIND_SHARED) {
        mmx::kv::shared_reset(cache);
    }
    return MMX_OK;
}

int mmx_kv_cache_begin_tx(mmx_kv_cache* cache) {
    if (!cache) return MMX_E_INVALID;
    if (cache->tx_active) return MMX_E_STATE;
    if (cache->cfg.kind == MMX_KV_KIND_SHARED) {
        const int rc = mmx::kv::shared_begin_tx(cache);
        if (rc != MMX_OK) return rc;
    }
    cache->tx_start_length = cache->length;
    cache->tx_active = true;
    return MMX_OK;
}

int mmx_kv_cache_commit_tx(mmx_kv_cache* cache) {
    if (!cache) return MMX_E_INVALID;
    if (!cache->tx_active) return MMX_E_STATE;
    if (cache->cfg.kind == MMX_KV_KIND_SHARED) mmx::kv::shared_commit_tx(cache);
    cache->tx_active = false;
    return MMX_OK;
}

int mmx_kv_cache_rollback_tx(mmx_kv_cache* cache) {
    if (!cache) return MMX_E_INVALID;
    if (!cache->tx_active) return MMX_E_STATE;
    if (cache->cfg.kind == MMX_KV_KIND_SHARED) {
        const int rc = mmx::kv::shared_rollback_tx(cache);
        if (rc != MMX_OK) return rc;
    }
    cache->length = cache->tx_start_length;
    cache->tx_active = false;
    return MMX_OK;
}

int mmx_kv_cache_append(mmx_kv_cache* cache, uint64_t past, uint64_t n_positions,
                        const float* const* k_layers,
                        const float* const* v_layers, const int32_t* cancel) {
    return mmx::kv::append_impl(cache, past, n_positions, k_layers, v_layers, cancel);
}

int mmx_kv_cache_attention(mmx_kv_cache* cache, uint32_t layer,
                           const float* q_rope, uint64_t past,
                           const float* local_k, const float* local_v,
                           uint64_t n_positions, float* context_out,
                           const int32_t* cancel) {
    if (!cache || !q_rope || !local_k || !local_v || !context_out ||
        n_positions == 0 || layer >= mmx::kv::kLayers) return MMX_E_INVALID;
    if (past != cache->length || n_positions > cache->capacity - cache->length) {
        return MMX_E_RANGE;
    }
    if (mmx::cancel_requested(cancel)) return MMX_E_CANCELLED;
    const uint64_t t0 = mmx::now_ns();
    int rc = MMX_OK;
    switch (cache->cfg.kind) {
        case MMX_KV_KIND_EXACT:
            mmx::kv::exact_attention(cache, layer, q_rope, past, local_k,
                                     local_v, n_positions, context_out, cancel);
            break;
        case MMX_KV_KIND_INT8:
            mmx::kv::int8_attention(cache, layer, q_rope, past, local_k,
                                    local_v, n_positions, context_out, cancel);
            break;
        case MMX_KV_KIND_INT4:
            mmx::kv::int4_attention(cache, layer, q_rope, past, local_k,
                                    local_v, n_positions, context_out, cancel);
            break;
        case MMX_KV_KIND_SHARED:
            rc = mmx::kv::shared_attention(cache, layer, q_rope, past, local_k,
                                           local_v, n_positions, context_out,
                                           cancel);
            break;
    }
    if (mmx::cancel_requested(cancel)) rc = MMX_E_CANCELLED;
    cache->attention_ns += mmx::now_ns() - t0;
    cache->query_count += n_positions;
    cache->attention_ops += n_positions * mmx::kv::kQHeads *
                            (past + n_positions) * (2 * mmx::kv::kD);
    return rc;
}

int mmx_kv_cache_rollback(mmx_kv_cache* cache, uint64_t new_length) {
    if (!cache) return MMX_E_INVALID;
    if (new_length > cache->length) return MMX_E_RANGE;
    if (cache->tx_active) return MMX_E_STATE;
    cache->length = new_length;
    if (cache->cfg.kind == MMX_KV_KIND_SHARED) {
        mmx::kv::shared_rollback_fill(cache, new_length);
    }
    return MMX_OK;
}

int mmx_kv_cache_inspect(const mmx_kv_cache* cache, mmx_kv_inspect* out) {
    if (!cache || !out) return MMX_E_INVALID;
    *out = mmx_kv_inspect{};
    out->persistent_bytes = cache->data_bytes + cache->meta_bytes;
    out->data_bytes = cache->data_bytes;
    out->metadata_bytes = cache->meta_bytes;
    out->scratch_bytes = cache->scratch_bytes;
    out->bytes_per_token = (cache->data_bytes + cache->capacity - 1) / cache->capacity;
    out->capacity = cache->capacity;
    out->length = cache->length;
    out->quantize_ns = cache->quantize_ns;
    out->attention_ns = cache->attention_ns;
    out->encode_ops = cache->encode_ops;
    out->attention_ops = cache->attention_ops;
    out->query_count = cache->query_count;
    out->append_count = cache->append_count;
    out->scratch_peak = cache->scratch_peak;
    out->codec_bytes = cache->codec_bytes;
    out->scratch_used_peak = cache->scratch_bytes;
    return MMX_OK;
}

} // extern "C"

namespace mmx {
namespace kv {

int kv_cache_plan_int8_footprint(uint64_t capacity, uint64_t* data_bytes,
                                 uint64_t* meta_bytes,
                                 uint64_t* scratch_bytes) {
    if (!data_bytes || !meta_bytes || !scratch_bytes || capacity == 0 ||
        capacity > 262144)
        return MMX_E_INVALID;
    const uint64_t elems = kLayers * capacity * kW;
    if (elems > UINT64_MAX / 4) return MMX_E_RANGE;
    const uint64_t code_part = align64(elems);
    const uint64_t scale_part = align64(kLayers * capacity * 2 * sizeof(float));
    if (code_part > UINT64_MAX - code_part) return MMX_E_RANGE;
    const uint64_t codes = code_part + code_part;
    if (codes > UINT64_MAX - scale_part) return MMX_E_RANGE;
    const uint64_t d = codes + scale_part;
    if (d > UINT64_MAX - scale_part) return MMX_E_RANGE;
    *data_bytes = d + scale_part;
    *meta_bytes = sizeof(mmx_kv_cache);
    *scratch_bytes = align64(capacity * sizeof(float));
    return MMX_OK;
}

} // namespace kv
} // namespace mmx
