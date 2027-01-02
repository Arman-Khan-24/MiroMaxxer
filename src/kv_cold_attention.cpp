// language: C++, file: src/kv_cold_attention.cpp
// target: Linux x86_64, MicroMaxxer v0.9 Stage 2B1/2B2 streaming cold-block
// INT8 attention (synchronous, one materialized cold block at a time, resident
// hot tail from v0.8 INT8 cache, online softmax across blocks and tail).
#include "mmx_kv_cold_attention.h"
#include "kv_cold_attention_internal.hpp"
#include "mmx_kv_cache.h"
#include "mmx_kv_cold_store.h"
#include "kv_cache_internal.hpp"
#include "kv_cold_store_internal.hpp"
#include "mmx_engine.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <new>

namespace {

constexpr uint64_t kLayers = mmx::kv::kLayers;
constexpr uint64_t kQHeads = mmx::kv::kQHeads;
constexpr uint64_t kD = mmx::kv::kD;
constexpr uint64_t kW = mmx::kv::kW;
constexpr uint64_t kHidden = mmx::kv::kHidden;

// Codes: k + v = 2 * 512 bytes/token; scales: k + v = 2 * 2 floats/token.
constexpr uint64_t kBlockTokenBytes = 2 * kW + 2 * 2 * sizeof(float);
constexpr uint64_t kStateRawBytes =
    kQHeads * kD * sizeof(double) + 2 * kQHeads * sizeof(double);
constexpr uint64_t kOutputRawBytes = kHidden * sizeof(float);

using DotFn = float (*)(const float*, const int8_t*, uint64_t);

struct ScratchLayout {
    uint64_t block_buffer_bytes;
    uint64_t state_bytes;
    uint64_t output_bytes;
    uint64_t total_bytes;
};

ScratchLayout compute_layout(uint32_t block_tokens, uint32_t max_positions) {
    ScratchLayout l{};
    l.block_buffer_bytes =
        mmx::kv::align64(uint64_t(block_tokens) * kBlockTokenBytes);
    l.state_bytes =
        mmx::kv::align64(uint64_t(max_positions) * kStateRawBytes);
    l.output_bytes =
        mmx::kv::align64(uint64_t(max_positions) * kOutputRawBytes);
    l.total_bytes = l.block_buffer_bytes + l.state_bytes + l.output_bytes;
    return l;
}

inline void online_update_i8(double* acc, double& m, double& l, float score,
                             const int8_t* vrow, float vscale) {
    const double s = double(score);
    if (s > m) {
        const double rescale =
            std::isinf(m) ? 0.0 : std::exp(m - s);
        if (rescale != 1.0) {
            for (uint64_t d = 0; d < kD; ++d) acc[d] *= rescale;
            l *= rescale;
        }
        m = s;
    }
    const double w = std::exp(s - m);
    l += w;
    const double coef = w * double(vscale);
    for (uint64_t d = 0; d < kD; ++d) acc[d] += coef * double(vrow[d]);
}

inline void online_update_f32(double* acc, double& m, double& l, float score,
                              const float* vrow) {
    const double s = double(score);
    if (s > m) {
        const double rescale =
            std::isinf(m) ? 0.0 : std::exp(m - s);
        if (rescale != 1.0) {
            for (uint64_t d = 0; d < kD; ++d) acc[d] *= rescale;
            l *= rescale;
        }
        m = s;
    }
    const double w = std::exp(s - m);
    l += w;
    for (uint64_t d = 0; d < kD; ++d) acc[d] += w * double(vrow[d]);
}

} // namespace

struct mmx_kv_cold_attention {
    mmx::MemoryBudget* budget{nullptr};
    mmx::BudgetHold meta_hold;
    mmx::BudgetHold scratch_hold;
    uint32_t block_tokens{0};
    uint32_t max_positions{1};
    uint64_t meta_bytes{0};
    uint64_t scratch_bytes{0};
    uint64_t block_buffer_bytes{0};
    uint64_t state_bytes{0};
    uint64_t output_bytes{0};

    uint8_t* scratch{nullptr};
    int8_t* k_codes{nullptr};
    int8_t* v_codes{nullptr};
    float* k_scales{nullptr};
    float* v_scales{nullptr};
    double* acc{nullptr};          // [P][8][256]
    double* running_max{nullptr};  // [P][8]
    double* running_l{nullptr};    // [P][8]
    float* out_tmp{nullptr};       // [P][2048]

    uint64_t decode_calls{0};
    uint64_t chunk_decode_calls{0};
    uint64_t blocks_read{0};
    uint64_t block_read_calls{0};
    uint64_t cold_tokens_processed{0};
    uint64_t hot_tokens_processed{0};
    uint64_t bytes_read{0};
    uint64_t read_io_ns{0};
    uint64_t checksum_ns{0};
    uint64_t store_io_ns{0};
    uint64_t attention_ns{0};
    uint64_t last_decode_ns{0};
    uint64_t last_blocks{0};
    uint64_t last_cold_tokens{0};
    uint64_t last_hot_tokens{0};
    uint64_t last_positions{0};
};

namespace {

void destroy_context(mmx_kv_cold_attention* ctx) {
    if (!ctx) return;
    delete[] ctx->scratch;
    ctx->scratch = nullptr;
    ctx->scratch_hold.reset();
    ctx->meta_hold.reset();
    delete ctx;
}

struct ContextGuard {
    mmx_kv_cold_attention* p{nullptr};
    ~ContextGuard() { if (p) destroy_context(p); }
    mmx_kv_cold_attention* release() {
        auto* q = p;
        p = nullptr;
        return q;
    }
};

int decode_impl(mmx_kv_cold_attention* ctx, mmx_cold_store* store,
                uint32_t layer, uint64_t cold_tokens, const float* q_rope,
                mmx_kv_cache* hot_kv, uint64_t hot_tokens,
                const float* local_k, const float* local_v,
                uint32_t n_positions, float* context_out,
                const int32_t* cancel) {
    if (!ctx || !q_rope || !local_k || !local_v || !context_out)
        return MMX_E_INVALID;
    if (n_positions == 0 || n_positions > ctx->max_positions)
        return MMX_E_INVALID;
    if (layer >= kLayers) return MMX_E_INVALID;
    if (cold_tokens > 0 && !store) return MMX_E_INVALID;
    if (hot_tokens > 0 && !hot_kv) return MMX_E_INVALID;
    if (hot_kv) {
        if (hot_kv->cfg.kind != MMX_KV_KIND_INT8) return MMX_E_INVALID;
        if (hot_kv->length != hot_tokens || hot_tokens > hot_kv->capacity)
            return MMX_E_RANGE;
        if (hot_tokens > 0 &&
            (!hot_kv->kq8 || !hot_kv->vq8 || !hot_kv->kscale ||
             !hot_kv->vscale))
            return MMX_E_INVALID;
    }

    const uint32_t P = n_positions;
    const uint64_t state_stride = kQHeads * kD;
    const DotFn dot_fn = mmx::kv::int8_use_avx2()
                             ? &mmx::kv::int8_key_dot_avx2
                             : &mmx::kv::int8_key_dot_scalar;
    const uint64_t t0 = mmx::now_ns();
    ++ctx->decode_calls;
    if (P > 1) ++ctx->chunk_decode_calls;
    uint64_t local_blocks = 0;
    uint64_t local_bytes = 0;
    uint64_t local_cold_tokens = 0;
    uint64_t local_hot_tokens = 0;
    uint64_t local_read_io_ns = 0;
    uint64_t bytes0 = 0, crc0 = 0, io0 = 0, calls0 = 0;
    uint64_t bytes1 = 0, crc1 = 0, io1 = 0, calls1 = 0;
    if (store)
        mmx::cold_store_telemetry(store, &bytes0, &crc0, &io0, &calls0);

    int rc = MMX_OK;
    if (mmx::cancel_requested(cancel)) {
        rc = MMX_E_CANCELLED;
        goto finish;
    }

    // Online-softmax state for every query: -inf running max, zero
    // denominator/accumulator.
    std::memset(ctx->acc, 0,
                size_t(P) * state_stride * sizeof(double));
    for (uint32_t q = 0; q < P; ++q) {
        for (uint64_t h = 0; h < kQHeads; ++h) {
            ctx->running_max[q * kQHeads + h] =
                -std::numeric_limits<double>::infinity();
            ctx->running_l[q * kQHeads + h] = 0.0;
        }
    }


    if (cold_tokens > 0) {
        if (mmx::cold_store_block_tokens(store) != ctx->block_tokens) {
            rc = MMX_E_INVALID;
            goto finish;
        }
        uint32_t expected_blocks = 0;
        uint64_t expected_record_bytes = 0;
        rc = mmx::cold_store_validate_prefix(
            store, layer, cold_tokens, &expected_blocks,
            &expected_record_bytes, cancel);
        if (rc != MMX_OK) goto finish;

        uint32_t cursor = 0;
        uint64_t cold_seen_tokens = 0;
        uint64_t cold_seen_bytes = 0;
        for (;;) {
            if (mmx::cancel_requested(cancel)) {
                rc = MMX_E_CANCELLED;
                goto finish;
            }
            mmx::ColdBlockRef ref{};
            int found = 0;
            rc = mmx::cold_store_next_block(store, layer, &cursor, &ref,
                                            &found, cancel);
            if (rc != MMX_OK) goto finish;
            if (!found) break;
            if (ref.start_token >= cold_tokens) continue;
            if (ref.token_count == 0 ||
                ref.start_token + ref.token_count > cold_tokens) {
                rc = MMX_E_RANGE;
                goto finish;
            }
            const uint32_t count = ref.token_count;
            const size_t code_bytes = size_t(count) * size_t(kW);
            const size_t scale_bytes = size_t(count) * 2 * sizeof(float);
            const uint64_t r0 = mmx::now_ns();
            rc = mmx_cold_store_read_block(
                store, layer, ref.start_token, count, ctx->k_codes,
                code_bytes, ctx->v_codes, code_bytes, ctx->k_scales,
                scale_bytes, ctx->v_scales, scale_bytes);
            local_read_io_ns += mmx::now_ns() - r0;
            if (mmx::cancel_requested(cancel)) {
                rc = MMX_E_CANCELLED;
                goto finish;
            }
            if (rc != MMX_OK) goto finish;
            ++local_blocks;
            local_bytes += ref.record_length;
            cold_seen_tokens += count;
            cold_seen_bytes += ref.record_length;
            local_cold_tokens += uint64_t(count) * uint64_t(P);

            for (uint32_t q = 0; q < P; ++q) {
                for (uint64_t h = 0; h < kQHeads; ++h) {
                    const uint64_t kh = h >> 2;
                    const float* qh = q_rope + q * kHidden + h * kD;
                    double* a = ctx->acc + q * state_stride + h * kD;
                    double m = ctx->running_max[q * kQHeads + h];
                    double l = ctx->running_l[q * kQHeads + h];
                    for (uint32_t t = 0; t < count; ++t) {
                        if ((t & 63u) == 0 && mmx::cancel_requested(cancel)) {
                            rc = MMX_E_CANCELLED;
                            goto finish;
                        }
                        const int8_t* krow =
                            ctx->k_codes + uint64_t(t) * kW + kh * kD;
                        const int8_t* vrow =
                            ctx->v_codes + uint64_t(t) * kW + kh * kD;
                        const float dot = dot_fn(qh, krow, kD) *
                                          ctx->k_scales[uint64_t(t) * 2 + kh];
                        const float score = dot * mmx::kv::kAttnScale;
                        online_update_i8(a, m, l, score, vrow,
                                         ctx->v_scales[uint64_t(t) * 2 + kh]);
                    }
                    ctx->running_max[q * kQHeads + h] = m;
                    ctx->running_l[q * kQHeads + h] = l;
                }
            }
        }
        if (local_blocks != expected_blocks ||
            cold_seen_bytes != expected_record_bytes ||
            cold_seen_tokens != cold_tokens) {
            rc = MMX_E_STATE;
            goto finish;
        }
    }

    // Resident hot tail: v0.8 INT8 rows [0, hot_tokens) of this layer, logical
    // positions [cold_tokens, cold_tokens + hot_tokens).
    if (hot_tokens > 0) {
        const uint64_t cap = hot_kv->capacity;
        const uint64_t layer_row = uint64_t(layer) * cap;
        const int8_t* hk = hot_kv->kq8 + layer_row * kW;
        const int8_t* hv = hot_kv->vq8 + layer_row * kW;
        const float* hks = hot_kv->kscale + layer_row * 2;
        const float* hvs = hot_kv->vscale + layer_row * 2;
        for (uint32_t q = 0; q < P; ++q) {
            for (uint64_t j = 0; j < hot_tokens; ++j) {
                if ((j & 63u) == 0 && mmx::cancel_requested(cancel)) {
                    rc = MMX_E_CANCELLED;
                    goto finish;
                }
                for (uint64_t h = 0; h < kQHeads; ++h) {
                    const uint64_t kh = h >> 2;
                    const float* qh = q_rope + q * kHidden + h * kD;
                    const int8_t* krow = hk + j * kW + kh * kD;
                    const int8_t* vrow = hv + j * kW + kh * kD;
                    const float dot = dot_fn(qh, krow, kD) * hks[j * 2 + kh];
                    const float score = dot * mmx::kv::kAttnScale;
                    online_update_i8(
                        ctx->acc + q * state_stride + h * kD,
                        ctx->running_max[q * kQHeads + h],
                        ctx->running_l[q * kQHeads + h], score, vrow,
                        hvs[j * 2 + kh]);
                }
            }
        }
        local_hot_tokens += hot_tokens * uint64_t(P);
    }

    // Causal local rows: query q attends to local rows [0, q].
    for (uint32_t q = 0; q < P; ++q) {
        for (uint32_t j = 0; j <= q; ++j) {
            if (mmx::cancel_requested(cancel)) {
                rc = MMX_E_CANCELLED;
                goto finish;
            }
            for (uint64_t h = 0; h < kQHeads; ++h) {
                const uint64_t kh = h >> 2;
                const float* qh = q_rope + q * kHidden + h * kD;
                const float* lk = local_k + uint64_t(j) * kW + kh * kD;
                double dot = 0.0;
                for (uint64_t d = 0; d < kD; ++d)
                    dot += double(qh[d]) * double(lk[d]);
                const float score = float(dot) * mmx::kv::kAttnScale;
                online_update_f32(
                    ctx->acc + q * state_stride + h * kD,
                    ctx->running_max[q * kQHeads + h],
                    ctx->running_l[q * kQHeads + h], score,
                    local_v + uint64_t(j) * kW + kh * kD);
            }
        }
    }

    for (uint32_t q = 0; q < P; ++q) {
        for (uint64_t h = 0; h < kQHeads; ++h) {
            const double l = ctx->running_l[q * kQHeads + h];
            const double* a = ctx->acc + q * state_stride + h * kD;
            float* dst = ctx->out_tmp + q * kHidden + h * kD;
            for (uint64_t d = 0; d < kD; ++d)
                dst[d] = float(a[d] / l);
        }
    }

    if (mmx::cancel_requested(cancel)) {
        rc = MMX_E_CANCELLED;
        goto finish;
    }
    std::memcpy(context_out, ctx->out_tmp,
                size_t(P) * kHidden * sizeof(float));
    rc = MMX_OK;

finish: {
    const uint64_t elapsed = mmx::now_ns() - t0;
    ctx->attention_ns += elapsed;
    ctx->last_decode_ns = elapsed;
    ctx->last_blocks = local_blocks;
    ctx->last_cold_tokens = local_cold_tokens;
    ctx->last_hot_tokens = local_hot_tokens;
    ctx->last_positions = P;
    ctx->blocks_read += local_blocks;
    ctx->block_read_calls += local_blocks;
    ctx->bytes_read += local_bytes;
    ctx->read_io_ns += local_read_io_ns;
    ctx->cold_tokens_processed += local_cold_tokens;
    ctx->hot_tokens_processed += local_hot_tokens;
    if (store) {
        mmx::cold_store_telemetry(store, &bytes1, &crc1, &io1, &calls1);
        if (crc1 >= crc0) ctx->checksum_ns += crc1 - crc0;
        if (io1 >= io0) ctx->store_io_ns += io1 - io0;
        (void)bytes1;
        (void)calls1;
    }
    return rc;
}
}

} // namespace

extern "C" {

int mmx_cold_attention_create_ex(void* budget_ptr, uint32_t block_tokens,
                                 uint32_t max_positions,
                                 mmx_kv_cold_attention** out, int* err) {
    if (err) *err = MMX_E_INVALID;
    if (out) *out = nullptr;
    if (!budget_ptr || !out || block_tokens == 0 ||
        block_tokens > MMX_COLD_ATTN_MAX_BLOCK_TOKENS ||
        max_positions == 0 || max_positions > MMX_COLD_ATTN_MAX_POSITIONS)
        return MMX_E_INVALID;
    auto* budget = static_cast<mmx::MemoryBudget*>(budget_ptr);
    const ScratchLayout layout = compute_layout(block_tokens, max_positions);
    const uint64_t meta_bytes = mmx::kv::align64(sizeof(mmx_kv_cold_attention));

    ContextGuard guard;
    guard.p = new (std::nothrow) mmx_kv_cold_attention();
    if (!guard.p) {
        if (err) *err = MMX_E_BUDGET;
        return MMX_E_BUDGET;
    }
    mmx_kv_cold_attention* ctx = guard.p;
    ctx->budget = budget;
    ctx->block_tokens = block_tokens;
    ctx->max_positions = max_positions;
    ctx->meta_bytes = meta_bytes;
    ctx->scratch_bytes = layout.total_bytes;
    ctx->block_buffer_bytes = layout.block_buffer_bytes;
    ctx->state_bytes = layout.state_bytes;
    ctx->output_bytes = layout.output_bytes;

    int rc = ctx->meta_hold.acquire(budget, mmx::kSchedulerMetadata,
                                    meta_bytes);
    if (rc != MMX_OK) {
        destroy_context(guard.release());
        if (err) *err = rc;
        return rc;
    }
    rc = ctx->scratch_hold.acquire(budget, mmx::kCache,
                                   layout.total_bytes);
    if (rc != MMX_OK) {
        destroy_context(guard.release());
        if (err) *err = rc;
        return rc;
    }
    ctx->scratch = new (std::nothrow) uint8_t[layout.total_bytes]();
    if (!ctx->scratch) {
        destroy_context(guard.release());
        if (err) *err = MMX_E_BUDGET;
        return MMX_E_BUDGET;
    }

    uint8_t* base = ctx->scratch;
    ctx->k_codes = reinterpret_cast<int8_t*>(base);
    ctx->v_codes = ctx->k_codes + uint64_t(block_tokens) * kW;
    ctx->k_scales = reinterpret_cast<float*>(
        base + 2 * uint64_t(block_tokens) * kW);
    ctx->v_scales = ctx->k_scales + uint64_t(block_tokens) * 2;
    uint8_t* state_base = base + layout.block_buffer_bytes;
    ctx->acc = reinterpret_cast<double*>(state_base);
    ctx->running_max = ctx->acc + uint64_t(max_positions) * kQHeads * kD;
    ctx->running_l = ctx->running_max + uint64_t(max_positions) * kQHeads;
    ctx->out_tmp = reinterpret_cast<float*>(state_base + layout.state_bytes);

    *out = guard.release();
    if (err) *err = MMX_OK;
    return MMX_OK;
}

int mmx_cold_attention_create(void* budget_ptr, uint32_t block_tokens,
                              mmx_kv_cold_attention** out, int* err) {
    return mmx_cold_attention_create_ex(budget_ptr, block_tokens, 1, out,
                                        err);
}

void mmx_cold_attention_destroy(mmx_kv_cold_attention* ctx) {
    destroy_context(ctx);
}

int mmx_cold_attention_inspect(const mmx_kv_cold_attention* ctx,
                               mmx_kv_cold_attention_info* out) {
    if (!ctx || !out) return MMX_E_INVALID;
    std::memset(out, 0, sizeof(*out));
    out->metadata_bytes = ctx->meta_bytes;
    out->scratch_bytes = ctx->scratch_bytes;
    out->block_buffer_bytes = ctx->block_buffer_bytes;
    out->state_bytes = ctx->state_bytes;
    out->output_bytes = ctx->output_bytes;
    out->block_tokens = ctx->block_tokens;
    out->decode_calls = ctx->decode_calls;
    out->blocks_read = ctx->blocks_read;
    out->block_read_calls = ctx->block_read_calls;
    out->cold_tokens_processed = ctx->cold_tokens_processed;
    out->hot_tokens_processed = ctx->hot_tokens_processed;
    out->bytes_read = ctx->bytes_read;
    out->read_io_ns = ctx->read_io_ns;
    out->checksum_ns = ctx->checksum_ns;
    out->store_io_ns = ctx->store_io_ns;
    out->attention_ns = ctx->attention_ns;
    out->last_decode_ns = ctx->last_decode_ns;
    out->last_blocks = ctx->last_blocks;
    out->last_cold_tokens = ctx->last_cold_tokens;
    out->last_hot_tokens = ctx->last_hot_tokens;
    return MMX_OK;
}

int mmx_cold_attention_inspect_v2(const mmx_kv_cold_attention* ctx,
                                  mmx_cold_attention_info_v2* out) {
    if (!ctx || !out) return MMX_E_INVALID;
    std::memset(out, 0, sizeof(*out));
    out->metadata_bytes = ctx->meta_bytes;
    out->scratch_bytes = ctx->scratch_bytes;
    out->block_buffer_bytes = ctx->block_buffer_bytes;
    out->state_bytes = ctx->state_bytes;
    out->output_bytes = ctx->output_bytes;
    out->block_tokens = ctx->block_tokens;
    out->decode_calls = ctx->decode_calls;
    out->blocks_read = ctx->blocks_read;
    out->block_read_calls = ctx->block_read_calls;
    out->cold_tokens_processed = ctx->cold_tokens_processed;
    out->hot_tokens_processed = ctx->hot_tokens_processed;
    out->bytes_read = ctx->bytes_read;
    out->read_io_ns = ctx->read_io_ns;
    out->checksum_ns = ctx->checksum_ns;
    out->store_io_ns = ctx->store_io_ns;
    out->attention_ns = ctx->attention_ns;
    out->last_decode_ns = ctx->last_decode_ns;
    out->last_blocks = ctx->last_blocks;
    out->last_cold_tokens = ctx->last_cold_tokens;
    out->last_hot_tokens = ctx->last_hot_tokens;
    out->max_positions = ctx->max_positions;
    out->chunk_decode_calls = ctx->chunk_decode_calls;
    out->last_positions = ctx->last_positions;
    return MMX_OK;
}

int mmx_cold_attention_decode(mmx_kv_cold_attention* ctx,
                              mmx_cold_store* store, uint32_t layer,
                              uint64_t cold_tokens, const float* q_rope,
                              mmx_kv_cache* hot_kv, uint64_t hot_tokens,
                              const float* local_k, const float* local_v,
                              float* context_out, const int32_t* cancel) {
    return decode_impl(ctx, store, layer, cold_tokens, q_rope, hot_kv,
                       hot_tokens, local_k, local_v, 1, context_out, cancel);
}

int mmx_cold_attention_decode_chunk(mmx_kv_cold_attention* ctx,
                                    mmx_cold_store* store, uint32_t layer,
                                    uint64_t cold_tokens,
                                    const float* q_rope,
                                    mmx_kv_cache* hot_kv, uint64_t hot_tokens,
                                    const float* local_k, const float* local_v,
                                    uint32_t n_positions,
                                    float* context_out,
                                    const int32_t* cancel) {
    return decode_impl(ctx, store, layer, cold_tokens, q_rope, hot_kv,
                       hot_tokens, local_k, local_v, n_positions,
                       context_out, cancel);
}

} // extern "C"

namespace mmx {

int cold_attention_plan_footprint(uint32_t block_tokens,
                                  uint32_t max_positions,
                                  uint64_t* meta_bytes,
                                  uint64_t* scratch_bytes) {
    if (!meta_bytes || !scratch_bytes || block_tokens == 0 ||
        block_tokens > MMX_COLD_ATTN_MAX_BLOCK_TOKENS || max_positions == 0 ||
        max_positions > MMX_COLD_ATTN_MAX_POSITIONS)
        return MMX_E_INVALID;
    const ScratchLayout layout = compute_layout(block_tokens, max_positions);
    *meta_bytes = mmx::kv::align64(sizeof(mmx_kv_cold_attention));
    *scratch_bytes = layout.total_bytes;
    return MMX_OK;
}

} // namespace mmx
