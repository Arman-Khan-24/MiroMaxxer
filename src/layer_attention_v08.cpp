// Native v0.8 full-attention layer runner backed by mmx_kv_cache. Same weight
// streaming, RMSNorm/RoPE/gating/SwiGLU math as v0.6; K/V history is held in
// the selected backend and attended directly without a full float copy.
#include "mmx_attention_v08.h"
#include "mmx_kv_cache.h"
#include "attention_v09_internal.hpp"
#include "kv_hot_cold_internal.hpp"
#include "mmx_recurrent_v06.h"
#include "mmx_qwen35_math_v05.hpp"
#include "mmx_v06_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace {

using namespace mmx;
using namespace mmx::qwen35;

constexpr uint64_t H = kHidden, D = kAttnHeadDim, KV = kAttnKvWidth, F = kFfn;

struct Spec { uint64_t cols, rows; int type; };
constexpr Spec specs[] = {
    {H,1,0}, {H,4096,2}, {H,KV,2}, {H,KV,2}, {D,1,0}, {D,1,0},
    {H,H,2}, {H,1,0}, {H,F,2}, {H,F,2}, {F,H,2}
};

#define ACTIVATIONS(X) \
 X(attn_norm,H) X(q_gate,4096) X(q,H) X(gate,H) X(k,KV) X(v,KV) \
 X(q_norm,H) X(k_norm,KV) X(q_rope,H) X(k_rope,KV) \
 X(attn_context,H) X(gate_sigmoid,H) X(attn_gated,H) X(attn_out,H) \
 X(residual1,H) X(post_norm,H) X(ffn_gate,F) X(ffn_up,F) X(ffn_act,F) \
 X(ffn_down,H) X(block_out,H)

struct Range { uintptr_t begin, end; };

bool range_of(const void* p, uint64_t bytes, Range& r) {
    r.begin = reinterpret_cast<uintptr_t>(p);
    if (!p || r.begin % alignof(float) || bytes > UINTPTR_MAX - r.begin) return false;
    r.end = r.begin + bytes;
    return true;
}

bool overlaps(const Range& a, const Range& b) {
    return a.begin < b.end && b.begin < a.end;
}

int validate(const mmx_attention_v08_params& pp, const float* x,
             float* block_out, float* new_k, float* new_v) {
    const auto& p = pp.base;
    if (!p.path || !*p.path || !v06_is_attention_block(p.block_index) ||
        !p.n_positions || p.n_positions > kMaxPositions || !p.tile_size ||
        p.workers < 1 || p.workers > 2 || p.buffer_count < 1 || p.buffer_count > 2 ||
        p.rms_eps != 1.0e-6f || p.rope_freq_base != 10000000.0f ||
        p.rope_dimensions != 64 || !p.cache_capacity || p.cache_capacity > 262144 ||
        p.past_length > p.cache_capacity ||
        p.n_positions > p.cache_capacity - p.past_length ||
        (p.cancel_flag && reinterpret_cast<uintptr_t>(p.cancel_flag) % alignof(int32_t)) ||
        !pp.cache || pp.attn_layer >= 6) {
        return MMX_E_INVALID;
    }
    for (int i = 0; i < MMX_Q35_ATTN_TENSOR_COUNT; ++i) {
        const auto& d = p.tensors[i];
        const auto& s = specs[i];
        if (d.type != s.type) {
            return (d.type == 0 || d.type == 2 || d.type == 3) ? MMX_E_INVALID
                                                               : MMX_E_UNSUPPORTED;
        }
        const uint64_t block_bytes = s.type == 2 ? 18 : 20;
        const uint64_t bytes =
            s.type == 0 ? s.cols * s.rows * 4 : (s.cols / 32) * block_bytes * s.rows;
        if (d.ne0 != s.cols || d.ne1 != s.rows || d.bytes != bytes || d.reserved ||
            d.file_offset > uint64_t(INT64_MAX) - bytes) {
            return MMX_E_INVALID;
        }
    }
    Range rx{}, ro{}, rk{}, rv{};
    if (!range_of(x, p.n_positions * H * 4, rx) ||
        !range_of(block_out, p.n_positions * H * 4, ro) ||
        !range_of(new_k, p.n_positions * KV * 4, rk) ||
        !range_of(new_v, p.n_positions * KV * 4, rv)) {
        return MMX_E_INVALID;
    }
    if (overlaps(ro, rk) || overlaps(ro, rv) || overlaps(rk, rv)) return MMX_E_INVALID;
    return MMX_OK;
}

} // namespace

static int attention_run_impl(const mmx_attention_v08_params* pp,
    void* hot_cold, const float* x, float* block_out, float* new_k,
    float* new_v, void* budget, mmx_qwen35_block_stats* stats) {
    mmx_qwen35_block_stats st{};
    const uint64_t start = mmx::now_ns();
    int rc = MMX_E_INVALID;
    auto* b = static_cast<mmx::MemoryBudget*>(budget);
    uint64_t rejected = 0;
    if (b) rejected = b->stats_v04().rejected_reservations;
    try {
        if (!pp || !b) {
            if (stats) { stats->error = MMX_E_INVALID; }
            return MMX_E_INVALID;
        }
        const auto& p = pp->base;
        rc = validate(*pp, x, block_out, new_k, new_v);
        if (rc != MMX_OK) {
            st.error = rc; st.wall_ns = mmx::now_ns() - start;
            if (stats) *stats = st;
            return rc;
        }
        if (cancel_requested(p.cancel_flag)) {
            st.error = MMX_E_CANCELLED; st.wall_ns = mmx::now_ns() - start;
            if (stats) *stats = st;
            return MMX_E_CANCELLED;
        }
        const uint64_t P = p.n_positions;
        st.n_positions = p.n_positions;
        st.tile_size = p.tile_size;
        st.workers = p.workers;
        st.buffer_count = p.buffer_count;
        st.caller_owned_input_bytes = P * H * 4;
        st.caller_owned_output_bytes = P * H * 4;
        uint64_t act_count = 0;
#define COUNT(name, width) act_count += P * (width);
        ACTIVATIONS(COUNT)
#undef COUNT
        BudgetHold ah, ch, ph;
        if ((rc = ah.acquire(b, kActivations, act_count * 4)) != MMX_OK) {
            st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc;
        }
        if ((rc = ch.acquire(b, kCache, 4608 * 4)) != MMX_OK) {
            st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc;
        }
        if ((rc = ph.acquire(b, kSchedulerMetadata, std::strlen(p.path) + 1)) != MMX_OK) {
            st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc;
        }
        std::string path(p.path);
        std::vector<float> act(act_count), small(4608);
        st.runtime_owned_activation_bytes = act_count * 4;
        st.runtime_owned_state_bytes = 0;
        st.runtime_owned_small_weight_cache_bytes = 4608 * 4;
        mmx_qwen35_attention_trace a{};
        uint64_t cursor = 0;
#define TAKE(name, width) a.name = act.data() + cursor; cursor += P * (width);
        ACTIVATIONS(TAKE)
#undef TAKE
        auto matrix = [&](int id, const float* mx, float* my) {
            const auto& d = p.tensors[id];
            mmx_stream_batch_params mp{};
            mp.type = d.type; mp.cols = d.ne0; mp.rows = d.ne1; mp.x = mx; mp.y = my;
            mp.n_positions = p.n_positions; mp.range_length = d.bytes;
            mp.tile_size = p.tile_size; mp.buffer_count = p.buffer_count;
            mp.workers = p.workers; mp.cancel_flag = p.cancel_flag;
            mmx_exec_stats es{};
            ++st.matvec_calls;
            const int result = run_stream_matvec_batch(path, d.file_offset, d.bytes, mp, *b, &es);
            if (result == MMX_OK) st.stream_calls += p.workers;
            st.tiles += es.tiles; st.weight_bytes_read += es.bytes_read;
            st.matrix_bytes_read += es.bytes_read; st.rows_processed += es.rows_processed;
            st.io_ns += es.io_ns; st.io_wait_ns += es.io_wait_ns;
            st.compute_ns += es.compute_ns; st.backpressure_ns += es.backpressure_wait_ns;
            st.staging_slots_peak = std::max(st.staging_slots_peak, uint64_t(es.staging_slots_peak_sum));
            st.staging_bytes_peak = std::max(st.staging_bytes_peak, uint64_t(es.staging_bytes_peak_sum));
            return result;
        };
        auto load = [&](int id, float* dst) {
            SmallLoadStats ls;
            const int result = load_small_tensor_v06(path, p.tensors[id], dst, p.tile_size,
                                                     p.buffer_count, p.cancel_flag, *b, &ls);
            if (ls.opened) ++st.stream_calls;
            st.tiles += ls.tiles; st.weight_bytes_read += ls.bytes;
            st.small_weight_bytes_read += ls.bytes; st.io_ns += ls.io_ns;
            st.io_wait_ns += ls.io_wait_ns; st.backpressure_ns += ls.backpressure_ns;
            st.staging_slots_peak = std::max(st.staging_slots_peak, uint64_t(ls.slots_peak));
            st.staging_bytes_peak = std::max(st.staging_bytes_peak, ls.bytes_peak);
            return result;
        };
        uint64_t t = now_ns();
        rc = load(MMX_Q35_A_NORM, small.data());
        if (!rc) rc = load(MMX_Q35_A_POST_NORM, small.data() + H);
        if (!rc) rc = load(MMX_Q35_A_Q_NORM, small.data() + 2 * H);
        if (!rc) rc = load(MMX_Q35_A_K_NORM, small.data() + 2 * H + D);
        if (!rc) {
            for (uint64_t i = 0; i < P; ++i)
                rms_norm_weighted(x + i * H, small.data(), a.attn_norm + i * H, H, p.rms_eps);
        }
        st.phase_ns[0] = now_ns() - t;
        if (rc) { st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc; }
        t = now_ns();
        rc = matrix(MMX_Q35_A_Q, a.attn_norm, a.q_gate);
        if (!rc) rc = matrix(MMX_Q35_A_K, a.attn_norm, a.k);
        if (!rc) rc = matrix(MMX_Q35_A_V, a.attn_norm, a.v);
        st.phase_ns[1] = now_ns() - t;
        if (rc) { st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc; }
        t = now_ns();
        for (uint64_t i = 0; i < P; ++i) {
            for (uint64_t h = 0; h < 8; ++h) {
                std::memcpy(a.q + i * H + h * D, a.q_gate + i * 4096 + h * 512, D * 4);
                std::memcpy(a.gate + i * H + h * D, a.q_gate + i * 4096 + h * 512 + D, D * 4);
                rms_norm_weighted(a.q + i * H + h * D, small.data() + 2 * H,
                                  a.q_norm + i * H + h * D, D, p.rms_eps);
            }
            for (uint64_t h = 0; h < 2; ++h) {
                rms_norm_weighted(a.k + i * KV + h * D, small.data() + 2 * H + D,
                                  a.k_norm + i * KV + h * D, D, p.rms_eps);
            }
            rope_partial(a.q_norm + i * H, a.q_rope + i * H, 8, D, p.rope_dimensions,
                         p.past_length + i, p.rope_freq_base);
            rope_partial(a.k_norm + i * KV, a.k_rope + i * KV, 2, D, p.rope_dimensions,
                         p.past_length + i, p.rope_freq_base);
            std::memcpy(new_k + i * KV, a.k_rope + i * KV, KV * 4);
            std::memcpy(new_v + i * KV, a.v + i * KV, KV * 4);
        }
        st.phase_ns[2] = now_ns() - t;
        t = now_ns();
        if (hot_cold) {
            rc = mmx_hot_cold_attention(static_cast<mmx_hot_cold*>(hot_cold),
                                        pp->attn_layer, a.q_rope,
                                        p.past_length, new_k, new_v, P,
                                        a.attn_context, p.cancel_flag);
        } else {
            rc = mmx_kv_cache_attention(static_cast<mmx_kv_cache*>(pp->cache),
                                        pp->attn_layer, a.q_rope,
                                        p.past_length, new_k, new_v, P,
                                        a.attn_context, p.cancel_flag);
        }
        if (rc == MMX_OK) {
            for (uint64_t i = 0; i < H * P; ++i) {
                a.gate_sigmoid[i] = 1.0f / (1.0f + std::exp(-a.gate[i]));
                a.attn_gated[i] = a.attn_context[i] * a.gate_sigmoid[i];
            }
        }
        st.phase_ns[3] = now_ns() - t;
        if (rc) { st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc; }
        t = now_ns();
        rc = matrix(MMX_Q35_A_OUTPUT, a.attn_gated, a.attn_out);
        st.phase_ns[4] = now_ns() - t;
        if (rc) { st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc; }
        t = now_ns();
        for (uint64_t i = 0; i < P * H; ++i) a.residual1[i] = x[i] + a.attn_out[i];
        for (uint64_t i = 0; i < P; ++i)
            rms_norm_weighted(a.residual1 + i * H, small.data() + H, a.post_norm + i * H, H, p.rms_eps);
        st.phase_ns[5] = now_ns() - t;
        t = now_ns();
        rc = matrix(MMX_Q35_A_FFN_GATE, a.post_norm, a.ffn_gate);
        if (!rc) rc = matrix(MMX_Q35_A_FFN_UP, a.post_norm, a.ffn_up);
        if (!rc) {
            for (uint64_t i = 0; i < P * F; ++i)
                a.ffn_act[i] = (a.ffn_gate[i] / (1.0f + std::exp(-a.ffn_gate[i]))) * a.ffn_up[i];
        }
        st.phase_ns[6] = now_ns() - t;
        if (rc) { st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc; }
        t = now_ns();
        rc = matrix(MMX_Q35_A_FFN_DOWN, a.ffn_act, a.ffn_down);
        if (!rc) {
            for (uint64_t i = 0; i < P * H; ++i)
                a.block_out[i] = a.residual1[i] + a.ffn_down[i];
        }
        st.phase_ns[7] = now_ns() - t;
        if (rc) { st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc; }
        if (cancel_requested(p.cancel_flag)) {
            st.error = MMX_E_CANCELLED; st.wall_ns = mmx::now_ns() - start;
            if (stats) *stats = st;
            return MMX_E_CANCELLED;
        }
        std::memcpy(block_out, a.block_out, P * H * 4);
        rc = MMX_OK;
    } catch (const std::bad_alloc&) {
        rc = MMX_E_BUDGET;
    } catch (...) {
        rc = MMX_E_INVALID;
    }
    st.wall_ns = mmx::now_ns() - start;
    st.error = rc;
    if (b) {
        const auto bs = b->stats_v04();
        st.runtime_total_peak_bytes = bs.total_peak;
        st.runtime_budget_rejected = bs.rejected_reservations - rejected;
    }
    if (stats) *stats = st;
    return rc;
}

extern "C" int mmx_qwen35_attention_v08_run(const mmx_attention_v08_params* pp,
    const float* x, float* block_out, float* new_k, float* new_v,
    void* budget, mmx_qwen35_block_stats* stats) {
    return attention_run_impl(pp, nullptr, x, block_out, new_k, new_v,
                              budget, stats);
}

extern "C" int mmx_qwen35_attention_v09_run(const mmx_attention_v08_params* pp,
    void* hot_cold, const float* x, float* block_out, float* new_k,
    float* new_v, void* budget, mmx_qwen35_block_stats* stats) {
    return attention_run_impl(pp, hot_cold, x, block_out, new_k, new_v,
                              budget, stats);
}
