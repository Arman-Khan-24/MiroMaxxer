// Native layer-general full-attention block executor (blocks 3,7,11,15,19,23).
// Shares RMSNorm/RoPE helpers with v0.5 math; no ggml execution dependency.
#include "mmx_attention_v06.h"
#include "mmx_recurrent_v06.h"
#include "mmx_qwen35_math_v05.hpp"
#include "mmx_v06_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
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

int validate_common(const mmx_attention_v06_params& p,
                    const mmx_qwen35_attention_inputs& in,
                    const mmx_qwen35_attention_outputs& out,
                    const mmx_qwen35_attention_trace* tr) {
    if (!p.path || !*p.path || !v06_is_attention_block(p.block_index) ||
        !p.n_positions || p.n_positions > kMaxPositions || !p.tile_size ||
        p.workers < 1 || p.workers > 2 || p.buffer_count < 1 || p.buffer_count > 2 ||
        p.rms_eps != 1.0e-6f || p.rope_freq_base != 10000000.0f ||
        p.rope_dimensions != 64 || !p.cache_capacity || p.cache_capacity > 262144 ||
        p.past_length > p.cache_capacity ||
        p.n_positions > p.cache_capacity - p.past_length ||
        (p.cancel_flag && reinterpret_cast<uintptr_t>(p.cancel_flag) % alignof(int32_t))) {
        return MMX_E_INVALID;
    }
    for (int i = 0; i < MMX_Q35_ATTN_TENSOR_COUNT; ++i) {
        const auto& d = p.tensors[i];
        const auto& s = specs[i];
        if (d.type != s.type) {
            return (d.type == 0 || d.type == 2 || d.type == 3) ? MMX_E_INVALID
                                                               : MMX_E_UNSUPPORTED;
        }
        const uint64_t block_bytes = s.type == 2 ? 18 : s.type == 3 ? 20 : 0;
        const uint64_t bytes =
            s.type == 0 ? s.cols * s.rows * 4 : (s.cols / 32) * block_bytes * s.rows;
        if (d.ne0 != s.cols || d.ne1 != s.rows || d.bytes != bytes || d.reserved ||
            d.file_offset > uint64_t(INT64_MAX) - bytes) {
            return MMX_E_INVALID;
        }
    }
    Range r{};
    if (!range_of(in.x, p.n_positions * H * 4, r) ||
        (p.past_length && (!range_of(in.k_cache, p.past_length * KV * 4, r) ||
                           !range_of(in.v_cache, p.past_length * KV * 4, r)))) {
        return MMX_E_INVALID;
    }
    // Disallow overlapping writable destinations: no ambiguous commit order.
    Range dest[27]{};
    size_t count = 0;
    auto add = [&](const void* ptr, uint64_t bytes) {
        Range a{};
        if (!range_of(ptr, bytes, a)) return false;
        for (size_t j = 0; j < count; ++j) {
            if (a.begin < dest[j].end && dest[j].begin < a.end) return false;
        }
        dest[count++] = a;
        return true;
    };
    if (!add(out.block_out, p.n_positions * H * 4) ||
        !add(out.k_cache, p.cache_capacity * KV * 4) ||
        !add(out.v_cache, p.cache_capacity * KV * 4) ||
        !out.length_out ||
        reinterpret_cast<uintptr_t>(out.length_out) % alignof(uint64_t) ||
        !add(out.length_out, sizeof(uint64_t))) {
        return MMX_E_INVALID;
    }
    if (tr) {
#define CHECK(name, width) \
        if (tr->name && !(tr->name == out.block_out && &tr->name == &tr->block_out) && \
            !add(tr->name, p.n_positions * (width) * 4)) return MMX_E_INVALID;
        ACTIVATIONS(CHECK)
#undef CHECK
        const uint64_t n = p.n_positions * 8 * (p.past_length + p.n_positions) * 4;
        if ((tr->scores && !add(tr->scores, n)) ||
            (tr->probabilities && !add(tr->probabilities, n))) {
            return MMX_E_INVALID;
        }
    }
    return MMX_OK;
}

} // namespace

extern "C" int mmx_qwen35_attention_v06_run(const mmx_attention_v06_params* pp,
    const mmx_qwen35_attention_inputs* inp, const mmx_qwen35_attention_outputs* outp,
    const mmx_qwen35_attention_trace* trace, void* budget, mmx_qwen35_block_stats* stats) {
    mmx_qwen35_block_stats st{};
    const uint64_t start = mmx::now_ns();
    int rc = MMX_E_INVALID;
    auto* b = static_cast<mmx::MemoryBudget*>(budget);
    uint64_t rejected = 0;
    if (b) rejected = b->stats_v04().rejected_reservations;
    try {
        if (!pp || !inp || !outp || !b) {
            if (stats) { stats->error = MMX_E_INVALID; }
            return MMX_E_INVALID;
        }
        const auto& p = *pp;
        const auto& in = *inp;
        const auto& out = *outp;
        rc = validate_common(p, in, out, trace);
        if (rc != MMX_OK) {
            st.error = rc;
            st.wall_ns = mmx::now_ns() - start;
            if (stats) *stats = st;
            return rc;
        }
        if (cancel_requested(p.cancel_flag)) {
            st.error = MMX_E_CANCELLED;
            st.wall_ns = mmx::now_ns() - start;
            if (stats) *stats = st;
            return MMX_E_CANCELLED;
        }
        const uint64_t P = p.n_positions, N = p.past_length + P;
        st.n_positions = p.n_positions;
        st.tile_size = p.tile_size;
        st.workers = p.workers;
        st.buffer_count = p.buffer_count;
        st.caller_owned_input_bytes = P * H * 4;
        st.caller_owned_output_bytes = P * H * 4;
        st.caller_owned_initial_state_bytes = p.past_length * KV * 8;
        st.caller_owned_final_state_bytes = p.cache_capacity * KV * 8 + sizeof(uint64_t);
        uint64_t act_count = 0;
#define COUNT(name, width) \
        act_count += P * (width); \
        if (trace && trace->name) st.caller_owned_trace_bytes += P * (width) * 4;
        ACTIVATIONS(COUNT)
#undef COUNT
        const uint64_t score_count = P * 8 * N;
        if (trace && trace->scores) {
            act_count += score_count;
            st.caller_owned_trace_bytes += score_count * 4;
        }
        if (trace && trace->probabilities) {
            act_count += score_count;
            st.caller_owned_trace_bytes += score_count * 4;
        }
        act_count += N; // one reused head softmax scratch
        BudgetHold ah, ch, kh, ph;
        if ((rc = ah.acquire(b, kActivations, act_count * 4)) != MMX_OK) {
            st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc;
        }
        if ((rc = ch.acquire(b, kCache, 4608 * 4)) != MMX_OK) {
            st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc;
        }
        if ((rc = kh.acquire(b, kAttentionKv, N * KV * 8)) != MMX_OK) {
            st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc;
        }
        if ((rc = ph.acquire(b, kSchedulerMetadata, std::strlen(p.path) + 1)) != MMX_OK) {
            st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc;
        }
        std::string path(p.path);
        std::vector<float> act(act_count), small(4608), state(N * KV * 2);
        st.runtime_owned_activation_bytes = act_count * 4;
        st.runtime_owned_state_bytes = N * KV * 8;
        st.runtime_owned_small_weight_cache_bytes = 4608 * 4;
        mmx_qwen35_attention_trace a{};
        uint64_t cursor = 0;
#define TAKE(name, width) a.name = act.data() + cursor; cursor += P * (width);
        ACTIVATIONS(TAKE)
#undef TAKE
        if (trace && trace->scores) { a.scores = act.data() + cursor; cursor += score_count; }
        if (trace && trace->probabilities) { a.probabilities = act.data() + cursor; cursor += score_count; }
        float* scratch = act.data() + cursor;
        float* keys = state.data();
        float* values = keys + N * KV;
        if (p.past_length) {
            std::memcpy(keys, in.k_cache, p.past_length * KV * 4);
            std::memcpy(values, in.v_cache, p.past_length * KV * 4);
        }
        auto matrix = [&](int id, const float* x, float* y) {
            const auto& d = p.tensors[id];
            mmx_stream_batch_params mp{};
            mp.type = d.type; mp.cols = d.ne0; mp.rows = d.ne1; mp.x = x; mp.y = y;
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
            st.staging_bytes_peak = std::max(st.staging_bytes_peak, es.staging_bytes_peak_sum);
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
            for (uint64_t i = 0; i < P; ++i) {
                rms_norm_weighted(in.x + i * H, small.data(), a.attn_norm + i * H, H, p.rms_eps);
            }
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
            std::memcpy(keys + (p.past_length + i) * KV, a.k_rope + i * KV, KV * 4);
            std::memcpy(values + (p.past_length + i) * KV, a.v + i * KV, KV * 4);
        }
        st.phase_ns[2] = now_ns() - t;
        t = now_ns();
        for (uint64_t i = 0; i < P; ++i) {
            for (uint64_t h = 0; h < 8; ++h) {
                if (cancel_requested(p.cancel_flag)) {
                    st.error = MMX_E_CANCELLED; st.wall_ns = mmx::now_ns() - start;
                    if (stats) *stats = st;
                    return MMX_E_CANCELLED;
                }
                const uint64_t valid = p.past_length + i + 1, kh = h / 4, base = (i * 8 + h) * N;
                float maximum = -std::numeric_limits<float>::infinity();
                for (uint64_t j = 0; j < valid; ++j) {
                    if ((j & 255) == 0 && cancel_requested(p.cancel_flag)) {
                        st.error = MMX_E_CANCELLED; st.wall_ns = mmx::now_ns() - start;
                        if (stats) *stats = st;
                        return MMX_E_CANCELLED;
                    }
                    double dot = 0;
                    for (uint64_t d = 0; d < D; ++d) {
                        dot += double(a.q_rope[i * H + h * D + d]) * keys[j * KV + kh * D + d];
                    }
                    scratch[j] = float(dot) * 0.0625f;
                    maximum = std::max(maximum, scratch[j]);
                }
                if (a.scores) {
                    std::memcpy(a.scores + base, scratch, valid * 4);
                    std::fill(a.scores + base + valid, a.scores + base + N,
                              -std::numeric_limits<float>::infinity());
                }
                double denominator = 0;
                for (uint64_t j = 0; j < valid; ++j) {
                    scratch[j] = std::exp(scratch[j] - maximum);
                    denominator += scratch[j];
                }
                const float inv = 1.0f / float(denominator);
                for (uint64_t j = 0; j < valid; ++j) scratch[j] *= inv;
                if (a.probabilities) {
                    std::memcpy(a.probabilities + base, scratch, valid * 4);
                    std::fill(a.probabilities + base + valid, a.probabilities + base + N, 0.0f);
                }
                for (uint64_t d = 0; d < D; ++d) {
                    double acc = 0;
                    for (uint64_t j = 0; j < valid; ++j) {
                        acc += double(scratch[j]) * values[j * KV + kh * D + d];
                    }
                    const uint64_t index = i * H + h * D + d;
                    a.attn_context[index] = float(acc);
                    a.gate_sigmoid[index] = 1.0f / (1.0f + std::exp(-a.gate[index]));
                    a.attn_gated[index] = a.attn_context[index] * a.gate_sigmoid[index];
                }
            }
        }
        st.phase_ns[3] = now_ns() - t;
        t = now_ns();
        rc = matrix(MMX_Q35_A_OUTPUT, a.attn_gated, a.attn_out);
        st.phase_ns[4] = now_ns() - t;
        if (rc) { st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc; }
        t = now_ns();
        for (uint64_t i = 0; i < P * H; ++i) a.residual1[i] = in.x[i] + a.attn_out[i];
        for (uint64_t i = 0; i < P; ++i) {
            rms_norm_weighted(a.residual1 + i * H, small.data() + H, a.post_norm + i * H, H, p.rms_eps);
        }
        st.phase_ns[5] = now_ns() - t;
        t = now_ns();
        rc = matrix(MMX_Q35_A_FFN_GATE, a.post_norm, a.ffn_gate);
        if (!rc) rc = matrix(MMX_Q35_A_FFN_UP, a.post_norm, a.ffn_up);
        if (!rc) {
            for (uint64_t i = 0; i < P * F; ++i) {
                a.ffn_act[i] = (a.ffn_gate[i] / (1.0f + std::exp(-a.ffn_gate[i]))) * a.ffn_up[i];
            }
        }
        st.phase_ns[6] = now_ns() - t;
        if (rc) { st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc; }
        t = now_ns();
        rc = matrix(MMX_Q35_A_FFN_DOWN, a.ffn_act, a.ffn_down);
        if (!rc) {
            for (uint64_t i = 0; i < P * H; ++i) a.block_out[i] = a.residual1[i] + a.ffn_down[i];
        }
        st.phase_ns[7] = now_ns() - t;
        if (rc) { st.error = rc; st.wall_ns = mmx::now_ns() - start; if (stats) *stats = st; return rc; }
        if (cancel_requested(p.cancel_flag)) {
            st.error = MMX_E_CANCELLED; st.wall_ns = mmx::now_ns() - start;
            if (stats) *stats = st;
                    return MMX_E_CANCELLED;
        }
        // Commit has no fallible operations.
        std::memcpy(out.block_out, a.block_out, P * H * 4);
        const bool alias_k = out.k_cache == in.k_cache;
        const bool alias_v = out.v_cache == in.v_cache;
        if (alias_k && p.past_length) {
            std::memcpy(out.k_cache + p.past_length * KV, keys + p.past_length * KV, P * KV * 4);
        } else {
            std::memcpy(out.k_cache, keys, N * KV * 4);
        }
        if (alias_v && p.past_length) {
            std::memcpy(out.v_cache + p.past_length * KV, values + p.past_length * KV, P * KV * 4);
        } else {
            std::memcpy(out.v_cache, values, N * KV * 4);
        }
        if (trace) {
#define COPY(name, width) if (trace->name) std::memcpy(trace->name, a.name, P * (width) * 4);
            ACTIVATIONS(COPY)
#undef COPY
            if (trace->scores) std::memcpy(trace->scores, a.scores, score_count * 4);
            if (trace->probabilities) std::memcpy(trace->probabilities, a.probabilities, score_count * 4);
        }
        *out.length_out = N;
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

namespace mmx {
int validate_qwen35_attention_v06(const mmx_attention_v06_params& p) {
    mmx_qwen35_attention_inputs in{};
    mmx_qwen35_attention_outputs out{};
    // Validate parameter/schema fields only; buffer validation happens at run.
    if (!p.path || !*p.path || !v06_is_attention_block(p.block_index) ||
        !p.n_positions || p.n_positions > kMaxPositions || !p.tile_size ||
        p.workers < 1 || p.workers > 2 || p.buffer_count < 1 || p.buffer_count > 2 ||
        p.rms_eps != 1.0e-6f || p.rope_freq_base != 10000000.0f ||
        p.rope_dimensions != 64 || !p.cache_capacity || p.cache_capacity > 262144 ||
        p.past_length > p.cache_capacity ||
        p.n_positions > p.cache_capacity - p.past_length ||
        (p.cancel_flag && reinterpret_cast<uintptr_t>(p.cancel_flag) % alignof(int32_t))) {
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
        if (d.ne0 != s.cols || d.ne1 != s.rows || d.bytes != bytes || d.reserved) {
            return MMX_E_INVALID;
        }
    }
    (void)in; (void)out;
    return MMX_OK;
}
} // namespace mmx
