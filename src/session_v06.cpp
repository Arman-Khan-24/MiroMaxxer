// MicroMaxxer v0.6 Stage 2 session: persistent 18 recurrent states + 6
// full-attention KV caches, chunked transactional eval over the verified
// 24-block plan, final RMSNorm, tied Q6_K LM head. No tokenizer, sampling, or
// text generation here.
#include "mmx_session_v06.h"
#include "mmx_session_v08.h"
#include "mmx_session_v09.h"
#include "mmx_resource_v09.h"
#include "mmx_resource_v10.h"
#include "uaim_internal.hpp"
#include "uaim_v10_internal.hpp"
#include "kv_hot_cold_internal.hpp"
#include "attention_v09_internal.hpp"
#include "mmx_eval_v07.h"
#include "mmx_recurrent_v06.h"
#include "mmx_attention_v06.h"
#include "mmx_attention_v08.h"
#include "mmx_kv_cache.h"
#include "mmx_q6k_v06.h"
#include "mmx_qwen35_math_v05.hpp"
#include "mmx_v06_io.hpp"
#include "mmx_engine.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace mmx;

constexpr uint64_t kHidden = MMX_V06_HIDDEN;
constexpr uint64_t kVocab = MMX_V06_VOCAB_SIZE;
constexpr uint64_t kAttnKvWidth = 512;       // 2 KV heads * 256
constexpr uint64_t kAttnLayers = 6;
constexpr uint64_t kRecLayers = 18;
constexpr uint64_t kConvStateFloats = 3 * 6144;          // 18,432
constexpr uint64_t kRecStateFloats = 16 * 128 * 128;     // 262,144
constexpr uint64_t kStateFloatsPerLayer = kConvStateFloats + kRecStateFloats;
constexpr uint64_t kTotalRecStateFloats = kRecLayers * kStateFloatsPerLayer;
constexpr uint64_t kRecStateBytes = kTotalRecStateFloats * sizeof(float);
constexpr uint64_t kKvBytesPerToken = kAttnLayers * 2 * kAttnKvWidth * sizeof(float);
constexpr uint64_t kSessionMetaReserve = 4096;
constexpr uint64_t kLogitsScratchBytes = kVocab * sizeof(float);
constexpr uint64_t kMaxChunk = 16;

struct SessionImpl {
    mmx_model_v06* model{nullptr};
    MemoryBudget* budget{nullptr};
    int32_t* cancel_flag{nullptr};
    uint32_t prefill_chunk{16};
    uint64_t capacity{0};
    uint64_t length{0};
    float* rec_states{nullptr};
    float* kv{nullptr};
    mmx_kv_cache* cache{nullptr};
    float* chunk_k{nullptr};
    float* chunk_v{nullptr};
    int32_t* token_history{nullptr};
    bool use_cache{false};
    float* capture_k{nullptr};
    float* capture_v{nullptr};
    uint64_t capture_tokens{0};
    BudgetHold rec_hold;
    BudgetHold kv_hold;
    BudgetHold meta_hold;
    BudgetHold chunk_hold;
    uint64_t meta_bytes{0};
    mmx_hot_cold* hot_cold{nullptr};
    int32_t poison_error{0};
    mmx_session_v06_profile profile{};
    // UAIM Stage 1 resource identity / admission record (no public ABI change).
    uint64_t uaim_session_id{0};
    uint64_t uaim_kv_id{0};
    uint64_t uaim_overhead_bytes{0};
    uint64_t uaim_overhead_by_category[9]{};
    bool uaim_admitted{false};
    mmx_uaim_admission_decision uaim_plan{};
    // UAIM Stage 2 v10 adaptive-backend admission record.
    bool uaim_v10{false};
    uint32_t uaim_v10_backend{MMX_UAIM_BACKEND_NONE};
    mmx_uaim_admission_decision_v10 uaim_v10_plan{};

    ~SessionImpl() {
        // Single ownership order: coordinator (undo -> cold attention ctx ->
        // cold store, never touching the borrowed hot pointer) is destroyed
        // before the hot cache is destroyed exactly once here.
        if (hot_cold) {
            mmx_hot_cold_destroy(hot_cold);
            hot_cold = nullptr;
        }
        if (cache) {
            mmx_kv_cache_destroy(cache);
            cache = nullptr;
        }
        delete[] rec_states;
        delete[] kv;
        delete[] chunk_k;
        delete[] chunk_v;
        delete[] token_history;
    }
};

struct EvalAccum {
    uint64_t io_ns{0};
    uint64_t io_wait_ns{0};
    uint64_t compute_ns{0};
    uint64_t weights_bytes{0};
};

// v0.7: optional preallocated scratch (workspace). When non-null the eval
// uses buffers owned by the caller and performs no heap allocation or budget
// acquisition in the hot path. When null the legacy v0.6 allocation path runs.
struct EvalScratch {
    float* shadow{nullptr};
    float* hidden{nullptr};
    float* logits{nullptr};
    uint64_t hidden_floats{0};
};

void accumulate_block_stats(const mmx_qwen35_block_stats& bs, EvalAccum& acc) {
    acc.io_ns += bs.io_ns;
    acc.io_wait_ns += bs.io_wait_ns;
    acc.compute_ns += bs.compute_ns;
    acc.weights_bytes += bs.weight_bytes_read;
}

void accumulate_q6k_stats(const mmx_q6k_stats& qs, EvalAccum& acc) {
    acc.io_ns += qs.io_ns;
    acc.io_wait_ns += qs.io_wait_ns;
    acc.compute_ns += qs.compute_ns;
    acc.weights_bytes += qs.bytes_read;
}

int eval_impl_run(SessionImpl& s, const int32_t* token_ids, size_t n_tokens,
                  float* logits_out, size_t logits_capacity,
                  const float** logits_view,
                  EvalScratch* scratch,
                  mmx_session_v06_eval_stats* out_stats,
                  const uint64_t wall_start, const uint64_t rejected_before) {
    s.profile = mmx_session_v06_profile{};
    mmx_session_v06_eval_stats st{};
    auto finish = [&](int code, uint64_t tokens_eval, uint64_t chunks_exec) -> int {
        st.wall_ns = now_ns() - wall_start;
        st.tokens_evaluated = tokens_eval;
        st.prefill_chunks = chunks_exec;
        st.context_length_after = s.length;
        const auto bs = s.budget->stats_v04();
        st.budget_peak_bytes = bs.total_peak;
        st.budget_rejected = bs.rejected_reservations - rejected_before;
        st.error = code;
        if (out_stats) *out_stats = st;
        return code;
    };

    if (!token_ids || n_tokens == 0 || n_tokens > static_cast<size_t>(UINT64_MAX)) {
        return finish(MMX_E_INVALID, 0, 0);
    }
    if (logits_out && logits_capacity < kVocab) {
        return finish(MMX_E_RANGE, 0, 0);
    }
    if (n_tokens > s.capacity - s.length) {
        // Overflow rejected before any allocation or state mutation.
        return finish(MMX_E_RANGE, 0, 0);
    }
    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t id = token_ids[i];
        if (id < 0 || static_cast<uint64_t>(id) >= kVocab) {
            return finish(MMX_E_RANGE, 0, 0);
        }
    }
    if (cancel_requested(s.cancel_flag)) {
        return finish(MMX_E_CANCELLED, 0, 0);
    }

    int rc = MMX_OK;
    struct BackendTx {
        mmx_kv_cache* cache{nullptr};
        bool active{false};
        ~BackendTx() {
            if (cache && active) mmx_kv_cache_rollback_tx(cache);
        }
    } tx{s.hot_cold ? nullptr : s.cache, false};
    if (s.cache) {
        if (s.hot_cold) {
            // Hot cache length is hot-local; coordinator validates
            // hot->length == s.length - C and the cold committed prefix.
            rc = mmx_hot_cold_begin_eval(s.hot_cold, s.length);
            if (rc != MMX_OK) return finish(rc, 0, 0);
        } else {
            mmx_kv_inspect ci{};
            if (mmx_kv_cache_inspect(s.cache, &ci) != MMX_OK ||
                ci.length != s.length) {
                return finish(MMX_E_INVALID, 0, 0);
            }
            rc = mmx_kv_cache_begin_tx(s.cache);
            if (rc != MMX_OK) return finish(rc, 0, 0);
            tx.active = true;
        }
    }

    const uint64_t old_length = s.length;
    const uint64_t chunk_cap = std::min<uint64_t>(s.prefill_chunk, n_tokens);
    const uint64_t hidden_hold_bytes = 2 * chunk_cap * kHidden * sizeof(float);

    const bool need_logits = (logits_out != nullptr) || (logits_view != nullptr);
    BudgetHold shadow_hold, hidden_hold, logits_hold;
    std::vector<float> shadow;
    std::vector<float> hidden;
    std::vector<float> logits_scratch;
    if (scratch) {
        if (scratch->hidden_floats < 2 * chunk_cap * kHidden) {
            return finish(MMX_E_INVALID, 0, 0);
        }
    } else {
        rc = shadow_hold.acquire(s.budget, kRecurrentConvState, kRecStateBytes);
        if (rc != MMX_OK) return finish(rc, 0, 0);
        rc = hidden_hold.acquire(s.budget, kHiddenIo, hidden_hold_bytes);
        if (rc != MMX_OK) return finish(rc, 0, 0);
        if (need_logits) {
            rc = logits_hold.acquire(s.budget, kActivations, kLogitsScratchBytes);
            if (rc != MMX_OK) return finish(rc, 0, 0);
        }
        try {
            shadow.resize(static_cast<size_t>(kTotalRecStateFloats));
            hidden.resize(static_cast<size_t>(2 * chunk_cap * kHidden));
            if (need_logits) logits_scratch.resize(static_cast<size_t>(kVocab));
        } catch (const std::bad_alloc&) {
            return finish(MMX_E_BUDGET, 0, 0);
        } catch (...) {
            return finish(MMX_E_BUDGET, 0, 0);
        }
    }
    float* const shadow_data = scratch ? scratch->shadow : shadow.data();
    float* const hidden_data = scratch ? scratch->hidden : hidden.data();
    float* const logits_data = scratch ? scratch->logits : logits_scratch.data();
    std::memcpy(shadow_data, s.rec_states, kRecStateBytes);

    const ModelPlan& plan = s.model->plan;
    EvalAccum acc;
    uint64_t chunks_executed = 0;
    uint64_t pos_done = 0;
    float* const buf_a = hidden_data;
    float* const buf_b = hidden_data + chunk_cap * kHidden;

    // Embedding row bytes for TileStream tile clamping.
    const uint64_t embed_row_bytes =
        plan.token_embd.ne1 ? plan.token_embd.bytes / plan.token_embd.ne1 : 0;
    const uint64_t embed_tile =
        embed_row_bytes ? std::min<uint64_t>(plan.tile_size, embed_row_bytes)
                        : plan.tile_size;

    while (pos_done < n_tokens && rc == MMX_OK) {
        if (cancel_requested(s.cancel_flag)) { rc = MMX_E_CANCELLED; break; }
        const uint64_t chunk_n = std::min<uint64_t>(chunk_cap, n_tokens - pos_done);
        const uint64_t chunk_start = old_length + pos_done;

        float* cur = buf_a;
        float* nxt = buf_b;

        // Embedding lookup for every position of this chunk.
        for (uint64_t i = 0; i < chunk_n && rc == MMX_OK; ++i) {
            mmx_q6k_embed_params ep{};
            ep.cols = plan.token_embd.ne0;
            ep.rows = plan.token_embd.ne1;
            ep.tile_size = embed_tile;
            ep.buffer_count = plan.buffer_count;
            ep.reserved = 0;
            ep.cancel_flag = s.cancel_flag;
            mmx_q6k_stats qs{};
            const uint64_t t_embed = now_ns();
            rc = mmx_q6k_embed_row(plan.path.c_str(), plan.token_embd.file_offset,
                                   plan.token_embd.bytes, s.budget, &ep,
                                   static_cast<uint64_t>(token_ids[pos_done + i]),
                                   cur + i * kHidden, &qs);
            s.profile.embed_ns += now_ns() - t_embed;
            s.profile.embed_bytes += qs.bytes_read;
            s.profile.embed_tiles += qs.tiles;
            accumulate_q6k_stats(qs, acc);
        }
        if (rc != MMX_OK) break;

        // 24 blocks in order (18 recurrent + 6 attention).
        for (uint32_t b = 0; b < MMX_V06_BLOCK_COUNT && rc == MMX_OK; ++b) {
            if (cancel_requested(s.cancel_flag)) { rc = MMX_E_CANCELLED; break; }
            const ModelPlanBlock& pb = plan.blocks[b];
            if (!pb.is_attention) {
                mmx_recurrent_v06_params rp{};
                rp.path = plan.path.c_str();
                for (int i = 0; i < MMX_QWEN35_TENSOR_COUNT; ++i) {
                    rp.tensors[i] = pb.tensors[i];
                }
                rp.block_index = b;
                rp.n_positions = static_cast<uint32_t>(chunk_n);
                rp.tile_size = plan.tile_size;
                rp.buffer_count = plan.buffer_count;
                rp.workers = plan.workers;
                rp.rms_eps = plan.rms_eps;
                rp.cancel_flag = s.cancel_flag;

                const uint32_t rec_index = b - (b / 4);
                float* layer_state =
                    shadow_data + static_cast<uint64_t>(rec_index) * kStateFloatsPerLayer;
                float* conv = layer_state;
                float* rec = layer_state + kConvStateFloats;

                mmx_qwen35_inputs in{};
                in.x = cur;
                in.conv_state_init = conv;
                in.rec_state_init = rec;
                mmx_qwen35_outputs out{};
                out.block_out = nxt;
                out.conv_state_out = conv;
                out.rec_state_out = rec;
                mmx_qwen35_block_stats bs{};
                const uint64_t t_block = now_ns();
                rc = run_qwen35_recurrent_v06(rp, in, out, nullptr, *s.budget, &bs);
                s.profile.block_ns[b] += now_ns() - t_block;
                s.profile.block_bytes[b] += bs.weight_bytes_read;
                s.profile.block_tiles[b] += bs.tiles;
                accumulate_block_stats(bs, acc);
            } else if (s.cache) {
                const uint64_t attn_index = b / 4;
                const uint64_t layer_stride = s.prefill_chunk * kAttnKvWidth;
                float* nk = s.chunk_k + attn_index * layer_stride;
                float* nv = s.chunk_v + attn_index * layer_stride;
                mmx_attention_v08_params ap{};
                ap.base.path = plan.path.c_str();
                for (int i = 0; i < MMX_Q35_ATTN_TENSOR_COUNT; ++i) {
                    ap.base.tensors[i] = pb.tensors[i];
                }
                ap.base.block_index = b;
                ap.base.n_positions = static_cast<uint32_t>(chunk_n);
                ap.base.tile_size = plan.tile_size;
                ap.base.buffer_count = plan.buffer_count;
                ap.base.workers = plan.workers;
                ap.base.rms_eps = plan.rms_eps;
                ap.base.rope_freq_base = plan.rope_freq_base;
                ap.base.rope_dimensions = plan.rope_dimensions;
                ap.base.cache_capacity = s.capacity;
                ap.base.past_length = chunk_start;
                ap.base.cancel_flag = s.cancel_flag;
                ap.cache = s.cache;
                ap.attn_layer = static_cast<uint32_t>(attn_index);
                mmx_qwen35_block_stats bs{};
                const uint64_t t_block = now_ns();
                if (s.hot_cold) {
                    rc = mmx_qwen35_attention_v09_run(
                        &ap, s.hot_cold, cur, nxt, nk, nv, s.budget, &bs);
                } else {
                    rc = mmx_qwen35_attention_v08_run(&ap, cur, nxt, nk, nv,
                                                      s.budget, &bs);
                }
                s.profile.block_ns[b] += now_ns() - t_block;
                s.profile.block_bytes[b] += bs.weight_bytes_read;
                s.profile.block_tiles[b] += bs.tiles;
                accumulate_block_stats(bs, acc);
            } else {
                const uint64_t attn_index = b / 4;
                const uint64_t layer_kv_stride = 2 * s.capacity * kAttnKvWidth;
                float* k_cache = s.kv + attn_index * layer_kv_stride;
                float* v_cache = k_cache + s.capacity * kAttnKvWidth;

                mmx_attention_v06_params ap{};
                ap.path = plan.path.c_str();
                for (int i = 0; i < MMX_Q35_ATTN_TENSOR_COUNT; ++i) {
                    ap.tensors[i] = pb.tensors[i];
                }
                ap.block_index = b;
                ap.n_positions = static_cast<uint32_t>(chunk_n);
                ap.tile_size = plan.tile_size;
                ap.buffer_count = plan.buffer_count;
                ap.workers = plan.workers;
                ap.rms_eps = plan.rms_eps;
                ap.rope_freq_base = plan.rope_freq_base;
                ap.rope_dimensions = plan.rope_dimensions;
                ap.cache_capacity = s.capacity;
                ap.past_length = chunk_start;
                ap.cancel_flag = s.cancel_flag;

                mmx_qwen35_attention_inputs in{};
                in.x = cur;
                in.k_cache = k_cache;
                in.v_cache = v_cache;
                mmx_qwen35_attention_outputs out{};
                out.block_out = nxt;
                out.k_cache = k_cache;
                out.v_cache = v_cache;
                uint64_t len_tmp = 0;
                out.length_out = &len_tmp;
                mmx_qwen35_block_stats bs{};
                const uint64_t t_block = now_ns();
                rc = mmx_qwen35_attention_v06_run(&ap, &in, &out, nullptr,
                                                  s.budget, &bs);
                s.profile.block_ns[b] += now_ns() - t_block;
                s.profile.block_bytes[b] += bs.weight_bytes_read;
                s.profile.block_tiles[b] += bs.tiles;
                accumulate_block_stats(bs, acc);
            }
            if (rc == MMX_OK) std::swap(cur, nxt);
        }
        if (rc != MMX_OK) break;
        if (s.cache && s.capture_k && s.capture_v &&
            chunk_start + chunk_n <= s.capture_tokens) {
            const uint64_t layer_stride = s.prefill_chunk * kAttnKvWidth;
            for (uint64_t l = 0; l < kAttnLayers; ++l) {
                for (uint64_t i = 0; i < chunk_n; ++i) {
                    std::memcpy(s.capture_k + (l * s.capture_tokens + chunk_start + i) * kAttnKvWidth,
                                s.chunk_k + l * layer_stride + i * kAttnKvWidth,
                                kAttnKvWidth * 4);
                    std::memcpy(s.capture_v + (l * s.capture_tokens + chunk_start + i) * kAttnKvWidth,
                                s.chunk_v + l * layer_stride + i * kAttnKvWidth,
                                kAttnKvWidth * 4);
                }
            }
        }
        if (s.cache) {
            const float* kp[kAttnLayers];
            const float* vp[kAttnLayers];
            const uint64_t layer_stride = s.prefill_chunk * kAttnKvWidth;
            for (uint64_t l = 0; l < kAttnLayers; ++l) {
                kp[l] = s.chunk_k + l * layer_stride;
                vp[l] = s.chunk_v + l * layer_stride;
            }
            if (s.hot_cold) {
                // Coordinator demotes if hot_len + P > H, then appends at
                // hot-local offset hot_len (never global chunk_start).
                rc = mmx_hot_cold_append(s.hot_cold, chunk_start, chunk_n,
                                         kp, vp, s.cancel_flag);
            } else {
                rc = mmx_kv_cache_append(s.cache, chunk_start, chunk_n, kp,
                                         vp, s.cancel_flag);
            }
            if (rc != MMX_OK) break;
        }
        ++chunks_executed;
        pos_done += chunk_n;

        // Final position of the last chunk feeds the final norm + LM head.
        if (pos_done == n_tokens && need_logits) {
            if (cancel_requested(s.cancel_flag)) { rc = MMX_E_CANCELLED; break; }
            float norm_w[kHidden];
            SmallLoadStats ls;
            const uint64_t t_norm = now_ns();
            rc = load_small_tensor_v06(plan.path, plan.output_norm, norm_w,
                                       plan.tile_size, plan.buffer_count,
                                       s.cancel_flag, *s.budget, &ls);
            acc.weights_bytes += ls.bytes;
            acc.io_ns += ls.io_ns;
            acc.io_wait_ns += ls.io_wait_ns;
            if (rc != MMX_OK) break;

            float normed[kHidden];
            const float* last_hidden = cur + (chunk_n - 1) * kHidden;
            qwen35::rms_norm_weighted(last_hidden, norm_w, normed, kHidden,
                                      plan.rms_eps);
            s.profile.final_norm_ns += now_ns() - t_norm;
            s.profile.final_norm_bytes += ls.bytes;
            if (cancel_requested(s.cancel_flag)) { rc = MMX_E_CANCELLED; break; }

            mmx_q6k_head_params hp{};
            hp.cols = plan.token_embd.ne0;
            hp.rows = plan.token_embd.ne1;
            hp.tile_size = plan.tile_size;
            hp.buffer_count = plan.buffer_count;
            hp.workers = plan.workers;
            hp.cancel_flag = s.cancel_flag;
            mmx_q6k_stats qs{};
            const uint64_t t_head = now_ns();
            rc = mmx_q6k_tied_head(plan.path.c_str(), plan.token_embd.file_offset,
                                   plan.token_embd.bytes, s.budget, &hp, normed,
                                   logits_data, &qs);
            s.profile.tied_head_ns += now_ns() - t_head;
            s.profile.tied_head_bytes += qs.bytes_read;
            s.profile.tied_head_tiles += qs.tiles;
            accumulate_q6k_stats(qs, acc);
        }
    }

    if (rc == MMX_OK && cancel_requested(s.cancel_flag)) rc = MMX_E_CANCELLED;

    st.io_ns = acc.io_ns;
    st.io_wait_ns = acc.io_wait_ns;
    st.compute_ns = acc.compute_ns;
    st.weights_bytes_read = acc.weights_bytes;

    if (rc != MMX_OK) {
        return finish(rc, 0, chunks_executed);
    }

    s.profile.chunks = chunks_executed;
    s.profile.tokens = n_tokens;
    if (s.cache) {
        if (s.hot_cold) {
            rc = mmx_hot_cold_commit_eval(s.hot_cold);
            if (rc != MMX_OK) return finish(rc, 0, chunks_executed);
        } else {
            rc = mmx_kv_cache_commit_tx(s.cache);
            if (rc != MMX_OK) return finish(rc, 0, chunks_executed);
            tx.active = false;
        }
    }
    // Commit: no fallible operations, no cancellation beyond this point.
    std::memcpy(s.rec_states, shadow_data, kRecStateBytes);
    s.length = old_length + n_tokens;
    if (s.token_history) {
        for (size_t i = 0; i < n_tokens; ++i)
            s.token_history[old_length + i] = token_ids[i];
    }
    if (logits_out) {
        std::memcpy(logits_out, logits_data, kLogitsScratchBytes);
    }
    if (logits_view) *logits_view = logits_data;
    return finish(MMX_OK, n_tokens, chunks_executed);
}

// Eval wrapper with hot/cold poisoning + abort orchestration. The core
// validation/run path above returns with an active coordinator transaction on
// any error/cancel after begin; abort restores pre-eval hot rows/length and
// truncates the cold savepoint. A failed abort (ftruncate/IO) poisons the
// session with the explicit cleanup error.
int eval_impl(SessionImpl& s, const int32_t* token_ids, size_t n_tokens,
              float* logits_out, size_t logits_capacity,
              const float** logits_view,
              EvalScratch* scratch,
              mmx_session_v06_eval_stats* out_stats,
              const uint64_t wall_start, const uint64_t rejected_before) {
    if (s.hot_cold && s.poison_error != 0) {
        s.profile = mmx_session_v06_profile{};
        if (logits_view) *logits_view = nullptr;
        if (out_stats) {
            *out_stats = mmx_session_v06_eval_stats{};
            out_stats->wall_ns = now_ns() - wall_start;
            out_stats->context_length_after = s.length;
            out_stats->error = s.poison_error;
            const auto bs = s.budget->stats_v04();
            out_stats->budget_peak_bytes = bs.total_peak;
            out_stats->budget_rejected =
                bs.rejected_reservations - rejected_before;
        }
        return s.poison_error;
    }
    int rc = eval_impl_run(s, token_ids, n_tokens, logits_out,
                           logits_capacity, logits_view, scratch, out_stats,
                           wall_start, rejected_before);
    if (s.hot_cold && mmx_hot_cold_tx_active(s.hot_cold)) {
        int arc = mmx_hot_cold_abort_eval(s.hot_cold);
        if (arc != MMX_OK) {
            s.poison_error = arc;
            if (out_stats) out_stats->error = arc;
            return arc;
        }
    }
    return rc;
}

} // namespace

struct mmx_session_v06 {
    SessionImpl impl;
};

namespace {

std::atomic<uint64_t> g_uaim_next_id{1};

uint64_t alloc_uaim_id() {
    uint64_t v = g_uaim_next_id.fetch_add(1, std::memory_order_relaxed);
    if (v == 0) v = g_uaim_next_id.fetch_add(1, std::memory_order_relaxed);
    return v;
}

constexpr uint64_t kUaimHotRowBytes =
    kAttnLayers * (2 * kAttnKvWidth + 2 * 2 * sizeof(float)); // 6240

uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

int create_v09_session_impl(mmx_model_v06* model, void* budget_ptr,
                            const mmx_session_v09_config* config,
                            const mmx_uaim_admission_decision* admission,
                            mmx_session_v06** out, int* err) {
    if (err) *err = MMX_E_INVALID;
    if (out) *out = nullptr;
    if (!model || !budget_ptr || !config || !out) return MMX_E_INVALID;
    auto* budget = static_cast<MemoryBudget*>(budget_ptr);
    mmx_session_v09_config cfg = *config;
    if (cfg.flags != 0 || cfg.kv.flags != 0 || cfg.kv.reserved != 0 ||
        cfg.kv.kind != MMX_KV_KIND_INT8)
        return MMX_E_INVALID;
    if (cfg.prefill_chunk == 0) cfg.prefill_chunk = 16;
    if (cfg.prefill_chunk > kMaxChunk) return MMX_E_INVALID;
    if (cfg.cancel_flag &&
        (reinterpret_cast<uintptr_t>(cfg.cancel_flag) % alignof(int32_t)) != 0)
        return MMX_E_INVALID;
    const uint64_t capacity = model->context_capacity;
    if (capacity == 0 || capacity > MMX_V06_MAX_CONTEXT_CAPACITY)
        return MMX_E_INVALID;
    if (cfg.block_tokens == 0 || cfg.block_tokens > 256)
        return MMX_E_INVALID;
    if (cfg.evict_tokens == 0 || cfg.evict_tokens < cfg.block_tokens ||
        (cfg.evict_tokens % cfg.block_tokens) != 0)
        return MMX_E_INVALID;
    const uint64_t B = cfg.block_tokens;
    const uint64_t E = cfg.evict_tokens;
    const uint64_t H = cfg.hot_capacity;
    if (H < B || H < E + uint64_t(cfg.prefill_chunk) ||
        H > capacity)
        return MMX_E_INVALID;
    const uint64_t required_blocks = 6ull * ((capacity + B - 1) / B);
    if (required_blocks > MMX_COLD_STORE_MAX_BLOCKS) return MMX_E_INVALID;
    uint64_t max_blocks = cfg.cold_max_blocks;
    if (max_blocks == 0) max_blocks = required_blocks;
    if (max_blocks < required_blocks ||
        max_blocks > MMX_COLD_STORE_MAX_BLOCKS)
        return MMX_E_INVALID;
    if (!cfg.cold_path || !*cfg.cold_path) return MMX_E_INVALID;
    try {
        struct PathCleanup {
            const char* path{nullptr};
            bool armed{false};
            ~PathCleanup() {
                if (armed && path && *path) ::unlink(path);
            }
        } path_guard{cfg.cold_path, false};
        auto s = std::make_unique<mmx_session_v06>();
        SessionImpl& im = s->impl;
        im.model = model;
        im.budget = budget;
        im.cancel_flag = cfg.cancel_flag;
        im.prefill_chunk = cfg.prefill_chunk;
        im.capacity = capacity;
        im.use_cache = true;
        int rc = im.rec_hold.acquire(budget, kRecurrentConvState, kRecStateBytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        const uint64_t meta_bytes = kSessionMetaReserve + model->plan.path.size() +
                                    1 + capacity * sizeof(int32_t);
        rc = im.meta_hold.acquire(budget, kSchedulerMetadata, meta_bytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        im.meta_bytes = meta_bytes;
        rc = mmx_kv_cache_create(budget, &cfg.kv, H, &im.cache, &rc);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        rc = mmx_hot_cold_create(budget, im.cache, capacity, H,
                                 cfg.block_tokens, cfg.evict_tokens,
                                 cfg.prefill_chunk,
                                 static_cast<uint32_t>(max_blocks),
                                 cfg.cold_path, &im.hot_cold);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        // Coordinator created the cold file; unlink it if any later step fails.
        path_guard.armed = true;
        const uint64_t chunk_rows = uint64_t(kAttnLayers) * cfg.prefill_chunk;
        const uint64_t chunk_bytes = chunk_rows * kAttnKvWidth * sizeof(float);
        rc = im.chunk_hold.acquire(budget, kHiddenIo, 2 * chunk_bytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        im.rec_states = new (std::nothrow) float[kTotalRecStateFloats]();
        im.chunk_k = new (std::nothrow) float[chunk_rows * kAttnKvWidth]();
        im.chunk_v = new (std::nothrow) float[chunk_rows * kAttnKvWidth]();
        im.token_history = new (std::nothrow) int32_t[capacity]();
        if (!im.rec_states || !im.chunk_k || !im.chunk_v || !im.token_history) {
            if (err) *err = MMX_E_BUDGET;
            return MMX_E_BUDGET;
        }
        im.length = 0;
        im.uaim_overhead_by_category[kRecurrentConvState] = kRecStateBytes;
        im.uaim_overhead_by_category[kSchedulerMetadata] = meta_bytes;
        im.uaim_overhead_by_category[kHiddenIo] = 2 * chunk_bytes;
        im.uaim_overhead_bytes = kRecStateBytes + meta_bytes + 2 * chunk_bytes;
        im.uaim_session_id = alloc_uaim_id();
        im.uaim_kv_id = alloc_uaim_id();
        if (admission) {
            im.uaim_admitted = true;
            im.uaim_plan = *admission;
        }
        path_guard.armed = false;
        *out = s.release();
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

int create_resident_v10_impl(mmx_model_v06* model, MemoryBudget* budget,
                             uint32_t prefill_chunk, int32_t* cancel_flag,
                             const mmx_uaim_admission_decision_v10* plan,
                             mmx_session_v06** out, int* err) {
    const uint64_t capacity = model->context_capacity;
    try {
        auto s = std::make_unique<mmx_session_v06>();
        SessionImpl& im = s->impl;
        im.model = model;
        im.budget = budget;
        im.cancel_flag = cancel_flag;
        im.prefill_chunk = prefill_chunk;
        im.capacity = capacity;
        im.use_cache = true;
        int rc = im.rec_hold.acquire(budget, kRecurrentConvState, kRecStateBytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        const uint64_t meta_bytes = kSessionMetaReserve + model->plan.path.size() +
                                    1 + capacity * sizeof(int32_t);
        rc = im.meta_hold.acquire(budget, kSchedulerMetadata, meta_bytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        im.meta_bytes = meta_bytes;
        mmx_kv_config kv{};
        kv.kind = MMX_KV_KIND_INT8;
        kv.flags = 0;
        rc = mmx_kv_cache_create(budget, &kv, capacity, &im.cache, &rc);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        const uint64_t chunk_rows = uint64_t(kAttnLayers) * prefill_chunk;
        const uint64_t chunk_bytes = chunk_rows * kAttnKvWidth * sizeof(float);
        rc = im.chunk_hold.acquire(budget, kHiddenIo, 2 * chunk_bytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        im.rec_states = new (std::nothrow) float[kTotalRecStateFloats]();
        im.chunk_k = new (std::nothrow) float[chunk_rows * kAttnKvWidth]();
        im.chunk_v = new (std::nothrow) float[chunk_rows * kAttnKvWidth]();
        im.token_history = new (std::nothrow) int32_t[capacity]();
        if (!im.rec_states || !im.chunk_k || !im.chunk_v || !im.token_history) {
            if (err) *err = MMX_E_BUDGET;
            return MMX_E_BUDGET;
        }
        im.length = 0;
        im.uaim_overhead_by_category[kRecurrentConvState] = kRecStateBytes;
        im.uaim_overhead_by_category[kSchedulerMetadata] = meta_bytes;
        im.uaim_overhead_by_category[kHiddenIo] = 2 * chunk_bytes;
        im.uaim_overhead_bytes = kRecStateBytes + meta_bytes + 2 * chunk_bytes;
        im.uaim_session_id = alloc_uaim_id();
        im.uaim_kv_id = alloc_uaim_id();
        im.uaim_v10 = true;
        im.uaim_v10_backend = MMX_UAIM_BACKEND_RESIDENT_INT8;
        if (plan) im.uaim_v10_plan = *plan;
        *out = s.release();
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

void fill_resident_kv_provider_info(const SessionImpl& s,
                                    const mmx_kv_inspect& ki,
                                    mmx_uaim_kv_provider_info* out) {
    *out = mmx_uaim_kv_provider_info{};
    out->abi_version = MMX_RESOURCE_V10_ABI_VERSION;
    out->implemented = 1;
    out->poisoned = s.poison_error != 0 ? 1u : 0u;
    out->poison_error = s.poison_error;
    out->health = s.poison_error != 0 ? MMX_RESOURCE_HEALTH_POISONED
                                      : MMX_RESOURCE_HEALTH_OK;
    out->kv_kind = MMX_KV_KIND_INT8;
    out->ownership_flags = MMX_UAIM_KV_BORROWS_HOT_CACHE;
    out->hot_capacity = ki.capacity;
    out->hot_tokens = ki.length;
    out->max_positions = s.prefill_chunk;
    out->context_capacity = s.capacity;
    out->logical_length = s.length;
    out->bytes_per_token = kUaimHotRowBytes;
    out->occupied_payload_bytes =
        ki.length > UINT64_MAX / kUaimHotRowBytes
            ? UINT64_MAX
            : ki.length * kUaimHotRowBytes;
    out->hot_data_bytes = ki.data_bytes;
    out->hot_metadata_bytes = ki.metadata_bytes;
    out->hot_scratch_bytes = ki.scratch_bytes;
    out->hot_resident_bytes =
        ki.data_bytes + ki.metadata_bytes + ki.scratch_bytes;
    out->kv_persistent_bytes = out->hot_resident_bytes;
    out->kv_temporary_bytes = 0;
    out->kv_resident_bytes = out->hot_resident_bytes;
    out->kv_peak_bytes = out->hot_resident_bytes;
    out->kv_budget_current[MMX_BUDGET_CACHE] = ki.scratch_bytes;
    out->kv_budget_current[MMX_BUDGET_SCHEDULER_METADATA] = ki.metadata_bytes;
    out->kv_budget_current[MMX_BUDGET_ATTENTION_KV] = ki.data_bytes;
    out->hot_attention_ns = ki.attention_ns;
    out->hot_append_count = ki.append_count;
}

void fill_kv_provider_info(const mmx_session_v09_info& vi,
                           mmx_uaim_kv_provider_info* out) {
    *out = mmx_uaim_kv_provider_info{};
    out->abi_version = MMX_RESOURCE_V09_ABI_VERSION;
    out->implemented = 1;
    out->health = vi.poisoned ? MMX_RESOURCE_HEALTH_POISONED
                              : MMX_RESOURCE_HEALTH_OK;
    out->poisoned = vi.poisoned ? 1u : 0u;
    out->poison_error = vi.poison_error;
    out->kv_kind = MMX_KV_KIND_INT8;
    out->ownership_flags = MMX_UAIM_KV_BORROWS_HOT_CACHE |
                           MMX_UAIM_KV_OWNS_COLD_STORE |
                           MMX_UAIM_KV_OWNS_COLD_ATTENTION |
                           MMX_UAIM_KV_OWNS_COLD_FILE;
    out->hot_capacity = vi.hot_capacity;
    out->hot_tokens = vi.hot_tokens;
    out->cold_tokens = vi.cold_tokens;
    out->cold_committed_blocks = vi.cold_committed_blocks;
    out->block_tokens = vi.block_tokens;
    out->evict_tokens = vi.evict_tokens;
    out->max_positions = vi.max_positions;
    out->context_capacity = vi.context_capacity;
    out->logical_length = vi.logical_length;
    out->cold_max_blocks = vi.cold_max_blocks;

    out->bytes_per_token = kUaimHotRowBytes;
    out->occupied_payload_bytes =
        sat_add_u64(vi.hot_tokens, 0) > UINT64_MAX / kUaimHotRowBytes
            ? UINT64_MAX
            : vi.hot_tokens * kUaimHotRowBytes;
    out->hot_data_bytes = vi.hot_data_bytes;
    out->hot_metadata_bytes = vi.hot_metadata_bytes;
    out->hot_scratch_bytes = vi.hot_scratch_bytes;
    out->hot_resident_bytes = vi.hot_data_bytes + vi.hot_metadata_bytes +
                              vi.hot_scratch_bytes;
    out->coordinator_meta_bytes = vi.coordinator_meta_bytes;
    out->cold_store_meta_bytes = vi.cold_store_meta_bytes;
    out->cold_store_scratch_bytes = vi.cold_store_scratch_bytes;
    out->cold_attention_meta_bytes = vi.cold_attention_meta_bytes;
    out->cold_attention_scratch_bytes = vi.cold_attention_scratch_bytes;
    out->cold_file_bytes = vi.cold_file_bytes;
    out->cold_record_bytes = vi.cold_record_bytes;
    out->cold_marker_bytes = vi.cold_marker_bytes;
    out->undo_bytes_current = vi.undo_bytes_current;
    out->undo_bytes_peak = vi.undo_bytes_peak;
    out->undo_bytes_last_eval = vi.undo_bytes_last_eval;
    out->undo_records_max = vi.undo_records_max;

    // Fixed-lifetime resident KV allocations (everything except lazy undo).
    out->kv_persistent_bytes =
        vi.hot_data_bytes + vi.hot_metadata_bytes + vi.hot_scratch_bytes +
        vi.coordinator_meta_bytes + vi.cold_store_meta_bytes +
        vi.cold_store_scratch_bytes + vi.cold_attention_meta_bytes +
        vi.cold_attention_scratch_bytes;
    out->kv_temporary_bytes = vi.undo_bytes_current;
    out->kv_resident_bytes =
        sat_add_u64(out->kv_persistent_bytes, out->kv_temporary_bytes);
    out->kv_peak_bytes =
        sat_add_u64(out->kv_persistent_bytes, vi.undo_bytes_peak);

    // KV reservation usage by MemoryBudget category (reconciles with holds).
    out->kv_budget_current[MMX_BUDGET_CACHE] =
        vi.hot_scratch_bytes + vi.cold_store_scratch_bytes +
        vi.cold_attention_scratch_bytes + vi.undo_bytes_current;
    out->kv_budget_current[MMX_BUDGET_SCHEDULER_METADATA] =
        vi.hot_metadata_bytes + vi.coordinator_meta_bytes +
        vi.cold_store_meta_bytes + vi.cold_attention_meta_bytes;
    out->kv_budget_current[MMX_BUDGET_ATTENTION_KV] = vi.hot_data_bytes;

    out->cold_bytes_written = vi.cold_bytes_written;
    out->cold_bytes_read = vi.cold_bytes_read;
    out->cold_bytes_truncated = vi.cold_bytes_truncated;
    out->cold_write_calls = vi.cold_write_calls;
    out->cold_read_calls = vi.cold_read_calls;
    out->cold_checksum_ns = vi.cold_checksum_ns;
    out->cold_io_ns = vi.cold_io_ns;
    out->cold_generation = vi.cold_generation;
    out->cold_committed_token_end = vi.cold_committed_token_end;
    out->cold_pending_blocks = vi.cold_pending_blocks;
    out->cold_savepoint_aborts = vi.cold_savepoint_aborts;
    out->cold_resets = vi.cold_resets;

    out->decode_calls = vi.decode_calls;
    out->chunk_decode_calls = vi.chunk_decode_calls;
    out->cold_blocks_read = vi.cold_blocks_read;
    out->cold_attention_bytes_read = vi.cold_attention_bytes_read;
    out->cold_attention_ns = vi.cold_attention_ns;
    out->cold_attention_checksum_ns = vi.cold_attention_checksum_ns;
    out->cold_attention_io_ns = vi.cold_attention_io_ns;
    out->cold_attention_read_io_ns = vi.cold_attention_read_io_ns;
    out->cold_attention_last_blocks = vi.cold_attention_last_blocks;
    out->cold_attention_last_positions = vi.cold_attention_last_positions;
    out->cold_tokens_processed = vi.cold_tokens_processed;
    out->hot_tokens_processed = vi.hot_tokens_processed;

    out->demotions = vi.demotions;
    out->demoted_tokens = vi.demoted_tokens;
    out->evals_committed = vi.evals_committed;
    out->hot_attention_calls = vi.hot_attention_calls;
    out->hot_attention_ns = vi.hot_attention_ns;
    out->hot_append_count = vi.hot_append_count;
    out->demotion_failures = vi.demotion_failures;
    out->savepoint_abort_failures = vi.savepoint_abort_failures;
}

mmx_resource_descriptor build_kv_descriptor(
    const SessionImpl& s, const mmx_uaim_kv_provider_info& kv,
    const mmx_session_v09_info& vi) {
    mmx_resource_descriptor d{};
    d.abi_version = MMX_RESOURCE_V09_ABI_VERSION;
    d.type = MMX_RESOURCE_TYPE_KV;
    d.implemented = 1;
    // SessionImpl is the single owner of the KV subsystem; the provider and
    // coordinator borrow the hot cache and the coordinator owns cold objects.
    d.ownership = MMX_RESOURCE_OWNED;
    d.lifecycle = MMX_RESOURCE_LIFECYCLE_ACTIVE;
    d.health = kv.health;
    d.resource_id = s.uaim_kv_id;
    d.owner_id = s.uaim_session_id;
    d.provider_id = s.uaim_kv_id;
    d.capacity_tokens = vi.hot_capacity;
    d.occupied_tokens = vi.hot_tokens;
    d.cold_blocks = vi.cold_committed_blocks;
    d.capacity_bytes = kv.kv_persistent_bytes;
    d.occupied_bytes = sat_add_u64(kv.occupied_payload_bytes,
                                   kv.kv_temporary_bytes);
    d.reserved_bytes = kv.kv_resident_bytes;
    d.persistent_bytes = kv.kv_persistent_bytes;
    d.temporary_bytes = kv.kv_temporary_bytes;
    d.resident_bytes = kv.kv_resident_bytes;
    d.peak_bytes = kv.kv_peak_bytes;
    d.file_backed_bytes = kv.cold_file_bytes;
    uint32_t mask = 0;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c) {
        d.budget_bytes_by_category[c] = kv.kv_budget_current[c];
        if (kv.kv_budget_current[c] != 0) mask |= (1u << c);
    }
    d.budget_categories_mask = mask;
    return d;
}

mmx_resource_descriptor build_v10_kv_descriptor(
    const SessionImpl& s, const mmx_uaim_kv_provider_info& kv) {
    mmx_resource_descriptor d{};
    d.abi_version = MMX_RESOURCE_V09_ABI_VERSION;
    d.type = MMX_RESOURCE_TYPE_KV;
    d.implemented = 1;
    d.ownership = MMX_RESOURCE_OWNED;
    d.lifecycle = MMX_RESOURCE_LIFECYCLE_ACTIVE;
    d.health = kv.health;
    d.resource_id = s.uaim_kv_id;
    d.owner_id = s.uaim_session_id;
    d.provider_id = s.uaim_kv_id;
    d.capacity_tokens = kv.hot_capacity;
    d.occupied_tokens = kv.hot_tokens;
    d.cold_blocks = kv.cold_committed_blocks;
    d.capacity_bytes = kv.kv_persistent_bytes;
    d.occupied_bytes = sat_add_u64(kv.occupied_payload_bytes,
                                   kv.kv_temporary_bytes);
    d.reserved_bytes = kv.kv_resident_bytes;
    d.persistent_bytes = kv.kv_persistent_bytes;
    d.temporary_bytes = kv.kv_temporary_bytes;
    d.resident_bytes = kv.kv_resident_bytes;
    d.peak_bytes = kv.kv_peak_bytes;
    d.file_backed_bytes = kv.cold_file_bytes;
    uint32_t mask = 0;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c) {
        d.budget_bytes_by_category[c] = kv.kv_budget_current[c];
        if (kv.kv_budget_current[c] != 0) mask |= (1u << c);
    }
    d.budget_categories_mask = mask;
    return d;
}

int append_uaim_resource_inspect(const mmx_session_v06* session,
                                 mmx_uaim_resource_snapshot* out) {
    if (!session || !out || !session->impl.hot_cold) return MMX_E_INVALID;
    const SessionImpl& s = session->impl;
    mmx_session_v09_info vi{};
    int rc = mmx_session_v09_inspect(session, &vi);
    if (rc != MMX_OK) return rc;
    const mmx::BudgetLimitsSnapshot bs = s.budget->snapshot();

    *out = mmx_uaim_resource_snapshot{};
    out->abi_version = MMX_RESOURCE_V09_ABI_VERSION;
    out->snapshot_version = MMX_UAIM_SNAPSHOT_VERSION;
    out->admitted = s.uaim_admitted ? 1u : 0u;
    out->policy = s.uaim_admitted ? s.uaim_plan.policy
                                  : static_cast<uint32_t>(MMX_UAIM_POLICY_NONE);
    out->poisoned = vi.poisoned ? 1u : 0u;
    out->poison_error = vi.poison_error;
    out->health = vi.poisoned ? MMX_RESOURCE_HEALTH_POISONED
                              : MMX_RESOURCE_HEALTH_OK;
    out->resource_count = 1;
    out->session_id = s.uaim_session_id;
    out->kv_resource_id = s.uaim_kv_id;

    out->hot_capacity = vi.hot_capacity;
    out->block_tokens = vi.block_tokens;
    out->evict_tokens = vi.evict_tokens;
    out->prefill_chunk = vi.prefill_chunk;
    out->context_capacity = vi.context_capacity;
    out->cold_max_blocks = vi.cold_max_blocks;
    out->logical_length = vi.logical_length;
    out->cold_tokens = vi.cold_tokens;
    out->hot_tokens = vi.hot_tokens;

    fill_kv_provider_info(vi, &out->kv);
    out->resources[0] = build_kv_descriptor(s, out->kv, vi);

    out->total_managed_resident_bytes = out->resources[0].resident_bytes;
    out->total_managed_persistent_bytes = out->resources[0].persistent_bytes;
    out->total_managed_temporary_bytes = out->resources[0].temporary_bytes;
    out->total_managed_peak_bytes = out->resources[0].peak_bytes;
    out->total_managed_reserved_bytes = out->resources[0].reserved_bytes;
    out->total_managed_file_backed_bytes = out->resources[0].file_backed_bytes;

    out->session_overhead_resident_bytes = s.uaim_overhead_bytes;
    out->session_overhead_persistent_bytes = s.uaim_overhead_bytes;
    out->session_managed_resident_bytes =
        sat_add_u64(out->total_managed_resident_bytes,
                    out->session_overhead_resident_bytes);
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c)
        out->session_overhead_by_category[c] = s.uaim_overhead_by_category[c];

    out->budget_total_limit = bs.total_limit;
    out->budget_total_current = bs.total_current;
    out->budget_total_peak = bs.total_peak;
    out->budget_rejected_reservations = bs.rejected;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c) {
        out->budget_category_current[c] = bs.current[c];
        out->budget_category_peak[c] = bs.peak[c];
        out->budget_category_limit[c] = bs.category_limit[c];
    }
    if (s.uaim_admitted) out->admission = s.uaim_plan;
    else out->admission.policy = MMX_UAIM_POLICY_NONE;
    return MMX_OK;
}

bool admission_decision_equal(const mmx_uaim_admission_decision& a,
                              const mmx_uaim_admission_decision& b) {
    if (a.abi_version != b.abi_version || a.admitted != b.admitted ||
        a.policy != b.policy || a.reason != b.reason ||
        a.prefill_chunk != b.prefill_chunk ||
        a.block_tokens != b.block_tokens || a.evict_tokens != b.evict_tokens ||
        a.flags != b.flags || a.error != b.error ||
        a.reserved0 != b.reserved0 ||
        a.context_capacity != b.context_capacity ||
        a.model_path_bytes != b.model_path_bytes ||
        a.chosen_hot_capacity != b.chosen_hot_capacity ||
        a.min_hot_capacity != b.min_hot_capacity ||
        a.max_hot_capacity != b.max_hot_capacity ||
        a.requested_hot_capacity != b.requested_hot_capacity ||
        a.cold_max_blocks != b.cold_max_blocks ||
        a.required_blocks != b.required_blocks ||
        a.reserve_bytes != b.reserve_bytes ||
        a.candidates_checked != b.candidates_checked ||
        a.budget_total_limit != b.budget_total_limit ||
        a.budget_total_current != b.budget_total_current ||
        a.budget_total_peak != b.budget_total_peak ||
        a.budget_rejected_reservations != b.budget_rejected_reservations ||
        a.budget_available_bytes != b.budget_available_bytes ||
        a.footprint_total != b.footprint_total ||
        a.footprint_persistent_bytes != b.footprint_persistent_bytes ||
        a.footprint_temporary_bytes != b.footprint_temporary_bytes)
        return false;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c) {
        if (a.budget_current_by_category[c] !=
                b.budget_current_by_category[c] ||
            a.budget_limit_by_category[c] != b.budget_limit_by_category[c] ||
            a.footprint_by_category[c] != b.footprint_by_category[c])
            return false;
    }
    return true;
}

} // namespace


struct mmx_eval_v07_workspace {
    mmx_session_v06* session{nullptr};
    mmx::MemoryBudget* budget{nullptr};
    float* shadow{nullptr};
    float* hidden{nullptr};
    float* logits{nullptr};
    uint64_t hidden_floats{0};
    mmx::BudgetHold shadow_hold;
    mmx::BudgetHold hidden_hold;
    mmx::BudgetHold logits_hold;
    bool busy{false};

    ~mmx_eval_v07_workspace() {
        delete[] shadow;
        delete[] hidden;
        delete[] logits;
    }
};

namespace mmx {

int session_v09_plan_fixed_footprint(uint64_t capacity, uint64_t path_bytes,
                                     uint32_t prefill_chunk,
                                     SessionV09FixedFootprint* out) {
    if (!out || capacity == 0 || capacity > MMX_V06_MAX_CONTEXT_CAPACITY ||
        prefill_chunk == 0 || prefill_chunk > 16 || path_bytes == 0)
        return MMX_E_INVALID;
    uint64_t meta = 0;
    if (path_bytes > UINT64_MAX - kSessionMetaReserve) return MMX_E_RANGE;
    meta = kSessionMetaReserve + path_bytes;
    uint64_t hist = 0;
    if (capacity > UINT64_MAX / sizeof(int32_t)) return MMX_E_RANGE;
    hist = capacity * sizeof(int32_t);
    if (meta > UINT64_MAX - hist) return MMX_E_RANGE;
    meta += hist;
    uint64_t chunk = 0;
    // 2 * 6 layers * P * 512 floats * 4 bytes
    if (prefill_chunk > UINT64_MAX / (2ull * kAttnLayers * kAttnKvWidth *
                                      sizeof(float)))
        return MMX_E_RANGE;
    chunk = 2ull * kAttnLayers * prefill_chunk * kAttnKvWidth * sizeof(float);
    out->rec_bytes = kRecStateBytes;
    out->session_meta_bytes = meta;
    out->chunk_bytes = chunk;
    return MMX_OK;
}

} // namespace mmx

extern "C" {

int mmx_session_v06_create(mmx_model_v06* model, void* budget_ptr,
                           const mmx_session_v06_config* config,
                           mmx_session_v06** out, int* err) {
    if (err) *err = MMX_E_INVALID;
    if (out) *out = nullptr;
    if (!model || !budget_ptr || !out) return MMX_E_INVALID;
    auto* budget = static_cast<MemoryBudget*>(budget_ptr);
    mmx_session_v06_config cfg{};
    if (config) cfg = *config;
    if (cfg.flags != 0) return MMX_E_INVALID;
    if (cfg.prefill_chunk == 0) cfg.prefill_chunk = 16;
    if (cfg.prefill_chunk > kMaxChunk) return MMX_E_INVALID;
    if (cfg.cancel_flag &&
        (reinterpret_cast<uintptr_t>(cfg.cancel_flag) % alignof(int32_t)) != 0) {
        return MMX_E_INVALID;
    }
    const uint64_t capacity = model->context_capacity;
    if (capacity == 0 || capacity > MMX_V06_MAX_CONTEXT_CAPACITY) {
        return MMX_E_INVALID;
    }
    try {
        auto s = std::make_unique<mmx_session_v06>();
        s->impl.model = model;
        s->impl.budget = budget;
        s->impl.cancel_flag = cfg.cancel_flag;
        s->impl.prefill_chunk = cfg.prefill_chunk;
        s->impl.capacity = capacity;

        int rc = s->impl.rec_hold.acquire(budget, kRecurrentConvState, kRecStateBytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        const uint64_t kv_bytes = capacity * kKvBytesPerToken;
        rc = s->impl.kv_hold.acquire(budget, kAttentionKv, kv_bytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }

        // Session metadata hold covers the fixed small bookkeeping struct plus
        // the path copy reserve.
        const uint64_t meta_bytes = kSessionMetaReserve + model->plan.path.size() + 1;
        rc = s->impl.meta_hold.acquire(budget, kSchedulerMetadata, meta_bytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        s->impl.meta_bytes = meta_bytes;

        s->impl.rec_states = new (std::nothrow) float[kTotalRecStateFloats]();
        const uint64_t kv_floats = capacity * kAttnLayers * 2 * kAttnKvWidth;
        s->impl.kv = new (std::nothrow) float[kv_floats]();
        if (!s->impl.rec_states || !s->impl.kv) {
            if (err) *err = MMX_E_BUDGET;
            return MMX_E_BUDGET;
        }
        s->impl.length = 0;
        *out = s.release();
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

void mmx_session_v06_destroy(mmx_session_v06* session) { delete session; }

int mmx_session_v06_reset(mmx_session_v06* session) {
    if (!session) return MMX_E_INVALID;
    SessionImpl& s = session->impl;
    if (s.poison_error != 0) return s.poison_error;
    if (!s.rec_states || (!s.kv && !s.cache)) return MMX_E_STATE;
    if (s.hot_cold) {
        // Cold reset_empty first while recurrent/hot/length remain unchanged;
        // failure returns with the whole session untouched.
        int rc = mmx_hot_cold_reset(s.hot_cold);
        if (rc != MMX_OK) return rc;
        std::memset(s.rec_states, 0, kRecStateBytes);
        rc = mmx_kv_cache_reset(s.cache);
        if (rc != MMX_OK) {
            s.poison_error = rc;
            return rc;
        }
        s.length = 0;
        return MMX_OK;
    }
    std::memset(s.rec_states, 0, kRecStateBytes);
    if (s.cache) {
        const int rc = mmx_kv_cache_reset(s.cache);
        if (rc != MMX_OK) return rc;
    } else {
        const uint64_t kv_bytes = s.capacity * kKvBytesPerToken;
        std::memset(s.kv, 0, static_cast<size_t>(kv_bytes));
    }
    s.length = 0;
    return MMX_OK;
}

int mmx_session_v06_eval(mmx_session_v06* session,
                         const int32_t* token_ids, size_t n_tokens,
                         float* logits_out, size_t logits_capacity,
                         mmx_session_v06_eval_stats* stats) {
    if (stats) *stats = mmx_session_v06_eval_stats{};
    if (!session || !session->impl.budget) {
        if (stats) stats->error = MMX_E_INVALID;
        return MMX_E_INVALID;
    }
    SessionImpl& s = session->impl;
    const uint64_t wall_start = now_ns();
    const uint64_t rejected_before = s.budget->stats_v04().rejected_reservations;
    int rc = MMX_E_INVALID;
    try {
        rc = eval_impl(s, token_ids, n_tokens, logits_out, logits_capacity,
                       nullptr, nullptr, stats, wall_start, rejected_before);
    } catch (const std::bad_alloc&) {
        rc = MMX_E_BUDGET;
        if (stats) {
            stats->error = rc;
            stats->wall_ns = now_ns() - wall_start;
            stats->context_length_after = s.length;
            const auto bs = s.budget->stats_v04();
            stats->budget_peak_bytes = bs.total_peak;
            stats->budget_rejected = bs.rejected_reservations - rejected_before;
        }
    } catch (...) {
        rc = MMX_E_INVALID;
        if (stats) stats->error = rc;
    }
    return rc;
}

int mmx_session_v06_last_profile(const mmx_session_v06* session,
                                 mmx_session_v06_profile* out) {
    if (!session || !out) return MMX_E_INVALID;
    *out = session->impl.profile;
    return MMX_OK;
}

int mmx_session_v07_context_info(const mmx_session_v06* session,
                                 uint64_t* length, uint64_t* capacity,
                                 uint32_t* prefill_chunk) {
    if (!session) return MMX_E_INVALID;
    if (length) *length = session->impl.length;
    if (capacity) *capacity = session->impl.capacity;
    if (prefill_chunk) *prefill_chunk = session->impl.prefill_chunk;
    return MMX_OK;
}

int mmx_eval_v07_workspace_create(mmx_session_v06* session, void* budget_ptr,
                                  mmx_eval_v07_workspace** out, int* err) {
    if (err) *err = MMX_E_INVALID;
    if (out) *out = nullptr;
    if (!session || !budget_ptr || !out) return MMX_E_INVALID;
    auto* budget = static_cast<mmx::MemoryBudget*>(budget_ptr);
    SessionImpl& s = session->impl;
    if (s.budget != budget) return MMX_E_INVALID;
    try {
        auto w = std::make_unique<mmx_eval_v07_workspace>();
        w->session = session;
        w->budget = budget;
        w->hidden_floats = 2ull * s.prefill_chunk * kHidden;
        const uint64_t hidden_bytes = w->hidden_floats * sizeof(float);
        int rc = w->shadow_hold.acquire(budget, mmx::kRecurrentConvState,
                                        kRecStateBytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        rc = w->hidden_hold.acquire(budget, mmx::kHiddenIo, hidden_bytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        rc = w->logits_hold.acquire(budget, mmx::kActivations,
                                    kLogitsScratchBytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        w->shadow = new (std::nothrow) float[kTotalRecStateFloats]();
        w->hidden = new (std::nothrow) float[w->hidden_floats]();
        w->logits = new (std::nothrow) float[kVocab]();
        if (!w->shadow || !w->hidden || !w->logits) {
            if (err) *err = MMX_E_BUDGET;
            return MMX_E_BUDGET;
        }
        *out = w.release();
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

void mmx_eval_v07_workspace_destroy(mmx_eval_v07_workspace* ws) {
    delete ws;
}

int mmx_session_v07_eval(mmx_session_v06* session, mmx_eval_v07_workspace* ws,
                         const int32_t* token_ids, size_t n_tokens,
                         float* logits_out, size_t logits_capacity,
                         const float** logits_view,
                         mmx_session_v06_eval_stats* stats) {
    if (stats) *stats = mmx_session_v06_eval_stats{};
    if (logits_view) *logits_view = nullptr;
    if (!session || !session->impl.budget || !ws) {
        if (stats) stats->error = MMX_E_INVALID;
        return MMX_E_INVALID;
    }
    if (ws->session != session || ws->budget != session->impl.budget) {
        if (stats) stats->error = MMX_E_INVALID;
        return MMX_E_INVALID;
    }
    if (ws->busy) {
        if (stats) stats->error = MMX_E_BUSY;
        return MMX_E_BUSY;
    }
    ws->busy = true;
    struct BusyReset {
        bool& flag;
        ~BusyReset() { flag = false; }
    } busy_reset{ws->busy};
    SessionImpl& s = session->impl;
    EvalScratch scratch{ws->shadow, ws->hidden, ws->logits, ws->hidden_floats};
    const uint64_t wall_start = now_ns();
    const uint64_t rejected_before = s.budget->stats_v04().rejected_reservations;
    int rc = MMX_E_INVALID;
    try {
        rc = eval_impl(s, token_ids, n_tokens, logits_out, logits_capacity,
                       logits_view, &scratch, stats, wall_start, rejected_before);
    } catch (const std::bad_alloc&) {
        rc = MMX_E_BUDGET;
        if (stats) {
            stats->error = rc;
            stats->wall_ns = now_ns() - wall_start;
            stats->context_length_after = s.length;
            const auto bs = s.budget->stats_v04();
            stats->budget_peak_bytes = bs.total_peak;
            stats->budget_rejected = bs.rejected_reservations - rejected_before;
        }
    } catch (...) {
        rc = MMX_E_INVALID;
        if (stats) stats->error = rc;
    }
    return rc;
}

int mmx_session_v08_create(mmx_model_v06* model, void* budget_ptr,
                           const mmx_session_v08_config* config,
                           mmx_session_v06** out, int* err) {
    if (err) *err = MMX_E_INVALID;
    if (out) *out = nullptr;
    if (!model || !budget_ptr || !out) return MMX_E_INVALID;
    auto* budget = static_cast<MemoryBudget*>(budget_ptr);
    mmx_session_v08_config cfg{};
    if (config) cfg = *config;
    if (cfg.prefill_chunk == 0) cfg.prefill_chunk = 16;
    if (cfg.prefill_chunk > kMaxChunk) return MMX_E_INVALID;
    if (cfg.cancel_flag &&
        (reinterpret_cast<uintptr_t>(cfg.cancel_flag) % alignof(int32_t)) != 0) {
        return MMX_E_INVALID;
    }
    const uint64_t capacity = model->context_capacity;
    if (capacity == 0 || capacity > MMX_V06_MAX_CONTEXT_CAPACITY) {
        return MMX_E_INVALID;
    }
    try {
        auto s = std::make_unique<mmx_session_v06>();
        SessionImpl& im = s->impl;
        im.model = model;
        im.budget = budget;
        im.cancel_flag = cfg.cancel_flag;
        im.prefill_chunk = cfg.prefill_chunk;
        im.capacity = capacity;
        im.use_cache = true;
        int rc = im.rec_hold.acquire(budget, kRecurrentConvState, kRecStateBytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        const uint64_t meta_bytes = kSessionMetaReserve + model->plan.path.size() +
                                    1 + capacity * sizeof(int32_t);
        rc = im.meta_hold.acquire(budget, kSchedulerMetadata, meta_bytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        im.meta_bytes = meta_bytes;
        rc = mmx_kv_cache_create(budget, &cfg.kv, capacity, &im.cache, &rc);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        const uint64_t chunk_rows = uint64_t(kAttnLayers) * cfg.prefill_chunk;
        const uint64_t chunk_bytes = chunk_rows * kAttnKvWidth * sizeof(float);
        rc = im.chunk_hold.acquire(budget, kHiddenIo, 2 * chunk_bytes);
        if (rc != MMX_OK) { if (err) *err = rc; return rc; }
        im.rec_states = new (std::nothrow) float[kTotalRecStateFloats]();
        im.chunk_k = new (std::nothrow) float[chunk_rows * kAttnKvWidth]();
        im.chunk_v = new (std::nothrow) float[chunk_rows * kAttnKvWidth]();
        im.token_history = new (std::nothrow) int32_t[capacity]();
        if (!im.rec_states || !im.chunk_k || !im.chunk_v || !im.token_history) {
            if (err) *err = MMX_E_BUDGET;
            return MMX_E_BUDGET;
        }
        im.length = 0;
        *out = s.release();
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

int mmx_session_v09_create(mmx_model_v06* model, void* budget_ptr,
                           const mmx_session_v09_config* config,
                           mmx_session_v06** out, int* err) {
    // Existing v0.9 create semantics are unchanged; it simply records no UAIM
    // admission decision (snapshot reports admitted == 0, policy NONE).
    return create_v09_session_impl(model, budget_ptr, config, nullptr, out,
                                   err);
}

int mmx_session_v09_create_admitted(mmx_model_v06* model, void* budget_ptr,
                                    const mmx_uaim_admission_request* request,
                                    const mmx_uaim_admission_decision* plan,
                                    mmx_session_v06** out, int* err) {
    if (err) *err = MMX_E_INVALID;
    if (out) *out = nullptr;
    if (!model || !budget_ptr || !request || !plan || !out)
        return MMX_E_INVALID;
    const uint64_t model_path_bytes = model->plan.path.size() + 1;
    if (request->abi_version != MMX_RESOURCE_V09_ABI_VERSION ||
        request->flags != 0 || request->reserved0 != 0 ||
        request->reserved1 != 0)
        return MMX_E_INVALID;
    if (request->context_capacity != model->context_capacity ||
        request->model_path_bytes != model_path_bytes)
        return MMX_E_INVALID;
    if (!request->cold_path || !*request->cold_path) return MMX_E_INVALID;
    if (request->cancel_flag &&
        (reinterpret_cast<uintptr_t>(request->cancel_flag) % alignof(int32_t)) != 0)
        return MMX_E_INVALID;

    mmx_uaim_admission_decision fresh{};
    int rc = mmx::uaim_admission_plan_from_budget(budget_ptr, request, &fresh);
    if (rc != MMX_OK) {
        if (err) *err = rc;
        return rc;
    }
    if (plan->abi_version != MMX_RESOURCE_V09_ABI_VERSION ||
        !plan->admitted || !admission_decision_equal(*plan, fresh)) {
        if (err) *err = MMX_E_STATE;
        return MMX_E_STATE;
    }

    mmx_session_v09_config cfg{};
    cfg.prefill_chunk = fresh.prefill_chunk;
    cfg.cancel_flag = request->cancel_flag;
    cfg.kv.kind = MMX_KV_KIND_INT8;
    cfg.kv.flags = 0;
    cfg.hot_capacity = fresh.chosen_hot_capacity;
    cfg.block_tokens = fresh.block_tokens;
    cfg.evict_tokens = fresh.evict_tokens;
    cfg.cold_max_blocks = fresh.cold_max_blocks;
    cfg.cold_path = request->cold_path;
    cfg.flags = 0;
    rc = create_v09_session_impl(model, budget_ptr, &cfg, &fresh, out, err);
    return rc;
}

int mmx_uaim_kv_provider_inspect(const mmx_session_v06* session,
                                 mmx_uaim_kv_provider_info* out) {
    if (!session || !out || !session->impl.hot_cold) return MMX_E_INVALID;
    mmx_session_v09_info vi{};
    int rc = mmx_session_v09_inspect(session, &vi);
    if (rc != MMX_OK) return rc;
    fill_kv_provider_info(vi, out);
    return MMX_OK;
}

int mmx_session_v09_resource_inspect(const mmx_session_v06* session,
                                     mmx_uaim_resource_snapshot* out) {
    if (!session || !out || !session->impl.hot_cold) return MMX_E_INVALID;
    return append_uaim_resource_inspect(session, out);
}

int mmx_session_v09_inspect(const mmx_session_v06* session,
                            mmx_session_v09_info* out) {
    if (!session || !out || !session->impl.hot_cold) return MMX_E_INVALID;
    const SessionImpl& s = session->impl;
    return mmx_hot_cold_fill_info(s.hot_cold, s.cache, s.length,
                                  s.poison_error, out);
}

/* Test-only: returns the borrowed hot cache pointer for a v0.9 session. */
void* mmx_test_session_v09_hot_cache(const mmx_session_v06* session) {
    if (!session || !session->impl.hot_cold) return nullptr;
    return session->impl.cache;
}

int mmx_session_uaim_create_v10(mmx_model_v06* model, void* budget_ptr,
                                const mmx_uaim_admission_request_v10* request,
                                const mmx_uaim_admission_decision_v10* plan,
                                mmx_session_v06** out, int* err) {
    if (err) *err = MMX_E_INVALID;
    if (out) *out = nullptr;
    if (!model || !budget_ptr || !request || !plan || !out)
        return MMX_E_INVALID;
    auto* budget = static_cast<MemoryBudget*>(budget_ptr);
    if (request->cancel_flag &&
        (reinterpret_cast<uintptr_t>(request->cancel_flag) %
         alignof(int32_t)) != 0)
        return MMX_E_INVALID;
    const uint64_t model_path_bytes = model->plan.path.size() + 1;
    if (request->context_capacity != model->context_capacity ||
        request->model_path_bytes != model_path_bytes)
        return MMX_E_INVALID;

    mmx_uaim_admission_decision_v10 fresh{};
    int rc = mmx_uaim_admission_plan_v10(budget_ptr, request, &fresh);
    if (rc != MMX_OK) {
        int out_rc = rc;
        if (rc == MMX_E_BUDGET) out_rc = MMX_E_STATE;
        if (err) *err = out_rc;
        return out_rc;
    }
    if (plan->abi_version != MMX_RESOURCE_V10_ABI_VERSION ||
        plan->plan_version != MMX_UAIM_PLAN_V10_VERSION ||
        !plan->admitted || plan->error != MMX_OK ||
        (plan->selected_backend != MMX_UAIM_BACKEND_RESIDENT_INT8 &&
         plan->selected_backend != MMX_UAIM_BACKEND_HOT_COLD_INT8) ||
        !mmx::uaim_plan_v10_equal(*plan, fresh)) {
        if (err) *err = MMX_E_STATE;
        return MMX_E_STATE;
    }

    if (fresh.selected_backend == MMX_UAIM_BACKEND_RESIDENT_INT8) {
        rc = create_resident_v10_impl(model, budget, fresh.prefill_chunk,
                                      request->cancel_flag, &fresh, out, err);
        if (err) *err = rc;
        return rc;
    }

    if (!request->cold_path || !*request->cold_path) {
        if (err) *err = MMX_E_INVALID;
        return MMX_E_INVALID;
    }
    mmx_session_v09_config cfg{};
    cfg.prefill_chunk = fresh.prefill_chunk;
    cfg.cancel_flag = request->cancel_flag;
    cfg.kv.kind = MMX_KV_KIND_INT8;
    cfg.kv.flags = 0;
    cfg.hot_capacity = fresh.selected_hot_capacity;
    cfg.block_tokens = fresh.selected_block_tokens;
    cfg.evict_tokens = fresh.selected_evict_tokens;
    cfg.cold_max_blocks = fresh.selected_cold_max_blocks;
    cfg.cold_path = request->cold_path;
    cfg.flags = 0;
    rc = create_v09_session_impl(model, budget_ptr, &cfg, nullptr, out, err);
    if (rc == MMX_OK && out && *out) {
        SessionImpl& im = (*out)->impl;
        im.uaim_v10 = true;
        im.uaim_v10_backend = MMX_UAIM_BACKEND_HOT_COLD_INT8;
        im.uaim_v10_plan = fresh;
    }
    if (err) *err = rc;
    return rc;
}

int mmx_uaim_kv_provider_inspect_v10(const mmx_session_v06* session,
                                     mmx_uaim_kv_provider_info* out) {
    if (!session || !out) return MMX_E_INVALID;
    const SessionImpl& s = session->impl;
    if (!s.cache) return MMX_E_INVALID;
    if (s.hot_cold) {
        mmx_session_v09_info vi{};
        int rc = mmx_session_v09_inspect(session, &vi);
        if (rc != MMX_OK) return rc;
        fill_kv_provider_info(vi, out);
        out->abi_version = MMX_RESOURCE_V10_ABI_VERSION;
        return MMX_OK;
    }
    mmx_kv_inspect ki{};
    int rc = mmx_kv_cache_inspect(s.cache, &ki);
    if (rc != MMX_OK) return rc;
    fill_resident_kv_provider_info(s, ki, out);
    return MMX_OK;
}

int mmx_uaim_resident_kv_provider_inspect_v10(
    const mmx_session_v06* session, mmx_uaim_kv_provider_info* out) {
    if (!session || !out) return MMX_E_INVALID;
    const SessionImpl& s = session->impl;
    if (!s.cache || s.hot_cold) return MMX_E_INVALID;
    mmx_kv_inspect ki{};
    int rc = mmx_kv_cache_inspect(s.cache, &ki);
    if (rc != MMX_OK) return rc;
    fill_resident_kv_provider_info(s, ki, out);
    return MMX_OK;
}

int mmx_session_uaim_resource_inspect_v10(
    const mmx_session_v06* session, mmx_uaim_resource_snapshot_v10* out) {
    if (!session || !out) return MMX_E_INVALID;
    const SessionImpl& s = session->impl;
    if (!s.uaim_v10 || !s.cache) return MMX_E_INVALID;
    mmx_uaim_kv_provider_info kv{};
    int rc = mmx_uaim_kv_provider_inspect_v10(session, &kv);
    if (rc != MMX_OK) return rc;
    const mmx::BudgetLimitsSnapshot bs = s.budget->snapshot();

    *out = mmx_uaim_resource_snapshot_v10{};
    out->abi_version = MMX_RESOURCE_V10_ABI_VERSION;
    out->snapshot_version = MMX_UAIM_SNAPSHOT_V10_VERSION;
    out->plan = s.uaim_v10_plan;
    out->admitted = s.uaim_v10_plan.admitted;
    out->requested_backend = s.uaim_v10_plan.requested_backend;
    out->selected_backend = s.uaim_v10_backend;
    out->preference = s.uaim_v10_plan.preference;
    out->admission_reason = s.uaim_v10_plan.reason;
    out->health = kv.health;
    out->poisoned = kv.poisoned;
    out->poison_error = kv.poison_error;
    out->resource_count = 1;
    out->session_id = s.uaim_session_id;
    out->kv_resource_id = s.uaim_kv_id;

    out->context_capacity = s.capacity;
    out->hot_capacity = kv.hot_capacity;
    out->block_tokens = kv.block_tokens;
    out->evict_tokens = kv.evict_tokens;
    out->prefill_chunk = s.prefill_chunk;
    out->max_positions = kv.max_positions;
    out->cold_max_blocks = kv.cold_max_blocks;
    out->logical_length = s.length;
    out->hot_tokens = kv.hot_tokens;
    out->cold_tokens = kv.cold_tokens;
    out->cold_committed_blocks = kv.cold_committed_blocks;

    out->required_evaluation_reserve_bytes =
        s.uaim_v10_plan.required_evaluation_reserve_bytes;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c)
        out->required_evaluation_reserve_by_category[c] =
            s.uaim_v10_plan.required_evaluation_reserve_by_category[c];
    if (s.uaim_v10_plan.resident.evaluated) {
        const auto& f = s.uaim_v10_plan.resident;
        out->resident_create_footprint_bytes = f.predicted_create_total_bytes;
        out->resident_peak_footprint_bytes = f.predicted_peak_total_bytes;
        for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c) {
            out->resident_create_by_category[c] =
                f.predicted_create_by_category[c];
            out->resident_peak_by_category[c] =
                f.predicted_peak_by_category[c];
        }
    }
    if (s.uaim_v10_plan.hot_cold.evaluated) {
        const auto& f = s.uaim_v10_plan.hot_cold;
        out->hot_cold_create_footprint_bytes = f.predicted_create_total_bytes;
        out->hot_cold_peak_footprint_bytes = f.predicted_peak_total_bytes;
        for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c) {
            out->hot_cold_create_by_category[c] =
                f.predicted_create_by_category[c];
            out->hot_cold_peak_by_category[c] =
                f.predicted_peak_by_category[c];
        }
    }
    out->selected_create_footprint_bytes =
        s.uaim_v10_plan.predicted_create_total_bytes;
    out->selected_peak_footprint_bytes =
        s.uaim_v10_plan.predicted_peak_total_bytes;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c) {
        out->selected_create_by_category[c] =
            s.uaim_v10_plan.predicted_create_by_category[c];
        out->selected_peak_by_category[c] =
            s.uaim_v10_plan.predicted_peak_by_category[c];
    }

    out->total_managed_resident_bytes = kv.kv_resident_bytes;
    out->total_managed_persistent_bytes = kv.kv_persistent_bytes;
    out->total_managed_temporary_bytes = kv.kv_temporary_bytes;
    out->total_managed_peak_bytes = kv.kv_peak_bytes;
    out->total_managed_reserved_bytes = kv.kv_resident_bytes;
    out->total_managed_file_backed_bytes = kv.cold_file_bytes;
    out->session_overhead_resident_bytes = s.uaim_overhead_bytes;
    out->session_overhead_persistent_bytes = s.uaim_overhead_bytes;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c)
        out->session_overhead_by_category[c] =
            s.uaim_overhead_by_category[c];
    out->session_managed_resident_bytes =
        sat_add_u64(kv.kv_resident_bytes, s.uaim_overhead_bytes);

    out->resident_data_bytes = kv.hot_data_bytes;
    out->resident_metadata_bytes = kv.hot_metadata_bytes;
    out->resident_scratch_bytes = kv.hot_scratch_bytes;
    out->resident_capacity_tokens = kv.hot_capacity;
    out->resident_occupied_tokens = kv.hot_tokens;

    if (s.uaim_v10_backend == MMX_UAIM_BACKEND_HOT_COLD_INT8) {
        out->cold_store_file_bytes = kv.cold_file_bytes;
        out->cold_record_bytes = kv.cold_record_bytes;
        out->cold_marker_bytes = kv.cold_marker_bytes;
        out->cold_blocks = kv.cold_committed_blocks;
        out->cold_attention_meta_bytes = kv.cold_attention_meta_bytes;
        out->cold_attention_scratch_bytes = kv.cold_attention_scratch_bytes;
        out->cold_undo_current_bytes = kv.undo_bytes_current;
        out->cold_undo_peak_bytes = kv.undo_bytes_peak;
    }
    out->temporary_working_bytes = kv.kv_temporary_bytes;
    out->peak_working_bytes = kv.kv_peak_bytes;

    out->budget_total_limit = bs.total_limit;
    out->budget_total_current = bs.total_current;
    out->budget_total_peak = bs.total_peak;
    out->budget_rejected_reservations = bs.rejected;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c) {
        out->budget_category_current[c] = bs.current[c];
        out->budget_category_peak[c] = bs.peak[c];
        out->budget_category_limit[c] = bs.category_limit[c];
    }
    out->resources[0] = build_v10_kv_descriptor(s, kv);
    out->kv = kv;
    return MMX_OK;
}

int mmx_session_v08_inspect(const mmx_session_v06* session,
                            mmx_kv_inspect* out) {
    if (!session || !out || !session->impl.cache) return MMX_E_INVALID;
    return mmx_kv_cache_inspect(session->impl.cache, out);
}

int mmx_session_v08_rollback(mmx_session_v06* session, uint64_t new_length) {
    if (!session) return MMX_E_INVALID;
    SessionImpl& s = session->impl;
    if (s.poison_error != 0) return s.poison_error;
    if (!s.cache || !s.token_history) return MMX_E_STATE;
    if (new_length > s.length) return MMX_E_RANGE;
    if (new_length == s.length) return MMX_OK;
    int32_t* keep_cancel = s.cancel_flag;
    s.cancel_flag = nullptr;
    int rc = mmx_session_v06_reset(session);
    if (rc != MMX_OK) {
        // Initial reset failure (e.g. cold reset_empty/ftruncate) must leave
        // the session exactly as it was; do not attempt a cleanup reset.
        s.cancel_flag = keep_cancel;
        return rc;
    }
    if (new_length > 0) {
        const uint64_t wall_start = now_ns();
        const uint64_t rejected_before = s.budget->stats_v04().rejected_reservations;
        try {
            rc = eval_impl(s, s.token_history, static_cast<size_t>(new_length),
                           nullptr, 0, nullptr, nullptr, nullptr,
                           wall_start, rejected_before);
        } catch (...) {
            rc = MMX_E_BUDGET;
        }
    }
    s.cancel_flag = keep_cancel;
    if (rc != MMX_OK) {
        int cleanup = mmx_session_v06_reset(session);
        if (s.hot_cold) {
            if (cleanup != MMX_OK) {
                // Cleanup reset failed: never claim length zero; poison the
                // session with the explicit cleanup error until destroy.
                if (s.poison_error == 0) s.poison_error = cleanup;
                return cleanup;
            }
            return rc;
        }
        return rc;
    }
    return MMX_OK;
}

int mmx_session_v08_capture_kv(const mmx_model_v06* model, void* budget,
                               const int32_t* token_ids, size_t n_tokens,
                               float* k_out, float* v_out,
                               mmx_session_v06_eval_stats* stats) {
    if (stats) *stats = mmx_session_v06_eval_stats{};
    if (!model || !budget || !token_ids || n_tokens == 0 || !k_out || !v_out) {
        if (stats) stats->error = MMX_E_INVALID;
        return MMX_E_INVALID;
    }
    if (static_cast<uint64_t>(n_tokens) > MMX_V06_MAX_CONTEXT_CAPACITY) {
        if (stats) stats->error = MMX_E_RANGE;
        return MMX_E_RANGE;
    }
    mmx_session_v08_config cfg{};
    cfg.prefill_chunk = 16;
    cfg.kv.kind = MMX_KV_KIND_EXACT;
    mmx_session_v06* temp = nullptr;
    int rc = MMX_E_INVALID;
    rc = mmx_session_v08_create(const_cast<mmx_model_v06*>(model), budget,
                                &cfg, &temp, &rc);
    if (rc != MMX_OK) {
        if (stats) stats->error = rc;
        return rc;
    }
    SessionImpl& s = temp->impl;
    s.capture_k = k_out;
    s.capture_v = v_out;
    s.capture_tokens = n_tokens;
    rc = mmx_session_v06_eval(temp, token_ids, n_tokens, nullptr, 0, stats);
    mmx_session_v06_destroy(temp);
    return rc;
}

} // extern "C"
