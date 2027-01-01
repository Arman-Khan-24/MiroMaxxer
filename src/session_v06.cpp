// MicroMaxxer v0.6 Stage 2 session: persistent 18 recurrent states + 6
// full-attention KV caches, chunked transactional eval over the verified
// 24-block plan, final RMSNorm, tied Q6_K LM head. No tokenizer, sampling, or
// text generation here.
#include "mmx_session_v06.h"
#include "mmx_session_v08.h"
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
#include <cmath>
#include <cstring>
#include <memory>
#include <new>
#include <string>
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
    mmx_session_v06_profile profile{};

    ~SessionImpl() {
        if (cache) mmx_kv_cache_destroy(cache);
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

int eval_impl(SessionImpl& s, const int32_t* token_ids, size_t n_tokens,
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
    } tx{s.cache, false};
    if (s.cache) {
        mmx_kv_inspect ci{};
        if (mmx_kv_cache_inspect(s.cache, &ci) != MMX_OK || ci.length != s.length) {
            return finish(MMX_E_INVALID, 0, 0);
        }
        rc = mmx_kv_cache_begin_tx(s.cache);
        if (rc != MMX_OK) return finish(rc, 0, 0);
        tx.active = true;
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
                rc = mmx_qwen35_attention_v08_run(&ap, cur, nxt, nk, nv,
                                                  s.budget, &bs);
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
            rc = mmx_kv_cache_append(s.cache, chunk_start, chunk_n, kp, vp,
                                     s.cancel_flag);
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
        rc = mmx_kv_cache_commit_tx(s.cache);
        if (rc != MMX_OK) return finish(rc, 0, chunks_executed);
        tx.active = false;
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

} // namespace

struct mmx_session_v06 {
    SessionImpl impl;
};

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
    if (!s.rec_states || (!s.kv && !s.cache)) return MMX_E_STATE;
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

int mmx_session_v08_inspect(const mmx_session_v06* session,
                            mmx_kv_inspect* out) {
    if (!session || !out || !session->impl.cache) return MMX_E_INVALID;
    return mmx_kv_cache_inspect(session->impl.cache, out);
}

int mmx_session_v08_rollback(mmx_session_v06* session, uint64_t new_length) {
    if (!session) return MMX_E_INVALID;
    SessionImpl& s = session->impl;
    if (!s.cache || !s.token_history) return MMX_E_STATE;
    if (new_length > s.length) return MMX_E_RANGE;
    if (new_length == s.length) return MMX_OK;
    int32_t* keep_cancel = s.cancel_flag;
    s.cancel_flag = nullptr;
    int rc = mmx_session_v06_reset(session);
    if (rc == MMX_OK && new_length > 0) {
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
        mmx_session_v06_reset(session);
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
