// MicroMaxxer v0.7 sampler + autoregressive generator. Greedy / temperature /
// top-k / top-p / repetition penalty, seeded SplitMix64, zero heap allocation
// in the per-token hot path, pluggable tokenizer callbacks, real session eval.
#include "mmx_generate_v07.h"
#include "mmx_tokenizer_v07.h"
#include "mmx_engine.hpp"
#include "mmx_tensor.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>

namespace {

using namespace mmx;

constexpr uint32_t kModelVocab = 248320u;
constexpr uint64_t kMaxPromptBytes = 16ull << 20;

uint64_t splitmix_next(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

} // namespace

struct mmx_sampler_v07 {
    mmx::MemoryBudget* budget{nullptr};
    mmx::BudgetHold hold;
    uint32_t vocab{0};
    uint64_t rng{0};
    uint32_t stamp{0};
    uint32_t* idx{nullptr};
    float* probs{nullptr};
    float* adj{nullptr};
    uint32_t* mark{nullptr};
    uint8_t* block{nullptr};
};

struct mmx_generator_v07 {
    mmx_session_v06* session{nullptr};
    mmx_eval_v07_workspace* ws{nullptr};
    mmx_sampler_v07* sampler{nullptr};
    mmx_tokenizer_v07_callbacks tok{};
    uint64_t capacity{0};
    uint32_t prefill_chunk{0};
    std::vector<int32_t> history;
    std::vector<int32_t> prompt_buf;
    bool busy{false};

    ~mmx_generator_v07() {
        mmx_sampler_v07_destroy(sampler);
        mmx_eval_v07_workspace_destroy(ws);
    }
};

namespace {

int encode_prompt(mmx_generator_v07& g, const mmx_generate_v07_params& p,
                  size_t* n_out, uint64_t* encode_ns) {
    if (p.prompt_ids) {
        *n_out = p.prompt_id_count;
        return MMX_OK;
    }
    if (!p.prompt || p.prompt_len == 0) return MMX_E_INVALID;
    if (p.prompt_len > kMaxPromptBytes) return MMX_E_RANGE;
    if (!g.tok.encode) return MMX_E_UNSUPPORTED;
    const uint64_t t0 = now_ns();
    size_t need = 0;
    int rc = g.tok.encode(g.tok.ctx, p.prompt, p.prompt_len, nullptr, 0,
                          &need, 1u);
    if (rc != MMX_E_RANGE && rc != MMX_OK) {
        if (encode_ns) *encode_ns = now_ns() - t0;
        return rc;
    }
    if (need == 0) {
        if (encode_ns) *encode_ns = now_ns() - t0;
        return MMX_E_INVALID;
    }
    if (need > g.capacity) {
        if (encode_ns) *encode_ns = now_ns() - t0;
        return MMX_E_RANGE;
    }
    try {
        g.prompt_buf.resize(need);
    } catch (const std::bad_alloc&) {
        if (encode_ns) *encode_ns = now_ns() - t0;
        return MMX_E_BUDGET;
    }
    size_t got = 0;
    rc = g.tok.encode(g.tok.ctx, p.prompt, p.prompt_len, g.prompt_buf.data(),
                      need, &got, 1u);
    if (encode_ns) *encode_ns = now_ns() - t0;
    if (rc != MMX_OK) return rc;
    if (got == 0 || got > need) return MMX_E_TOKENIZER;
    *n_out = got;
    return MMX_OK;
}

} // namespace

extern "C" {

void mmx_tokenizer_v07_fill_callbacks(const mmx_tokenizer_v07* tok,
                                      mmx_tokenizer_v07_callbacks* cb) {
    if (!cb) return;
    std::memset(cb, 0, sizeof(*cb));
    if (!tok) return;
    cb->ctx = const_cast<mmx_tokenizer_v07*>(tok);
    cb->encode = [](void* ctx, const char* text, size_t len, int32_t* ids,
                    size_t cap, size_t* n_out, uint32_t flags) -> int {
        return mmx_tokenizer_v07_encode(
            static_cast<const mmx_tokenizer_v07*>(ctx), text, len, ids, cap,
            n_out, flags);
    };
    cb->decode = [](void* ctx, const int32_t* ids, size_t n, char* out,
                    size_t cap, size_t* n_out, uint32_t flags) -> int {
        return mmx_tokenizer_v07_decode(
            static_cast<const mmx_tokenizer_v07*>(ctx), ids, n, out, cap,
            n_out, flags);
    };
    cb->eos_id = mmx_tokenizer_v07_eos_id(tok);
    cb->vocab_size = mmx_tokenizer_v07_vocab_size(tok);
}

void mmx_sampler_v07_default_params(mmx_sampler_v07_params* params) {
    if (!params) return;
    params->temperature = MMX_SAMPLER_V07_DEFAULT_TEMPERATURE;
    params->top_k = MMX_SAMPLER_V07_DEFAULT_TOP_K;
    params->top_p = MMX_SAMPLER_V07_DEFAULT_TOP_P;
    params->repetition_penalty =
        MMX_SAMPLER_V07_DEFAULT_REPETITION_PENALTY;
}

int mmx_sampler_v07_create(void* budget_ptr, uint32_t vocab_size,
                           mmx_sampler_v07** out, int* err) {
    if (err) *err = MMX_E_INVALID;
    if (out) *out = nullptr;
    if (!budget_ptr || !out || vocab_size == 0 || vocab_size > 2000000u) {
        return MMX_E_INVALID;
    }
    auto* budget = static_cast<MemoryBudget*>(budget_ptr);
    const uint64_t bytes = static_cast<uint64_t>(vocab_size) * 16ull;
    try {
        auto s = std::make_unique<mmx_sampler_v07>();
        s->budget = budget;
        s->vocab = vocab_size;
        int rc = s->hold.acquire(budget, kKernelWorkspace, bytes);
        if (rc != MMX_OK) {
            if (err) *err = rc;
            return rc;
        }
        s->block = new (std::nothrow) uint8_t[bytes]();
        if (!s->block) {
            if (err) *err = MMX_E_BUDGET;
            return MMX_E_BUDGET;
        }
        const uint64_t v = vocab_size;
        s->idx = reinterpret_cast<uint32_t*>(s->block);
        s->probs = reinterpret_cast<float*>(s->block + v * sizeof(uint32_t));
        s->adj = reinterpret_cast<float*>(s->block + v * (sizeof(uint32_t) +
                                                         sizeof(float)));
        s->mark = reinterpret_cast<uint32_t*>(
            s->block + v * (sizeof(uint32_t) + 2 * sizeof(float)));
        s->rng = 0;
        s->stamp = 0;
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

void mmx_sampler_v07_destroy(mmx_sampler_v07* sampler) {
    if (!sampler) return;
    delete[] sampler->block;
    delete sampler;
}

int mmx_sampler_v07_seed(mmx_sampler_v07* sampler, uint64_t seed) {
    if (!sampler) return MMX_E_INVALID;
    sampler->rng = seed;
    return MMX_OK;
}

int mmx_sampler_v07_sample(mmx_sampler_v07* sampler,
                           const mmx_sampler_v07_params* params,
                           const float* logits,
                           const int32_t* history, size_t history_len,
                           int32_t* out_token) {
    if (!sampler || !params || !logits || !out_token) return MMX_E_INVALID;
    if (history_len > 0 && !history) return MMX_E_INVALID;
    const uint32_t V = sampler->vocab;
    const float temp = params->temperature;
    const float top_p = params->top_p;
    const float penalty = params->repetition_penalty;
    if (!std::isfinite(temp) || temp < 0.0f) return MMX_E_INVALID;
    if (!std::isfinite(top_p) || top_p < 0.0f || top_p > 1.0f) {
        return MMX_E_INVALID;
    }
    if (!std::isfinite(penalty) || penalty <= 0.0f) return MMX_E_INVALID;
    for (size_t i = 0; i < history_len; ++i) {
        const int32_t h = history[i];
        if (h < 0 || static_cast<uint32_t>(h) >= V) return MMX_E_RANGE;
    }
    for (uint32_t i = 0; i < V; ++i) {
        if (!std::isfinite(logits[i])) return MMX_E_STATE;
    }
    const float* base = logits;
    if (penalty != 1.0f) {
        std::memcpy(sampler->adj, logits, static_cast<size_t>(V) * sizeof(float));
        base = sampler->adj;
        if (++sampler->stamp == 0) {
            std::memset(sampler->mark, 0,
                        static_cast<size_t>(V) * sizeof(uint32_t));
            sampler->stamp = 1;
        }
        const uint32_t stamp = sampler->stamp;
        for (size_t i = 0; i < history_len; ++i) {
            const uint32_t id = static_cast<uint32_t>(history[i]);
            if (sampler->mark[id] == stamp) continue;
            sampler->mark[id] = stamp;
            float l = sampler->adj[id];
            l = (l > 0.0f) ? (l / penalty) : (l * penalty);
            if (!std::isfinite(l)) return MMX_E_STATE;
            sampler->adj[id] = l;
        }
    }

    if (temp == 0.0f) {
        uint32_t best = 0;
        float best_v = base[0];
        for (uint32_t i = 1; i < V; ++i) {
            if (base[i] > best_v) {
                best_v = base[i];
                best = i;
            }
        }
        *out_token = static_cast<int32_t>(best);
        return MMX_OK;
    }

    uint32_t* idx = sampler->idx;
    float* probs = sampler->probs;
    for (uint32_t i = 0; i < V; ++i) idx[i] = i;
    auto cmp = [base](uint32_t a, uint32_t b) {
        const float la = base[a], lb = base[b];
        if (la != lb) return la > lb;
        return a < b;
    };
    uint32_t limit = V;
    if (params->top_k > 0 && params->top_k < V) {
        limit = params->top_k;
        std::partial_sort(idx, idx + limit, idx + V, cmp);
    } else {
        std::sort(idx, idx + limit, cmp);
    }
    const double max_l = static_cast<double>(base[idx[0]]);
    const double inv_t = 1.0 / static_cast<double>(temp);
    for (uint32_t j = 0; j < limit; ++j) {
        probs[j] = static_cast<float>(
            std::exp((static_cast<double>(base[idx[j]]) - max_l) * inv_t));
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double total_all = 0.0;
        for (uint32_t j = 0; j < limit; ++j) total_all += probs[j];
        const double threshold = static_cast<double>(top_p) * total_all;
        double cum = 0.0;
        uint32_t keep = limit;
        for (uint32_t j = 0; j < limit; ++j) {
            cum += probs[j];
            if (cum >= threshold) {
                keep = j + 1;
                break;
            }
        }
        if (keep < limit) {
            limit = keep;
        }
    }
    double total = 0.0;
    for (uint32_t j = 0; j < limit; ++j) total += probs[j];
    const uint64_t r = splitmix_next(sampler->rng);
    const double u = static_cast<double>(r >> 11) *
                     (1.0 / 9007199254740992.0);
    const double target = u * total;
    double cum = 0.0;
    uint32_t chosen = limit - 1;
    for (uint32_t j = 0; j < limit; ++j) {
        cum += probs[j];
        if (target < cum || j + 1 == limit) {
            chosen = j;
            break;
        }
    }
    *out_token = static_cast<int32_t>(idx[chosen]);
    return MMX_OK;
}

int mmx_generate_v07_create(mmx_session_v06* session, void* budget_ptr,
                            const mmx_tokenizer_v07_callbacks* callbacks,
                            mmx_generator_v07** out, int* err) {
    if (err) *err = MMX_E_INVALID;
    if (out) *out = nullptr;
    if (!session || !budget_ptr || !callbacks || !out) return MMX_E_INVALID;
    if (callbacks->vocab_size != kModelVocab) return MMX_E_INVALID;
    if (callbacks->eos_id < -1 ||
        callbacks->eos_id >= static_cast<int32_t>(kModelVocab)) {
        return MMX_E_INVALID;
    }
    try {
        auto g = std::make_unique<mmx_generator_v07>();
        g->session = session;
        g->tok = *callbacks;
        int rc = mmx_session_v07_context_info(session, nullptr, &g->capacity,
                                              &g->prefill_chunk);
        if (rc != MMX_OK || g->capacity == 0) {
            if (err) *err = MMX_E_INVALID;
            return MMX_E_INVALID;
        }
        rc = mmx_eval_v07_workspace_create(session, budget_ptr, &g->ws, &rc);
        if (rc != MMX_OK || !g->ws) {
            if (err) *err = rc;
            return rc;
        }
        rc = mmx_sampler_v07_create(budget_ptr, kModelVocab, &g->sampler, &rc);
        if (rc != MMX_OK || !g->sampler) {
            if (err) *err = rc;
            return rc;
        }
        g->history.resize(static_cast<size_t>(g->capacity));
        *out = g.release();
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

void mmx_generate_v07_destroy(mmx_generator_v07* gen) { delete gen; }

int mmx_generate_v07_generate(mmx_generator_v07* gen,
                              const mmx_generate_v07_params* params,
                              mmx_generate_v07_stats* stats_out) {
    if (stats_out) *stats_out = mmx_generate_v07_stats{};
    if (!gen || !params) return MMX_E_INVALID;
    mmx_generate_v07_stats st{};
    auto finish = [&](int rc, uint64_t total_start) -> int {
        mmx_session_v07_context_info(gen->session, &st.context_length_after,
                                     nullptr, nullptr);
        st.total_ns = now_ns() - total_start;
        if (st.total_ns >= st.encode_ns + st.prefill_ns) {
            st.generation_ns = st.total_ns - st.encode_ns - st.prefill_ns;
            if (st.generation_ns < st.decode_ns) st.generation_ns = st.decode_ns;
        } else {
            st.generation_ns = st.decode_ns;
        }
        st.error = rc;
        if (stats_out) *stats_out = st;
        return rc;
    };

    if (params->flags != 0 || params->max_new_tokens == 0 ||
        !params->out_tokens || params->out_token_cap < params->max_new_tokens ||
        params->stop_id < -1 ||
        params->stop_id >= static_cast<int32_t>(kModelVocab)) {
        st.stop_reason = MMX_GEN_V07_STOP_NONE;
        return finish(MMX_E_INVALID, now_ns());
    }
    if (params->cancel_flag &&
        (reinterpret_cast<uintptr_t>(params->cancel_flag) % alignof(int32_t)) != 0) {
        st.stop_reason = MMX_GEN_V07_STOP_NONE;
        return finish(MMX_E_INVALID, now_ns());
    }
    if (params->out_text && !params->out_text_len) {
        st.stop_reason = MMX_GEN_V07_STOP_NONE;
        return finish(MMX_E_INVALID, now_ns());
    }
    if (params->prompt_ids) {
        if (params->prompt_id_count == 0) {
            st.stop_reason = MMX_GEN_V07_STOP_NONE;
            return finish(MMX_E_INVALID, now_ns());
        }
        if (params->prompt_id_count > gen->capacity) {
            st.stop_reason = MMX_GEN_V07_STOP_NONE;
            return finish(MMX_E_RANGE, now_ns());
        }
        for (size_t i = 0; i < params->prompt_id_count; ++i) {
            const int32_t id = params->prompt_ids[i];
            if (id < 0 || static_cast<uint32_t>(id) >= kModelVocab) {
                st.stop_reason = MMX_GEN_V07_STOP_NONE;
                return finish(MMX_E_RANGE, now_ns());
            }
        }
    } else if (!params->prompt || params->prompt_len == 0) {
        st.stop_reason = MMX_GEN_V07_STOP_NONE;
        return finish(MMX_E_INVALID, now_ns());
    }
    if (gen->busy) {
        st.stop_reason = MMX_GEN_V07_STOP_NONE;
        return finish(MMX_E_BUSY, now_ns());
    }
    if (params->out_text && params->out_text_len) *params->out_text_len = 0;
    gen->busy = true;
    struct BusyReset {
        bool& flag;
        ~BusyReset() { flag = false; }
    } busy_reset{gen->busy};

    const uint64_t total_start = now_ns();
    if (params->cancel_flag && *params->cancel_flag != 0) {
        int rc0 = mmx_session_v06_reset(gen->session);
        if (rc0 != MMX_OK) {
            st.stop_reason = MMX_GEN_V07_STOP_NONE;
            return finish(rc0, total_start);
        }
        st.stop_reason = MMX_GEN_V07_STOP_CANCELLED;
        return finish(MMX_OK, total_start);
    }
    int rc = mmx_sampler_v07_seed(gen->sampler, params->seed);
    if (rc != MMX_OK) {
        st.stop_reason = MMX_GEN_V07_STOP_NONE;
        return finish(rc, total_start);
    }
    rc = mmx_session_v06_reset(gen->session);
    if (rc != MMX_OK) {
        st.stop_reason = MMX_GEN_V07_STOP_NONE;
        return finish(rc, total_start);
    }

    size_t n_prompt = 0;
    rc = encode_prompt(*gen, *params, &n_prompt, &st.encode_ns);
    if (rc != MMX_OK) {
        st.stop_reason = MMX_GEN_V07_STOP_NONE;
        return finish(rc, total_start);
    }
    if (n_prompt == 0 || n_prompt > gen->capacity) {
        st.stop_reason = MMX_GEN_V07_STOP_NONE;
        return finish(MMX_E_RANGE, total_start);
    }
    const int32_t* pids = params->prompt_ids ? params->prompt_ids
                                              : gen->prompt_buf.data();
    if (params->prompt_ids) {
        for (size_t i = 0; i < n_prompt; ++i) {
            if (pids[i] < 0 || static_cast<uint32_t>(pids[i]) >= kModelVocab) {
                st.stop_reason = MMX_GEN_V07_STOP_NONE;
                return finish(MMX_E_RANGE, total_start);
            }
        }
    }
    for (size_t i = 0; i < n_prompt; ++i) gen->history[i] = pids[i];
    size_t history_len = n_prompt;
    st.prompt_tokens = n_prompt;

    const float* view = nullptr;
    mmx_session_v06_eval_stats es{};
    const uint64_t t_prefill0 = now_ns();
    rc = mmx_session_v07_eval(gen->session, gen->ws, pids, n_prompt, nullptr,
                              0, &view, &es);
    st.prefill_ns = now_ns() - t_prefill0;
    st.weights_bytes_read += es.weights_bytes_read;
    st.tokens_evaluated += es.tokens_evaluated;
    if (rc != MMX_OK) {
        if (rc == MMX_E_CANCELLED) {
            st.stop_reason = MMX_GEN_V07_STOP_CANCELLED;
            return finish(MMX_OK, total_start);
        }
        st.stop_reason = MMX_GEN_V07_STOP_NONE;
        return finish(rc, total_start);
    }
    if (n_prompt >= gen->capacity) {
        st.stop_reason = MMX_GEN_V07_STOP_CONTEXT_FULL;
        return finish(MMX_OK, total_start);
    }

    uint64_t generated = 0;
    int stop = MMX_GEN_V07_STOP_NONE;
    while (true) {
        if (params->cancel_flag && *params->cancel_flag != 0) {
            stop = MMX_GEN_V07_STOP_CANCELLED;
            break;
        }
        if (generated >= params->max_new_tokens) {
            stop = MMX_GEN_V07_STOP_MAX_NEW;
            break;
        }
        int32_t tok = -1;
        const uint64_t t_s0 = now_ns();
        rc = mmx_sampler_v07_sample(gen->sampler, &params->sampling, view,
                                    gen->history.data(), history_len, &tok);
        st.sampling_ns += now_ns() - t_s0;
        if (rc != MMX_OK) {
            st.stop_reason = MMX_GEN_V07_STOP_NONE;
            return finish(rc, total_start);
        }
        if (gen->tok.eos_id >= 0 && tok == gen->tok.eos_id) {
            stop = MMX_GEN_V07_STOP_EOS;
            break;
        }
        if (params->stop_id >= 0 && tok == params->stop_id) {
            stop = MMX_GEN_V07_STOP_ID;
            break;
        }
        const uint64_t t_e0 = now_ns();
        rc = mmx_session_v07_eval(gen->session, gen->ws, &tok, 1, nullptr, 0,
                                  &view, &es);
        st.eval_ns += now_ns() - t_e0;
        st.weights_bytes_read += es.weights_bytes_read;
        st.tokens_evaluated += es.tokens_evaluated;
        if (rc != MMX_OK) {
            if (rc == MMX_E_CANCELLED) {
                stop = MMX_GEN_V07_STOP_CANCELLED;
                break;
            }
            st.stop_reason = MMX_GEN_V07_STOP_NONE;
            return finish(rc, total_start);
        }
        params->out_tokens[generated] = tok;
        gen->history[history_len++] = tok;
        ++generated;
        if (params->on_token) {
            params->on_token(params->on_token_ctx, tok, generated - 1);
        }
        if (generated >= params->max_new_tokens) {
            stop = MMX_GEN_V07_STOP_MAX_NEW;
            break;
        }
        if (params->cancel_flag && *params->cancel_flag != 0) {
            stop = MMX_GEN_V07_STOP_CANCELLED;
            break;
        }
        if (n_prompt + generated >= gen->capacity) {
            stop = MMX_GEN_V07_STOP_CONTEXT_FULL;
            break;
        }
    }
    st.generated_tokens = generated;
    st.stop_reason = stop;
    if (params->out_text) {
        *params->out_text_len = 0;
        if (generated > 0) {
            if (!gen->tok.decode) {
                return finish(MMX_E_UNSUPPORTED, total_start);
            }
            const uint64_t t_d0 = now_ns();
            size_t need = 0;
            int drc = gen->tok.decode(gen->tok.ctx, params->out_tokens,
                                      static_cast<size_t>(generated), nullptr,
                                      0, &need, 0);
            if (drc != MMX_E_RANGE && drc != MMX_OK) {
                st.decode_ns += now_ns() - t_d0;
                return finish(drc, total_start);
            }
            if (need > params->out_text_cap) {
                st.decode_ns += now_ns() - t_d0;
                return finish(MMX_E_RANGE, total_start);
            }
            size_t got = 0;
            if (need > 0) {
                drc = gen->tok.decode(gen->tok.ctx, params->out_tokens,
                                      static_cast<size_t>(generated),
                                      params->out_text, params->out_text_cap,
                                      &got, 0);
                if (drc != MMX_OK) {
                    st.decode_ns += now_ns() - t_d0;
                    return finish(drc, total_start);
                }
            }
            st.decode_ns += now_ns() - t_d0;
            *params->out_text_len = got;
        }
    }
    return finish(MMX_OK, total_start);
}

} // extern "C"
