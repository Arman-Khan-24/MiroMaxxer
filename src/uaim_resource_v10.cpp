// language: C++, file: src/uaim_resource_v10.cpp
// target: Linux x86_64, MicroMaxxer v0.9/v10 UAIM Stage 2 deterministic
// backend selection planner and footprint accounting.
#include "mmx_resource_v10.h"
#include "uaim_v10_internal.hpp"

#include "mmx_engine.hpp"
#include "kv_cache_internal.hpp"
#include "kv_cold_store_internal.hpp"
#include "kv_cold_attention_internal.hpp"
#include "kv_hot_cold_internal.hpp"

#include <limits>
#include <string.h>

namespace mmx {

namespace {

constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
constexpr uint64_t kConvStateFloats = 3ull * 6144ull;
constexpr uint64_t kRecStateFloats = 16ull * 128ull * 128ull;
constexpr uint64_t kRecStateBytes =
    18ull * (kConvStateFloats + kRecStateFloats) * sizeof(float);
constexpr uint64_t kLayerStateBytes =
    (kConvStateFloats + kRecStateFloats) * sizeof(float);
constexpr uint64_t kSessionMetaReserve = 4096;
constexpr uint64_t kMaxContextCapacity = MMX_V06_MAX_CONTEXT_CAPACITY;
constexpr uint64_t kMaxColdBlocks = MMX_COLD_STORE_MAX_BLOCKS;
constexpr uint64_t kHidden = MMX_V06_HIDDEN;
constexpr uint64_t kVocab = MMX_V06_VOCAB_SIZE;
constexpr uint64_t kAttnLayers = 6;
constexpr uint64_t kAttnKvWidth = 512;
constexpr uint64_t kSmallCacheFloats = 28832;
constexpr uint64_t kRecActivationFloatsPerPos = 55328;
constexpr uint64_t kStreamWorkers = 2;
constexpr uint64_t kStreamBuffers = 2;
constexpr uint64_t kStreamTileBytes = MMX_V06_DEFAULT_TILE_SIZE;
constexpr uint64_t kStreamMetadataReserve = 4096;
constexpr uint64_t kKernelWorkspaceReserve = 512;
constexpr uint64_t kUndoRowBytes = 2 * 512 + 2 * 2 * sizeof(float); // 1040
constexpr uint64_t kLayers = 6;

struct Footprint {
    uint64_t c[MMX_UAIM_BUDGET_CATEGORIES_V10]{};
    uint64_t total{0};
};

bool add_checked(uint64_t a, uint64_t b, uint64_t* out) {
    if (a > kMaxU64 - b) return false;
    *out = a + b;
    return true;
}

bool mul_checked(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0 && b > kMaxU64 / a) return false;
    *out = a * b;
    return true;
}

bool add_category(Footprint& f, int category, uint64_t bytes) {
    if (category < 0 || category >= MMX_UAIM_BUDGET_CATEGORIES_V10)
        return false;
    if (!add_checked(f.c[category], bytes, &f.c[category])) return false;
    return add_checked(f.total, bytes, &f.total);
}


int session_fixed_footprint(uint64_t capacity, uint64_t path_bytes,
                            uint32_t prefill_chunk, Footprint* out) {
    if (!out || capacity == 0 || capacity > kMaxContextCapacity ||
        prefill_chunk == 0 || prefill_chunk > 16 || path_bytes == 0)
        return MMX_E_INVALID;
    *out = Footprint{};
    if (!add_category(*out, kRecurrentConvState, kRecStateBytes))
        return MMX_E_RANGE;
    uint64_t meta = 0, hist = 0;
    if (!add_checked(kSessionMetaReserve, path_bytes, &meta))
        return MMX_E_RANGE;
    if (!mul_checked(capacity, sizeof(int32_t), &hist))
        return MMX_E_RANGE;
    if (!add_checked(meta, hist, &meta)) return MMX_E_RANGE;
    if (!add_category(*out, kSchedulerMetadata, meta)) return MMX_E_RANGE;
    uint64_t chunk = 0;
    if (!mul_checked(2ull * kAttnLayers * kAttnKvWidth * sizeof(float),
                     prefill_chunk, &chunk))
        return MMX_E_RANGE;
    if (!add_category(*out, kHiddenIo, chunk)) return MMX_E_RANGE;
    return MMX_OK;
}

int resident_create_footprint(uint64_t capacity, uint64_t path_bytes,
                              uint32_t prefill_chunk, Footprint* out) {
    int rc = session_fixed_footprint(capacity, path_bytes, prefill_chunk, out);
    if (rc != MMX_OK) return rc;
    uint64_t data = 0, meta = 0, scratch = 0;
    rc = kv::kv_cache_plan_int8_footprint(capacity, &data, &meta, &scratch);
    if (rc != MMX_OK) return rc;
    if (!add_category(*out, kAttentionKv, data)) return MMX_E_RANGE;
    if (!add_category(*out, kSchedulerMetadata, meta)) return MMX_E_RANGE;
    if (!add_category(*out, kCache, scratch)) return MMX_E_RANGE;
    return MMX_OK;
}

int hot_cold_create_footprint(uint64_t hot_capacity, uint32_t prefill_chunk,
                              uint32_t block_tokens, uint64_t max_blocks,
                              uint64_t capacity, uint64_t path_bytes,
                              Footprint* out) {
    int rc = session_fixed_footprint(capacity, path_bytes, prefill_chunk, out);
    if (rc != MMX_OK) return rc;
    uint64_t data = 0, meta = 0, scratch = 0;
    rc = kv::kv_cache_plan_int8_footprint(hot_capacity, &data, &meta, &scratch);
    if (rc != MMX_OK) return rc;
    if (!add_category(*out, kAttentionKv, data)) return MMX_E_RANGE;
    if (!add_category(*out, kSchedulerMetadata, meta)) return MMX_E_RANGE;
    if (!add_category(*out, kCache, scratch)) return MMX_E_RANGE;

    uint64_t hc_meta = 0, undo_records = 0;
    rc = mmx_hot_cold_plan_footprint(hot_capacity, block_tokens, &hc_meta,
                                     &undo_records);
    if (rc != MMX_OK) return rc;
    if (!add_category(*out, kSchedulerMetadata, hc_meta)) return MMX_E_RANGE;

    uint64_t cs_meta = 0, cs_scratch = 0;
    rc = cold_store_plan_footprint(static_cast<uint32_t>(max_blocks),
                                   block_tokens, &cs_meta, &cs_scratch);
    if (rc != MMX_OK) return rc;
    if (!add_category(*out, kSchedulerMetadata, cs_meta)) return MMX_E_RANGE;
    if (!add_category(*out, kCache, cs_scratch)) return MMX_E_RANGE;

    uint64_t ca_meta = 0, ca_scratch = 0;
    rc = cold_attention_plan_footprint(block_tokens, prefill_chunk, &ca_meta,
                                       &ca_scratch);
    if (rc != MMX_OK) return rc;
    if (!add_category(*out, kSchedulerMetadata, ca_meta)) return MMX_E_RANGE;
    if (!add_category(*out, kCache, ca_scratch)) return MMX_E_RANGE;
    return MMX_OK;
}

// Safe worst-case undo reserve (kCache) for one evaluation. A demotion record
// copies p pre-eval hot rows per layer as align64(p*1040) bytes; the sum of p
// over one eval is <= H and at most ceil(H/B)+1 records are created. Each
// record's alignment overshoot is at most 48 bytes (1040 mod 64 == 16).
int eval_undo_reserve(uint64_t hot_capacity, uint32_t block_tokens,
                      uint64_t* out) {
    if (!out || hot_capacity == 0 || block_tokens == 0) return MMX_E_INVALID;
    uint64_t r = 0;
    if (!add_checked(hot_capacity, uint64_t(block_tokens) - 1, &r))
        return MMX_E_RANGE;
    r /= block_tokens;
    if (!add_checked(r, 1, &r)) return MMX_E_RANGE;
    uint64_t raw = 0, over = 0, per_layer = 0, total = 0;
    if (!mul_checked(hot_capacity, kUndoRowBytes, &raw)) return MMX_E_RANGE;
    if (!mul_checked(r, 48, &over)) return MMX_E_RANGE;
    if (!add_checked(raw, over, &per_layer)) return MMX_E_RANGE;
    if (!mul_checked(kLayers, per_layer, &total)) return MMX_E_RANGE;
    *out = total;
    return MMX_OK;
}

int eval_reserve_footprint(bool hot_cold, uint64_t hot_capacity,
                           uint32_t block_tokens, uint32_t prefill_chunk,
                           uint64_t path_bytes, Footprint* out) {
    if (!out || prefill_chunk == 0 || prefill_chunk > 16 || path_bytes == 0)
        return MMX_E_INVALID;
    *out = Footprint{};
    uint64_t rec = 0, hidden = 0, cache = 0, act = 0, staging = 0,
             kernel = 0, meta = 0;

    if (!add_checked(kRecStateBytes, kLayerStateBytes, &rec))
        return MMX_E_RANGE;
    if (!add_category(*out, kRecurrentConvState, rec)) return MMX_E_RANGE;

    uint64_t hidden_buf = 0;
    if (!mul_checked(2ull * kHidden * sizeof(float), prefill_chunk,
                     &hidden_buf))
        return MMX_E_RANGE;
    uint64_t logits = kVocab * sizeof(float);
    if (!add_checked(hidden_buf, logits, &hidden)) return MMX_E_RANGE;
    if (!add_category(*out, kHiddenIo, hidden)) return MMX_E_RANGE;

    if (!mul_checked(kSmallCacheFloats, sizeof(float), &cache))
        return MMX_E_RANGE;
    if (hot_cold) {
        uint64_t undo = 0;
        int rc = eval_undo_reserve(hot_capacity, block_tokens, &undo);
        if (rc != MMX_OK) return rc;
        if (!add_checked(cache, undo, &cache)) return MMX_E_RANGE;
    }
    if (!add_category(*out, kCache, cache)) return MMX_E_RANGE;

    uint64_t layer_act = 0;
    if (!mul_checked(kRecActivationFloatsPerPos * sizeof(float),
                     prefill_chunk, &layer_act))
        return MMX_E_RANGE;
    if (!add_checked(logits, layer_act, &act)) return MMX_E_RANGE;
    if (!add_category(*out, kActivations, act)) return MMX_E_RANGE;

    uint64_t per_worker_staging = 0;
    if (!mul_checked(kStreamTileBytes, kStreamBuffers, &per_worker_staging))
        return MMX_E_RANGE;
    if (!mul_checked(per_worker_staging, kStreamWorkers, &staging))
        return MMX_E_RANGE;
    if (!add_category(*out, kStaging, staging)) return MMX_E_RANGE;

    if (!mul_checked(kKernelWorkspaceReserve, kStreamWorkers, &kernel))
        return MMX_E_RANGE;
    if (!add_category(*out, kKernelWorkspace, kernel)) return MMX_E_RANGE;

    uint64_t worker_meta = 0;
    if (!mul_checked(kStreamMetadataReserve, kStreamWorkers, &worker_meta))
        return MMX_E_RANGE;
    if (!add_checked(path_bytes, worker_meta, &meta)) return MMX_E_RANGE;
    if (!add_category(*out, kSchedulerMetadata, meta)) return MMX_E_RANGE;
    return MMX_OK;
}

bool make_peak(const Footprint& create, const Footprint& reserve,
               Footprint* peak, uint32_t* limited) {
    *peak = Footprint{};
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES_V10; ++c) {
        if (!add_checked(create.c[c], reserve.c[c], &peak->c[c])) {
            if (limited) *limited = static_cast<uint32_t>(c);
            return false;
        }
    }
    if (!add_checked(create.total, reserve.total, &peak->total)) {
        if (limited) *limited = MMX_UAIM_V10_TOTAL_LIMIT;
        return false;
    }
    return true;
}

// Returns true iff the complete predicted peak + requested total headroom fits
// the budget view. On failure *limited identifies the first failing category
// (0..8) or MMX_UAIM_V10_TOTAL_LIMIT.
bool peak_fits(const mmx_uaim_budget_view_v10& bv, const Footprint& peak,
               uint64_t reserve_bytes, uint32_t* limited) {
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES_V10; ++c) {
        const uint64_t cur = bv.category_current[c];
        const uint64_t lim = bv.category_limit[c];
        if (cur > lim || peak.c[c] > lim - cur) {
            if (limited) *limited = static_cast<uint32_t>(c);
            return false;
        }
    }
    if (bv.total_current > bv.total_limit) {
        if (limited) *limited = MMX_UAIM_V10_TOTAL_LIMIT;
        return false;
    }
    const uint64_t remaining = bv.total_limit - bv.total_current;
    if (peak.total > remaining) {
        if (limited) *limited = MMX_UAIM_V10_TOTAL_LIMIT;
        return false;
    }
    const uint64_t after_peak = remaining - peak.total;
    if (reserve_bytes > after_peak) {
        if (limited) *limited = MMX_UAIM_V10_TOTAL_LIMIT;
        return false;
    }
    return true;
}

void fill_feasibility_footprints(
    const Footprint& create, const Footprint& reserve, const Footprint& peak,
    mmx_uaim_backend_feasibility_v10* f) {
    f->required_evaluation_reserve_bytes = reserve.total;
    f->predicted_create_total_bytes = create.total;
    f->predicted_peak_total_bytes = peak.total;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES_V10; ++c) {
        f->required_evaluation_reserve_by_category[c] = reserve.c[c];
        f->predicted_create_by_category[c] = create.c[c];
        f->predicted_peak_by_category[c] = peak.c[c];
    }
}

// Evaluates ONE hot/cold H candidate. Returns MMX_OK on computation (whether
// or not it fits); error code only for arithmetic/geometry failure.
int eval_hot_cold_candidate(const mmx_uaim_budget_view_v10& bv,
                            uint64_t capacity, uint64_t path_bytes,
                            uint32_t prefill_chunk, uint32_t B, uint32_t E,
                            uint64_t max_blocks, uint64_t H,
                            uint64_t reserve_bytes, uint64_t* candidates,
                            mmx_uaim_backend_feasibility_v10* f) {
    Footprint create, reserve, peak;
    int rc = hot_cold_create_footprint(H, prefill_chunk, B, max_blocks,
                                       capacity, path_bytes, &create);
    if (rc != MMX_OK) return rc;
    rc = eval_reserve_footprint(true, H, B, prefill_chunk, path_bytes,
                                &reserve);
    if (rc != MMX_OK) return rc;
    uint32_t limited = MMX_UAIM_V10_NO_LIMIT;
    if (!make_peak(create, reserve, &peak, &limited)) return MMX_E_RANGE;
    if (candidates) ++*candidates;
    f->backend = MMX_UAIM_BACKEND_HOT_COLD_INT8;
    f->evaluated = 1;
    f->geometry_valid = 1;
    f->selected_hot_capacity = H;
    f->block_tokens = B;
    f->evict_tokens = E;
    f->required_cold_max_blocks = max_blocks;
    fill_feasibility_footprints(create, reserve, peak, f);
    limited = MMX_UAIM_V10_NO_LIMIT;
    if (peak_fits(bv, peak, reserve_bytes, &limited)) {
        f->feasible = 1;
        f->reason = MMX_UAIM_REASON_V10_CANDIDATE_FITS;
        f->error = MMX_OK;
        f->limited_by_category = MMX_UAIM_V10_NO_LIMIT;
    } else {
        f->feasible = 0;
        f->reason = MMX_UAIM_REASON_V10_HOT_COLD_BUDGET_INFEASIBLE;
        f->error = MMX_E_BUDGET;
        f->limited_by_category = limited;
    }
    return MMX_OK;
}

int eval_resident_candidate(const mmx_uaim_budget_view_v10& bv,
                            uint64_t capacity, uint64_t path_bytes,
                            uint32_t prefill_chunk, uint64_t reserve_bytes,
                            uint64_t* candidates,
                            mmx_uaim_backend_feasibility_v10* f) {
    Footprint create, reserve, peak;
    int rc = resident_create_footprint(capacity, path_bytes, prefill_chunk,
                                       &create);
    if (rc != MMX_OK) return rc;
    rc = eval_reserve_footprint(false, 0, 0, prefill_chunk, path_bytes,
                                &reserve);
    if (rc != MMX_OK) return rc;
    uint32_t limited = MMX_UAIM_V10_NO_LIMIT;
    if (!make_peak(create, reserve, &peak, &limited)) return MMX_E_RANGE;
    if (candidates) ++*candidates;
    f->backend = MMX_UAIM_BACKEND_RESIDENT_INT8;
    f->evaluated = 1;
    f->geometry_valid = 1;
    f->selected_hot_capacity = 0;
    f->block_tokens = 0;
    f->evict_tokens = 0;
    f->required_cold_max_blocks = 0;
    fill_feasibility_footprints(create, reserve, peak, f);
    limited = MMX_UAIM_V10_NO_LIMIT;
    if (peak_fits(bv, peak, reserve_bytes, &limited)) {
        f->feasible = 1;
        f->reason = MMX_UAIM_REASON_V10_CANDIDATE_FITS;
        f->error = MMX_OK;
        f->limited_by_category = MMX_UAIM_V10_NO_LIMIT;
    } else {
        f->feasible = 0;
        f->reason = MMX_UAIM_REASON_V10_RESIDENT_BUDGET_INFEASIBLE;
        f->error = MMX_E_BUDGET;
        f->limited_by_category = limited;
    }
    return MMX_OK;
}

void mark_not_evaluated(uint32_t backend,
                        mmx_uaim_backend_feasibility_v10* f) {
    *f = mmx_uaim_backend_feasibility_v10{};
    f->backend = backend;
    f->evaluated = 0;
    f->feasible = 0;
    f->geometry_valid = 0;
    f->reason = MMX_UAIM_REASON_V10_NOT_EVALUATED;
    f->error = MMX_OK;
    f->limited_by_category = MMX_UAIM_V10_NO_LIMIT;
}

int eval_hot_cold_geometry(const mmx_uaim_budget_view_v10& bv,
                           const mmx_uaim_admission_request_v10& req,
                           uint64_t capacity, uint64_t path_bytes,
                           uint32_t pmax, uint32_t B, uint32_t E,
                           uint64_t max_blocks, uint32_t preference,
                           uint64_t reserve_bytes, uint64_t min_h,
                           uint64_t* candidates,
                           mmx_uaim_backend_feasibility_v10* f) {
    if (req.hot_capacity != 0) {
        // Exact caller H: never silently changed.
        int rc = eval_hot_cold_candidate(bv, capacity, path_bytes, pmax, B, E,
                                         max_blocks, req.hot_capacity,
                                         reserve_bytes, candidates, f);
        if (rc != MMX_OK) {
            f->candidates_checked = *candidates;
            return rc;
        }
        f->candidates_checked = *candidates;
        return MMX_OK;
    }
    if (preference == MMX_UAIM_PREF_MEMORY_FIRST) {
        // Minimize resident KV allocation: smallest valid H first.
        int rc = eval_hot_cold_candidate(bv, capacity, path_bytes, pmax, B, E,
                                         max_blocks, min_h, reserve_bytes,
                                         candidates, f);
        f->candidates_checked = *candidates;
        return rc;
    }
    // Latency/automatic: largest valid H that fits. First test min_h.
    mmx_uaim_backend_feasibility_v10 best{};
    int rc = eval_hot_cold_candidate(bv, capacity, path_bytes, pmax, B, E,
                                     max_blocks, min_h, reserve_bytes,
                                     candidates, &best);
    if (rc != MMX_OK) {
        f->candidates_checked = *candidates;
        return rc;
    }
    if (!best.feasible) {
        best.candidates_checked = *candidates;
        *f = best;
        return MMX_OK;
    }
    uint64_t lo = min_h;
    uint64_t hi = capacity;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo + 1) / 2;
        mmx_uaim_backend_feasibility_v10 mid_f{};
        rc = eval_hot_cold_candidate(bv, capacity, path_bytes, pmax, B, E,
                                     max_blocks, mid, reserve_bytes,
                                     candidates, &mid_f);
        if (rc != MMX_OK) {
            f->candidates_checked = *candidates;
            return rc;
        }
        if (mid_f.feasible) {
            lo = mid;
            best = mid_f;
        } else {
            hi = mid - 1;
        }
    }
    best.candidates_checked = *candidates;
    *f = best;
    return MMX_OK;
}

void fill_plan_budget(const mmx_uaim_budget_view_v10& bv,
                      mmx_uaim_admission_decision_v10* out) {
    out->budget_total_limit = bv.total_limit;
    out->budget_total_current = bv.total_current;
    out->budget_total_peak = bv.total_peak;
    out->budget_rejected_reservations = bv.rejected;
    out->budget_available_bytes =
        bv.total_limit > bv.total_current ? bv.total_limit - bv.total_current
                                          : 0;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES_V10; ++c) {
        out->budget_current_by_category[c] = bv.category_current[c];
        out->budget_limit_by_category[c] = bv.category_limit[c];
    }
}

void copy_feasibility_into_plan(
    const mmx_uaim_backend_feasibility_v10& f,
    mmx_uaim_admission_decision_v10* out, bool selected) {
    if (selected) {
        out->selected_hot_capacity = f.selected_hot_capacity;
        out->selected_block_tokens = static_cast<uint32_t>(f.block_tokens);
        out->selected_evict_tokens = static_cast<uint32_t>(f.evict_tokens);
        out->selected_cold_max_blocks = f.required_cold_max_blocks;
        out->required_evaluation_reserve_bytes =
            f.required_evaluation_reserve_bytes;
        out->predicted_create_total_bytes = f.predicted_create_total_bytes;
        out->predicted_create_persistent_bytes =
            f.predicted_create_total_bytes;
        out->predicted_create_temporary_bytes = 0;
        out->predicted_peak_total_bytes = f.predicted_peak_total_bytes;
        for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES_V10; ++c) {
            out->required_evaluation_reserve_by_category[c] =
                f.required_evaluation_reserve_by_category[c];
            out->predicted_create_by_category[c] =
                f.predicted_create_by_category[c];
            out->predicted_peak_by_category[c] = f.predicted_peak_by_category[c];
        }
    }
}

void fill_remaining(const mmx_uaim_admission_decision_v10& plan,
                    uint64_t reserve_bytes, bool admitted,
                    mmx_uaim_admission_decision_v10* out) {
    if (!admitted) {
        out->remaining_budget_bytes = 0;
        out->remaining_after_reserve_bytes = 0;
        for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES_V10; ++c)
            out->remaining_by_category[c] = 0;
        return;
    }
    const uint64_t remaining =
        plan.budget_total_limit > plan.budget_total_current
            ? plan.budget_total_limit - plan.budget_total_current : 0;
    const uint64_t after_peak =
        remaining > plan.predicted_peak_total_bytes
            ? remaining - plan.predicted_peak_total_bytes : 0;
    out->remaining_budget_bytes = after_peak;
    out->remaining_after_reserve_bytes =
        after_peak > reserve_bytes ? after_peak - reserve_bytes : 0;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES_V10; ++c) {
        const uint64_t cur = plan.budget_current_by_category[c];
        const uint64_t lim = plan.budget_limit_by_category[c];
        const uint64_t cat_rem = lim > cur ? lim - cur : 0;
        out->remaining_by_category[c] =
            cat_rem > plan.predicted_peak_by_category[c]
                ? cat_rem - plan.predicted_peak_by_category[c] : 0;
    }
}

bool feasibility_equal(const mmx_uaim_backend_feasibility_v10& a,
                       const mmx_uaim_backend_feasibility_v10& b) {
    if (a.backend != b.backend || a.evaluated != b.evaluated ||
        a.feasible != b.feasible || a.geometry_valid != b.geometry_valid ||
        a.reason != b.reason || a.error != b.error ||
        a.limited_by_category != b.limited_by_category ||
        a.candidates_checked != b.candidates_checked ||
        a.selected_hot_capacity != b.selected_hot_capacity ||
        a.block_tokens != b.block_tokens || a.evict_tokens != b.evict_tokens ||
        a.required_cold_max_blocks != b.required_cold_max_blocks ||
        a.required_evaluation_reserve_bytes !=
            b.required_evaluation_reserve_bytes ||
        a.predicted_create_total_bytes != b.predicted_create_total_bytes ||
        a.predicted_peak_total_bytes != b.predicted_peak_total_bytes)
        return false;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES_V10; ++c) {
        if (a.required_evaluation_reserve_by_category[c] !=
                b.required_evaluation_reserve_by_category[c] ||
            a.predicted_create_by_category[c] !=
                b.predicted_create_by_category[c] ||
            a.predicted_peak_by_category[c] != b.predicted_peak_by_category[c])
            return false;
    }
    return true;
}

} // namespace

int uaim_admission_plan_v10_from_budget(
    const void* budget, const mmx_uaim_admission_request_v10* request,
    mmx_uaim_admission_decision_v10* out) {
    if (!budget || !request || !out) return MMX_E_INVALID;
    const auto* mb = static_cast<const MemoryBudget*>(budget);
    const BudgetLimitsSnapshot snap = mb->snapshot();
    mmx_uaim_budget_view_v10 bv{};
    bv.total_limit = snap.total_limit;
    bv.total_current = snap.total_current;
    bv.total_peak = snap.total_peak;
    bv.rejected = snap.rejected;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES_V10; ++c) {
        bv.category_limit[c] = snap.category_limit[c];
        bv.category_current[c] = snap.current[c];
    }
    return mmx_uaim_admission_plan_v10_with_budget(&bv, request, out);
}

bool uaim_plan_v10_equal(const mmx_uaim_admission_decision_v10& a,
                         const mmx_uaim_admission_decision_v10& b) {
    if (a.abi_version != b.abi_version || a.plan_version != b.plan_version ||
        a.admitted != b.admitted || a.requested_backend != b.requested_backend ||
        a.selected_backend != b.selected_backend ||
        a.preference != b.preference || a.reason != b.reason ||
        a.prefill_chunk != b.prefill_chunk ||
        a.requested_block_tokens != b.requested_block_tokens ||
        a.requested_evict_tokens != b.requested_evict_tokens ||
        a.selected_block_tokens != b.selected_block_tokens ||
        a.selected_evict_tokens != b.selected_evict_tokens ||
        a.flags != b.flags || a.error != b.error ||
        a.limited_by_category != b.limited_by_category ||
        a.reserved0 != b.reserved0 || a.context_capacity != b.context_capacity ||
        a.model_path_bytes != b.model_path_bytes ||
        a.requested_hot_capacity != b.requested_hot_capacity ||
        a.selected_hot_capacity != b.selected_hot_capacity ||
        a.min_hot_capacity != b.min_hot_capacity ||
        a.max_hot_capacity != b.max_hot_capacity ||
        a.selected_cold_max_blocks != b.selected_cold_max_blocks ||
        a.required_blocks != b.required_blocks ||
        a.reserve_bytes != b.reserve_bytes ||
        a.candidates_checked != b.candidates_checked ||
        a.required_evaluation_reserve_bytes !=
            b.required_evaluation_reserve_bytes ||
        a.predicted_create_total_bytes != b.predicted_create_total_bytes ||
        a.predicted_create_persistent_bytes !=
            b.predicted_create_persistent_bytes ||
        a.predicted_create_temporary_bytes !=
            b.predicted_create_temporary_bytes ||
        a.predicted_peak_total_bytes != b.predicted_peak_total_bytes ||
        a.budget_total_limit != b.budget_total_limit ||
        a.budget_total_current != b.budget_total_current ||
        a.budget_total_peak != b.budget_total_peak ||
        a.budget_rejected_reservations != b.budget_rejected_reservations ||
        a.budget_available_bytes != b.budget_available_bytes ||
        a.remaining_budget_bytes != b.remaining_budget_bytes ||
        a.remaining_after_reserve_bytes != b.remaining_after_reserve_bytes)
        return false;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES_V10; ++c) {
        if (a.required_evaluation_reserve_by_category[c] !=
                b.required_evaluation_reserve_by_category[c] ||
            a.predicted_create_by_category[c] !=
                b.predicted_create_by_category[c] ||
            a.predicted_peak_by_category[c] != b.predicted_peak_by_category[c] ||
            a.budget_current_by_category[c] !=
                b.budget_current_by_category[c] ||
            a.budget_limit_by_category[c] != b.budget_limit_by_category[c] ||
            a.remaining_by_category[c] != b.remaining_by_category[c])
            return false;
    }
    return feasibility_equal(a.resident, b.resident) &&
           feasibility_equal(a.hot_cold, b.hot_cold);
}

} // namespace mmx

extern "C" {

int mmx_uaim_admission_plan_v10_with_budget(
    const mmx_uaim_budget_view_v10* budget_view,
    const mmx_uaim_admission_request_v10* request,
    mmx_uaim_admission_decision_v10* out) {
    if (!out) return MMX_E_INVALID;
    *out = mmx_uaim_admission_decision_v10{};
    out->abi_version = MMX_RESOURCE_V10_ABI_VERSION;
    out->plan_version = MMX_UAIM_PLAN_V10_VERSION;
    out->selected_backend = MMX_UAIM_BACKEND_NONE;
    out->selected_hot_capacity = 0;
    out->limited_by_category = MMX_UAIM_V10_NO_LIMIT;
    mmx::mark_not_evaluated(MMX_UAIM_BACKEND_RESIDENT_INT8, &out->resident);
    mmx::mark_not_evaluated(MMX_UAIM_BACKEND_HOT_COLD_INT8, &out->hot_cold);

    auto reject = [&](uint32_t why, int rc) {
        out->admitted = 0;
        out->selected_backend = MMX_UAIM_BACKEND_NONE;
        out->reason = why;
        out->error = rc;
        out->remaining_budget_bytes = 0;
        out->remaining_after_reserve_bytes = 0;
        for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES_V10; ++c)
            out->remaining_by_category[c] = 0;
        return rc;
    };

    if (!request || !budget_view)
        return reject(MMX_UAIM_REASON_V10_INVALID_REQUEST, MMX_E_INVALID);

    out->requested_backend = request->backend;
    out->preference = request->preference;
    out->prefill_chunk = request->prefill_chunk;
    out->requested_block_tokens = request->block_tokens;
    out->requested_evict_tokens = request->evict_tokens;
    out->context_capacity = request->context_capacity;
    out->model_path_bytes = request->model_path_bytes;
    out->requested_hot_capacity = request->hot_capacity;
    out->reserve_bytes = request->reserve_bytes;
    mmx::fill_plan_budget(*budget_view, out);

    if (request->abi_version != MMX_RESOURCE_V10_ABI_VERSION ||
        request->flags != 0 || request->reserved0 != 0 ||
        request->reserved1 != 0)
        return reject(MMX_UAIM_REASON_V10_INVALID_REQUEST, MMX_E_INVALID);
    if (request->backend != MMX_UAIM_BACKEND_RESIDENT_INT8 &&
        request->backend != MMX_UAIM_BACKEND_HOT_COLD_INT8 &&
        request->backend != MMX_UAIM_BACKEND_AUTO)
        return reject(MMX_UAIM_REASON_V10_INVALID_REQUEST, MMX_E_INVALID);
    if (request->preference != MMX_UAIM_PREF_LATENCY_FIRST &&
        request->preference != MMX_UAIM_PREF_MEMORY_FIRST &&
        request->preference != MMX_UAIM_PREF_AUTOMATIC)
        return reject(MMX_UAIM_REASON_V10_INVALID_REQUEST, MMX_E_INVALID);
    if (request->context_capacity == 0 ||
        request->context_capacity > mmx::kMaxContextCapacity ||
        request->model_path_bytes == 0)
        return reject(MMX_UAIM_REASON_V10_INVALID_REQUEST, MMX_E_INVALID);
    uint32_t pmax = request->prefill_chunk;
    if (pmax == 0) pmax = 16;
    if (pmax > 16)
        return reject(MMX_UAIM_REASON_V10_INVALID_REQUEST, MMX_E_INVALID);
    out->prefill_chunk = pmax;

    const uint64_t capacity = request->context_capacity;
    const uint64_t path_bytes = request->model_path_bytes;
    const bool needs_hot_cold =
        request->backend != MMX_UAIM_BACKEND_RESIDENT_INT8;

    uint32_t B = 0, E = 0;
    uint64_t max_blocks = 0, required_blocks = 0, min_h = 0;
    if (needs_hot_cold) {
        B = request->block_tokens;
        E = request->evict_tokens;
        if (B == 0 || B > MMX_COLD_STORE_BLOCK_TOKENS_MAX)
            return reject(MMX_UAIM_REASON_V10_INVALID_REQUEST,
                          MMX_E_INVALID);
        if (E == 0 || E < B || (E % B) != 0)
            return reject(MMX_UAIM_REASON_V10_INVALID_REQUEST,
                          MMX_E_INVALID);
        uint64_t per_layer = 0;
        if (!mmx::add_checked(capacity, uint64_t(B) - 1, &per_layer))
            return reject(MMX_UAIM_REASON_V10_ARITHMETIC_OVERFLOW,
                          MMX_E_RANGE);
        per_layer /= B;
        if (!mmx::mul_checked(6, per_layer, &required_blocks))
            return reject(MMX_UAIM_REASON_V10_ARITHMETIC_OVERFLOW,
                          MMX_E_RANGE);
        if (required_blocks > mmx::kMaxColdBlocks)
            return reject(MMX_UAIM_REASON_V10_INVALID_GEOMETRY,
                          MMX_E_INVALID);
        max_blocks = request->cold_max_blocks;
        if (max_blocks == 0) max_blocks = required_blocks;
        if (max_blocks < required_blocks || max_blocks > mmx::kMaxColdBlocks)
            return reject(MMX_UAIM_REASON_V10_INVALID_GEOMETRY,
                          MMX_E_INVALID);
        out->required_blocks = required_blocks;
        out->selected_cold_max_blocks = max_blocks;
        if (!mmx::add_checked(E, pmax, &min_h))
            return reject(MMX_UAIM_REASON_V10_ARITHMETIC_OVERFLOW,
                          MMX_E_RANGE);
        out->min_hot_capacity = min_h;
        out->max_hot_capacity = capacity;
        if (min_h > capacity)
            return reject(MMX_UAIM_REASON_V10_INVALID_GEOMETRY,
                          MMX_E_INVALID);
        if (request->hot_capacity != 0) {
            const uint64_t H = request->hot_capacity;
            if (H < min_h || H > capacity)
                return reject(MMX_UAIM_REASON_V10_INVALID_GEOMETRY,
                              MMX_E_INVALID);
        }
    }

    uint64_t candidates = 0;

    auto select = [&](uint32_t backend, uint32_t reason,
                      const mmx_uaim_backend_feasibility_v10& f) {
        out->admitted = 1;
        out->selected_backend = backend;
        out->reason = reason;
        out->error = MMX_OK;
        out->limited_by_category = MMX_UAIM_V10_NO_LIMIT;
        out->candidates_checked = candidates;
        mmx::copy_feasibility_into_plan(f, out, true);
        mmx::fill_remaining(*out, request->reserve_bytes, true, out);
        return MMX_OK;
    };

    // Explicit RESIDENT backend.
    if (request->backend == MMX_UAIM_BACKEND_RESIDENT_INT8) {
        int rc = mmx::eval_resident_candidate(
            *budget_view, capacity, path_bytes, pmax, request->reserve_bytes,
            &candidates, &out->resident);
        out->resident.candidates_checked = out->resident.evaluated ? 1 : 0;
        if (rc != MMX_OK) {
            out->candidates_checked = candidates;
            if (rc == MMX_E_RANGE)
                return reject(MMX_UAIM_REASON_V10_ARITHMETIC_OVERFLOW, rc);
            return reject(MMX_UAIM_REASON_V10_INVALID_GEOMETRY, rc);
        }
        out->candidates_checked = candidates;
        if (!out->resident.feasible) {
            out->limited_by_category = out->resident.limited_by_category;
            mmx::copy_feasibility_into_plan(out->resident, out, true);
            return reject(MMX_UAIM_REASON_V10_RESIDENT_BUDGET_INFEASIBLE,
                          MMX_E_BUDGET);
        }
        return select(MMX_UAIM_BACKEND_RESIDENT_INT8,
                      MMX_UAIM_REASON_V10_EXPLICIT_RESIDENT, out->resident);
    }

    // Explicit HOT_COLD backend.
    if (request->backend == MMX_UAIM_BACKEND_HOT_COLD_INT8) {
        uint64_t hc_candidates = 0;
        int rc = mmx::eval_hot_cold_geometry(
            *budget_view, *request, capacity, path_bytes, pmax, B, E,
            max_blocks, request->preference, request->reserve_bytes, min_h,
            &hc_candidates, &out->hot_cold);
        out->hot_cold.candidates_checked = hc_candidates;
        candidates += hc_candidates;
        out->candidates_checked = candidates;
        if (rc != MMX_OK) {
            if (rc == MMX_E_RANGE)
                return reject(MMX_UAIM_REASON_V10_ARITHMETIC_OVERFLOW, rc);
            return reject(MMX_UAIM_REASON_V10_INVALID_GEOMETRY, rc);
        }
        if (!out->hot_cold.feasible) {
            out->limited_by_category = out->hot_cold.limited_by_category;
            mmx::copy_feasibility_into_plan(out->hot_cold, out, true);
            return reject(MMX_UAIM_REASON_V10_HOT_COLD_BUDGET_INFEASIBLE,
                          MMX_E_BUDGET);
        }
        return select(MMX_UAIM_BACKEND_HOT_COLD_INT8,
                      MMX_UAIM_REASON_V10_EXPLICIT_HOT_COLD, out->hot_cold);
    }

    // AUTO: evaluate both backends; both feasibility results are reported.
    int rc = mmx::eval_resident_candidate(
        *budget_view, capacity, path_bytes, pmax, request->reserve_bytes,
        &candidates, &out->resident);
    if (rc != MMX_OK) {
        out->candidates_checked = candidates;
        if (rc == MMX_E_RANGE)
            return reject(MMX_UAIM_REASON_V10_ARITHMETIC_OVERFLOW, rc);
        return reject(MMX_UAIM_REASON_V10_INVALID_GEOMETRY, rc);
    }
    out->resident.candidates_checked = 1;
    uint64_t hc_candidates = 0;
    rc = mmx::eval_hot_cold_geometry(
        *budget_view, *request, capacity, path_bytes, pmax, B, E, max_blocks,
        request->preference, request->reserve_bytes, min_h, &hc_candidates,
        &out->hot_cold);
    out->hot_cold.candidates_checked = hc_candidates;
    candidates += hc_candidates;
    out->candidates_checked = candidates;
    if (rc != MMX_OK) {
        if (rc == MMX_E_RANGE)
            return reject(MMX_UAIM_REASON_V10_ARITHMETIC_OVERFLOW, rc);
        return reject(MMX_UAIM_REASON_V10_INVALID_GEOMETRY, rc);
    }

    if (request->preference == MMX_UAIM_PREF_MEMORY_FIRST) {
        if (out->hot_cold.feasible)
            return select(MMX_UAIM_BACKEND_HOT_COLD_INT8,
                          MMX_UAIM_REASON_V10_MEMORY_HOT_COLD_PREFERRED,
                          out->hot_cold);
        if (out->resident.feasible)
            return select(MMX_UAIM_BACKEND_RESIDENT_INT8,
                          MMX_UAIM_REASON_V10_MEMORY_RESIDENT_FALLBACK,
                          out->resident);
    } else if (request->preference == MMX_UAIM_PREF_LATENCY_FIRST) {
        if (out->resident.feasible)
            return select(MMX_UAIM_BACKEND_RESIDENT_INT8,
                          MMX_UAIM_REASON_V10_LATENCY_RESIDENT,
                          out->resident);
        if (out->hot_cold.feasible)
            return select(MMX_UAIM_BACKEND_HOT_COLD_INT8,
                          MMX_UAIM_REASON_V10_LATENCY_HOT_COLD_FALLBACK,
                          out->hot_cold);
    } else { // AUTOMATIC
        if (out->resident.feasible)
            return select(MMX_UAIM_BACKEND_RESIDENT_INT8,
                          MMX_UAIM_REASON_V10_AUTOMATIC_RESIDENT,
                          out->resident);
        if (out->hot_cold.feasible)
            return select(MMX_UAIM_BACKEND_HOT_COLD_INT8,
                          MMX_UAIM_REASON_V10_AUTOMATIC_HOT_COLD_FALLBACK,
                          out->hot_cold);
    }

    // Neither backend fits. Report complete per-backend feasibility and the
    // attempted candidate footprint on the top-level decision.
    if (!out->resident.feasible) {
        out->limited_by_category = out->resident.limited_by_category;
        mmx::copy_feasibility_into_plan(out->resident, out, true);
    } else {
        out->limited_by_category = out->hot_cold.limited_by_category;
        mmx::copy_feasibility_into_plan(out->hot_cold, out, true);
    }
    return reject(MMX_UAIM_REASON_V10_NO_BACKEND_FITS, MMX_E_BUDGET);
}

int mmx_uaim_admission_plan_v10(
    const void* budget, const mmx_uaim_admission_request_v10* request,
    mmx_uaim_admission_decision_v10* out) {
    if (!out) return MMX_E_INVALID;
    if (!budget || !request) {
        *out = mmx_uaim_admission_decision_v10{};
        out->abi_version = MMX_RESOURCE_V10_ABI_VERSION;
        out->plan_version = MMX_UAIM_PLAN_V10_VERSION;
        out->selected_backend = MMX_UAIM_BACKEND_NONE;
        out->admitted = 0;
        out->reason = MMX_UAIM_REASON_V10_INVALID_REQUEST;
        out->error = MMX_E_INVALID;
        return MMX_E_INVALID;
    }
    return mmx::uaim_admission_plan_v10_from_budget(budget, request, out);
}

} // extern "C"
