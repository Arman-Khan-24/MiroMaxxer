// language: C++, file: src/uaim_resource.cpp
// target: Linux x86_64, MicroMaxxer v0.9 UAIM Stage 1 resource contract,
// deterministic admission planner and KV provider observation.
#include "mmx_resource_v09.h"
#include "uaim_internal.hpp"

#include "mmx_engine.hpp"
#include "kv_cache_internal.hpp"
#include "kv_cold_store_internal.hpp"
#include "kv_cold_attention_internal.hpp"
#include "kv_hot_cold_internal.hpp"

#include <limits>
#include <string.h>

namespace mmx {

int session_v09_plan_fixed_footprint(uint64_t capacity, uint64_t path_bytes,
                                     uint32_t prefill_chunk,
                                     SessionV09FixedFootprint* out);

namespace {

constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
constexpr uint64_t kRecStateBytes = 18ull * (3ull * 6144ull +
                                             16ull * 128ull * 128ull) *
                                    4ull; // 20,201,472
constexpr uint64_t kSessionMetaReserve = 4096;
constexpr uint64_t kMaxContextCapacity = MMX_V06_MAX_CONTEXT_CAPACITY;
constexpr uint64_t kMaxColdBlocks = MMX_COLD_STORE_MAX_BLOCKS;

struct Footprint {
    uint64_t bytes[MMX_UAIM_BUDGET_CATEGORIES]{};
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
    if (category < 0 || category >= MMX_UAIM_BUDGET_CATEGORIES) return false;
    if (!add_checked(f.bytes[category], bytes, &f.bytes[category])) return false;
    if (!add_checked(f.total, bytes, &f.total)) return false;
    return true;
}

int compute_footprint(uint64_t hot_capacity, uint32_t prefill_chunk,
                      uint32_t block_tokens, uint64_t max_blocks,
                      const SessionV09FixedFootprint& fixed, Footprint* out) {
    if (!out) return MMX_E_INVALID;
    *out = Footprint{};

    // Fixed session holds.
    if (!add_category(*out, kRecurrentConvState, fixed.rec_bytes))
        return MMX_E_RANGE;
    if (!add_category(*out, kSchedulerMetadata, fixed.session_meta_bytes))
        return MMX_E_RANGE;
    if (!add_category(*out, kHiddenIo, fixed.chunk_bytes))
        return MMX_E_RANGE;

    // Hot INT8 KV cache (data, metadata, scratch).
    uint64_t data = 0, meta = 0, scratch = 0;
    int rc = kv::kv_cache_plan_int8_footprint(hot_capacity, &data, &meta,
                                              &scratch);
    if (rc != MMX_OK) return rc;
    if (!add_category(*out, kAttentionKv, data)) return MMX_E_RANGE;
    if (!add_category(*out, kSchedulerMetadata, meta)) return MMX_E_RANGE;
    if (!add_category(*out, kCache, scratch)) return MMX_E_RANGE;

    // Stage 2B2 coordinator metadata (fixed undo-record array; lazy data 0).
    uint64_t hc_meta = 0, undo_records = 0;
    rc = mmx_hot_cold_plan_footprint(hot_capacity, block_tokens, &hc_meta,
                                     &undo_records);
    if (rc != MMX_OK) return rc;
    if (!add_category(*out, kSchedulerMetadata, hc_meta)) return MMX_E_RANGE;

    // Stage 2A cold store metadata + scratch.
    uint64_t cs_meta = 0, cs_scratch = 0;
    rc = cold_store_plan_footprint(static_cast<uint32_t>(max_blocks),
                                   block_tokens, &cs_meta, &cs_scratch);
    if (rc != MMX_OK) return rc;
    if (!add_category(*out, kSchedulerMetadata, cs_meta)) return MMX_E_RANGE;
    if (!add_category(*out, kCache, cs_scratch)) return MMX_E_RANGE;

    // Stage 2B2 batched cold-attention metadata + scratch.
    uint64_t ca_meta = 0, ca_scratch = 0;
    rc = cold_attention_plan_footprint(block_tokens, prefill_chunk, &ca_meta,
                                       &ca_scratch);
    if (rc != MMX_OK) return rc;
    if (!add_category(*out, kSchedulerMetadata, ca_meta)) return MMX_E_RANGE;
    if (!add_category(*out, kCache, ca_scratch)) return MMX_E_RANGE;
    return MMX_OK;
}

void fill_decision_footprint(const Footprint& f,
                             mmx_uaim_admission_decision* out) {
    out->footprint_total = f.total;
    out->footprint_persistent_bytes = f.total;
    out->footprint_temporary_bytes = 0;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c)
        out->footprint_by_category[c] = f.bytes[c];
}

bool footprint_fits(const mmx_uaim_budget_view& bv, const Footprint& f,
                    uint64_t reserve_bytes) {
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c) {
        const uint64_t cur = bv.category_current[c];
        const uint64_t lim = bv.category_limit[c];
        if (cur > lim) return false;
        if (f.bytes[c] > lim - cur) return false;
    }
    if (bv.total_current > bv.total_limit) return false;
    const uint64_t remaining = bv.total_limit - bv.total_current;
    if (reserve_bytes > remaining) return false;
    const uint64_t headroom = remaining - reserve_bytes;
    return f.total <= headroom;
}

} // namespace

int uaim_admission_plan_from_budget(const void* budget,
                                    const mmx_uaim_admission_request* request,
                                    mmx_uaim_admission_decision* out) {
    if (!budget || !request || !out) return MMX_E_INVALID;
    const auto* mb = static_cast<const MemoryBudget*>(budget);
    const BudgetLimitsSnapshot snap = mb->snapshot();
    mmx_uaim_budget_view bv{};
    bv.total_limit = snap.total_limit;
    bv.total_current = snap.total_current;
    bv.total_peak = snap.total_peak;
    bv.rejected = snap.rejected;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c) {
        bv.category_limit[c] = snap.category_limit[c];
        bv.category_current[c] = snap.current[c];
    }
    return mmx_uaim_admission_plan_with_budget(&bv, request, out);
}

} // namespace mmx

extern "C" {

int mmx_resource_v09_type_implemented(uint32_t type) {
    if (type == MMX_RESOURCE_TYPE_KV) return 1;
    if (type == MMX_RESOURCE_TYPE_RECURRENT ||
        type == MMX_RESOURCE_TYPE_WEIGHTS)
        return 0;
    return MMX_E_INVALID;
}

int mmx_resource_v09_validate_descriptor(const mmx_resource_descriptor* desc,
                                         int* reason) {
    auto fail = [&](int why) {
        if (reason) *reason = why;
        return MMX_E_INVALID;
    };
    if (reason) *reason = MMX_RESOURCE_CHECK_OK;
    if (!desc) return fail(MMX_RESOURCE_CHECK_NULL);
    if (desc->abi_version != MMX_RESOURCE_V09_ABI_VERSION)
        return fail(MMX_RESOURCE_CHECK_ABI);
    if (desc->type > MMX_RESOURCE_TYPE_WEIGHTS)
        return fail(MMX_RESOURCE_CHECK_TYPE);
    const bool kv = desc->type == MMX_RESOURCE_TYPE_KV;
    if ((kv && desc->implemented != 1) || (!kv && desc->implemented != 0))
        return fail(MMX_RESOURCE_CHECK_IMPLEMENTED);
    if (desc->ownership > MMX_RESOURCE_BORROWED)
        return fail(MMX_RESOURCE_CHECK_OWNERSHIP);
    if (desc->lifecycle > MMX_RESOURCE_LIFECYCLE_FAILED)
        return fail(MMX_RESOURCE_CHECK_LIFECYCLE);
    if (desc->health > MMX_RESOURCE_HEALTH_FAULTED)
        return fail(MMX_RESOURCE_CHECK_HEALTH);
    if (desc->flags != 0 || desc->reserved0 != 0 || desc->reserved1 != 0)
        return fail(MMX_RESOURCE_CHECK_FLAGS);
    if (desc->lifecycle == MMX_RESOURCE_LIFECYCLE_FAILED &&
        desc->health == MMX_RESOURCE_HEALTH_OK)
        return fail(MMX_RESOURCE_CHECK_HEALTH);

    if (!desc->implemented) {
        // Declared future resource: no active allocations or claims allowed.
        if (desc->lifecycle != MMX_RESOURCE_LIFECYCLE_UNBOUND)
            return fail(MMX_RESOURCE_CHECK_UNIMPLEMENTED);
        if (desc->capacity_tokens != 0 || desc->occupied_tokens != 0 ||
            desc->cold_blocks != 0 || desc->capacity_bytes != 0 ||
            desc->occupied_bytes != 0 || desc->reserved_bytes != 0 ||
            desc->persistent_bytes != 0 || desc->temporary_bytes != 0 ||
            desc->resident_bytes != 0 || desc->peak_bytes != 0 ||
            desc->file_backed_bytes != 0 ||
            desc->budget_categories_mask != 0)
            return fail(MMX_RESOURCE_CHECK_UNIMPLEMENTED);
        for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c)
            if (desc->budget_bytes_by_category[c] != 0)
                return fail(MMX_RESOURCE_CHECK_UNIMPLEMENTED);
        if (desc->resource_id == 0 || desc->owner_id == 0)
            return fail(MMX_RESOURCE_CHECK_IDENTITY);
        return MMX_OK;
    }

    // Implemented resource (KV Stage 1).
    if (desc->lifecycle != MMX_RESOURCE_LIFECYCLE_ACTIVE &&
        desc->lifecycle != MMX_RESOURCE_LIFECYCLE_FAILED)
        return fail(MMX_RESOURCE_CHECK_LIFECYCLE);
    if (desc->resource_id == 0 || desc->owner_id == 0 ||
        desc->provider_id == 0)
        return fail(MMX_RESOURCE_CHECK_IDENTITY);
    if (desc->occupied_tokens > desc->capacity_tokens)
        return fail(MMX_RESOURCE_CHECK_ARITHMETIC);

    uint64_t sum_pt = 0;
    if (!mmx::add_checked(desc->persistent_bytes, desc->temporary_bytes,
                          &sum_pt))
        return fail(MMX_RESOURCE_CHECK_ARITHMETIC);
    if (sum_pt != desc->resident_bytes)
        return fail(MMX_RESOURCE_CHECK_ARITHMETIC);
    if (desc->reserved_bytes != desc->resident_bytes)
        return fail(MMX_RESOURCE_CHECK_ARITHMETIC);
    if (desc->capacity_bytes != desc->persistent_bytes)
        return fail(MMX_RESOURCE_CHECK_ARITHMETIC);
    if (desc->peak_bytes < desc->resident_bytes)
        return fail(MMX_RESOURCE_CHECK_ARITHMETIC);
    uint64_t cap_temp = 0;
    if (!mmx::add_checked(desc->capacity_bytes, desc->temporary_bytes,
                          &cap_temp))
        return fail(MMX_RESOURCE_CHECK_ARITHMETIC);
    if (desc->occupied_bytes > desc->resident_bytes ||
        desc->occupied_bytes > cap_temp)
        return fail(MMX_RESOURCE_CHECK_ARITHMETIC);

    // Budget category accounting must sum exactly to resident RAM; file-backed
    // bytes are excluded by the caller and never appear in these categories.
    uint32_t expected_mask = 0;
    uint64_t sum_cat = 0;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c) {
        const uint64_t v = desc->budget_bytes_by_category[c];
        if (v != 0) expected_mask |= (1u << c);
        if (!mmx::add_checked(sum_cat, v, &sum_cat))
            return fail(MMX_RESOURCE_CHECK_BUDGET);
    }
    if ((desc->budget_categories_mask & ~((1u << MMX_UAIM_BUDGET_CATEGORIES) - 1u)) != 0)
        return fail(MMX_RESOURCE_CHECK_BUDGET);
    if (desc->budget_categories_mask != expected_mask)
        return fail(MMX_RESOURCE_CHECK_BUDGET);
    if (sum_cat != desc->resident_bytes)
        return fail(MMX_RESOURCE_CHECK_BUDGET);
    return MMX_OK;
}

int mmx_uaim_admission_plan_with_budget(
    const mmx_uaim_budget_view* budget_view,
    const mmx_uaim_admission_request* request,
    mmx_uaim_admission_decision* out) {
    if (!out) return MMX_E_INVALID;
    *out = mmx_uaim_admission_decision{};
    out->abi_version = MMX_RESOURCE_V09_ABI_VERSION;
    out->flags = 0;
    if (!request || !budget_view) {
        out->admitted = MMX_UAIM_DECISION_REJECTED;
        out->reason = MMX_UAIM_REASON_INVALID_REQUEST;
        out->error = MMX_E_INVALID;
        return MMX_E_INVALID;
    }
    out->policy = request->policy;
    out->prefill_chunk = request->prefill_chunk;
    out->block_tokens = request->block_tokens;
    out->evict_tokens = request->evict_tokens;
    out->context_capacity = request->context_capacity;
    out->model_path_bytes = request->model_path_bytes;
    out->requested_hot_capacity =
        request->policy == MMX_UAIM_POLICY_FIXED ? request->hot_capacity : 0;
    out->reserve_bytes = request->reserve_bytes;
    out->budget_total_limit = budget_view->total_limit;
    out->budget_total_current = budget_view->total_current;
    out->budget_total_peak = budget_view->total_peak;
    out->budget_rejected_reservations = budget_view->rejected;

    auto reject_invalid = [&](int why, int rc) {
        out->admitted = MMX_UAIM_DECISION_REJECTED;
        out->reason = static_cast<uint32_t>(why);
        out->error = rc;
        return rc;
    };

    if (request->abi_version != MMX_RESOURCE_V09_ABI_VERSION ||
        request->flags != 0 || request->reserved0 != 0 ||
        request->reserved1 != 0)
        return reject_invalid(MMX_UAIM_REASON_INVALID_REQUEST, MMX_E_INVALID);
    if (request->policy != MMX_UAIM_POLICY_FIXED &&
        request->policy != MMX_UAIM_POLICY_AUTOMATIC)
        return reject_invalid(MMX_UAIM_REASON_INVALID_REQUEST, MMX_E_INVALID);
    if (request->context_capacity == 0 ||
        request->context_capacity > mmx::kMaxContextCapacity ||
        request->model_path_bytes == 0)
        return reject_invalid(MMX_UAIM_REASON_INVALID_REQUEST, MMX_E_INVALID);
    uint32_t pmax = request->prefill_chunk;
    if (pmax == 0) pmax = 16;
    if (pmax > 16)
        return reject_invalid(MMX_UAIM_REASON_INVALID_REQUEST, MMX_E_INVALID);
    const uint32_t B = request->block_tokens;
    const uint32_t E = request->evict_tokens;
    if (B == 0 || B > MMX_COLD_STORE_BLOCK_TOKENS_MAX)
        return reject_invalid(MMX_UAIM_REASON_INVALID_REQUEST, MMX_E_INVALID);
    if (E == 0 || E < B || (E % B) != 0)
        return reject_invalid(MMX_UAIM_REASON_INVALID_REQUEST, MMX_E_INVALID);
    out->prefill_chunk = pmax;

    const uint64_t capacity = request->context_capacity;
    // Required cold blocks: 6 * ceil(capacity / B), checked.
    uint64_t blocks_per_layer = 0;
    if (!mmx::add_checked(capacity, uint64_t(B) - 1, &blocks_per_layer))
        return reject_invalid(MMX_UAIM_REASON_ARITHMETIC_OVERFLOW,
                              MMX_E_RANGE);
    blocks_per_layer /= B;
    uint64_t required_blocks = 0;
    if (!mmx::mul_checked(6, blocks_per_layer, &required_blocks))
        return reject_invalid(MMX_UAIM_REASON_ARITHMETIC_OVERFLOW,
                              MMX_E_RANGE);
    if (required_blocks > mmx::kMaxColdBlocks)
        return reject_invalid(MMX_UAIM_REASON_INVALID_GEOMETRY,
                              MMX_E_INVALID);
    uint64_t max_blocks = request->cold_max_blocks;
    if (max_blocks == 0) max_blocks = required_blocks;
    if (max_blocks < required_blocks || max_blocks > mmx::kMaxColdBlocks)
        return reject_invalid(MMX_UAIM_REASON_INVALID_GEOMETRY,
                              MMX_E_INVALID);
    out->cold_max_blocks = max_blocks;
    out->required_blocks = required_blocks;

    const uint64_t min_h = uint64_t(E) + uint64_t(pmax);
    if (min_h < uint64_t(B)) // E >= B and pmax >= 1 already implies this
        return reject_invalid(MMX_UAIM_REASON_INVALID_GEOMETRY,
                              MMX_E_INVALID);
    out->min_hot_capacity = min_h;
    out->max_hot_capacity = capacity;
    if (min_h > capacity)
        return reject_invalid(MMX_UAIM_REASON_INVALID_GEOMETRY,
                              MMX_E_INVALID);

    if (request->policy == MMX_UAIM_POLICY_FIXED) {
        const uint64_t H = request->hot_capacity;
        if (H == 0 || H < min_h || H > capacity)
            return reject_invalid(MMX_UAIM_REASON_INVALID_GEOMETRY,
                                  MMX_E_INVALID);
        out->chosen_hot_capacity = H;
    }

    // Copy budget snapshot fields into the decision.
    out->budget_total_limit = budget_view->total_limit;
    out->budget_total_current = budget_view->total_current;
    out->budget_total_peak = budget_view->total_peak;
    out->budget_rejected_reservations = budget_view->rejected;
    out->budget_available_bytes =
        budget_view->total_limit > budget_view->total_current
            ? budget_view->total_limit - budget_view->total_current
            : 0;
    for (int c = 0; c < MMX_UAIM_BUDGET_CATEGORIES; ++c) {
        out->budget_current_by_category[c] = budget_view->category_current[c];
        out->budget_limit_by_category[c] = budget_view->category_limit[c];
    }

    mmx::SessionV09FixedFootprint fixed{};
    int rc = mmx::session_v09_plan_fixed_footprint(
        capacity, request->model_path_bytes, pmax, &fixed);
    if (rc != MMX_OK)
        return reject_invalid(MMX_UAIM_REASON_ARITHMETIC_OVERFLOW, rc);

    auto footprint_for = [&](uint64_t H, mmx::Footprint* fp) -> int {
        return mmx::compute_footprint(H, pmax, B, max_blocks, fixed, fp);
    };

    if (request->policy == MMX_UAIM_POLICY_FIXED) {
        const uint64_t H = request->hot_capacity;
        mmx::Footprint fp{};
        rc = footprint_for(H, &fp);
        if (rc != MMX_OK)
            return reject_invalid(MMX_UAIM_REASON_ARITHMETIC_OVERFLOW, rc);
        fill_decision_footprint(fp, out);
        out->candidates_checked = 1;
        if (!mmx::footprint_fits(*budget_view, fp, request->reserve_bytes))
            return reject_invalid(MMX_UAIM_REASON_FIXED_BUDGET_INFEASIBLE,
                                  MMX_E_BUDGET);
        out->admitted = MMX_UAIM_DECISION_ADMITTED;
        out->reason = MMX_UAIM_REASON_OK;
        out->error = MMX_OK;
        return MMX_OK;
    }

    // Automatic: largest H in [min_h, capacity] whose predicted footprint fits.
    mmx::Footprint fp_min{};
    rc = footprint_for(min_h, &fp_min);
    if (rc != MMX_OK)
        return reject_invalid(MMX_UAIM_REASON_ARITHMETIC_OVERFLOW, rc);
    out->candidates_checked = 1;
    if (!mmx::footprint_fits(*budget_view, fp_min, request->reserve_bytes)) {
        fill_decision_footprint(fp_min, out);
        return reject_invalid(MMX_UAIM_REASON_NO_H_FITS_BUDGET,
                              MMX_E_BUDGET);
    }
    uint64_t lo = min_h;
    uint64_t hi = capacity;
    while (lo < hi) {
        const uint64_t mid = lo + (hi - lo + 1) / 2;
        mmx::Footprint fp_mid{};
        rc = footprint_for(mid, &fp_mid);
        if (rc != MMX_OK)
            return reject_invalid(MMX_UAIM_REASON_ARITHMETIC_OVERFLOW, rc);
        ++out->candidates_checked;
        if (mmx::footprint_fits(*budget_view, fp_mid, request->reserve_bytes))
            lo = mid;
        else
            hi = mid - 1;
    }
    mmx::Footprint fp_chosen{};
    rc = footprint_for(lo, &fp_chosen);
    if (rc != MMX_OK)
        return reject_invalid(MMX_UAIM_REASON_ARITHMETIC_OVERFLOW, rc);
    fill_decision_footprint(fp_chosen, out);
    out->chosen_hot_capacity = lo;
    out->admitted = MMX_UAIM_DECISION_ADMITTED;
    out->reason = MMX_UAIM_REASON_OK;
    out->error = MMX_OK;
    return MMX_OK;
}

int mmx_uaim_admission_plan(const void* budget,
                            const mmx_uaim_admission_request* request,
                            mmx_uaim_admission_decision* out) {
    if (!budget || !request || !out) {
        if (out) {
            *out = mmx_uaim_admission_decision{};
            out->abi_version = MMX_RESOURCE_V09_ABI_VERSION;
            out->admitted = MMX_UAIM_DECISION_REJECTED;
            out->reason = MMX_UAIM_REASON_INVALID_REQUEST;
            out->error = MMX_E_INVALID;
        }
        return MMX_E_INVALID;
    }
    return mmx::uaim_admission_plan_from_budget(budget, request, out);
}

} // extern "C"
