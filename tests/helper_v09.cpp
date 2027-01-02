// Test-only shim for Stage 2B2 internal cold-store savepoint/reset/CRC and
// hot/cold coordinator introspection. No production ABI change.
#include "kv_cold_store_internal.hpp"
#include "kv_hot_cold_internal.hpp"
#include "kv_cache_internal.hpp"

#include <cstdint>
#include <new>

extern "C" {

int mmx_test_cold_savepoint_begin(void* store) {
    return mmx::cold_store_savepoint_begin(static_cast<mmx_cold_store*>(store));
}
int mmx_test_cold_savepoint_commit(void* store) {
    return mmx::cold_store_savepoint_commit(static_cast<mmx_cold_store*>(store));
}
int mmx_test_cold_savepoint_abort(void* store) {
    return mmx::cold_store_savepoint_abort(static_cast<mmx_cold_store*>(store));
}
int mmx_test_cold_savepoint_active(void* store) {
    return mmx::cold_store_savepoint_active(
               static_cast<const mmx_cold_store*>(store)) ? 1 : 0;
}
int mmx_test_cold_reset_empty(void* store) {
    return mmx::cold_store_reset_empty(static_cast<mmx_cold_store*>(store));
}
int mmx_test_cold_ext_stats(void* store, mmx::ColdStoreExtStats* out) {
    return mmx::cold_store_ext_stats(
        static_cast<const mmx_cold_store*>(store), out);
}
uint64_t mmx_test_crc64(const void* data, uint64_t n) {
    return mmx::cold_store_crc64(data, static_cast<size_t>(n));
}

/* Direct coordinator fixture: create a hot INT8 cache and coordinator over it
 * without a model, so demotion/attention/undo paths can be exercised on
 * synthetic rows. */
struct mmx_test_hc {
    void* budget;
    mmx_kv_cache* hot;
    mmx_hot_cold* hc;
};

int mmx_test_hc_create(void* budget, uint64_t context_capacity,
                       uint64_t hot_capacity, uint32_t block_tokens,
                       uint32_t evict_tokens, uint32_t max_positions,
                       uint32_t max_blocks, const char* cold_path,
                       mmx_test_hc** out) {
    if (!budget || !cold_path || !out) return MMX_E_INVALID;
    *out = nullptr;
    mmx_kv_config cfg{};
    cfg.kind = MMX_KV_KIND_INT8;
    mmx_kv_cache* hot = nullptr;
    int rc = MMX_E_INVALID;
    rc = mmx_kv_cache_create(budget, &cfg, hot_capacity, &hot, &rc);
    if (rc != MMX_OK) return rc;
    mmx_hot_cold* hc = nullptr;
    rc = mmx_hot_cold_create(budget, hot, context_capacity, hot_capacity,
                             block_tokens, evict_tokens, max_positions,
                             max_blocks, cold_path, &hc);
    if (rc != MMX_OK) {
        mmx_kv_cache_destroy(hot);
        return rc;
    }
    auto* t = new (std::nothrow) mmx_test_hc();
    if (!t) {
        mmx_hot_cold_destroy(hc);
        mmx_kv_cache_destroy(hot);
        return MMX_E_BUDGET;
    }
    t->budget = budget;
    t->hot = hot;
    t->hc = hc;
    *out = t;
    return MMX_OK;
}

void mmx_test_hc_destroy(mmx_test_hc* t) {
    if (!t) return;
    mmx_hot_cold_destroy(t->hc);
    mmx_kv_cache_destroy(t->hot);
    delete t;
}

mmx_kv_cache* mmx_test_hc_hot(mmx_test_hc* t) { return t ? t->hot : nullptr; }
mmx_hot_cold* mmx_test_hc_coord(mmx_test_hc* t) { return t ? t->hc : nullptr; }
mmx_cold_store* mmx_test_hc_store(mmx_test_hc* t) {
    return t ? mmx_hot_cold_store(t->hc) : nullptr;
}
int mmx_test_hc_info(mmx_test_hc* t, uint64_t logical_length, int32_t poison,
                     mmx_session_v09_info* out) {
    if (!t || !out) return MMX_E_INVALID;
    return mmx_hot_cold_fill_info(t->hc, t->hot, logical_length, poison, out);
}

int mmx_test_hc_begin(mmx_test_hc* t, uint64_t logical_length) {
    return mmx_hot_cold_begin_eval(t->hc, logical_length);
}
int mmx_test_hc_commit(mmx_test_hc* t) {
    return mmx_hot_cold_commit_eval(t->hc);
}
int mmx_test_hc_abort(mmx_test_hc* t) {
    return mmx_hot_cold_abort_eval(t->hc);
}
int mmx_test_hc_tx_active(mmx_test_hc* t) {
    return mmx_hot_cold_tx_active(t->hc) ? 1 : 0;
}
int mmx_test_hc_attention(mmx_test_hc* t, uint32_t layer,
                          const float* q_rope, uint64_t global_past,
                          const float* local_k, const float* local_v,
                          uint32_t n_positions, float* context_out,
                          const int32_t* cancel) {
    return mmx_hot_cold_attention(t->hc, layer, q_rope, global_past, local_k,
                                  local_v, n_positions, context_out, cancel);
}
int mmx_test_hc_append(mmx_test_hc* t, uint64_t chunk_start,
                       uint64_t n_positions, const float* const* k_layers,
                       const float* const* v_layers, const int32_t* cancel) {
    return mmx_hot_cold_append(t->hc, chunk_start, n_positions, k_layers,
                               v_layers, cancel);
}
int mmx_test_hc_reset(mmx_test_hc* t) { return mmx_hot_cold_reset(t->hc); }
uint64_t mmx_test_hc_cold_tokens(mmx_test_hc* t) {
    return mmx_hot_cold_cold_tokens(t->hc);
}
uint64_t mmx_test_hc_max_undo_records(mmx_test_hc* t) {
    return mmx_hot_cold_max_undo_records(t->hc);
}
uint64_t mmx_test_hc_undo_peak(mmx_test_hc* t) {
    return mmx_hot_cold_undo_peak(t->hc);
}

/* Read current hot rows [start, start+count) from all layers. */
int mmx_test_hot_dump_rows(mmx_kv_cache* hot, uint32_t layer, uint64_t start,
                           uint64_t count, int8_t* k_codes, int8_t* v_codes,
                           float* k_scales, float* v_scales) {
    if (!hot || !k_codes || !v_codes || !k_scales || !v_scales) return -1;
    if (layer >= 6u || count == 0) return -1;
    if (start > hot->capacity || count > hot->capacity - start) return -2;
    const size_t code_bytes = size_t(count) * (MMX_KV_WIDTH * 1);
    const size_t row = size_t(layer) * size_t(hot->capacity) + size_t(start);
    __builtin_memcpy(k_codes, hot->kq8 + row * MMX_KV_WIDTH, code_bytes);
    __builtin_memcpy(v_codes, hot->vq8 + row * MMX_KV_WIDTH, code_bytes);
    __builtin_memcpy(k_scales, hot->kscale + row * 2,
                     size_t(count) * 2 * sizeof(float));
    __builtin_memcpy(v_scales, hot->vscale + row * 2,
                     size_t(count) * 2 * sizeof(float));
    return 0;
}

} // extern "C"
