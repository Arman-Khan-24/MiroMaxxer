// language: C++, file: src/kv_hot_cold.cpp
// target: Linux x86_64, MicroMaxxer v0.9 Stage 2B2 hot/cold KV coordinator.
// SessionImpl owns the bounded hot INT8 cache; this coordinator borrows it,
// owns the cold store + batched cold-attention context + lazy budgeted undo,
// and enforces commit-before-release demotion and savepoint eval abort.
#include "kv_hot_cold_internal.hpp"
#include "kv_cache_internal.hpp"
#include "kv_cold_store_internal.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <unistd.h>

namespace {

constexpr uint64_t kLayers = mmx::kv::kLayers;
constexpr uint64_t kW = mmx::kv::kW;
constexpr uint64_t kHeadDim = mmx::kv::kD;
constexpr uint64_t kRowBytes = 2 * kW + 2 * 2 * sizeof(float); // 1040
constexpr uint64_t kCodesBytes = kW * sizeof(int8_t);          // 512
constexpr uint64_t kScaleBytes = 2 * sizeof(float);            // 8

struct UndoRecord {
    uint64_t p{0};
    uint64_t bytes{0};
    uint8_t* data{nullptr};
    mmx::BudgetHold hold;
};

} // namespace

struct mmx_hot_cold {
    mmx::MemoryBudget* budget{nullptr};
    mmx_kv_cache* hot{nullptr};          // borrowed, never owned
    mmx_cold_store* store{nullptr};      // owned
    mmx_kv_cold_attention* cold_attn{nullptr}; // owned
    uint64_t context_capacity{0};
    uint64_t hot_capacity{0};
    uint32_t block_tokens{0};
    uint32_t evict_tokens{0};
    uint32_t max_positions{16};
    uint32_t max_blocks{0};
    uint64_t max_undo_records{0};

    uint64_t cold_tokens{0};
    bool tx_active{false};
    uint64_t tx_c0{0};
    uint64_t tx_l0{0};
    uint64_t tx_hot_len0{0};
    std::unique_ptr<UndoRecord[]> undo;
    uint32_t undo_count{0};
    uint64_t undo_bytes_current{0};
    uint64_t undo_bytes_peak{0};
    uint64_t undo_bytes_eval_peak{0};
    uint64_t undo_bytes_last_eval{0};

    uint64_t demotions{0};
    uint64_t demoted_tokens{0};
    uint64_t evals_committed{0};
    uint64_t hot_attention_calls{0};
    uint64_t demotion_failures{0};
    uint64_t savepoint_abort_failures{0};
    int abort_poison{0};

    mmx::BudgetHold meta_hold;
    uint64_t meta_bytes{0};
};

namespace {

void release_undo_records(mmx_hot_cold* hc) {
    for (uint32_t i = 0; i < hc->undo_count; ++i) {
        UndoRecord& r = hc->undo[i];
        if (r.data) {
            delete[] r.data;
            r.data = nullptr;
        }
        r.p = 0;
        r.bytes = 0;
        r.hold.reset();
    }
    hc->undo_count = 0;
    hc->undo_bytes_current = 0;
}

void drop_last_undo(mmx_hot_cold* hc) {
    if (!hc || hc->undo_count == 0) return;
    UndoRecord& r = hc->undo[hc->undo_count - 1];
    if (r.data) {
        delete[] r.data;
        r.data = nullptr;
    }
    if (hc->undo_bytes_current >= r.bytes)
        hc->undo_bytes_current -= r.bytes;
    else
        hc->undo_bytes_current = 0;
    r.p = 0;
    r.bytes = 0;
    r.hold.reset();
    --hc->undo_count;
}

void destroy_all(mmx_hot_cold* hc) {
    if (!hc) return;
    release_undo_records(hc);
    hc->undo.reset();
    if (hc->cold_attn) {
        mmx_cold_attention_destroy(hc->cold_attn);
        hc->cold_attn = nullptr;
    }
    if (hc->store) {
        mmx_cold_store_close(hc->store);
        hc->store = nullptr;
    }
    hc->meta_hold.reset();
    delete hc;
}

// Saves hot rows [0, p) for all 6 layers into a lazily budgeted kCache
// buffer. Layout per layer: align64(p * 1040); per row: K codes, V codes,
// K scales, V scales (1040 B). Must be called before any shift of these rows.
int save_undo(mmx_hot_cold* hc, uint64_t p) {
    if (p == 0) return MMX_OK;
    if (hc->undo_count >= hc->max_undo_records) return MMX_E_STATE;
    mmx_kv_cache* hot = hc->hot;
    if (p > hot->length) return MMX_E_STATE;
    const uint64_t per_layer = mmx::kv::align64(p * kRowBytes);
    const uint64_t bytes = kLayers * per_layer;
    UndoRecord& rec = hc->undo[hc->undo_count];
    int rc = rec.hold.acquire(hc->budget, mmx::kCache, bytes);
    if (rc != MMX_OK) return rc;
    uint8_t* data = new (std::nothrow) uint8_t[bytes];
    if (!data) {
        rec.hold.reset();
        return MMX_E_BUDGET;
    }
    rec.p = p;
    rec.bytes = bytes;
    rec.data = data;
    const uint64_t cap = hot->capacity;
    for (uint64_t l = 0; l < kLayers; ++l) {
        uint8_t* layer_base = data + l * per_layer;
        for (uint64_t j = 0; j < p; ++j) {
            uint8_t* row = layer_base + j * kRowBytes;
            const uint64_t idx = l * cap + j;
            std::memcpy(row, hot->kq8 + idx * kW, kCodesBytes);
            std::memcpy(row + kCodesBytes, hot->vq8 + idx * kW, kCodesBytes);
            std::memcpy(row + 2 * kCodesBytes, hot->kscale + idx * 2,
                        kScaleBytes);
            std::memcpy(row + 2 * kCodesBytes + kScaleBytes,
                        hot->vscale + idx * 2, kScaleBytes);
        }
    }
    ++hc->undo_count;
    hc->undo_bytes_current += bytes;
    if (hc->undo_bytes_current > hc->undo_bytes_peak)
        hc->undo_bytes_peak = hc->undo_bytes_current;
    if (hc->undo_bytes_current > hc->undo_bytes_eval_peak)
        hc->undo_bytes_eval_peak = hc->undo_bytes_current;
    return MMX_OK;
}

// Copies one undo record's rows into hot rows [dst_row, dst_row + rec.p) for
// all 6 layers.
void restore_undo_record(mmx_kv_cache* hot, const UndoRecord& rec,
                         uint64_t dst_row) {
    if (rec.p == 0 || !rec.data) return;
    const uint64_t cap = hot->capacity;
    const uint64_t per_layer = mmx::kv::align64(rec.p * kRowBytes);
    for (uint64_t l = 0; l < kLayers; ++l) {
        const uint8_t* layer_base = rec.data + l * per_layer;
        for (uint64_t j = 0; j < rec.p; ++j) {
            const uint8_t* row = layer_base + j * kRowBytes;
            const uint64_t idx = l * cap + dst_row + j;
            std::memcpy(hot->kq8 + idx * kW, row, kCodesBytes);
            std::memcpy(hot->vq8 + idx * kW, row + kCodesBytes, kCodesBytes);
            std::memcpy(hot->kscale + idx * 2,
                        row + 2 * kCodesBytes, kScaleBytes);
            std::memcpy(hot->vscale + idx * 2,
                        row + 2 * kCodesBytes + kScaleBytes, kScaleBytes);
        }
    }
}

// Shift hot rows [0, suffix_rows) right to [dst_row, dst_row+suffix_rows)
// within every layer. memmove handles overlap.
void shift_hot_rows_right(mmx_kv_cache* hot, uint64_t dst_row,
                          uint64_t suffix_rows) {
    if (suffix_rows == 0 || dst_row == 0) return;
    const uint64_t cap = hot->capacity;
    for (uint64_t l = 0; l < kLayers; ++l) {
        std::memmove(hot->kq8 + (l * cap + dst_row) * kW,
                     hot->kq8 + (l * cap) * kW,
                     static_cast<size_t>(suffix_rows * kW));
        std::memmove(hot->vq8 + (l * cap + dst_row) * kW,
                     hot->vq8 + (l * cap) * kW,
                     static_cast<size_t>(suffix_rows * kW));
        std::memmove(hot->kscale + (l * cap + dst_row) * 2,
                     hot->kscale + (l * cap) * 2,
                     static_cast<size_t>(suffix_rows * 2 * sizeof(float)));
        std::memmove(hot->vscale + (l * cap + dst_row) * 2,
                     hot->vscale + (l * cap) * 2,
                     static_cast<size_t>(suffix_rows * 2 * sizeof(float)));
    }
}

void shift_hot_rows_left(mmx_kv_cache* hot, uint64_t d, uint64_t hot_len) {
    if (d == 0 || hot_len <= d) return;
    const uint64_t keep = hot_len - d;
    const uint64_t cap = hot->capacity;
    for (uint64_t l = 0; l < kLayers; ++l) {
        std::memmove(hot->kq8 + (l * cap) * kW,
                     hot->kq8 + (l * cap + d) * kW,
                     static_cast<size_t>(keep * kW));
        std::memmove(hot->vq8 + (l * cap) * kW,
                     hot->vq8 + (l * cap + d) * kW,
                     static_cast<size_t>(keep * kW));
        std::memmove(hot->kscale + (l * cap) * 2,
                     hot->kscale + (l * cap + d) * 2,
                     static_cast<size_t>(keep * 2 * sizeof(float)));
        std::memmove(hot->vscale + (l * cap) * 2,
                     hot->vscale + (l * cap + d) * 2,
                     static_cast<size_t>(keep * 2 * sizeof(float)));
    }
}

// One demotion batch ending in a single cold commit before any hot shift.
int demote_batch(mmx_hot_cold* hc, uint64_t need, const int32_t* cancel) {
    const uint64_t B = hc->block_tokens;
    const uint64_t hot_len = hc->hot->length;
    const uint64_t full = (hot_len / B) * B;
    const uint64_t target =
        std::max<uint64_t>(hc->evict_tokens, need);
    const uint64_t rounded = ((target + B - 1) / B) * B;
    const uint64_t D = std::min<uint64_t>(rounded, full);
    if (D == 0 || (D % B) != 0 || D > hot_len ||
        (hc->cold_tokens % B) != 0 || D < need)
        return MMX_E_STATE;
    const uint64_t blocks = D / B;
    const uint64_t committed = mmx::cold_store_committed_count(hc->store);
    if (committed + kLayers * blocks > hc->max_blocks)
        return MMX_E_RANGE;
    if (mmx::cancel_requested(cancel)) return MMX_E_CANCELLED;

    const uint64_t C = hc->cold_tokens;
    // Pre-eval rows among the demoted hot rows [0, D): p > 0 only while the
    // cold frontier has not yet passed the pre-eval logical length.
    uint64_t p = 0;
    if (hc->tx_l0 > C) {
        const uint64_t upto = std::min(hc->tx_l0, C + D);
        p = upto > C ? upto - C : 0;
    }
    bool saved = false;
    if (p > 0) {
        int rc = save_undo(hc, p);
        if (rc != MMX_OK) {
            ++hc->demotion_failures;
            return rc;
        }
        saved = true;
    }
    bool started = false;
    auto fail = [&](int code) {
        if (started) (void)mmx_cold_store_rollback_tx(hc->store);
        if (saved) drop_last_undo(hc);
        ++hc->demotion_failures;
        return code;
    };

    int rc = mmx_cold_store_begin_tx(hc->store);
    if (rc != MMX_OK) return fail(rc);
    started = true;

    const uint64_t cap = hc->hot->capacity;
    for (uint64_t l = 0; l < kLayers; ++l) {
        for (uint64_t b = 0; b < blocks; ++b) {
            if (mmx::cancel_requested(cancel))
                return fail(MMX_E_CANCELLED);
            const uint64_t row0 = b * B;
            const uint64_t idx = l * cap + row0;
            const int8_t* kcodes = hc->hot->kq8 + idx * kW;
            const int8_t* vcodes = hc->hot->vq8 + idx * kW;
            const float* kscales = hc->hot->kscale + idx * 2;
            const float* vscales = hc->hot->vscale + idx * 2;
            rc = mmx_cold_store_append_block(
                hc->store, static_cast<uint32_t>(l), C + row0,
                static_cast<uint32_t>(B), kcodes, vcodes, kscales, vscales,
                cancel);
            if (rc != MMX_OK) return fail(rc);
        }
    }
    if (mmx::cancel_requested(cancel)) return fail(MMX_E_CANCELLED);
    rc = mmx_cold_store_commit_tx(hc->store);
    if (rc != MMX_OK) return fail(rc);

    // Commit succeeded: release hot rows only now (I3).
    shift_hot_rows_left(hc->hot, D, hot_len);
    hc->hot->length = hot_len - D;
    hc->cold_tokens = C + D;
    ++hc->demotions;
    hc->demoted_tokens += D;
    return MMX_OK;
}

} // namespace

int mmx_hot_cold_create(void* budget_ptr, mmx_kv_cache* hot,
                        uint64_t context_capacity, uint64_t hot_capacity,
                        uint32_t block_tokens, uint32_t evict_tokens,
                        uint32_t max_positions, uint32_t max_blocks,
                        const char* cold_path, mmx_hot_cold** out) {
    if (!budget_ptr || !hot || !cold_path || !*cold_path || !out)
        return MMX_E_INVALID;
    *out = nullptr;
    const uint64_t max_records = (hot_capacity + block_tokens - 1) / block_tokens + 1;
    const uint64_t meta_bytes =
        mmx::kv::align64(sizeof(mmx_hot_cold)) +
        mmx::kv::align64(uint64_t(max_records) * sizeof(UndoRecord));
    auto* hc = new (std::nothrow) mmx_hot_cold();
    if (!hc) return MMX_E_BUDGET;
    hc->budget = static_cast<mmx::MemoryBudget*>(budget_ptr);
    hc->hot = hot;
    hc->context_capacity = context_capacity;
    hc->hot_capacity = hot_capacity;
    hc->block_tokens = block_tokens;
    hc->evict_tokens = evict_tokens;
    hc->max_positions = max_positions;
    hc->max_blocks = max_blocks;
    hc->max_undo_records = max_records;
    hc->meta_bytes = meta_bytes;

    int rc = hc->meta_hold.acquire(hc->budget, mmx::kSchedulerMetadata,
                                   meta_bytes);
    if (rc != MMX_OK) {
        delete hc;
        return rc;
    }
    hc->undo.reset(new (std::nothrow) UndoRecord[max_records]);
    if (!hc->undo) {
        hc->meta_hold.reset();
        delete hc;
        return MMX_E_BUDGET;
    }

    mmx_cold_store_config scfg{};
    scfg.block_tokens = block_tokens;
    scfg.max_blocks = max_blocks;
    scfg.flags = 0;
    scfg.reserved = 0;
    rc = mmx_cold_store_create(cold_path, hc->budget, &scfg, &hc->store, &rc);
    if (rc != MMX_OK) {
        destroy_all(hc);
        return rc;
    }
    rc = mmx_cold_attention_create_ex(hc->budget, block_tokens, max_positions,
                                      &hc->cold_attn, &rc);
    if (rc != MMX_OK) {
        destroy_all(hc); // closes the store just created
        ::unlink(cold_path);
        return rc;
    }
    *out = hc;
    return MMX_OK;
}

void mmx_hot_cold_destroy(mmx_hot_cold* hc) { destroy_all(hc); }

int mmx_hot_cold_begin_eval(mmx_hot_cold* hc, uint64_t logical_length) {
    if (!hc || !hc->store || !hc->hot || !hc->cold_attn)
        return MMX_E_INVALID;
    if (hc->abort_poison != 0) return hc->abort_poison;
    if (hc->tx_active) return MMX_E_STATE;
    if (hc->cold_tokens > logical_length) return MMX_E_INVALID;
    if (hc->hot->length != logical_length - hc->cold_tokens)
        return MMX_E_INVALID;
    if ((hc->cold_tokens % hc->block_tokens) != 0) return MMX_E_INVALID;
    if (hc->cold_tokens > 0) {
        for (uint32_t l = 0; l < kLayers; ++l) {
            uint32_t blocks = 0;
            uint64_t record_bytes = 0;
            int rc = mmx::cold_store_validate_prefix(
                hc->store, l, hc->cold_tokens, &blocks, &record_bytes,
                nullptr);
            if (rc != MMX_OK) return rc;
            if (uint64_t(blocks) != hc->cold_tokens / hc->block_tokens)
                return MMX_E_STATE;
        }
    }
    int rc = mmx_kv_cache_begin_tx(hc->hot);
    if (rc != MMX_OK) return rc;
    rc = mmx::cold_store_savepoint_begin(hc->store);
    if (rc != MMX_OK) {
        (void)mmx_kv_cache_rollback_tx(hc->hot);
        return rc;
    }
    hc->tx_c0 = hc->cold_tokens;
    hc->tx_l0 = logical_length;
    hc->tx_hot_len0 = hc->hot->length;
    hc->undo_count = 0;
    hc->undo_bytes_current = 0;
    hc->undo_bytes_eval_peak = 0;
    hc->tx_active = true;
    return MMX_OK;
}

bool mmx_hot_cold_tx_active(const mmx_hot_cold* hc) {
    return hc && hc->tx_active;
}

int mmx_hot_cold_commit_eval(mmx_hot_cold* hc) {
    if (!hc || !hc->tx_active) return MMX_E_STATE;
    if (hc->abort_poison != 0) return hc->abort_poison;
    if (!mmx::cold_store_savepoint_active(hc->store) ||
        !hc->hot->tx_active)
        return MMX_E_STATE;
    // Both operations are non-fallible once activations are verified.
    int rc = mmx::cold_store_savepoint_commit(hc->store);
    if (rc != MMX_OK) return rc;
    rc = mmx_kv_cache_commit_tx(hc->hot);
    if (rc != MMX_OK) return rc;
    release_undo_records(hc);
    hc->undo_bytes_last_eval = hc->undo_bytes_eval_peak;
    hc->tx_active = false;
    ++hc->evals_committed;
    return MMX_OK;
}

int mmx_hot_cold_abort_eval(mmx_hot_cold* hc) {
    if (!hc) return MMX_OK;
    if (hc->abort_poison != 0) return hc->abort_poison;
    if (!hc->tx_active) return MMX_OK;
    int abort_rc = MMX_OK;

    // Drop any active cold append transaction first; savepoint truncate
    // handles both committed-during-eval markers and partial records.
    (void)mmx_cold_store_rollback_tx(hc->store);

    const uint64_t c0 = hc->tx_c0;
    const uint64_t l0 = hc->tx_l0;
    const uint64_t hot_len0 = hc->tx_hot_len0;
    const uint64_t ccur = hc->cold_tokens;
    const uint64_t saved_rows = (ccur > c0 && l0 > c0)
                                    ? std::min<uint64_t>(ccur, l0) - c0
                                    : 0;
    uint64_t sum_rows = 0;
    for (uint32_t i = 0; i < hc->undo_count; ++i)
        sum_rows += hc->undo[i].p;
    if (sum_rows != saved_rows) abort_rc = MMX_E_STATE;
    const uint64_t suffix_rows =
        (l0 > std::max<uint64_t>(ccur, c0)) ? l0 - std::max<uint64_t>(ccur, c0)
                                           : 0;

    // Shift pre-eval rows that are still resident right by the number of
    // pre-eval rows that had been demoted, then copy undo rows to the front.
    if (saved_rows > 0 && suffix_rows > 0)
        shift_hot_rows_right(hc->hot, sum_rows, suffix_rows);
    uint64_t dst_row = 0;
    for (uint32_t i = 0; i < hc->undo_count; ++i) {
        restore_undo_record(hc->hot, hc->undo[i], dst_row);
        dst_row += hc->undo[i].p;
    }
    hc->hot->length = hot_len0;
    // Close the hot cache transaction (length restored above either way).
    if (hc->hot->tx_active) (void)mmx_kv_cache_rollback_tx(hc->hot);
    else hc->hot->length = hot_len0;

    int sp = mmx::cold_store_savepoint_abort(hc->store);
    if (sp != MMX_OK) {
        if (abort_rc == MMX_OK) abort_rc = sp;
        ++hc->savepoint_abort_failures;
        // Cannot restore the cold file; poison until destroy rather than
        // pretending recovery on a later call.
        hc->abort_poison = sp;
    }
    hc->cold_tokens = c0;
    release_undo_records(hc);
    hc->undo_bytes_last_eval = hc->undo_bytes_eval_peak;
    hc->tx_active = false;
    return abort_rc;
}

int mmx_hot_cold_attention(mmx_hot_cold* hc, uint32_t layer,
                           const float* q_rope, uint64_t global_past,
                           const float* local_k, const float* local_v,
                           uint32_t n_positions, float* context_out,
                           const int32_t* cancel) {
    if (!hc || !hc->hot || !hc->cold_attn || !q_rope || !local_k ||
        !local_v || !context_out || n_positions == 0 || layer >= kLayers)
        return MMX_E_INVALID;
    if (hc->abort_poison != 0) return hc->abort_poison;
    const uint64_t C = hc->cold_tokens;
    const uint64_t hot_len = hc->hot->length;
    if (global_past != C + hot_len) return MMX_E_STATE;
    if (n_positions > hc->max_positions) return MMX_E_RANGE;
    // Resident path requires room for both history and local score scratch
    // (hot_len + P <= H). At the pre-demotion boundary (hot_len == H) the
    // shared hot cache has no spare rows for that scratch, so use the batched
    // decode with cold_tokens == 0 over the same hot rows and local rows.
    if (C == 0 && hot_len + n_positions <= hc->hot_capacity) {
        ++hc->hot_attention_calls;
        return mmx_kv_cache_attention(hc->hot, layer, q_rope, hot_len,
                                      local_k, local_v, n_positions,
                                      context_out, cancel);
    }
    return mmx_cold_attention_decode_chunk(
        hc->cold_attn, hc->store, layer, C, q_rope, hc->hot, hot_len,
        local_k, local_v, n_positions, context_out, cancel);
}

int mmx_hot_cold_append(mmx_hot_cold* hc, uint64_t chunk_start,
                        uint64_t n_positions, const float* const* k_layers,
                        const float* const* v_layers, const int32_t* cancel) {
    if (!hc || !hc->hot || !k_layers || !v_layers || n_positions == 0)
        return MMX_E_INVALID;
    if (hc->abort_poison != 0) return hc->abort_poison;
    if (n_positions > hc->max_positions) return MMX_E_RANGE;
    uint64_t C = hc->cold_tokens;
    uint64_t hot_len = hc->hot->length;
    if (chunk_start != C + hot_len) return MMX_E_STATE;
    if (hot_len + n_positions > hc->hot_capacity) {
        const uint64_t need = hot_len + n_positions - hc->hot_capacity;
        int rc = demote_batch(hc, need, cancel);
        if (rc != MMX_OK) return rc;
        hot_len = hc->hot->length;
        C = hc->cold_tokens;
        if (hot_len + n_positions > hc->hot_capacity)
            return MMX_E_STATE;
        if (chunk_start != C + hot_len) return MMX_E_STATE;
    }
    // Hot-local append offset only: past == hot->length, never global.
    return mmx_kv_cache_append(hc->hot, hot_len, n_positions, k_layers,
                               v_layers, cancel);
}

int mmx_hot_cold_reset(mmx_hot_cold* hc) {
    if (!hc || !hc->store) return MMX_E_INVALID;
    if (hc->abort_poison != 0) return hc->abort_poison;
    if (hc->tx_active || mmx::cold_store_savepoint_active(hc->store))
        return MMX_E_STATE;
    int rc = mmx::cold_store_reset_empty(hc->store);
    if (rc != MMX_OK) return rc;
    release_undo_records(hc);
    hc->cold_tokens = 0;
    return MMX_OK;
}

int mmx_hot_cold_fill_info(mmx_hot_cold* hc, mmx_kv_cache* hot,
                           uint64_t logical_length, int32_t poison_error,
                           mmx_session_v09_info* out) {
    if (!hc || !hot || !out) return MMX_E_INVALID;
    std::memset(out, 0, sizeof(*out));
    out->prefill_chunk = hc->max_positions;
    out->block_tokens = hc->block_tokens;
    out->evict_tokens = hc->evict_tokens;
    out->flags = 0;
    out->max_positions = hc->max_positions;
    out->poison_error = poison_error;
    out->hot_capacity = hc->hot_capacity;
    out->cold_max_blocks = hc->max_blocks;
    out->context_capacity = hc->context_capacity;
    out->logical_length = logical_length;
    out->cold_tokens = hc->cold_tokens;
    out->hot_tokens = hot->length;
    out->poisoned = poison_error != 0 ? 1u : 0u;
    out->savepoint_active = mmx::cold_store_savepoint_active(hc->store) ? 1u : 0u;
    out->eval_tx_active = hc->tx_active ? 1u : 0u;

    out->demotions = hc->demotions;
    out->demoted_tokens = hc->demoted_tokens;
    out->evals_committed = hc->evals_committed;
    out->hot_attention_calls = hc->hot_attention_calls;
    out->demotion_failures = hc->demotion_failures;
    out->savepoint_abort_failures = hc->savepoint_abort_failures;
    out->undo_records_max = hc->max_undo_records;
    out->undo_bytes_current = hc->undo_bytes_current;
    out->undo_bytes_peak = hc->undo_bytes_peak;
    out->undo_bytes_last_eval = hc->undo_bytes_last_eval;
    out->coordinator_meta_bytes = hc->meta_bytes;

    mmx::ColdStoreExtStats es{};
    if (mmx::cold_store_ext_stats(hc->store, &es) == MMX_OK) {
        out->cold_store_meta_bytes = es.meta_bytes;
        out->cold_store_scratch_bytes = es.scratch_bytes;
        out->cold_file_bytes = es.file_bytes;
        out->cold_committed_blocks = es.committed_blocks;
        out->cold_pending_blocks = es.pending_blocks;
        out->cold_generation = es.generation;
        out->cold_committed_token_end = es.committed_token_end;
        out->cold_record_bytes = es.committed_record_bytes;
        out->cold_marker_bytes = es.marker_bytes_committed;
        out->cold_bytes_written = es.bytes_written;
        out->cold_bytes_read = es.bytes_read;
        out->cold_bytes_truncated = es.bytes_truncated;
        out->cold_write_calls = es.write_calls;
        out->cold_read_calls = es.read_calls;
        out->cold_savepoint_aborts = es.savepoint_aborts;
        out->cold_resets = es.reset_count;
        out->cold_checksum_ns = es.checksum_ns;
        out->cold_io_ns = es.io_ns;
    }

    mmx_cold_attention_info_v2 ai{};
    if (mmx_cold_attention_inspect_v2(hc->cold_attn, &ai) == MMX_OK) {
        out->cold_attention_meta_bytes = ai.metadata_bytes;
        out->cold_attention_scratch_bytes = ai.scratch_bytes;
        out->decode_calls = ai.decode_calls;
        out->chunk_decode_calls = ai.chunk_decode_calls;
        out->cold_blocks_read = ai.blocks_read;
        out->cold_attention_bytes_read = ai.bytes_read;
        out->cold_attention_ns = ai.attention_ns;
        out->cold_attention_checksum_ns = ai.checksum_ns;
        out->cold_attention_io_ns = ai.store_io_ns;
        out->cold_attention_read_io_ns = ai.read_io_ns;
        out->cold_attention_last_blocks = ai.last_blocks;
        out->cold_attention_last_positions = ai.last_positions;
        out->cold_tokens_processed = ai.cold_tokens_processed;
        out->hot_tokens_processed = ai.hot_tokens_processed;
    }

    mmx_kv_inspect ki{};
    if (mmx_kv_cache_inspect(hot, &ki) == MMX_OK) {
        out->hot_data_bytes = ki.data_bytes;
        out->hot_metadata_bytes = ki.metadata_bytes;
        out->hot_scratch_bytes = ki.scratch_bytes;
        out->hot_attention_ns = ki.attention_ns;
        out->hot_append_count = ki.append_count;
    }
    return MMX_OK;
}

uint64_t mmx_hot_cold_cold_tokens(const mmx_hot_cold* hc) {
    return hc ? hc->cold_tokens : 0;
}

uint64_t mmx_hot_cold_max_undo_records(const mmx_hot_cold* hc) {
    return hc ? hc->max_undo_records : 0;
}

uint64_t mmx_hot_cold_undo_peak(const mmx_hot_cold* hc) {
    return hc ? hc->undo_bytes_peak : 0;
}

mmx_cold_store* mmx_hot_cold_store(mmx_hot_cold* hc) {
    return hc ? hc->store : nullptr;
}

int mmx_hot_cold_plan_footprint(uint64_t hot_capacity, uint32_t block_tokens,
                                uint64_t* meta_bytes,
                                uint64_t* undo_records_max) {
    if (!meta_bytes || !undo_records_max || hot_capacity == 0 ||
        block_tokens == 0 || block_tokens > MMX_COLD_ATTN_MAX_BLOCK_TOKENS)
        return MMX_E_INVALID;
    const uint64_t b = block_tokens;
    if (hot_capacity > UINT64_MAX - (b - 1)) return MMX_E_RANGE;
    const uint64_t max_records = (hot_capacity + b - 1) / b + 1;
    if (max_records > UINT64_MAX / sizeof(UndoRecord)) return MMX_E_RANGE;
    const uint64_t rec_bytes = max_records * sizeof(UndoRecord);
    const uint64_t struct_bytes = mmx::kv::align64(sizeof(mmx_hot_cold));
    const uint64_t rec_array = mmx::kv::align64(rec_bytes);
    if (struct_bytes > UINT64_MAX - rec_array) return MMX_E_RANGE;
    *meta_bytes = struct_bytes + rec_array;
    *undo_records_max = max_records;
    return MMX_OK;
}
