/* MicroMaxxer v0.9/v10 UAIM Stage 2 — adaptive KV backend selection and
 * resource-aware session creation.
 *
 * Additive, versioned contract on top of Stage 1 (mmx_resource_v09.h):
 *   - backend/preference enums for the two existing INT8 KV backends:
 *       * resident INT8 (v0.8 mmx_kv_cache, capacity == context_capacity)
 *       * bounded hot + cold INT8 (v0.9 Stage 2B2 coordinator + Stage 2A file)
 *   - deterministic admission planner that rejects a backend unless the exact
 *     session-create reservation AND the worst-case evaluation working-memory
 *     reserve fit every MemoryBudget category and the total limit;
 *   - explicit opt-in create path (mmx_session_uaim_create_v10) consuming a
 *     planner decision, rechecking the live budget and rejecting stale or
 *     forged plans before any allocation/file/fd/lock is created;
 *   - unified inspection (mmx_session_uaim_resource_inspect_v10) and KV
 *     provider inspection for both resident and hot/cold sessions. Resident
 *     inspection reports zero cold-store/cold-attention/undo bytes and never
 *     fabricates file-backed counters.
 *
 * Existing v0.6/v0.7/v0.8/v0.9 APIs, structs and disk formats are unchanged.
 * MemoryBudget remains the sole accounting authority. Cold-store file bytes
 * are file-backed storage, excluded from resident/peak/budget RAM bytes.
 *
 * The planner is pure and deterministic for an identical request and budget
 * snapshot. It never resizes a KV cache at runtime and never modifies a
 * caller-supplied explicit geometry (B/E/P/H): hot_capacity == 0 lets the
 * planner choose H; a nonzero hot_capacity is an exact constraint.
 *
 * Non-goals: WeightResidencyManager, RecurrentStateManager, MoE/expert cache,
 * async I/O, io_uring, O_DIRECT, background prefetch, general scheduler,
 * Blood integration, new quantization formats, dynamic hot-cache resizing,
 * Stage 2A format changes. */
#ifndef MMX_RESOURCE_V10_H
#define MMX_RESOURCE_V10_H

#include <stddef.h>
#include <stdint.h>

#include "mmx_resource_v09.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MMX_RESOURCE_V10_ABI_VERSION 1u
#define MMX_UAIM_PLAN_V10_VERSION 1u
#define MMX_UAIM_SNAPSHOT_V10_VERSION 1u
#define MMX_UAIM_MAX_RESOURCES_V10 4u
#define MMX_UAIM_BUDGET_CATEGORIES_V10 MMX_UAIM_BUDGET_CATEGORIES

/* Backends. AUTO is request-only; a selected backend is always RESIDENT_INT8
 * or HOT_COLD_INT8. NONE marks a rejected plan. */
enum {
    MMX_UAIM_BACKEND_RESIDENT_INT8 = 0,
    MMX_UAIM_BACKEND_HOT_COLD_INT8 = 1,
    MMX_UAIM_BACKEND_AUTO = 2,
    MMX_UAIM_BACKEND_NONE = 255
};

/* Preferences:
 *   LATENCY_FIRST: resident when the full resident session fits; otherwise
 *                  hot/cold fallback (largest H that fits unless H fixed).
 *   MEMORY_FIRST : evaluate hot/cold first and minimize resident KV
 *                  allocation (smallest valid H unless H fixed); resident only
 *                  as fallback. A smaller hot window is NOT claimed faster.
 *   AUTOMATIC    : resident when practical (fits), else hot/cold; same
 *                  deterministic ordering as LATENCY_FIRST with distinct
 *                  reason codes. */
enum {
    MMX_UAIM_PREF_LATENCY_FIRST = 0,
    MMX_UAIM_PREF_MEMORY_FIRST = 1,
    MMX_UAIM_PREF_AUTOMATIC = 2
};

/* Explicit per-decision reason codes. Success reasons are 1..8, rejection
 * reasons 100+, candidate feasibility reasons 10/103/104. */
enum {
    MMX_UAIM_REASON_V10_NONE = 0,
    MMX_UAIM_REASON_V10_EXPLICIT_RESIDENT = 1,
    MMX_UAIM_REASON_V10_EXPLICIT_HOT_COLD = 2,
    MMX_UAIM_REASON_V10_LATENCY_RESIDENT = 3,
    MMX_UAIM_REASON_V10_LATENCY_HOT_COLD_FALLBACK = 4,
    MMX_UAIM_REASON_V10_MEMORY_HOT_COLD_PREFERRED = 5,
    MMX_UAIM_REASON_V10_MEMORY_RESIDENT_FALLBACK = 6,
    MMX_UAIM_REASON_V10_AUTOMATIC_RESIDENT = 7,
    MMX_UAIM_REASON_V10_AUTOMATIC_HOT_COLD_FALLBACK = 8,
    MMX_UAIM_REASON_V10_NOT_EVALUATED = 9,
    MMX_UAIM_REASON_V10_CANDIDATE_FITS = 10,
    MMX_UAIM_REASON_V10_INVALID_REQUEST = 100,
    MMX_UAIM_REASON_V10_INVALID_GEOMETRY = 101,
    MMX_UAIM_REASON_V10_ARITHMETIC_OVERFLOW = 102,
    MMX_UAIM_REASON_V10_RESIDENT_BUDGET_INFEASIBLE = 103,
    MMX_UAIM_REASON_V10_HOT_COLD_BUDGET_INFEASIBLE = 104,
    MMX_UAIM_REASON_V10_NO_BACKEND_FITS = 105,
    MMX_UAIM_REASON_V10_PLAN_STALE = 106,
    MMX_UAIM_REASON_V10_MODEL_MISMATCH = 107
};

/* limited_by_category markers for plans/feasibility. */
#define MMX_UAIM_V10_NO_LIMIT 0xFFFFFFFFu
#define MMX_UAIM_V10_TOTAL_LIMIT 0xFEu

typedef struct {
    uint32_t abi_version;      /* MMX_RESOURCE_V10_ABI_VERSION */
    uint32_t backend;          /* requested: RESIDENT/HOT_COLD/AUTO */
    uint32_t preference;       /* MMX_UAIM_PREF_* */
    uint32_t prefill_chunk;    /* 1..16; 0 => 16 */
    uint32_t block_tokens;     /* B: 1..256; required for HOT_COLD/AUTO */
    uint32_t evict_tokens;     /* E: >= B, E % B == 0 */
    uint32_t flags;            /* must be 0 */
    uint64_t context_capacity; /* 1..MMX_V06_MAX_CONTEXT_CAPACITY */
    uint64_t model_path_bytes; /* >= 1, strlen(model path)+1 */
    uint64_t hot_capacity;     /* 0 => planner-selected H; >0 exact H */
    uint64_t cold_max_blocks;  /* 0 => 6 * ceil(capacity / B) */
    uint64_t reserve_bytes;    /* required unallocated TOTAL headroom after
                                * the predicted evaluation peak */
    const char* cold_path;     /* create only; used iff HOT_COLD selected */
    int32_t* cancel_flag;      /* create only; NULL or aligned int32 poll */
    uint32_t reserved0;        /* must be 0 */
    uint32_t reserved1;        /* must be 0 */
} mmx_uaim_admission_request_v10;

/* Pure budget view accepted by mmx_uaim_admission_plan_v10_with_budget. */
typedef struct {
    uint64_t total_limit;
    uint64_t total_current;
    uint64_t total_peak;      /* informational; does not affect feasibility */
    uint64_t rejected;        /* informational; prior rejected reservations */
    uint64_t category_limit[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t category_current[MMX_UAIM_BUDGET_CATEGORIES_V10];
} mmx_uaim_budget_view_v10;

/* Per-backend feasibility result. All footprint fields are predicted exact
 * MemoryBudget reservations for that candidate:
 *   predicted_create_*: session create persistent reservations.
 *   required_evaluation_reserve_*: worst-case eval working-memory holds.
 *   predicted_peak_* = predicted_create_* + required_evaluation_reserve_*.
 * Cold-store file bytes are file-backed and excluded. */
typedef struct {
    uint32_t backend;              /* candidate backend */
    uint32_t evaluated;            /* 1 if feasibility was computed */
    uint32_t feasible;             /* 1 if geometry + budget fit */
    uint32_t geometry_valid;       /* 1 if candidate geometry is valid */
    uint32_t reason;               /* candidate reason (CANDIDATE_FITS or
                                    * NOT_EVALUATED or a rejection code) */
    int32_t error;                 /* MMX_OK or negative MMX_E_* */
    uint32_t limited_by_category;  /* MMX_UAIM_V10_NO_LIMIT, 0..8, TOTAL */
    uint32_t candidates_checked;   /* evaluations performed for this backend */
    uint64_t selected_hot_capacity;/* H (0 for resident) */
    uint64_t block_tokens;         /* B (0 for resident) */
    uint64_t evict_tokens;         /* E (0 for resident) */
    uint64_t required_cold_max_blocks; /* resolved max blocks (0 resident) */
    uint64_t required_evaluation_reserve_bytes;
    uint64_t predicted_create_total_bytes;
    uint64_t predicted_peak_total_bytes;
    uint64_t required_evaluation_reserve_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t predicted_create_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t predicted_peak_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
} mmx_uaim_backend_feasibility_v10;

/* Full deterministic planner output. Filled on admission and rejection. */
typedef struct {
    uint32_t abi_version;      /* MMX_RESOURCE_V10_ABI_VERSION */
    uint32_t plan_version;     /* MMX_UAIM_PLAN_V10_VERSION */
    uint32_t admitted;         /* 1 if selected_backend != NONE */
    uint32_t requested_backend;
    uint32_t selected_backend; /* RESIDENT/HOT_COLD or NONE */
    uint32_t preference;
    uint32_t reason;           /* explicit per-decision reason code */
    uint32_t prefill_chunk;    /* resolved Pmax */
    uint32_t requested_block_tokens;
    uint32_t requested_evict_tokens;
    uint32_t selected_block_tokens; /* 0 for resident */
    uint32_t selected_evict_tokens; /* 0 for resident */
    uint32_t flags;            /* 0 */
    int32_t error;             /* MMX_OK or negative MMX_E_* */
    uint32_t limited_by_category; /* NO_LIMIT, 0..8, TOTAL */
    uint32_t reserved0;        /* 0 */

    uint64_t context_capacity;
    uint64_t model_path_bytes;
    uint64_t requested_hot_capacity; /* request.hot_capacity (0 if auto H) */
    uint64_t selected_hot_capacity;  /* 0 for resident */
    uint64_t min_hot_capacity;
    uint64_t max_hot_capacity;
    uint64_t selected_cold_max_blocks;
    uint64_t required_blocks;
    uint64_t reserve_bytes;
    uint64_t candidates_checked;     /* total evaluations across backends */

    /* Worst-case evaluation working-memory reserve for the selected backend
     * (or the attempted candidate on rejection). */
    uint64_t required_evaluation_reserve_bytes;

    /* Predicted selected-backend footprint. */
    uint64_t predicted_create_total_bytes;
    uint64_t predicted_create_persistent_bytes;
    uint64_t predicted_create_temporary_bytes;
    uint64_t predicted_peak_total_bytes;

    /* Budget snapshot at plan time. */
    uint64_t budget_total_limit;
    uint64_t budget_total_current;
    uint64_t budget_total_peak;
    uint64_t budget_rejected_reservations;
    uint64_t budget_available_bytes;
    uint64_t remaining_budget_bytes;       /* after predicted peak */
    uint64_t remaining_after_reserve_bytes;/* after peak + reserve (0 fail) */

    uint64_t required_evaluation_reserve_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t predicted_create_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t predicted_peak_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t budget_current_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t budget_limit_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t remaining_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];

    mmx_uaim_backend_feasibility_v10 resident;
    mmx_uaim_backend_feasibility_v10 hot_cold;
} mmx_uaim_admission_decision_v10;

/* Dry-run deterministic planner over a live MemoryBudget (mutex-protected
 * snapshot; no budget/session mutation). Same return codes as Stage 1:
 *   MMX_OK        admitted == 1
 *   MMX_E_BUDGET  valid geometry, insufficient total/category budget
 *   MMX_E_INVALID invalid request/geometry/backend/preference
 *   MMX_E_RANGE   checked arithmetic overflow */
int mmx_uaim_admission_plan_v10(const void* budget,
                                const mmx_uaim_admission_request_v10* request,
                                mmx_uaim_admission_decision_v10* out);

/* Pure planner over an explicit budget view. */
int mmx_uaim_admission_plan_v10_with_budget(
    const mmx_uaim_budget_view_v10* budget_view,
    const mmx_uaim_admission_request_v10* request,
    mmx_uaim_admission_decision_v10* out);

/* Validate a plan against a fresh live plan and create only the selected
 * backend. The request must describe the same model (context_capacity and
 * model_path_bytes equal to the opened model), the plan must be admitted and
 * identical to a fresh plan computed against the live budget snapshot.
 *   - stale plan / forged plan / rejected plan -> MMX_E_STATE, no file/hold
 *   - model/path mismatch                       -> MMX_E_INVALID, no file/hold
 *   - invalid request fields                    -> MMX_E_INVALID
 *   - selected RESIDENT_INT8: no cold file, no file lock, cold_path ignored
 *   - selected HOT_COLD_INT8: request.cold_path must be a fresh non-empty path
 * On any failure *out is nullptr, no budget hold or file/fd/lock created by
 * this call remains, and the live budget is unchanged. Existing session APIs
 * are untouched. */
int mmx_session_uaim_create_v10(mmx_model_v06* model, void* budget,
                                const mmx_uaim_admission_request_v10* request,
                                const mmx_uaim_admission_decision_v10* plan,
                                mmx_session_v06** out, int* err);

/* KV provider inspection for either backend. For resident INT8 this reports
 * the borrowed SessionImpl.cache (Section 1): ownership_flags is only
 * MMX_UAIM_KV_BORROWS_HOT_CACHE, hot_capacity == context_capacity,
 * hot_tokens == logical_length, and every cold/cold-attention/undo counter is
 * exactly 0 (cold_file_bytes, cold_tokens, cold_committed_blocks,
 * cold_attention_meta/scratch, undo_bytes_*). For hot/cold it returns the
 * existing Stage 2B2 provider view unchanged. Side-effect-free and valid while
 * poisoned. */
int mmx_uaim_kv_provider_inspect_v10(const mmx_session_v06* session,
                                     mmx_uaim_kv_provider_info* out);

/* Resident-only variant: returns MMX_E_INVALID for a hot/cold session. */
int mmx_uaim_resident_kv_provider_inspect_v10(
    const mmx_session_v06* session, mmx_uaim_kv_provider_info* out);

/* Unified Stage 2 inspection snapshot for a v10-created session (either
 * backend). Includes the selected backend/preference/admission reason, stored
 * admission plan (with per-backend feasibility footprints), predicted selected
 * footprint, current actual managed footprint, resident KV data/capacity,
 * cold-storage data only when the hot/cold backend is selected, session
 * overhead, temporary/peak working memory, authoritative Budget snapshot and
 * rejected reservations, health/poison, resource descriptor and full provider
 * view. Reconciles with MemoryBudget. For resident sessions every cold field
 * is zero. Works while poisoned. Returns MMX_E_INVALID for NULL or a session
 * not created through mmx_session_uaim_create_v10. */
typedef struct {
    uint32_t abi_version;       /* MMX_RESOURCE_V10_ABI_VERSION */
    uint32_t snapshot_version;  /* MMX_UAIM_SNAPSHOT_V10_VERSION */
    uint32_t admitted;
    uint32_t requested_backend;
    uint32_t selected_backend;
    uint32_t preference;
    uint32_t admission_reason;
    uint32_t health;
    uint32_t poisoned;
    int32_t poison_error;
    uint32_t resource_count;
    uint32_t reserved0;
    uint32_t reserved1;
    uint32_t reserved2;

    uint64_t session_id;
    uint64_t kv_resource_id;

    /* Selected session configuration (hot_capacity is context_capacity for
     * resident INT8; H for hot/cold). */
    uint64_t context_capacity;
    uint64_t hot_capacity;
    uint64_t block_tokens;
    uint64_t evict_tokens;
    uint64_t prefill_chunk;
    uint64_t max_positions;
    uint64_t cold_max_blocks;
    uint64_t logical_length;
    uint64_t hot_tokens;
    uint64_t cold_tokens;
    uint64_t cold_committed_blocks;

    /* Predicted admission footprints (per category and totals). */
    uint64_t required_evaluation_reserve_bytes;
    uint64_t required_evaluation_reserve_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t resident_create_footprint_bytes;
    uint64_t resident_create_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t hot_cold_create_footprint_bytes;
    uint64_t hot_cold_create_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t selected_create_footprint_bytes;
    uint64_t selected_create_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t resident_peak_footprint_bytes;
    uint64_t resident_peak_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t hot_cold_peak_footprint_bytes;
    uint64_t hot_cold_peak_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t selected_peak_footprint_bytes;
    uint64_t selected_peak_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];

    /* Current actual managed footprint (KV descriptor + session overhead). */
    uint64_t total_managed_resident_bytes;
    uint64_t total_managed_persistent_bytes;
    uint64_t total_managed_temporary_bytes;
    uint64_t total_managed_peak_bytes;
    uint64_t total_managed_reserved_bytes;
    uint64_t total_managed_file_backed_bytes;
    uint64_t session_overhead_resident_bytes;
    uint64_t session_overhead_persistent_bytes;
    uint64_t session_overhead_by_category[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t session_managed_resident_bytes;

    /* Resident INT8 hot cache data/capacity/occupancy (selected backend). */
    uint64_t resident_data_bytes;
    uint64_t resident_metadata_bytes;
    uint64_t resident_scratch_bytes;
    uint64_t resident_capacity_tokens;
    uint64_t resident_occupied_tokens;

    /* Cold-storage data, populated only for the hot/cold backend; all zero
     * for resident INT8. Cold file bytes are never resident RAM. */
    uint64_t cold_store_file_bytes;
    uint64_t cold_record_bytes;
    uint64_t cold_marker_bytes;
    uint64_t cold_blocks;
    uint64_t cold_attention_meta_bytes;
    uint64_t cold_attention_scratch_bytes;
    uint64_t cold_undo_current_bytes;
    uint64_t cold_undo_peak_bytes;

    /* Current temporary / peak working memory of the selected KV resource. */
    uint64_t temporary_working_bytes;
    uint64_t peak_working_bytes;

    /* Authoritative MemoryBudget snapshot. */
    uint64_t budget_total_limit;
    uint64_t budget_total_current;
    uint64_t budget_total_peak;
    uint64_t budget_rejected_reservations;
    uint64_t budget_category_current[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t budget_category_peak[MMX_UAIM_BUDGET_CATEGORIES_V10];
    uint64_t budget_category_limit[MMX_UAIM_BUDGET_CATEGORIES_V10];

    mmx_resource_descriptor resources[MMX_UAIM_MAX_RESOURCES_V10];
    mmx_uaim_admission_decision_v10 plan;
    mmx_uaim_kv_provider_info kv;
} mmx_uaim_resource_snapshot_v10;

int mmx_session_uaim_resource_inspect_v10(
    const mmx_session_v06* session, mmx_uaim_resource_snapshot_v10* out);

#ifdef __cplusplus
}
#endif
#endif
