/* MicroMaxxer v0.9 UAIM Stage 1 — KV-first unified resource plane.
 *
 * This header is the additive, versioned resource-management contract for
 * Stage 1:
 *   - resource contract (type, identity, ownership, lifecycle, health,
 *     resident/persistent/temporary/peak bytes, capacity/occupancy, budget
 *     category usage, file-backed exclusion);
 *   - deterministic admission planner (fixed + automatic H selection) over
 *     the actual MemoryBudget limits and current usage;
 *   - explicit opt-in session create path that consumes a planner decision;
 *   - unified, side-effect-free inspection snapshot reconciling with
 *     MemoryBudget and the Stage 2B2 mmx_session_v09_inspect view.
 *
 * Stage 1 active provider: KV only. The KV resource is a single-owner
 * composite owned by SessionImpl:
 *   - SessionImpl owns the hot INT8 mmx_kv_cache and recurrent/session state;
 *   - the Stage 2B2 coordinator owns the Stage 2A cold store + batched cold
 *     attention context and borrows the hot cache pointer;
 *   - the UAIM KV provider only borrows all of those objects for observation,
 *     admission and reporting. It owns no KV allocation and adds no eviction,
 *     cold-store or attention logic.
 *
 * Recurrent and weight resource types are declared for forward compatibility
 * and report implemented == 0 in Stage 1; no WeightResidencyManager,
 * recurrent compression/migration, MoE expert cache, async I/O, prefetch,
 * scheduler or Blood integration exists here.
 *
 * Memory accounting rules:
 *   - MemoryBudget remains the sole authoritative accountant. All bytes in
 *     budget_*_by_category / budget_* arrays come from MemoryBudget or are
 *     exact predictions of the reservations the session create path makes.
 *   - Cold-store file bytes are file-backed storage. They are reported in
 *     file_backed_bytes / cold_file_bytes and are NEVER included in resident,
 *     persistent, temporary, reserved, occupied, capacity or peak RAM bytes,
 *     nor in any MemoryBudget category.
 *   - reserved_bytes is the current MemoryBudget reservation; for the KV
 *     resource it equals resident_bytes == persistent_bytes + temporary_bytes.
 *   - peak_bytes is the resource's peak resident RAM: fixed persistent bytes
 *     plus the coordinator's peak lazy undo bytes. Cold file bytes are not
 *     part of it.
 */
#ifndef MMX_RESOURCE_V09_H
#define MMX_RESOURCE_V09_H

#include <stddef.h>
#include <stdint.h>

#include "mmx_tensor.h"        /* MMX_E_*, MMX_BUDGET_V04_CATEGORIES */
#include "mmx_session_v06.h"   /* mmx_session_v06, mmx_model_v06 */

#ifdef __cplusplus
extern "C" {
#endif

#define MMX_RESOURCE_V09_ABI_VERSION 1u
#define MMX_UAIM_SNAPSHOT_VERSION 1u
#define MMX_UAIM_MAX_RESOURCES 4u
#define MMX_UAIM_BUDGET_CATEGORIES MMX_BUDGET_V04_CATEGORIES

/* ---- Resource contract -------------------------------------------------- */

enum {
    MMX_RESOURCE_TYPE_KV = 0,       /* active Stage 1 provider */
    MMX_RESOURCE_TYPE_RECURRENT = 1,/* declared, unimplemented in Stage 1 */
    MMX_RESOURCE_TYPE_WEIGHTS = 2   /* declared, unimplemented in Stage 1 */
};

typedef enum {
    MMX_RESOURCE_OWNED = 0,    /* owner owns underlying storage */
    MMX_RESOURCE_BORROWED = 1  /* provider/resource borrows another owner's object */
} mmx_resource_ownership;

typedef enum {
    MMX_RESOURCE_LIFECYCLE_UNBOUND = 0,
    MMX_RESOURCE_LIFECYCLE_ACTIVE = 1,
    MMX_RESOURCE_LIFECYCLE_DESTROYED = 2,
    MMX_RESOURCE_LIFECYCLE_FAILED = 3
} mmx_resource_lifecycle;

typedef enum {
    MMX_RESOURCE_HEALTH_OK = 0,
    MMX_RESOURCE_HEALTH_POISONED = 1,
    MMX_RESOURCE_HEALTH_FAULTED = 2
} mmx_resource_health;

/* Stable validation reason codes for mmx_resource_v09_validate_descriptor. */
enum {
    MMX_RESOURCE_CHECK_OK = 0,
    MMX_RESOURCE_CHECK_NULL = 1,
    MMX_RESOURCE_CHECK_ABI = 2,
    MMX_RESOURCE_CHECK_TYPE = 3,
    MMX_RESOURCE_CHECK_IMPLEMENTED = 4,
    MMX_RESOURCE_CHECK_OWNERSHIP = 5,
    MMX_RESOURCE_CHECK_LIFECYCLE = 6,
    MMX_RESOURCE_CHECK_HEALTH = 7,
    MMX_RESOURCE_CHECK_FLAGS = 8,
    MMX_RESOURCE_CHECK_IDENTITY = 9,
    MMX_RESOURCE_CHECK_ARITHMETIC = 10,
    MMX_RESOURCE_CHECK_BUDGET = 11,
    MMX_RESOURCE_CHECK_UNIMPLEMENTED = 12,
};

typedef struct {
    uint32_t abi_version;   /* must equal MMX_RESOURCE_V09_ABI_VERSION */
    uint32_t type;          /* MMX_RESOURCE_TYPE_* */
    uint32_t implemented;   /* 1 only for active Stage 1 providers */
    uint32_t ownership;     /* mmx_resource_ownership */
    uint32_t lifecycle;     /* mmx_resource_lifecycle */
    uint32_t health;        /* mmx_resource_health */
    uint32_t flags;         /* must be 0 */
    uint32_t reserved0;     /* must be 0 */

    uint64_t resource_id;   /* stable nonzero identity of this resource */
    uint64_t owner_id;      /* identity of the owning session/plane */
    uint64_t provider_id;   /* identity of the observing/borrowing provider */

    uint64_t capacity_tokens; /* configured capacity in tokens */
    uint64_t occupied_tokens; /* currently occupied tokens */
    uint64_t cold_blocks;     /* committed file-backed blocks */

    /* Byte accounting (RAM bytes exclude file_backed_bytes). */
    uint64_t capacity_bytes;    /* allocated resident capacity (== persistent) */
    uint64_t occupied_bytes;    /* live occupied payload + temporary bytes */
    uint64_t reserved_bytes;    /* current MemoryBudget reservation (== resident) */
    uint64_t persistent_bytes;  /* fixed-lifetime resident allocations */
    uint64_t temporary_bytes;   /* transient resident allocations (current) */
    uint64_t resident_bytes;    /* RAM resident = persistent + temporary */
    uint64_t peak_bytes;        /* peak resident RAM over resource lifetime */
    uint64_t file_backed_bytes; /* cold-store file bytes; NOT resident RAM */

    uint32_t budget_categories_mask; /* bit i set iff budget_bytes_by_category[i] != 0 */
    uint32_t reserved1;              /* must be 0 */
    uint64_t budget_bytes_by_category[MMX_UAIM_BUDGET_CATEGORIES];
} mmx_resource_descriptor;

/* Returns 1 if type is an implemented active provider (KV), 0 if the type is
 * declared but unimplemented (RECURRENT/WEIGHTS), MMX_E_INVALID if unknown. */
int mmx_resource_v09_type_implemented(uint32_t type);

/* Validates the descriptor contract invariants and accounting identities.
 * Pure side-effect-free check. Returns MMX_OK or MMX_E_INVALID; if reason is
 * non-NULL it receives the MMX_RESOURCE_CHECK_* code. */
int mmx_resource_v09_validate_descriptor(const mmx_resource_descriptor* desc,
                                         int* reason);

/* ---- Admission planner -------------------------------------------------- */

typedef enum {
    MMX_UAIM_POLICY_FIXED = 0,     /* preserve requested H exactly */
    MMX_UAIM_POLICY_AUTOMATIC = 1, /* pick largest valid H that fits */
    MMX_UAIM_POLICY_NONE = 2       /* legacy v0.9 create, no admission record */
} mmx_uaim_admission_policy;

/* Request accepted by both dry-run planning and create_admitted. All geometry
 * is validated deterministically; arithmetic is overflow-checked everywhere.
 *   B in 1..256; E >= B; E % B == 0; H >= E + Pmax; H <= capacity
 *   prefill_chunk (Pmax) 1..16, 0 => 16
 *   cold_max_blocks 0 => 6 * ceil(capacity / B); must be <= 1,048,576
 *   reserve_bytes: extra total-budget headroom that must remain unallocated
 *     after the session's predicted reservations; applies to total limit only.
 * context_capacity and model_path_bytes (strlen(path)+1) must match the model
 * passed to create_admitted; the dry-run planner is pure and model-free.
 * cold_path / cancel_flag are used only by create_admitted (planner ignores
 * cold_path; cancel_flag must be NULL or aligned when create validates it). */
typedef struct {
    uint32_t abi_version;    /* MMX_RESOURCE_V09_ABI_VERSION */
    uint32_t policy;         /* FIXED or AUTOMATIC */
    uint32_t prefill_chunk;  /* 1..16; 0 => 16 */
    uint32_t block_tokens;   /* B: 1..256 */
    uint32_t evict_tokens;   /* E: >= B, multiple of B */
    uint32_t flags;          /* must be 0 */
    uint64_t context_capacity; /* 1..MMX_V06_MAX_CONTEXT_CAPACITY */
    uint64_t model_path_bytes; /* >= 1, strlen(model path)+1 */
    uint64_t hot_capacity;     /* fixed: requested H; automatic: ignored */
    uint64_t cold_max_blocks;  /* 0 => derived required blocks */
    uint64_t reserve_bytes;    /* required unallocated total headroom */
    const char* cold_path;     /* create only; caller-owned path, must not exist */
    int32_t* cancel_flag;      /* create only; NULL or aligned int32 poll flag */
    uint32_t reserved0;        /* must be 0 */
    uint32_t reserved1;        /* must be 0 */
} mmx_uaim_admission_request;

enum {
    MMX_UAIM_DECISION_REJECTED = 0,
    MMX_UAIM_DECISION_ADMITTED = 1
};

enum {
    MMX_UAIM_REASON_OK = 0,
    MMX_UAIM_REASON_INVALID_REQUEST = 1,
    MMX_UAIM_REASON_INVALID_GEOMETRY = 2,
    MMX_UAIM_REASON_ARITHMETIC_OVERFLOW = 3,
    MMX_UAIM_REASON_FIXED_BUDGET_INFEASIBLE = 4,
    MMX_UAIM_REASON_NO_H_FITS_BUDGET = 5,
    MMX_UAIM_REASON_PLAN_STALE = 6,
};

/* Full deterministic planner output. Filled on both admission and rejection
 * whenever out is non-NULL. Predicted footprint is the exact set of holds the
 * v0.9 session create path reserves:
 *   kRecurrentConvState : recurrent states
 *   kSchedulerMetadata  : session meta + hot cache meta + coordinator meta +
 *                         cold store meta + cold attention meta
 *   kAttentionKv        : hot INT8 KV data (H * 6240 aligned per array)
 *   kCache              : hot cache score scratch + cold store scratch +
 *                         cold attention scratch (lazy undo is 0 at create)
 *   kHiddenIo           : chunk K/V staging buffers
 * The 4096-byte cold-store superblock file is file-backed and excluded. */
typedef struct {
    uint32_t abi_version;    /* MMX_RESOURCE_V09_ABI_VERSION */
    uint32_t admitted;       /* MMX_UAIM_DECISION_* */
    uint32_t policy;         /* resolved policy */
    uint32_t reason;         /* MMX_UAIM_REASON_* */
    uint32_t prefill_chunk;  /* resolved Pmax */
    uint32_t block_tokens;   /* B */
    uint32_t evict_tokens;   /* E */
    uint32_t flags;          /* 0 */
    int32_t error;           /* MMX_OK or negative MMX_E_* */
    uint32_t reserved0;      /* 0 */

    uint64_t context_capacity;
    uint64_t model_path_bytes;
    uint64_t chosen_hot_capacity;     /* selected H (0 when rejected no-H) */
    uint64_t min_hot_capacity;        /* E + Pmax (valid lower bound) */
    uint64_t max_hot_capacity;        /* context_capacity */
    uint64_t requested_hot_capacity;  /* fixed request (0 for automatic) */
    uint64_t cold_max_blocks;         /* resolved max blocks */
    uint64_t required_blocks;         /* 6 * ceil(capacity / B) */
    uint64_t reserve_bytes;
    uint64_t candidates_checked;      /* feasibility evaluations performed */

    /* MemoryBudget snapshot at plan time. */
    uint64_t budget_total_limit;
    uint64_t budget_total_current;
    uint64_t budget_total_peak;
    uint64_t budget_rejected_reservations;
    uint64_t budget_available_bytes;  /* max(0, total_limit - total_current) */
    uint64_t budget_current_by_category[MMX_UAIM_BUDGET_CATEGORIES];
    uint64_t budget_limit_by_category[MMX_UAIM_BUDGET_CATEGORIES];

    /* Predicted session reservation footprint (persistent; temporary is 0). */
    uint64_t footprint_total;
    uint64_t footprint_persistent_bytes;
    uint64_t footprint_temporary_bytes;
    uint64_t footprint_by_category[MMX_UAIM_BUDGET_CATEGORIES];
} mmx_uaim_admission_decision;

/* Pure budget view accepted by mmx_uaim_admission_plan_with_budget. */
typedef struct {
    uint64_t total_limit;
    uint64_t total_current;
    uint64_t total_peak;      /* informational; does not affect feasibility */
    uint64_t rejected;        /* informational; prior rejected reservations */
    uint64_t category_limit[MMX_UAIM_BUDGET_CATEGORIES];
    uint64_t category_current[MMX_UAIM_BUDGET_CATEGORIES];
} mmx_uaim_budget_view;

/* Dry-run planner against a live MemoryBudget (opaque void*, same object as
 * mmx_budget_v04_create). Reads a consistent mutex-protected snapshot; does
 * not mutate budget or session state. Deterministic for identical budget
 * snapshot + request.
 * Returns:
 *   MMX_OK        -> admitted == 1; exact chosen H/B/E/P/max_blocks produced
 *   MMX_E_BUDGET  -> feasible geometry but insufficient total/category budget;
 *                    admitted == 0, reason FIXED_BUDGET_INFEASIBLE / NO_H_FITS
 *   MMX_E_INVALID -> invalid request/geometry (admitted == 0)
 *   MMX_E_RANGE   -> checked arithmetic overflow (admitted == 0) */
int mmx_uaim_admission_plan(const void* budget,
                            const mmx_uaim_admission_request* request,
                            mmx_uaim_admission_decision* out);

/* Pure planner over an explicit budget view (no live MemoryBudget needed).
 * Same validation, arithmetic, determinism and return codes. */
int mmx_uaim_admission_plan_with_budget(
    const mmx_uaim_budget_view* budget_view,
    const mmx_uaim_admission_request* request,
    mmx_uaim_admission_decision* out);

/* Explicit opt-in create path consuming a planner decision. The request must
 * describe the same model (context_capacity and model_path_bytes equal), and
 * the plan must be non-NULL, admitted, and exactly equal to a fresh plan
 * computed against the current budget snapshot; otherwise MMX_E_STATE is
 * returned (stale/mismatched plan) with *out = nullptr. On success the created
 * session behaves exactly like a v0.9 session created with the planned H/B/E/P
 * and records the admission decision for inspection. No dynamic hot-cache
 * resizing is performed. On any failure *out is nullptr and no file, fd/lock,
 * or budget hold created by this call is left behind. */
int mmx_session_v09_create_admitted(mmx_model_v06* model, void* budget,
                                    const mmx_uaim_admission_request* request,
                                    const mmx_uaim_admission_decision* plan,
                                    mmx_session_v06** out, int* err);

/* ---- KV provider view --------------------------------------------------- */

/* Borrowing relationship flags in mmx_uaim_kv_provider_info. */
#define MMX_UAIM_KV_OWNS_HOT_CACHE 0x0u     /* SessionImpl owns the hot cache */
#define MMX_UAIM_KV_BORROWS_HOT_CACHE 0x1u  /* provider/coordinator borrow it */
#define MMX_UAIM_KV_OWNS_COLD_STORE 0x2u    /* coordinator owns cold store */
#define MMX_UAIM_KV_OWNS_COLD_ATTENTION 0x4u/* coordinator owns attention ctx */
#define MMX_UAIM_KV_OWNS_COLD_FILE 0x8u     /* coordinator owns cold file/fd */

/* KV resource provider snapshot. All values are read-only observations of the
 * borrowed Stage 2B2 coordinator/hot cache + MemoryBudget; no eviction or
 * cold-store logic is duplicated. Cold-store bytes are file-backed and never
 * resident RAM. Byte-per-token is the full encoded hot row (6 layers *
 * (2*512 codes + 2*2*4 scale bytes) = 6240). */
typedef struct {
    uint32_t abi_version;    /* MMX_RESOURCE_V09_ABI_VERSION */
    uint32_t implemented;    /* 1 */
    uint32_t health;         /* mmx_resource_health */
    uint32_t poisoned;       /* 1 if session poisoned */
    int32_t poison_error;    /* negative MMX_E_* or 0 */
    uint32_t kv_kind;        /* MMX_KV_KIND_INT8 (1) */
    uint32_t ownership_flags;/* MMX_UAIM_KV_* bits */
    uint32_t reserved0;

    uint64_t hot_capacity;    /* H */
    uint64_t hot_tokens;      /* occupied hot tokens */
    uint64_t cold_tokens;     /* C */
    uint64_t cold_committed_blocks;
    uint64_t block_tokens;    /* B */
    uint64_t evict_tokens;    /* E */
    uint64_t max_positions;   /* Pmax */
    uint64_t context_capacity;
    uint64_t logical_length;
    uint64_t cold_max_blocks;

    uint64_t bytes_per_token;        /* 6240 */
    uint64_t occupied_payload_bytes; /* hot_tokens * bytes_per_token */
    uint64_t hot_data_bytes;         /* hot INT8 KV data (resident) */
    uint64_t hot_metadata_bytes;     /* hot cache metadata (resident) */
    uint64_t hot_scratch_bytes;      /* hot cache scratch (resident) */
    uint64_t hot_resident_bytes;     /* sum of the three above */
    uint64_t coordinator_meta_bytes; /* coordinator + undo record array */
    uint64_t cold_store_meta_bytes;  /* committed/pending descriptor arrays */
    uint64_t cold_store_scratch_bytes;
    uint64_t cold_attention_meta_bytes;
    uint64_t cold_attention_scratch_bytes;
    uint64_t cold_file_bytes;        /* file-backed, NOT resident RAM */
    uint64_t cold_record_bytes;      /* committed record bytes in file */
    uint64_t cold_marker_bytes;      /* committed marker bytes in file */
    uint64_t undo_bytes_current;     /* temporary resident undo bytes */
    uint64_t undo_bytes_peak;        /* peak undo bytes */
    uint64_t undo_bytes_last_eval;
    uint64_t undo_records_max;

    uint64_t kv_persistent_bytes;    /* fixed-lifetime resident KV allocations */
    uint64_t kv_temporary_bytes;     /* == undo_bytes_current */
    uint64_t kv_resident_bytes;      /* persistent + temporary */
    uint64_t kv_peak_bytes;          /* persistent + undo_bytes_peak */
    uint64_t kv_budget_current[MMX_UAIM_BUDGET_CATEGORIES];

    /* Stage 2A cold store telemetry (extended view). */
    uint64_t cold_bytes_written;
    uint64_t cold_bytes_read;
    uint64_t cold_bytes_truncated;
    uint64_t cold_write_calls;
    uint64_t cold_read_calls;
    uint64_t cold_checksum_ns;
    uint64_t cold_io_ns;
    uint64_t cold_generation;
    uint64_t cold_committed_token_end;
    uint64_t cold_pending_blocks;
    uint64_t cold_savepoint_aborts;
    uint64_t cold_resets;

    /* Cold decode/attention telemetry. cold_attention_ns is total decode wall;
     * cold_attention_read_io_ns is full mmx_cold_store_read_block wall time
     * (including CRC); cold_attention_io_ns is pread time only;
     * cold_attention_checksum_ns is CRC time accumulated in decodes. */
    uint64_t decode_calls;
    uint64_t chunk_decode_calls;
    uint64_t cold_blocks_read;
    uint64_t cold_attention_bytes_read;
    uint64_t cold_attention_ns;
    uint64_t cold_attention_checksum_ns;
    uint64_t cold_attention_io_ns;
    uint64_t cold_attention_read_io_ns;
    uint64_t cold_attention_last_blocks;
    uint64_t cold_attention_last_positions;
    uint64_t cold_tokens_processed;
    uint64_t hot_tokens_processed;

    /* Coordinator policy/telemetry. */
    uint64_t demotions;
    uint64_t demoted_tokens;
    uint64_t evals_committed;
    uint64_t hot_attention_calls;
    uint64_t hot_attention_ns;
    uint64_t hot_append_count;
    uint64_t demotion_failures;
    uint64_t savepoint_abort_failures;
} mmx_uaim_kv_provider_info;

/* Inspect the KV provider attached to a v0.9 session. Side-effect-free and
 * valid while the session is poisoned so callers see health/poison_error. */
int mmx_uaim_kv_provider_inspect(const mmx_session_v06* session,
                                 mmx_uaim_kv_provider_info* out);

/* ---- Unified inspection snapshot ---------------------------------------- */

/* Side-effect-free snapshot of the UAIM Stage 1 plane for one v0.9 session.
 * Does not mutate session/budget state; counters reconcile with
 * MemoryBudget and mmx_session_v09_inspect. Legacy v0.9 sessions created with
 * mmx_session_v09_create are inspectable: admitted == 0, policy == NONE. */
typedef struct {
    uint32_t abi_version;    /* MMX_RESOURCE_V09_ABI_VERSION */
    uint32_t snapshot_version; /* MMX_UAIM_SNAPSHOT_VERSION */
    uint32_t policy;         /* admission policy or MMX_UAIM_POLICY_NONE */
    uint32_t admitted;       /* 1 if created via create_admitted */
    uint32_t health;         /* mmx_resource_health of the snapshot */
    uint32_t poisoned;
    int32_t poison_error;
    uint32_t resource_count; /* active descriptors in resources[] (1 for KV) */
    uint32_t reserved0;
    uint32_t reserved1;

    uint64_t session_id;     /* owning session identity */
    uint64_t kv_resource_id; /* active KV resource identity */

    /* Session configuration snapshot. */
    uint64_t hot_capacity;
    uint64_t block_tokens;
    uint64_t evict_tokens;
    uint64_t prefill_chunk;
    uint64_t context_capacity;
    uint64_t cold_max_blocks;
    uint64_t logical_length;
    uint64_t cold_tokens;
    uint64_t hot_tokens;

    /* Totals over active resources; file-backed bytes are separate. */
    uint64_t total_managed_resident_bytes;
    uint64_t total_managed_persistent_bytes;
    uint64_t total_managed_temporary_bytes;
    uint64_t total_managed_peak_bytes;
    uint64_t total_managed_reserved_bytes;
    uint64_t total_managed_file_backed_bytes;

    /* Fixed session infrastructure outside the active KV resource descriptor:
     * recurrent conv state, session metadata reserve, and chunk K/V staging.
     * SessionImpl owns these directly; the KV provider does not borrow them. */
    uint64_t session_overhead_resident_bytes;
    uint64_t session_overhead_persistent_bytes;
    uint64_t session_managed_resident_bytes; /* resources + overhead */
    uint64_t session_overhead_by_category[MMX_UAIM_BUDGET_CATEGORIES];

    /* Authoritative MemoryBudget view at the snapshot instant. */
    uint64_t budget_total_limit;
    uint64_t budget_total_current;
    uint64_t budget_total_peak;
    uint64_t budget_rejected_reservations;
    uint64_t budget_category_current[MMX_UAIM_BUDGET_CATEGORIES];
    uint64_t budget_category_peak[MMX_UAIM_BUDGET_CATEGORIES];
    uint64_t budget_category_limit[MMX_UAIM_BUDGET_CATEGORIES];

    /* Active per-resource descriptors (resources[0..resource_count)). */
    mmx_resource_descriptor resources[MMX_UAIM_MAX_RESOURCES];

    /* Stored admission decision (zeroed with policy NONE if legacy create). */
    mmx_uaim_admission_decision admission;

    /* KV provider breakdown at the snapshot instant. */
    mmx_uaim_kv_provider_info kv;
} mmx_uaim_resource_snapshot;

/* Fills *out (zeroed first) with a consistent side-effect-free snapshot.
 * Returns MMX_OK, MMX_E_INVALID for NULL args or a non-v0.9 session. */
int mmx_session_v09_resource_inspect(const mmx_session_v06* session,
                                     mmx_uaim_resource_snapshot* out);

#ifdef __cplusplus
}
#endif
#endif
