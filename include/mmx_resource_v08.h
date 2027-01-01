/* MicroMaxxer v0.8 future resource-plane contracts.
 *
 * v0.8 ships only the KVMemoryManager core (mmx_kv_cache): exact, INT8, INT4
 * and an isolated shared cross-layer backend, all resident in accounted RAM.
 * The types below fix the boundary for later milestones without claiming a
 * cold tier, weight/expert residency manager, or resource scheduler exists:
 *
 *   WeightResidencyManager  - future model/expert placement, prefetch, evict
 *   KVMemoryManager         - mmx_kv_cache today; cold blocks via the tier ops
 *   RecurrentStateManager   - stays outside the KV cache by design
 *   ResourceScheduler       - arbitrates budgets and prefetch across managers
 *
 * Design references (architecture only, no source copied):
 *   Magnitude (Apache-2.0): multi-tier weight/expert residency and prefetch.
 *   HorizonKV (MIT): bounded hot working set, cold block tiers, async fetch.
 *   KVBits (MITNC-1.0): shared cross-layer compressed representation.
 */
#ifndef MMX_RESOURCE_V08_H
#define MMX_RESOURCE_V08_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    MMX_TIER_HOT = 0,  /* directly addressable RAM working set */
    MMX_TIER_COLD = 1  /* file-backed block storage; HDD or SSD, not NVMe-only */
} mmx_memory_tier;

/* History block descriptor. A cold tier stores already-compressed backend
 * payloads; token ranges are half-open and layer indices are inclusive. */
typedef struct {
    uint32_t kind;         /* MMX_KV_KIND_* used to produce the payload */
    mmx_memory_tier tier;
    uint32_t layer_begin;
    uint32_t layer_end;
    uint64_t token_begin;
    uint64_t token_end;
    uint64_t payload_bytes;
    uint64_t block_id;     /* tier-defined stable block address */
} mmx_kv_tier_block;

/* Optional cold-storage callbacks. Implementations must return MMX_OK or a
 * negative MMX_E_* value and must not assume fourth-generation NVMe latency.
 * prefetch may be asynchronous and is advisory; load must be synchronous and
 * transactional with respect to dst (failure leaves dst and cache length
 * unchanged). v0.8 does not register a tier backend. */
typedef struct {
    void* ctx;
    int (*prefetch)(void* ctx, const mmx_kv_tier_block* block,
                    const int32_t* cancel);
    int (*load)(void* ctx, const mmx_kv_tier_block* block, void* dst,
                size_t dst_bytes, const int32_t* cancel);
    int (*store)(void* ctx, const mmx_kv_tier_block* block, const void* src,
                 size_t src_bytes);
} mmx_kv_tier_ops;

/* Future cross-manager reservation classes. MemoryBudget remains the concrete
 * hard-budget primitive in v0.8; a scheduler will mediate these managers. */
typedef enum {
    MMX_RESOURCE_WEIGHTS = 0,
    MMX_RESOURCE_KV_HOT = 1,
    MMX_RESOURCE_KV_COLD_IO = 2,
    MMX_RESOURCE_RECURRENT = 3,
    MMX_RESOURCE_PREFETCH = 4
} mmx_resource_class;

typedef struct {
    mmx_resource_class cls;
    uint64_t bytes;
    uint32_t priority;     /* 0 = background prefetch, higher = demand */
    uint32_t reserved;
} mmx_resource_request;

typedef struct {
    void* ctx;
    int (*reserve)(void* ctx, const mmx_resource_request* req,
                   void** out_handle);
    int (*release)(void* ctx, void* handle);
    int (*prefetch)(void* ctx, const mmx_kv_tier_block* block);
} mmx_resource_scheduler_ops;

#ifdef __cplusplus
}
#endif
#endif
