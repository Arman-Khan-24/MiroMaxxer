// MicroMaxxer v0.9 Stage 2B1 internal accessors for the cold store, used by
// streaming cold attention. Not a public header. The public enumeration API
// stays in mmx_kv_cold_store.h; these helpers let attention stream descriptors
// in committed order with bounded scratch (no descriptor array allocation).
#ifndef MMX_KV_COLD_STORE_INTERNAL_HPP
#define MMX_KV_COLD_STORE_INTERNAL_HPP

#include "mmx_kv_cold_store.h"

#include <stdint.h>

namespace mmx {

struct ColdBlockRef {
    uint64_t start_token;
    uint64_t record_offset;
    uint64_t record_length;
    uint64_t record_id;
    uint64_t checksum;
    uint32_t token_count;
    uint32_t layer;
};

uint32_t cold_store_block_tokens(const mmx_cold_store* store);
uint64_t cold_store_committed_token_end(const mmx_cold_store* store);

/* Read-only telemetry snapshot for attention stats (no file I/O). */
void cold_store_telemetry(const mmx_cold_store* store, uint64_t* bytes_read,
                          uint64_t* checksum_ns, uint64_t* io_ns,
                          uint64_t* read_calls);

/* Advance *cursor past committed descriptors not matching layer, returning the
 * next matching committed descriptor in record (commit) order. Pending blocks
 * are never returned. Descriptor geometry is validated against the store
 * configuration; returns MMX_E_INVALID for malformed metadata, MMX_E_RANGE
 * for a cursor past committed_count, MMX_E_CANCELLED when cancel is set.
 * *found is 0 (and MMX_OK returned) when no matching descriptor remains. */
int cold_store_next_block(const mmx_cold_store* store, uint32_t layer,
                          uint32_t* cursor, ColdBlockRef* out, int* found,
                          const int32_t* cancel);

/* Validate that committed blocks of layer exactly cover the prefix
 * [0, cold_tokens): every block intersecting the prefix lies wholly inside
 * it, ranges do not overlap, and the covered token count equals cold_tokens.
 * Pure metadata; no payload reads. Returns MMX_E_RANGE for gaps, a prefix
 * that cuts a block, or cold_tokens beyond committed coverage; MMX_E_INVALID
 * for malformed descriptor geometry/overlap; MMX_E_CANCELLED on cancel.
 * On success optionally reports the number of matching blocks and the sum of
 * their on-disk record lengths (the bytes attention will read). */
int cold_store_validate_prefix(const mmx_cold_store* store, uint32_t layer,
                               uint64_t cold_tokens, uint32_t* out_blocks,
                               uint64_t* out_record_bytes,
                               const int32_t* cancel);

/* ---- Stage 2B2 internal savepoint / reset operations (exclusive owner) ----
 * No public Stage 2A ABI changes: these are internal to the session
 * coordinator. Savepoint captures O(1) scalar metadata; abort truncates the
 * owned file back to the pre-savepoint size (no power-loss durability claim)
 * and restores the pre-savepoint committed descriptor count/scalars. */
int cold_store_savepoint_begin(mmx_cold_store* store);
int cold_store_savepoint_commit(mmx_cold_store* store);
int cold_store_savepoint_abort(mmx_cold_store* store);
int cold_store_reset_empty(mmx_cold_store* store);

bool cold_store_savepoint_active(const mmx_cold_store* store);
uint32_t cold_store_committed_count(const mmx_cold_store* store);
uint32_t cold_store_max_blocks(const mmx_cold_store* store);
uint64_t cold_store_append_off(const mmx_cold_store* store);

struct ColdStoreExtStats {
    uint64_t committed_token_end{0};
    uint64_t file_bytes{0};
    uint64_t committed_record_bytes{0};
    uint64_t marker_bytes_committed{0};
    uint64_t bytes_written{0};
    uint64_t bytes_read{0};
    uint64_t bytes_truncated{0};
    uint64_t checksum_ns{0};
    uint64_t io_ns{0};
    uint64_t write_calls{0};
    uint64_t read_calls{0};
    uint64_t generation{0};
    uint64_t savepoint_aborts{0};
    uint64_t reset_count{0};
    uint64_t meta_bytes{0};
    uint64_t scratch_bytes{0};
    uint32_t committed_blocks{0};
    uint32_t pending_blocks{0};
    uint32_t max_blocks{0};
    uint32_t block_tokens{0};
    uint32_t tx_active{0};
    uint32_t savepoint_active{0};
};

/* Read-only telemetry snapshot (fstat for current on-disk size). */
int cold_store_ext_stats(const mmx_cold_store* store, ColdStoreExtStats* out);

/* Deterministic admission footprint for a cold store (same arithmetic as
 * mmx_cold_store_create: struct + two descriptor arrays metadata, fixed record
 * + aux scratch). Pure; no allocation and no budget access. */
int cold_store_plan_footprint(uint32_t max_blocks, uint32_t block_tokens,
                              uint64_t* meta_bytes, uint64_t* scratch_bytes);

/* Test-only bit-exact CRC-64/XZ wrapper over the slicing-by-8 path. */
uint64_t cold_store_crc64(const void* data, size_t n);

} // namespace mmx

#endif
