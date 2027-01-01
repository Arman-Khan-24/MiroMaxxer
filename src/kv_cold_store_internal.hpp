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

} // namespace mmx

#endif
