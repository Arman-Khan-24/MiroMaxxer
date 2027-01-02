// MicroMaxxer v0.9 internal cold-attention admission footprint helper.
// Not a public header; used by UAIM admission planning to match create_ex.
#ifndef MMX_KV_COLD_ATTENTION_INTERNAL_HPP
#define MMX_KV_COLD_ATTENTION_INTERNAL_HPP

#include <stdint.h>

namespace mmx {

int cold_attention_plan_footprint(uint32_t block_tokens,
                                  uint32_t max_positions,
                                  uint64_t* meta_bytes,
                                  uint64_t* scratch_bytes);

} // namespace mmx

#endif
