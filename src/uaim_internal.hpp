// MicroMaxxer v0.9 UAIM Stage 1 internal helpers. Not a public header.
#ifndef MMX_UAIM_INTERNAL_HPP
#define MMX_UAIM_INTERNAL_HPP

#include "mmx_resource_v09.h"

#include <stdint.h>

namespace mmx {

struct SessionV09FixedFootprint {
    uint64_t rec_bytes{0};
    uint64_t session_meta_bytes{0};
    uint64_t chunk_bytes{0};
};

// Exact fixed session-create footprint (recurrent states, session metadata,
// chunk K/V staging) matching mmx_session_v09_create's reservations. Pure.
int session_v09_plan_fixed_footprint(uint64_t capacity, uint64_t path_bytes,
                                     uint32_t prefill_chunk,
                                     SessionV09FixedFootprint* out);

// Planner over a live MemoryBudget (reads one consistent snapshot; no
// mutation). Does not check request.cold_path/cancel_flag (create does).
int uaim_admission_plan_from_budget(const void* budget,
                                    const mmx_uaim_admission_request* request,
                                    mmx_uaim_admission_decision* out);

} // namespace mmx

#endif
