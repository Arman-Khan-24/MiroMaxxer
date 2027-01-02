// MicroMaxxer v0.9/v10 UAIM Stage 2 internal helpers. Not a public header.
#ifndef MMX_UAIM_V10_INTERNAL_HPP
#define MMX_UAIM_V10_INTERNAL_HPP

#include "mmx_resource_v10.h"

namespace mmx {

// Planner over a live MemoryBudget (one consistent snapshot; no mutation).
int uaim_admission_plan_v10_from_budget(
    const void* budget, const mmx_uaim_admission_request_v10* request,
    mmx_uaim_admission_decision_v10* out);

// Field-wise exact equality (ignores struct padding bytes).
bool uaim_plan_v10_equal(const mmx_uaim_admission_decision_v10& a,
                         const mmx_uaim_admission_decision_v10& b);

} // namespace mmx

#endif
