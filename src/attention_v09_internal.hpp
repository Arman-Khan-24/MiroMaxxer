// MicroMaxxer v0.9 internal attention entry point. The v0.8 param/API stays
// unchanged; the v0.9 runner takes the coordinator as an extra void* borrowed
// from SessionImpl (nullptr selects the exact v0.8 resident path).
#ifndef MMX_ATTENTION_V09_INTERNAL_HPP
#define MMX_ATTENTION_V09_INTERNAL_HPP

#include "mmx_attention_v08.h"

extern "C" int mmx_qwen35_attention_v09_run(
    const mmx_attention_v08_params* params, void* hot_cold,
    const float* x, float* block_out, float* new_k, float* new_v,
    void* budget, mmx_qwen35_block_stats* stats);

#endif
