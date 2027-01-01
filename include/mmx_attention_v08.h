/* MicroMaxxer v0.8 full-attention layer runner backed by the KV-cache
 * abstraction. Same block math as v0.6; K/V history lives in mmx_kv_cache and
 * is never copied into a full float reconstruction buffer. */
#ifndef MMX_ATTENTION_V08_H
#define MMX_ATTENTION_V08_H
#include "mmx_attention_v06.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    mmx_attention_v06_params base;
    void* cache;          /* mmx_kv_cache* */
    uint32_t attn_layer;  /* 0..5 index among attention blocks */
} mmx_attention_v08_params;

/* x: [P][2048] hidden input; block_out: [P][2048]; new_k/new_v: [P][512]
 * scratch rows produced by this layer for this chunk. */
int mmx_qwen35_attention_v08_run(const mmx_attention_v08_params* params,
                                 const float* x, float* block_out,
                                 float* new_k, float* new_v,
                                 void* budget, mmx_qwen35_block_stats* stats);

#ifdef __cplusplus
}
#endif
#endif
