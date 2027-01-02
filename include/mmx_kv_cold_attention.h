/* MicroMaxxer v0.9 Stage 2B1 streaming cold-block INT8 attention.
 *
 * Single-token autoregressive decode over an exact cold prefix read from
 * committed Stage 2A cold-store blocks, a resident hot tail held in a v0.8
 * INT8 KV cache, and the current local K/V row. Only one cold block is
 * materialized at a time; all workspace is reserved against MemoryBudget and
 * sized from block_tokens (never from history length or block count).
 *
 * Synchronous only: no eviction, hot/cold migration, prefetch, async I/O,
 * io_uring, O_DIRECT, weight streaming, scheduler or session ownership. The
 * v0.8 resident attention remains the reference/fallback. */
#ifndef MMX_KV_COLD_ATTENTION_H
#define MMX_KV_COLD_ATTENTION_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mmx_kv_cold_attention mmx_kv_cold_attention;
typedef struct mmx_kv_cache mmx_kv_cache;
typedef struct mmx_cold_store mmx_cold_store;

#define MMX_COLD_ATTN_MAX_BLOCK_TOKENS 256u
#define MMX_COLD_ATTN_MAX_POSITIONS 16u
#define MMX_COLD_ATTN_LAYERS 6u
#define MMX_COLD_ATTN_Q_HEADS 8u
#define MMX_COLD_ATTN_KV_HEADS 2u
#define MMX_COLD_ATTN_HEAD_DIM 256u
#define MMX_COLD_ATTN_WIDTH 512u
#define MMX_COLD_ATTN_HIDDEN 2048u

typedef struct {
    uint64_t metadata_bytes;        /* context bookkeeping (kSchedulerMetadata) */
    uint64_t scratch_bytes;         /* held scratch (kCache) */
    uint64_t block_buffer_bytes;    /* one materialized block: codes + scales */
    uint64_t state_bytes;           /* online-softmax state for 8 query heads */
    uint64_t output_bytes;          /* staged 2048-float output */
    uint64_t block_tokens;          /* context block capacity (<= 256) */
    uint64_t decode_calls;
    uint64_t blocks_read;
    uint64_t block_read_calls;      /* one read per materialized cold block */
    uint64_t cold_tokens_processed;
    uint64_t hot_tokens_processed;
    uint64_t bytes_read;            /* cold record bytes requested (header+payload) */
    uint64_t read_io_ns;            /* time inside mmx_cold_store_read_block */
    uint64_t checksum_ns;           /* store CRC time accumulated during decodes */
    uint64_t store_io_ns;           /* store pread time accumulated during decodes */
    uint64_t attention_ns;          /* total decode wall time */
    uint64_t last_decode_ns;
    uint64_t last_blocks;
    uint64_t last_cold_tokens;
    uint64_t last_hot_tokens;
} mmx_kv_cold_attention_info;

/* Creates a cold-attention context. block_tokens must be 1..256 and match the
 * cold store used at decode time; metadata and scratch are acquired from
 * budget under kSchedulerMetadata/kCache. */
int mmx_cold_attention_create(void* budget, uint32_t block_tokens,
                              mmx_kv_cold_attention** out, int* err);
/* Stage 2B2: bounded batched cold decode. max_positions is 1..16; existing
 * create() is equivalent to max_positions == 1 and keeps its scratch layout. */
int mmx_cold_attention_create_ex(void* budget, uint32_t block_tokens,
                                 uint32_t max_positions,
                                 mmx_kv_cold_attention** out, int* err);
void mmx_cold_attention_destroy(mmx_kv_cold_attention* ctx);
int mmx_cold_attention_inspect(const mmx_kv_cold_attention* ctx,
                               mmx_kv_cold_attention_info* out);

/* Append-only v2 inspect (existing struct untouched). */
typedef struct {
    uint64_t metadata_bytes;
    uint64_t scratch_bytes;
    uint64_t block_buffer_bytes;
    uint64_t state_bytes;
    uint64_t output_bytes;
    uint64_t block_tokens;
    uint64_t decode_calls;
    uint64_t blocks_read;
    uint64_t block_read_calls;
    uint64_t cold_tokens_processed;
    uint64_t hot_tokens_processed;
    uint64_t bytes_read;
    uint64_t read_io_ns;
    uint64_t checksum_ns;
    uint64_t store_io_ns;
    uint64_t attention_ns;
    uint64_t last_decode_ns;
    uint64_t last_blocks;
    uint64_t last_cold_tokens;
    uint64_t last_hot_tokens;
    uint64_t max_positions;
    uint64_t chunk_decode_calls;
    uint64_t last_positions;
} mmx_cold_attention_info_v2;
int mmx_cold_attention_inspect_v2(const mmx_kv_cold_attention* ctx,
                                  mmx_cold_attention_info_v2* out);

/* Streaming cold attention for one query token.
 *
 * Causal history is exactly:
 *   logical [0, cold_tokens)                      committed cold blocks, layer
 *   logical [cold_tokens, cold_tokens+hot_tokens) hot_kv INT8 rows [0, hot_tokens)
 *   logical position cold_tokens+hot_tokens        local_k / local_v
 *
 * The cold prefix must be covered exactly by committed blocks of `layer`
 * (gaps, overlaps, block-straddling prefixes and blocks of the wrong
 * block size are rejected). Committed blocks of `layer` starting at or after
 * cold_tokens are ignored. hot_kv must be a resident v0.8 INT8 cache with
 * length == hot_tokens; hot_tokens == 0 may pass hot_kv == NULL. cold_tokens
 * == 0 skips cold-store access and may pass store == NULL.
 *
 * q_rope is [2048]; context_out is [2048]; local_k/local_v are [512].
 * context_out is written only after all reads and math succeed and a final
 * cancel poll passes; on any error or cancellation it is left untouched and
 * the store, hot cache and budget state are not modified.
 *
 * Return codes: MMX_OK; MMX_E_INVALID (arguments/geometry/descriptor layout
 * or store block-size mismatch); MMX_E_RANGE (missing/straddling prefix or
 * hot-cache length/capacity mismatch); MMX_E_CANCELLED; MMX_E_IO/corrupt
 * record errors propagated from the cold store. */
int mmx_cold_attention_decode(mmx_kv_cold_attention* ctx,
                              mmx_cold_store* store, uint32_t layer,
                              uint64_t cold_tokens,
                              const float* q_rope,
                              mmx_kv_cache* hot_kv, uint64_t hot_tokens,
                              const float* local_k, const float* local_v,
                              float* context_out,
                              const int32_t* cancel);

/* Batched causal cold decode for n_positions in 1..max_positions.
 * q_rope: [P][2048]; local_k/local_v: [P][512]; context_out: [P][2048].
 * Each committed cold block and the hot tail are read once per chunk; each
 * query i attends to cold [0,C), hot [0,hot_tokens), and causal local rows
 * [0,i]. context_out is written only after full success and final cancel. */
int mmx_cold_attention_decode_chunk(mmx_kv_cold_attention* ctx,
                                    mmx_cold_store* store, uint32_t layer,
                                    uint64_t cold_tokens,
                                    const float* q_rope,
                                    mmx_kv_cache* hot_kv, uint64_t hot_tokens,
                                    const float* local_k, const float* local_v,
                                    uint32_t n_positions,
                                    float* context_out,
                                    const int32_t* cancel);

#ifdef __cplusplus
}
#endif
#endif
