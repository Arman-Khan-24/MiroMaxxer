/* MicroMaxxer v0.8 KV-cache backend abstraction.
 * Exact, symmetric INT8, experimental INT4 (per-head or group-32) and a
 * shared cross-layer int4 codec with recent/sink exact attention.
 * All persistent and scratch memory is reserved against MemoryBudget. */
#ifndef MMX_KV_CACHE_H
#define MMX_KV_CACHE_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mmx_kv_cache mmx_kv_cache;

#define MMX_KV_KIND_EXACT 0u
#define MMX_KV_KIND_INT8 1u
#define MMX_KV_KIND_INT4 2u
#define MMX_KV_KIND_SHARED 3u

#define MMX_KV_LAYERS 6u
#define MMX_KV_HEADS 2u
#define MMX_KV_HEAD_DIM 256u
#define MMX_KV_WIDTH 512u
#define MMX_KV_Q_HEADS 8u

#define MMX_KV_CFG_WINDOW 16u
#define MMX_KV_CFG_SINKS 4u
#define MMX_KV_CFG_INT4_GROUP 32u

typedef struct {
    uint32_t kind;          /* MMX_KV_KIND_* */
    uint32_t flags;         /* reserved, must be 0 */
    uint32_t int4_group;    /* 32 (group-wise) or 256 (symmetric per head); 0 => 32 */
    uint32_t reserved;
    uint64_t recent_window; /* shared: exact tail window; 0 => 16 (shared) */
    uint64_t sinks;         /* shared: exact leading tokens; 0 => 4 (shared) */
    const char* codec_path; /* shared: trained codec file */
} mmx_kv_config;

typedef struct {
    uint64_t persistent_bytes; /* data + metadata held against budget */
    uint64_t data_bytes;       /* quantized codes + scales + exact window */
    uint64_t metadata_bytes;   /* codec weights + bookkeeping */
    uint64_t scratch_bytes;    /* per-call scratch held against budget */
    uint64_t bytes_per_token;  /* ceil(data_bytes / capacity); metadata separate */
    uint64_t capacity;
    uint64_t length;
    uint64_t quantize_ns;
    uint64_t attention_ns;
    uint64_t encode_ops;
    uint64_t attention_ops;
    uint64_t query_count;
    uint64_t append_count;
    uint64_t scratch_peak;
    uint64_t codec_bytes;
    uint64_t scratch_used_peak;
} mmx_kv_inspect;

typedef struct {
    uint64_t tokens;
    uint64_t codec_bytes;
    uint64_t pca_iters;
    double relative_error;
    double baseline_error; /* zero-code c error */
    uint32_t m_vars;
    uint32_t levels;
    int32_t status;
} mmx_kv_codec_stats;

/* Creates a cache with capacity tokens. Persistent allocations are held under
 * kAttentionKv (data) and kSchedulerMetadata (bookkeeping/codec); score
 * scratch under kCache. Returns MMX_OK or negative MMX_E_*. */
int mmx_kv_cache_create(void* budget, const mmx_kv_config* cfg,
                        uint64_t capacity, mmx_kv_cache** out, int* err);
void mmx_kv_cache_destroy(mmx_kv_cache* cache);

int mmx_kv_cache_reset(mmx_kv_cache* cache);
int mmx_kv_cache_rollback(mmx_kv_cache* cache, uint64_t new_length);

/* Transaction over one evaluation: begin snapshots length and window undo.
 * rollback_tx restores exact state as of begin; commit_tx keeps appends. */
int mmx_kv_cache_begin_tx(mmx_kv_cache* cache);
int mmx_kv_cache_commit_tx(mmx_kv_cache* cache);
int mmx_kv_cache_rollback_tx(mmx_kv_cache* cache);

/* Appends n_positions tokens at absolute positions [past, past+n). k_layers[l]
 * and v_layers[l] point to [n_positions][512] rows for layer l. Transactional:
 * on failure/cancel length is unchanged. */
int mmx_kv_cache_append(mmx_kv_cache* cache, uint64_t past, uint64_t n_positions,
                        const float* const* k_layers,
                        const float* const* v_layers,
                        const int32_t* cancel);

/* Attention for one attention layer over committed history [0, past) plus the
 * causal local rows [0, i] of local_k/local_v for each query i.
 * q_rope: [n_positions][2048], context_out: [n_positions][2048]. */
int mmx_kv_cache_attention(mmx_kv_cache* cache, uint32_t layer,
                           const float* q_rope, uint64_t past,
                           const float* local_k, const float* local_v,
                           uint64_t n_positions, float* context_out,
                           const int32_t* cancel);

int mmx_kv_cache_inspect(const mmx_kv_cache* cache, mmx_kv_inspect* out);

/* Shared codec training prototype (native CPU, no external framework).
 * k_all/v_all layout [6][n_tokens][512]. Fits RoPE key means, per-block scales,
 * PCA subspace, quantized shared code z, least-squares decoder W,c and seed
 * map Gk. Model weights are never touched. Deterministic for fixed inputs. */
int mmx_kv_codec_train(const float* k_all, const float* v_all,
                       uint64_t n_tokens, uint32_t m_vars, uint32_t levels,
                       uint32_t pca_iters, uint32_t seed, const char* out_path,
                       mmx_kv_codec_stats* stats);

#ifdef __cplusplus
}
#endif
#endif
