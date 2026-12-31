/* MicroMaxxer v0.6 verified model open/inspection (Qwen3.5 2B, 24 blocks).
 *
 * Stage 2: metadata-driven GGUF validation, 24-block execution plan
 * (18 recurrent + 6 full-attention), tied Q6_K embedding/LM head descriptor,
 * final output_norm descriptor. Weights stay file-backed and read-only; no
 * tensor payload is copied into engine heap at open. No tokenizer decoding or
 * text generation is performed by this API (Stage 2).
 */
#ifndef MMX_MODEL_V06_H
#define MMX_MODEL_V06_H
#include <stddef.h>
#include <stdint.h>
#include "mmx_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Additional v0.6 error codes after MMX_E_BUSY (-11). */
#define MMX_E_STATE (-12)
#define MMX_E_TOKENIZER (-13)

#define MMX_V06_BLOCK_COUNT 24u
#define MMX_V06_RECURRENT_COUNT 18u
#define MMX_V06_ATTENTION_COUNT 6u
#define MMX_V06_VOCAB_SIZE 248320u
#define MMX_V06_HIDDEN 2048u
#define MMX_V06_FFN 6144u
#define MMX_V06_ATTN_HEADS 8u
#define MMX_V06_ATTN_KV_HEADS 2u
#define MMX_V06_HEAD_DIM 256u
#define MMX_V06_ROPE_DIM 64u
#define MMX_V06_TENSOR_COUNT 320u
#define MMX_V06_MAX_CONTEXT_CAPACITY 4096u
#define MMX_V06_DEFAULT_TILE_SIZE (1024u * 1024u)

typedef struct mmx_model_v06 mmx_model_v06;

typedef struct {
    const char* gguf_path;       /* required regular read-only GGUF v2/v3 */
    uint32_t workers;            /* 1..2; 0 => 2 */
    uint32_t buffer_count;       /* 1..2; 0 => 2 */
    uint64_t tile_size;          /* bytes; 0 => 1 MiB */
    uint64_t context_capacity;   /* tokens; >0 and <= 4096 */
    int32_t* cancel_flag;        /* optional aligned int32, polled at open */
} mmx_model_v06_params;

typedef struct {
    uint32_t block_count;          /* 24 */
    uint32_t recurrent_count;      /* 18 */
    uint32_t attention_count;      /* 6 */
    uint32_t vocab_size;           /* 248320 */
    uint32_t embedding_length;     /* 2048 */
    uint32_t feed_forward_length;  /* 6144 */
    uint64_t context_capacity;     /* configured */
    uint64_t weight_file_bytes;    /* GGUF file size */
    uint64_t tensor_storage_bytes; /* sum of tensor payload bytes */
    uint32_t tensor_count;         /* 320 */
    int tied_lm_head;              /* 1 */
    int has_tokenizer;             /* 1 (validated metadata arrays) */
} mmx_model_v06_info;

/* Opens and fully validates the model. On success returns MMX_OK and writes
 * a new model handle to *out. On failure returns negative MMX_E_*, leaves
 * *out NULL, and releases all budget reservations. err receives the code. */
int mmx_model_v06_open(const mmx_model_v06_params* params, void* budget,
                       mmx_model_v06** out, int* err);
void mmx_model_v06_close(mmx_model_v06* model);
int mmx_model_v06_info_get(const mmx_model_v06* model, mmx_model_v06_info* info);

#ifdef __cplusplus
}

#include "mmx_engine.hpp"

namespace mmx {
struct ModelPlanBlock {
    bool is_attention{false};
    uint32_t block_index{0};
    uint32_t tensor_count{0};
    mmx_qwen35_tensor_desc tensors[MMX_QWEN35_TENSOR_COUNT]{};
};

struct ModelPlan {
    std::string path;
    uint64_t file_size{0};
    uint32_t workers{2};
    uint32_t buffer_count{2};
    uint64_t tile_size{MMX_V06_DEFAULT_TILE_SIZE};
    float rms_eps{1.0e-6f};
    float rope_freq_base{10000000.0f};
    uint32_t rope_dimensions{64};
    ModelPlanBlock blocks[MMX_V06_BLOCK_COUNT];
    mmx_qwen35_tensor_desc token_embd{};
    mmx_qwen35_tensor_desc output_norm{};
};
} // namespace

struct mmx_model_v06 {
    mmx::ModelPlan plan;
    mmx::MemoryBudget* budget{nullptr};
    mmx::BudgetHold meta_hold;
    uint64_t context_capacity{0};
    uint64_t tensor_storage_bytes{0};
    uint64_t meta_bytes_reserved{0};
};
#endif
#endif
