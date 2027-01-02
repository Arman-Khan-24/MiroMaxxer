// MicroMaxxer v0.8 internal KV-cache definitions shared by kv_cache.cpp and
// kv_codec.cpp. Not a public header.
#ifndef MMX_KV_CACHE_INTERNAL_HPP
#define MMX_KV_CACHE_INTERNAL_HPP
#include "mmx_kv_cache.h"
#include "mmx_engine.hpp"

#ifndef MMX_E_STATE
#define MMX_E_STATE (-12)
#endif

#include <cstdint>
#include <vector>

namespace mmx {
namespace kv {

constexpr uint64_t kLayers = MMX_KV_LAYERS;
constexpr uint64_t kW = MMX_KV_WIDTH;
constexpr uint64_t kHeads = MMX_KV_HEADS;
constexpr uint64_t kD = MMX_KV_HEAD_DIM;
constexpr uint64_t kQHeads = MMX_KV_Q_HEADS;
constexpr uint64_t kHidden = 2048;
constexpr uint64_t kLayersD = kLayers * 2 * kW; // 6144
constexpr uint64_t kRopeDims = 64;
constexpr float kRopeBase = 10000000.0f;
constexpr float kAttnScale = 0.0625f;

inline uint64_t align64(uint64_t x) { return (x + 63u) & ~uint64_t(63u); }

/* Deterministic admission footprint for an INT8 KV cache (same arithmetic as
 * mmx_kv_cache_create: aligned data, metadata struct, aligned score scratch).
 * Pure; no allocation and no budget access. */
int kv_cache_plan_int8_footprint(uint64_t capacity, uint64_t* data_bytes,
                                 uint64_t* meta_bytes,
                                 uint64_t* scratch_bytes);

// Shared cross-layer codec (KVBits-style).
struct Codec {
    uint32_t m{0};
    uint32_t levels{0};
    std::vector<float> mu;      // [6][2][256] pre-RoPE per-head key mean
    std::vector<float> kscale;  // [6] key block RMS scale
    std::vector<float> vscale;  // [6] value block RMS scale
    std::vector<float> c;       // [6144] decoder bias, layer-major [K,V]
    std::vector<float> Wt;      // [6144][m] decoder columns
    std::vector<float> Gk;      // [m][m] encoder seed map = (W W^T + ridge)^-1
    std::vector<float> G;       // [m][m] W W^T for greedy refinement
    uint64_t bytes{0};
    bool loaded{false};
};

// Shared helpers implemented in kv_codec.cpp.
int codec_load(const char* path, Codec* out, int* err);
int codec_train(const float* k_all, const float* v_all, uint64_t n_tokens,
                uint32_t m_vars, uint32_t levels, uint32_t pca_iters,
                uint32_t seed, const char* out_path,
                mmx_kv_codec_stats* stats);
void rope_rotate_vec(const float* x, float* y, uint64_t heads,
                     uint64_t head_dim, uint64_t rotary_dim, uint64_t pos,
                     float freq_base, bool inverse);

// Shared-backend operations implemented in kv_codec.cpp.
int shared_append(mmx_kv_cache* cache, uint64_t past, uint64_t n_positions,
                  const float* const* k_layers, const float* const* v_layers,
                  const int32_t* cancel);
int shared_attention(mmx_kv_cache* cache, uint32_t layer, const float* q_rope,
                     uint64_t past, const float* local_k, const float* local_v,
                     uint64_t n_positions, float* context_out,
                     const int32_t* cancel);
void shared_reset(mmx_kv_cache* cache);
void shared_rollback_fill(mmx_kv_cache* cache, uint64_t new_length);
int shared_begin_tx(mmx_kv_cache* cache);
int shared_rollback_tx(mmx_kv_cache* cache);
void shared_commit_tx(mmx_kv_cache* cache);

} // namespace kv
} // namespace mmx

struct mmx_kv_cache {
    mmx::MemoryBudget* budget{nullptr};
    mmx_kv_config cfg{};
    uint64_t capacity{0};
    uint64_t length{0};

    mmx::BudgetHold data_hold;
    mmx::BudgetHold meta_hold;
    mmx::BudgetHold scratch_hold;
    uint64_t data_bytes{0};
    uint64_t meta_bytes{0};
    uint64_t scratch_bytes{0};
    uint64_t codec_bytes{0};
    uint8_t* data{nullptr};
    uint8_t* scratch{nullptr};

    // exact / int8 / int4 data pointers (carved from data)
    float* kf{nullptr};
    float* vf{nullptr};
    int8_t* kq8{nullptr};
    int8_t* vq8{nullptr};
    uint8_t* kq4{nullptr};
    uint8_t* vq4{nullptr};
    float* kscale{nullptr};
    float* vscale{nullptr};
    uint32_t int4_groups_per_head{1};

    // shared backend
    mmx::kv::Codec codec;
    uint32_t m_vars{0};
    uint32_t levels{0};
    uint32_t top{0};
    uint64_t window{0};
    uint64_t sinks{0};
    uint8_t* codes{nullptr};
    float* win_k{nullptr};
    float* win_v{nullptr};
    float* sink_k{nullptr};
    float* sink_v{nullptr};
    int64_t* win_pos{nullptr};
    float* undo_k{nullptr};
    float* undo_v{nullptr};
    int64_t* undo_pos{nullptr};
    uint8_t* undo_saved{nullptr};
    bool tx_active{false};
    uint64_t tx_start_length{0};

    // scratch
    float* scores{nullptr};
    float* enc_h{nullptr};
    float* enc_y{nullptr};
    double* attn_g{nullptr};
    double* attn_zbar{nullptr};

    uint64_t quantize_ns{0};
    uint64_t attention_ns{0};
    uint64_t encode_ops{0};
    uint64_t attention_ops{0};
    uint64_t query_count{0};
    uint64_t append_count{0};
    uint64_t scratch_peak{0};
};

namespace mmx {
namespace kv {
// Implemented in kv_cache.cpp; used by shared ops.
int append_impl(mmx_kv_cache* cache, uint64_t past, uint64_t n_positions,
                const float* const* k_layers, const float* const* v_layers,
                const int32_t* cancel);

// INT8 query/key dot used by resident INT8 attention, exposed so Stage 2B1
// cold attention keeps the same scalar/AVX2 dispatch and reduction order as
// the resident v0.8 INT8 oracle. Dispatch is resolved once per decode by the
// caller via int8_use_avx2(); the two kernels match dot_q_i8 exactly.
bool int8_use_avx2();
float int8_key_dot_scalar(const float* q, const int8_t* x, uint64_t n);
float int8_key_dot_avx2(const float* q, const int8_t* x, uint64_t n);
} // namespace kv
} // namespace mmx

#endif
