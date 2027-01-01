// Test-only accessor for the in-memory v0.8 INT8 backend layout. Allows the
// Stage 2A cold-store tests to compare cold block readback byte-for-byte
// against the actual resident INT8 cache arrays without changing production
// ABI or attention behavior.
#include "kv_cache_internal.hpp"

#include <cstring>

extern "C" int mmx_test_int8_dump_block(void* cache, uint32_t layer,
                                        uint64_t start, uint64_t count,
                                        int8_t* k_codes, int8_t* v_codes,
                                        float* k_scales, float* v_scales) {
    auto* c = static_cast<mmx_kv_cache*>(cache);
    if (!c || !c->kq8 || !c->vq8 || !c->kscale || !c->vscale ||
        !k_codes || !v_codes || !k_scales || !v_scales)
        return -1;
    if (layer >= 6u || count == 0) return -1;
    if (start > c->capacity || count > c->capacity - start) return -2;
    const size_t code_bytes = size_t(count) * (MMX_KV_WIDTH * sizeof(int8_t));
    const size_t row = size_t(layer) * size_t(c->capacity) + size_t(start);
    std::memcpy(k_codes, reinterpret_cast<const int8_t*>(c->kq8) + row * MMX_KV_WIDTH,
                code_bytes);
    std::memcpy(v_codes, reinterpret_cast<const int8_t*>(c->vq8) + row * MMX_KV_WIDTH,
                code_bytes);
    std::memcpy(k_scales, c->kscale + row * 2, size_t(count) * 2 * sizeof(float));
    std::memcpy(v_scales, c->vscale + row * 2, size_t(count) * 2 * sizeof(float));
    return 0;
}
