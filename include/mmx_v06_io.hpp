// Shared v0.6 small-tensor streaming helper (MicroMaxxer-owned).
#ifndef MMX_V06_IO_HPP
#define MMX_V06_IO_HPP

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>

#include "mmx_engine.hpp"

namespace mmx {

struct SmallLoadStats {
    bool opened{false};
    uint64_t tiles{0};
    uint64_t bytes{0};
    uint64_t io_ns{0};
    uint64_t io_wait_ns{0};
    uint64_t backpressure_ns{0};
    uint32_t slots_peak{0};
    uint64_t bytes_peak{0};
};

inline int load_small_tensor_v06(const std::string& path,
                                 const mmx_qwen35_tensor_desc& desc, float* dst,
                                 uint64_t tile_size, uint32_t buffer_count,
                                 const int32_t* cancel_flag, MemoryBudget& budget,
                                 SmallLoadStats* out) {
    *out = SmallLoadStats{};
    const uint64_t eff_tile = std::min(tile_size, desc.bytes);
    if (eff_tile == 0) return MMX_E_INVALID;
    const StreamRange range{0, desc.bytes, eff_tile, buffer_count};
    int err = MMX_OK;
    auto stream = TileStream::open(path, desc.file_offset, desc.bytes, range, budget,
                                   &err, cancel_flag);
    if (!stream) return err != MMX_OK ? err : MMX_E_IO;
    out->opened = true;

    uint64_t copied = 0;
    int rc = MMX_OK;
    for (;;) {
        if (cancel_requested(cancel_flag)) {
            rc = MMX_E_CANCELLED;
            break;
        }
        TileView view{};
        const int nrc = stream->next(&view);
        if (nrc == 1) break;
        if (nrc < 0) {
            rc = nrc;
            break;
        }
        if (view.size == 0 || view.size > desc.bytes - copied) {
            rc = MMX_E_SHORT;
            stream->release(view.token);
            break;
        }
        std::memcpy(reinterpret_cast<uint8_t*>(dst) + copied, view.data,
                    static_cast<size_t>(view.size));
        copied += view.size;
        const int rrc = stream->release(view.token);
        if (rrc != MMX_OK) {
            rc = rrc;
            break;
        }
    }
    if (rc == MMX_OK && copied != desc.bytes) rc = MMX_E_SHORT;
    if (rc != MMX_OK) stream->cancel();
    const mmx_stream_stats ss = stream->stats();
    const int close_rc = stream->close();
    if (rc == MMX_OK && close_rc != MMX_OK) rc = close_rc;
    if (rc == MMX_OK && ss.error != MMX_OK) rc = ss.error;

    out->tiles = ss.tiles_consumed;
    out->bytes = ss.bytes_consumed;
    out->io_ns = ss.io_ns;
    out->io_wait_ns = ss.io_wait_ns;
    out->backpressure_ns = ss.backpressure_wait_ns;
    out->slots_peak = ss.max_occupied_slots;
    out->bytes_peak = ss.max_occupied_bytes;
    return rc;
}

} // namespace mmx

#endif
