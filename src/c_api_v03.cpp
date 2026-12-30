// MicroMaxxer v0.3 C ABI wrappers (thin, exception-safe, MicroMaxxer-owned).
#include "mmx_engine.hpp"

#include <new>

using mmx::MemoryBudget;
using mmx::TileStream;

extern "C" {

void* mmx_stream_open(const char* path, uint64_t tensor_offset, uint64_t tensor_bytes,
                      const mmx_stream_range* range, void* budget) {
    if (!path || !range || !budget) return nullptr;
    try {
        mmx::StreamRange sr{range->offset, range->length, range->tile_size, range->buffer_count};
        int err = MMX_OK;
        std::unique_ptr<TileStream> stream = TileStream::open(
            std::string(path), tensor_offset, tensor_bytes, sr,
            *static_cast<MemoryBudget*>(budget), &err);
        return stream.release();
    } catch (...) {
        return nullptr;
    }
}

int mmx_stream_next(void* stream, mmx_tile_view* out) {
    if (!stream || !out) return MMX_E_INVALID;
    try {
        mmx::TileView view{};
        const int rc = static_cast<TileStream*>(stream)->next(&view);
        if (rc == MMX_OK) {
            out->data = view.data;
            out->size = view.size;
            out->file_offset = view.file_offset;
            out->tile_index = view.tile_index;
            out->token = view.token;
        }
        return rc;
    } catch (...) {
        return MMX_E_INVALID;
    }
}

int mmx_stream_release(void* stream, uint64_t token) {
    if (!stream) return MMX_E_INVALID;
    try {
        return static_cast<TileStream*>(stream)->release(token);
    } catch (...) {
        return MMX_E_INVALID;
    }
}

void mmx_stream_cancel(void* stream) {
    if (!stream) return;
    try {
        static_cast<TileStream*>(stream)->cancel();
    } catch (...) {
    }
}

int mmx_stream_close(void* stream) {
    if (!stream) return MMX_E_INVALID;
    auto* s = static_cast<TileStream*>(stream);
    int rc;
    try {
        rc = s->close();
    } catch (...) {
        rc = MMX_E_INVALID;
    }
    if (rc == MMX_E_BUSY) return rc; // lease still held: keep handle alive
    delete s;
    return rc;
}

int mmx_stream_get_stats(const void* stream, mmx_stream_stats* out) {
    if (!stream || !out) return MMX_E_INVALID;
    try {
        *out = static_cast<const TileStream*>(stream)->stats();
        return MMX_OK;
    } catch (...) {
        return MMX_E_INVALID;
    }
}

int mmx_stream_matvec(const char* path, uint64_t tensor_offset, uint64_t tensor_bytes,
                      void* budget, const mmx_stream_matvec_params* params,
                      mmx_exec_stats* out_stats) {
    if (out_stats) *out_stats = mmx_exec_stats{};
    if (!path || !budget || !params) {
        if (out_stats) out_stats->error = MMX_E_INVALID;
        return MMX_E_INVALID;
    }
    try {
        return mmx::run_stream_matvec(std::string(path), tensor_offset, tensor_bytes, *params,
                                      *static_cast<MemoryBudget*>(budget), out_stats);
    } catch (const std::bad_alloc&) {
        if (out_stats) {
            *out_stats = mmx_exec_stats{};
            out_stats->error = MMX_E_BUDGET;
        }
        return MMX_E_BUDGET;
    } catch (...) {
        if (out_stats) {
            *out_stats = mmx_exec_stats{};
            out_stats->error = MMX_E_INVALID;
        }
        return MMX_E_INVALID;
    }
}

} // extern "C"
