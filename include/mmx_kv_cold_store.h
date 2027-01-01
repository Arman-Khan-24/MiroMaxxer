/* MicroMaxxer v0.9 Stage 2A synchronous INT8 cold-block KV storage.
 *
 * Native synchronous, single-writer storage primitive for already-encoded
 * v0.8 INT8 KV blocks (per-head symmetric INT8 codes + float32 per-head
 * scales). This header exposes the Stage 2A storage contract only; it does
 * not integrate cold blocks into attention (that is Stage 2B).
 *
 * File layout (single file, explicit fixed-width little-endian fields):
 *   [0, 4096)          superblock: magic, version, backend/quantization,
 *                      geometry, block_tokens, CRC-64 checksum
 *   [4096, EOF)        append-only stream of:
 *                      - data records: 144-byte header + K codes + V codes
 *                        + K scales + V scales, each with record identity,
 *                        layer/start/count/dims and CRC-64 checksum;
 *                      - commit markers: 64-byte header + full committed
 *                        descriptor snapshot + CRC-64 checksum.
 * A commit marker publishes its descriptor snapshot only after all records
 * and the marker bytes are written. Open scans backward for the latest valid
 * marker, so incomplete/tentative trailing bytes are ignored. No process-crash
 * or power-loss durability is claimed; fsync is not issued by this primitive.
 *
 * Exclusive writer ownership is enforced with flock(LOCK_EX|LOCK_NB).
 * All persistent and scratch memory is reserved against MemoryBudget.
 * Scratch is one fixed record-size buffer plus a fixed staging/scan buffer,
 * independent of total committed context size. */
#ifndef MMX_KV_COLD_STORE_H
#define MMX_KV_COLD_STORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct mmx_cold_store mmx_cold_store;

#define MMX_COLD_STORE_FORMAT_VERSION 1u
#define MMX_COLD_STORE_HEADER_BYTES 4096u
#define MMX_COLD_STORE_LAYERS 6u
#define MMX_COLD_STORE_HEADS 2u
#define MMX_COLD_STORE_HEAD_DIM 256u
#define MMX_COLD_STORE_WIDTH 512u
#define MMX_COLD_STORE_BLOCK_TOKENS_MIN 1u
#define MMX_COLD_STORE_BLOCK_TOKENS_MAX 256u
#define MMX_COLD_STORE_MAX_BLOCKS 1048576u
#define MMX_COLD_STORE_DEFAULT_BLOCK_TOKENS 64u

typedef struct {
    uint32_t block_tokens; /* 1..256; max tokens per block record and scratch bound */
    uint32_t max_blocks;   /* >=1; committed + pending descriptor capacity */
    uint32_t flags;        /* must be 0 */
    uint32_t reserved;     /* must be 0 */
} mmx_cold_store_config;

typedef struct {
    uint64_t committed_token_end;
    uint64_t file_bytes;
    uint64_t scratch_bytes;
    uint64_t metadata_bytes;
    uint64_t committed_record_bytes;
    uint64_t generation;
    uint64_t bytes_written;
    uint64_t bytes_read;
    uint64_t checksum_ns;
    uint64_t io_ns;
    uint64_t write_calls;
    uint64_t read_calls;
    uint32_t format_version;
    uint32_t block_tokens;
    uint32_t layers;
    uint32_t heads;
    uint32_t head_dim;
    uint32_t width;
    uint32_t max_blocks;
    uint32_t committed_blocks;
    uint32_t pending_blocks;
    uint32_t tx_active;
    uint32_t reserved;
    uint32_t reserved2;
} mmx_cold_store_info;

/* Create a new exclusive store at explicit path (must not exist). The path
 * is caller-owned; no model directory is ever modified implicitly. */
int mmx_cold_store_create(const char* path, void* budget,
                          const mmx_cold_store_config* cfg,
                          mmx_cold_store** out, int* err);

/* Open an existing store, validate its superblock, take exclusive writer lock,
 * and reconstruct committed descriptors from the latest valid commit marker. */
int mmx_cold_store_open(const char* path, void* budget, uint32_t max_blocks,
                        mmx_cold_store** out, int* err);

/* Close the store and release fd, lock, buffers and budget holds. Any active
 * transaction is discarded in memory; committed data is untouched. */
int mmx_cold_store_close(mmx_cold_store* store);

int mmx_cold_store_begin_tx(mmx_cold_store* store);
int mmx_cold_store_rollback_tx(mmx_cold_store* store);

/* Append one layer's encoded INT8 block [start_token, start_token+count).
 * Requires an active transaction. k_codes/v_codes: [count][512] int8;
 * k_scales/v_scales: [count][2] float32 (host order). The record is written
 * synchronously and queued as tentative; it is invisible to reads until
 * commit_tx. cancel is polled before and during the write. On failure no
 * descriptor is queued; unreachable append-only bytes may remain. */
int mmx_cold_store_append_block(mmx_cold_store* store, uint32_t layer,
                                uint64_t start_token, uint32_t token_count,
                                const int8_t* k_codes, const int8_t* v_codes,
                                const float* k_scales, const float* v_scales,
                                const int32_t* cancel);

/* Publish all tentative descriptors with one commit marker. On failure the
 * committed state is unchanged and the transaction remains active for retry
 * or rollback; partial marker bytes are unreachable. */
int mmx_cold_store_commit_tx(mmx_cold_store* store);

/* Read a committed block exactly, validating descriptor/record identity,
 * dimensions, bounds and CRC-64 checksum. Output byte sizes must match the
 * expected encoded layout exactly. Pending/tentative blocks are invisible. */
int mmx_cold_store_read_block(mmx_cold_store* store, uint32_t layer,
                              uint64_t start_token, uint32_t token_count,
                              int8_t* k_codes, size_t k_codes_bytes,
                              int8_t* v_codes, size_t v_codes_bytes,
                              float* k_scales, size_t k_scales_bytes,
                              float* v_scales, size_t v_scales_bytes);

int mmx_cold_store_inspect(const mmx_cold_store* store,
                           mmx_cold_store_info* out);

/* ---- Stage 2B1 committed-descriptor enumeration (read-only metadata) ---- */
#define MMX_COLD_STORE_LAYER_ALL 0xFFFFFFFFu

typedef struct {
    uint64_t start_token;
    uint64_t record_offset;
    uint64_t record_length;
    uint64_t record_id;
    uint64_t checksum;
    uint32_t token_count;
    uint32_t layer;
} mmx_cold_block_desc;

/* Count committed descriptors matching layer (0..5 or MMX_COLD_STORE_LAYER_ALL).
 * Pending/tentative blocks are never counted. Reads no file data; validates
 * per-descriptor geometry and rejects malformed metadata with MMX_E_INVALID. */
int mmx_cold_store_count_blocks(const mmx_cold_store* store, uint32_t layer,
                                uint32_t* out_count);

/* Enumerate committed descriptors matching layer, sorted by
 * (layer, start_token). Pending blocks are excluded. Validates descriptor
 * geometry, ordering and rejects overlap/duplicate ranges within a layer with
 * MMX_E_INVALID. Does not read file payloads or load whole-file contents;
 * operates on the in-memory committed metadata only (bounded by max_blocks).
 * If out == NULL, writes the required count to *out_count and returns OK.
 * If capacity < required, writes required count and returns MMX_E_RANGE.
 * cancel is polled. On success *out_count is the number of descriptors
 * written. Gaps (missing ranges) are reported by the range consumer (e.g.
 * mmx_cold_attention_decode), not by this generic enumerator. */
int mmx_cold_store_enumerate_blocks(const mmx_cold_store* store, uint32_t layer,
                                    mmx_cold_block_desc* out, uint32_t capacity,
                                    uint32_t* out_count,
                                    const int32_t* cancel);

#ifdef __cplusplus
}
#endif
#endif
