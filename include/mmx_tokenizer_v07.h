/* MicroMaxxer v0.7 native GPT-2 byte-level BPE tokenizer with the qwen35
 * pre-tokenizer, built from the actual GGUF tokenizer metadata arrays.
 *
 * State is immutable after create and cheap to share read-only across threads
 * (encode/decode keep all scratch local to the call). Resident memory is
 * bounded and reserved through MemoryBudget (kSchedulerMetadata); the real
 * 248,320-token / 247,587-merge table accounts ~13.8 MiB (< 16 MiB budget).
 * No llama.cpp/ggml code or data is linked or executed.
 */
#ifndef MMX_TOKENIZER_V07_H
#define MMX_TOKENIZER_V07_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MMX_TOK_V07_VOCAB_SIZE 248320u
#define MMX_TOK_V07_MERGE_COUNT 247587u
#define MMX_TOK_V07_EOS_ID 248046
#define MMX_TOK_V07_PAD_ID 248044

/* encode flags */
#define MMX_TOK_V07_PARSE_SPECIAL 1u

/* decode flags */
#define MMX_TOK_V07_DECODE_RAW 1u             /* lossless raw bytes, may end mid-UTF-8 */
#define MMX_TOK_V07_DECODE_INCLUDE_SPECIAL 2u /* render control/user/unused tokens */

typedef struct mmx_tokenizer_v07 mmx_tokenizer_v07;

typedef struct {
    uint32_t vocab_size;
    uint32_t merge_count;
    uint32_t special_count;
    uint64_t resident_bytes;
    int32_t eos_id;
    int32_t pad_id;
    uint32_t unicode_version;
} mmx_tokenizer_v07_info;

/* Opens and parses tokenizer metadata from the model GGUF (read-only).
 * budget must be a valid MemoryBudget handle (reserved under
 * kSchedulerMetadata for the lifetime of the tokenizer). Returns MMX_OK or
 * negative MMX_E_*. On failure *out is NULL. */
int mmx_tokenizer_v07_create(const char* gguf_path, void* budget,
                             mmx_tokenizer_v07** out, int* err);
void mmx_tokenizer_v07_destroy(mmx_tokenizer_v07* tok);

/* Encode length-delimited input bytes (NUL-safe; invalid UTF-8 bytes are
 * tokenized losslessly as single non-letter/non-space bytes).
 * With MMX_TOK_V07_PARSE_SPECIAL, declared special token strings are matched
 * atomically and emitted directly. If cap is insufficient, returns
 * MMX_E_RANGE and sets *n_out to the required token count without overrun. */
int mmx_tokenizer_v07_encode(const mmx_tokenizer_v07* tok,
                             const char* data, size_t len,
                             int32_t* ids, size_t cap, size_t* n_out,
                             uint32_t flags);

/* Decode token IDs to bytes. Default output is valid UTF-8: incomplete
 * trailing codepoints are withheld and malformed sequences become U+FFFD.
 * MMX_TOK_V07_DECODE_RAW returns lossless raw bytes. Control/user/unused
 * tokens are skipped unless MMX_TOK_V07_DECODE_INCLUDE_SPECIAL is set.
 * If cap is insufficient, returns MMX_E_RANGE and sets *n_out to the required
 * output byte count. */
int mmx_tokenizer_v07_decode(const mmx_tokenizer_v07* tok,
                             const int32_t* ids, size_t n,
                             char* out, size_t cap, size_t* n_out,
                             uint32_t flags);

/* Raw GGUF token bytes (GPT-2 symbol string for normal tokens, literal text
 * for special tokens). Pointer is owned by tok and valid until destroy. */
int mmx_tokenizer_v07_token_text(const mmx_tokenizer_v07* tok, int32_t id,
                                 const char** data, size_t* len);
int mmx_tokenizer_v07_token_type(const mmx_tokenizer_v07* tok, int32_t id,
                                 int32_t* type_out);
int mmx_tokenizer_v07_is_special(const mmx_tokenizer_v07* tok, int32_t id);
int32_t mmx_tokenizer_v07_eos_id(const mmx_tokenizer_v07* tok);
int32_t mmx_tokenizer_v07_pad_id(const mmx_tokenizer_v07* tok);
uint32_t mmx_tokenizer_v07_vocab_size(const mmx_tokenizer_v07* tok);
int mmx_tokenizer_v07_info_get(const mmx_tokenizer_v07* tok,
                               mmx_tokenizer_v07_info* info);

#ifdef __cplusplus
}
#endif
#endif
