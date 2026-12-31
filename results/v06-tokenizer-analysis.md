# MicroMaxxer v0.6 Stage 0 — Tokenizer Analysis

**Source:** tokenizer metadata arrays decoded directly from the local GGUF (`tokenizer.ggml.*`, all 248,320 tokens, 248,320 token types, 247,587 merges).
**Scope:** analysis and requirements only; v0.5 contains no tokenizer implementation and Stage 0 does not add one.

## 1. GGUF tokenizer facts

| Key | Value |
|---|---|
| `tokenizer.ggml.model` | `gpt2` (byte-level BPE) |
| `tokenizer.ggml.pre` | `qwen35` |
| Vocab size | **248,320** tokens (IDs `0..248319`; all unique) |
| Merges | **247,587** pairs (all unique; each has exactly 2 space-separated parts; 0 malformed; every part exists in vocab; ranks `0..247586`) |
| Token types | type 1 normal = 248,044; type 3 control = 27; type 4 user-defined = 6; type 5 unused = 243; type 2 unknown = 0 |
| `tokenizer.ggml.add_bos_token` | `false` |
| `tokenizer.ggml.add_eos_token` | absent |
| `tokenizer.ggml.bos_token_id` | absent |
| `tokenizer.ggml.unk_token_id` | absent |
| `tokenizer.ggml.eos_token_id` | `248046` (`<|im_end|>`) |
| `tokenizer.ggml.padding_token_id` | `248044` (`<|endoftext|>`) |
| Chat template | present, 7,755 UTF-8 bytes |
| Token strings raw UTF-8 | 2,866,798 B (tokens) + 3,105,672 B (merges) + 248,320 B element types = **6,220,790 B** |
| Same with NUL terminators | +248,320 +247,587 = **6,716,697 B** (6.41 MiB) |

`mmx_gguf.py` validates the metadata layout but intentionally returns only array type/count for arrays, so the Stage 0 audit decoded the arrays with a separate bounded read-only decoder inline. No tokenizer table was written to the repository as a standalone file; the tensor inventory JSON records counts, byte sizes and the special-token table.

## 2. Vocabulary layout

### 2.1 Base byte alphabet — IDs 0..255

The first 256 tokens are **not raw bytes**; they are the GPT-2 byte-to-Unicode alphabet, one symbol per byte value 0..255. Verified against the canonical GPT-2 `bytes_to_unicode` construction (`bs = 33..126, 161..172, 174..255`; remaining 68 bytes mapped to Unicode `256..323`):

- IDs `0..93` map to bytes `33..126` (`!` through `~`).
- IDs `94..105` map to bytes `161..172` (`¡` through `¬`).
- IDs `106..187` map to bytes `174..255` (`®` through `ÿ`).
- IDs `188..255` are the remaining mapped symbols (`Ā`, `ā`, … `Ń`), covering bytes `0..32`, `127..160`, `173`.
- All 256 symbols are unique and cover all 256 byte values exactly once.

Examples: token 256 = `ĠĠ` (two space characters, since `Ġ` is the byte-level symbol for 0x20); token 258 = `in`; token 270 = `Ġth` (space + `th`). Encoding must convert input UTF-8 bytes to these Unicode symbols **before** BPE merging; decoding must map symbols back to bytes, concatenate, then interpret as UTF-8.

### 2.2 Normal and unused ranges

- Normal tokens (type 1): IDs `0..248043`, including the 256 base symbols, 247,788 learned BPE tokens, and long multi-byte tokens (longest observed token string is 128 symbols, token 55036 of repeated `Ġ`).
- Unused tokens (type 5): IDs `248077..248319`, 243 entries named `[PAD248077]` … `[PAD248319]`; these are placeholder slots, not normal text tokens.
- No unknown-token entry is declared; byte-level coverage means arbitrary input bytes always have a base-symbol fallback if encoding is defined that way. The engine needs an explicit policy for raw bytes that do not form valid UTF-8 in the input API.

## 3. Special and control tokens

33 tokens have type 3 (control) or type 4 (user-defined). All are declared in the GGUF token list; only EOS and padding IDs are named in scalar metadata.

| ID | Token | Type |
|---:|---|---|
| 248044 | `<\|endoftext\|>` | control (also `padding_token_id`) |
| 248045 | `<\|im_start\|>` | control |
| 248046 | `<\|im_end\|>` | control (also `eos_token_id`) |
| 248047 | `<\|object_ref_start\|>` | control |
| 248048 | `<\|object_ref_end\|>` | control |
| 248049 | `<\|box_start\|>` | control |
| 248050 | `<\|box_end\|>` | control |
| 248051 | `<\|quad_start\|>` | control |
| 248052 | `<\|quad_end\|>` | control |
| 248053 | `<\|vision_start\|>` | control |
| 248054 | `<\|vision_end\|>` | control |
| 248055 | `<\|vision_pad\|>` | control |
| 248056 | `<\|image_pad\|>` | control |
| 248057 | `<\|video_pad\|>` | control |
| 248058 | `<tool_call>` | user-defined |
| 248059 | `</tool_call>` | user-defined |
| 248060 | `<\|fim_prefix\|>` | control |
| 248061 | `<\|fim_middle\|>` | control |
| 248062 | `<\|fim_suffix\|>` | control |
| 248063 | `<\|fim_pad\|>` | control |
| 248064 | `<\|repo_name\|>` | control |
| 248065 | `<\|file_sep\|>` | control |
| 248066 | `<tool_response>` | user-defined |
| 248067 | `</tool_response>` | user-defined |
| 248068 | ` thinking` | user-defined |
| 248069 | ` response` | user-defined |
| 248070 | `<\|audio_start\|>` | control |
| 248071 | `<\|audio_end\|>` | control |
| 248072 | `<tts_pad>` | control |
| 248073 | `<tts_text_bos>` | control |
| 248074 | `<tts_text_eod>` | control |
| 248075 | `<tts_text_bos_single>` | control |
| 248076 | `<\|audio_pad\|>` | control |

Requirements:
- Special tokens must be matched **atomically before** pre-tokenization/BPE when special-token parsing is enabled; otherwise `<|im_end|>` would be split into ordinary characters. Special-token matching should use the 33 declared strings (and should be configurable to disable or restrict to a caller list).
- `<|im_end|>` (248046) is the generation EOS by metadata. `<|endoftext|>` (248044) is the padding token ID. Generation should stop on 248046 by default and accept a caller-provided stop set; it must not silently treat padding as EOS.
- No BOS token is added (`add_bos_token=false`, no bos ID).
- Vision/audio special tokens exist in the vocabulary and template, but this GGUF has no vision/audio tensors; v0.6 is text-only and must reject image/audio content paths rather than pretend to process them.

## 4. Pre-tokenization: `qwen35` split rules

The metadata names the pre-tokenizer `qwen35`; there is no regex string in the GGUF. The equivalent behavior was read from `llama.cpp` (`src/unicode.cpp: unicode_split_qwen35`, `src/llama-vocab.cpp`), which documents the rule as:

```
(?i:'s|'t|'re|'ve|'m|'ll|'d)
|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
|\p{N}
| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
|\s*[\r\n]+
|\s+(?!\S)
|\s+
```

Verified behavior from the reference implementation:
1. **Contractions** (case-insensitive apostrophe forms `'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`) are split as their own pre-token when encountered at the current position.
2. **Letters with combining marks:** an optional single prefix character that is not `\r`, `\n`, a letter, or a number, followed by one or more Unicode letters/combining marks (`\p{L}\p{M}+`). This is the Qwen3.5 difference from older Qwen2 rules that used only `\p{L}+`.
3. **Numbers:** a single Unicode number character (`\p{N}`), not groups of 1–3 digits. Each digit is its own pre-token candidate before BPE.
4. **Punctuation run:** optional single leading space, then one or more characters that are not whitespace/letter/number/combining-mark, then optional `\r`/`\n` suffix.
5. **Newlines and whitespace:** runs ending in CR/LF; whitespace runs with a lookahead so the final non-space position is handled separately (`\s+(?!\S)` vs `\s+`); trailing spaces stay with the pre-token before a following token boundary.
6. Unicode classification uses full Unicode general-category data (letters `L`, combining marks `M`, numbers `N`, whitespace), plus case folding for the contraction rule. A correct engine cannot rely on ASCII-only `isalpha`/`isdigit`/`isspace`.

No normalization is declared in GGUF metadata; the reference path does not apply NFKC/case normalization. That should be locked by tests with non-ASCII and mixed-script inputs.

## 5. BPE algorithm and decoding requirements

1. **Input segmentation:** split raw input into special-token spans (if enabled) and ordinary text spans; ordinary spans are split by the `qwen35` pre-tokenizer into UTF-8 byte offsets.
2. **Byte-to-symbol:** each ordinary span's UTF-8 bytes map through the GPT-2 byte→Unicode alphabet so multi-byte UTF-8 characters become sequences of base symbols.
3. **Merge loop:** start with each symbol as a token; repeatedly find the adjacent pair with the lowest merge rank in `tokenizer.ggml.merges` (247,587 ranked pairs) and merge it, until no adjacent pair is in the rank table. Final symbol sequence maps through vocab to token IDs. Standard GPT-2 greedy BPE: uses the minimum rank pair, not arbitrary left-to-right pair order.
4. **Special tokens:** emit their exact IDs directly, bypassing pre-tokenization/BPE.
5. **Decode:** ID → vocabulary string → GPT-2 byte decoder → append raw bytes; emit valid UTF-8 with a small incremental buffer so a token that ends mid-codepoint is held until the next token completes it. Special tokens are normally omitted from returned text; optional rendering/token-level output can include them.
6. **Error handling:** unknown IDs → error (no unk ID exists); malformed UTF-8 input bytes handled per explicit API contract (recommend accepting length-delimited bytes and emitting replacement character on decode only when requested); vocab/merge arrays missing/malformed → fail closed with distinct `MMX_E_UNSUPPORTED`/`MMX_E_INVALID`.

## 6. Chat template (host-side, not core tokenizer)

The GGUF embeds a 7,755-byte Jinja chat template:
- ChatML structure using `<|im_start|>` (248045), `<|im_end|>` (248046), roles `system`, `user`, `assistant`, `tool`; tool-call/tool-response markdown; raises on unsupported roles/content.
- `add_generation_prompt` emits `<|im_start|>assistant\n` and, when `enable_thinking` is false, the literal ` thinking\n\n</think>\n\n` (tokenized through normal tokenizer special handling); with thinking true it emits ` thinking\n`.
- Template references vision tokens and video/image content, which this text-only model cannot consume.
- No BOS token is added by the template or metadata.

v0.6 does not need a general Jinja engine in C++ for inference bring-up. Minimum: tokenizer API handles special tokens; host/examples can format plain ChatML prompts explicitly or accept pre-rendered text. If a template helper is added, it should cover only the text roles and fail closed on multimodal/tool-schema cases it does not implement; exact Jinja equivalence is an unresolved item for later.

## 7. Required tokenizer API and memory (design target)

New native module (proposed names; detailed in `v06-full-inference-design.md`):

```c
typedef struct mmx_tokenizer_v06 mmx_tokenizer_v06;

int         mmx_tokenizer_v06_create(const char* gguf_path, void* budget,
                                     mmx_tokenizer_v06** out, int* err);
void        mmx_tokenizer_v06_destroy(mmx_tokenizer_v06*);
int         mmx_tokenizer_v06_encode(const mmx_tokenizer_v06*, const char* utf8, size_t len,
                                     int32_t* ids, size_t cap, size_t* n_out,
                                     uint32_t flags);   /* MMX_TOK_PARSE_SPECIAL */
int         mmx_tokenizer_v06_decode(const mmx_tokenizer_v06*, const int32_t* ids, size_t n,
                                     char* out, size_t cap, size_t* n_out,
                                     uint32_t flags);   /* MMX_TOK_SKIP_SPECIAL */
int         mmx_tokenizer_v06_token_text(const mmx_tokenizer_v06*, int32_t id,
                                         const char** data, size_t* len);
uint32_t    mmx_tokenizer_v06_vocab_size(const mmx_tokenizer_v06*);
int32_t     mmx_tokenizer_v06_eos_id(const mmx_tokenizer_v06*);
int32_t     mmx_tokenizer_v06_pad_id(const mmx_tokenizer_v06*);
```

Calculated memory:
- Raw string/type data lower bound: **6.22 MB** without terminators, **6.72 MB** with NUL terminators.
- Vocab lookup (string → id) and merge lookup (pair of token strings → rank) need hash tables or sorted indexes. Design budget: **≤16 MiB total tokenizer resident state**, including one arena for strings, compact 32-bit ID/rank tables, and open-addressed hash slots; no `std::unordered_map<std::string,…>` per-token allocation (that would multiply overhead far past the raw 6.7 MB). Tokenizer state is a separate budget line and is accounted at create time; it is not counted as free page cache.
- Encode scratch is bounded by longest input span × merge pairs; enforce a caller-configurable input limit and return `MMX_E_BUDGET`/`MMX_E_RANGE` instead of unbounded allocation.

## 8. Verification gates for implementation

- Parse all 248,320 tokens, 248,320 types and 247,587 merges from the real GGUF and assert: vocab count, unique IDs, every merge has 2 parts present in vocab, encode/decode round-trip on ASCII, all byte values 0x00..0xFF (via raw byte API), and every token ID 0..248319 decodes without crash.
- Golden test vectors from an independent implementation (the engine must not link or call llama.cpp; reference vectors may be precomputed offline and stored as test data):
  - Empty string; `"Hello"`; `"Hello, world!\n"`;
  - leading/multiple/trailing spaces, tabs, CRLF, blank lines;
  - contractions in both cases (`'s`, `'S`, `'re`, `'VE`);
  - digits `"123456"` (single-digit pre-token rule), CJK, Cyrillic, Arabic, combining marks `e\u0301`, emoji and ZWJ sequences, invalid UTF-8 bytes;
  - special-token boundaries: `<|im_start|>user\nHello<|im_end|>\n`, ` thinking`, `<tool_call>`, `<|endoftext|>`;
  - long repeated symbols for worst-case merge loop performance.
- Test both encode ID sequences and decoded bytes against reference vectors; test incremental detokenization at every token boundary for multi-byte output.
- Tokenizer tests are pure read-only CPU tests and must run through the same serialized, `MemoryMax`/`MemorySwapMax=0`, single-backend harness as model tests.

## 9. Open items

- No tokenizer golden vectors were generated in Stage 0 (Stage 0 forbids implementation work; only actual GGUF arrays were inspected). Exact test-vector IDs must be locked before the tokenizer module is accepted.
- Whether the engine exposes a raw-byte encode entry point in addition to UTF-8 `const char*` is a design choice; raw bytes are recommended for lossless handling of arbitrary byte input.
- Whether a minimal text-only ChatML formatter ships in v0.6 or prompt formatting stays in examples is open; core tokenizer special-token support is required either way.
