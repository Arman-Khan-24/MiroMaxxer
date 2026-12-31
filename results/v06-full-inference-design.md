# MicroMaxxer v0.6 Stage 0 — Full-Model Inference Design

**Goal:** complete native MicroMaxxer-owned end-to-end text inference for the local dense Qwen3.5 2B GGUF (`Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf`): tokenizer → embedding → 24 blocks (18 recurrent + 6 full attention) → final RMSNorm → tied Q6_K LM head → logits → sampler → detokenizer, on the i5-5200U / 4 GB / HDD host, with no llama.cpp/ggml runtime dependency.

**Scope for v0.6 implementation (proposed):** dense Qwen3.5 2B target only, single sequence per session, F32 recurrent and KV state, F32 activations/logits, GPT-2 byte-level BPE tokenizer with `qwen35` pre-tokenizer, greedy sampling first plus optional temperature/top-k/top-p. Out of scope: MoE, ternary/BitNet models, KV compression, GPU, multimodal vision/audio, speculative/MTP decoding, multi-session concurrency, chat-template Jinja engine.

## 1. Design principles

1. **One verified target, fail closed.** Model load validates architecture metadata, all 320 tensor descriptors, block kinds, required formats (F32/Q4_0/Q4_1/Q6_K), tied LM head, and fixed hyperparameters before any inference. Unknown tensors, missing tensors, unsupported formats, wrong block count/interval, or non-identical constants return a clear error; never silently skip or route to ggml.
2. **Reuse the proven v0.5 execution machinery.** Keep `TileStream`, `MemoryBudget`, streaming kernel contract, transactional staging, cancellation, and the verified block math. Extend it rather than writing a parallel engine.
3. **Layer-general execution.** Make block logic parameterized by layer index/descriptor: 18 recurrent layers share one implementation (accepting per-block `ffn_down` Q4_0 or Q4_1); 6 attention layers share one implementation with independent KV cache slices.
4. **Bounded and accounted memory.** Weights stay read-only file-backed through `pread`/page cache; engine-owned allocations are formula-known, budget-enforced and reported separately from kernel page cache and process overhead.
5. **Deterministic correctness first.** Independent double-precision oracles remain test-only. Greedy argmax is the first sampler; performance tuning comes after exactness and lifecycle tests.
6. **No hidden state mutation on failure.** `eval` is transactional across all 18 recurrent states and 6 KV caches using shadow recurrent state plus append-only KV writes below the committed length; caller logits are copied only on success.

## 2. Proposed source organization

v0.5 files/APIs/tests/results remain untouched during implementation unless a deliberate, documented refactor is approved. New v0.6 units:

| Proposed file | Responsibility |
|---|---|
| `include/mmx_tokenizer_v06.h`, `src/tokenizer_v06.cpp` | Bounded GGUF tokenizer array loader, GPT-2 byte map, `qwen35` pre-tokenizer (Unicode categories/contractions), BPE encode, detokenize, special-token handling |
| `include/mmx_model_v06.h`, `src/model_v06.cpp` | Model open/close, metadata + all-tensor validation, layer descriptor table (kind/offset/type/dims/states), Q6_K embedding/head descriptors, tokenizer ownership, introspection |
| `src/layer_recurrent_v06.cpp` | Layer-general recurrent block executor (reuses shared norm/conv/DeltaNet/SwiGLU helpers; accepts both Q4_1 and Q4_0 `ffn_down`; explicit state pointers) |
| `src/layer_attention_v06.cpp` | Layer-general full-attention block executor (any attention layer index; explicit K/V cache slice and capacity) |
| `include/mmx_session_v06.h`, `src/session_v06.cpp` | Session state/lifetime, prefill chunking, eval transaction, generation loop, cancellation, telemetry; ties together tokenizer/model/sampler |
| `include/mmx_sampler_v06.h`, `src/sampler_v06.cpp` | Greedy/temperature/top-k/top-p sampler with explicit seeded RNG; deterministic tie-breaking |
| `src/kernels_q6k_v06.cpp` (or sections in `kernels.cpp`/`kernels_avx2.cpp`) | Native Q6_K descriptor, scalar + AVX2 streaming row/batch kernels, Q6_K embedding row decode and tied LM-head GEMV, software fp16 decode |
| `include/mmx_pipeline_v06.h` (if a low-level layer-pipeline API is useful) | Optional low-level 24-layer eval entry for tests/benchmarks; session API is the public surface |
| `tests/oracle_q6k_v06.cpp`, `tests/oracle_v06.cpp` | Test-only double-precision Q6_K dequant/dot oracle; independent layer/full-graph oracles and golden test vectors |
| `tests/test_q6k_v06.py`, `tests/test_model_v06.py`, `tests/test_layers_v06.py`, `tests/test_tokenizer_v06.py`, `tests/test_session_v06.py` | Python/ctypes tests following v0.5 conventions; serialized model runs |
| `tools/mmx_v06_cli.cpp` | CLI: `inspect`, `encode`, `decode`, `eval-logits`, `generate`; safety/diagnostic flags (`--workers`, `--tile`, `--max-context`, `--seed`, `--max-new`, `--cold-ish`, stats JSON) |
| `scripts/run_v06_bench.py`, `scripts/v06-safe-run.sh` | Serialized memory-limited benchmark + test harness (extend v0.5 patterns) |

Implementation should share code with v0.5 helpers (RMSNorm, L2 norm, conv/DeltaNet, RoPE, GQA attention, SwiGLU) rather than copy-pasting them; either extract them into internal helpers used by both generations or generalize the v0.5 block internals while keeping v0.5 wrapper contracts intact. The Stage 0 deliverables do not alter any source.

## 3. Public API design (proposed C ABI)

Existing error codes are reused: `MMX_OK=0`, `MMX_E_INVALID=-1`, `MMX_E_RANGE=-2`, `MMX_E_BUDGET=-3`, `MMX_E_IO=-4`, `MMX_E_EOF=-5`, `MMX_E_CANCELLED=-6`, `MMX_E_UNSUPPORTED=-9`, `MMX_E_SHORT=-10`, `MMX_E_BUSY=-11`. Proposed additions (after existing range): `MMX_E_STATE=-12` (invalid session state) and `MMX_E_TOKENIZER=-13` (tokenizer data/operation error).

### 3.1 Model

```c
typedef struct mmx_model_v06 mmx_model_v06;

typedef struct {
    const char* gguf_path;      /* required, regular read-only file */
    uint32_t workers;           /* 1..2; default 2 */
    uint32_t buffer_count;      /* 1..2; default 2 */
    uint64_t tile_size;         /* bytes, e.g. 1 MiB; 0 => default */
    uint64_t context_capacity;  /* tokens; required >0; recommended test <=4096 */
    int32_t* cancel_flag;       /* optional aligned int32, polled at open/load */
} mmx_model_v06_params;

typedef struct {
    uint32_t block_count;           /* 24 */
    uint32_t recurrent_count;       /* 18 */
    uint32_t attention_count;       /* 6 */
    uint32_t vocab_size;            /* 248320 */
    uint32_t embedding_length;      /* 2048 */
    uint32_t feed_forward_length;   /* 6144 */
    uint64_t context_capacity;      /* configured */
    uint64_t weight_file_bytes;     /* 1204847328 */
    uint64_t tensor_storage_bytes;  /* 1193884928 */
    uint32_t tensor_count;          /* 320 */
    int      tied_lm_head;          /* 1 */
    int      has_tokenizer;         /* 1 */
} mmx_model_v06_info;

int mmx_model_v06_open(const mmx_model_v06_params*, void* budget,
                       mmx_model_v06** out, int* err);
void mmx_model_v06_close(mmx_model_v06*);
int mmx_model_v06_info_get(const mmx_model_v06*, mmx_model_v06_info*);
```

Open performs full validator: GGUF/version/data layout; architecture `qwen35`; block count 24; interval 4 → full-attention indices 3,7,11,15,19,23; embedding 2048/F 6144/heads 8/2/head dim 256/RoPE constants/eps/SSM constants; vocab 248320; tensor count/names/schema exactly matching the 320-tensor inventory; formats per layer (Q4_1 only on blocks 0–2 `ffn_down`; Q4_0 elsewhere; F32 norms/scalars/conv; Q6_K `token_embd`); `output.weight` absent (tied); no unknown tensors; tokenizer arrays decodable with valid sizes. Context capacity must be ≥1 and within a safe cap (default 4096; any larger requires explicit caller override and budget admission). Model object owns metadata table, descriptors and optional tokenizer handle; it is immutable after open; inference state lives in sessions.

### 3.2 Tokenizer

```c
typedef struct mmx_tokenizer_v06 mmx_tokenizer_v06;
#define MMX_TOK_PARSE_SPECIAL 1u
#define MMX_TOK_SKIP_SPECIAL  2u

int mmx_tokenizer_v06_encode(const mmx_tokenizer_v06*, const char* utf8, size_t len,
                             int32_t* ids, size_t cap, size_t* n_out, uint32_t flags);
int mmx_tokenizer_v06_decode(const mmx_tokenizer_v06*, const int32_t* ids, size_t n,
                             char* out, size_t cap, size_t* n_out, uint32_t flags);
int mmx_tokenizer_v06_token_text(const mmx_tokenizer_v06*, int32_t id,
                                 const char** data, size_t* len);
uint32_t mmx_tokenizer_v06_vocab_size(const mmx_tokenizer_v06*);
int32_t mmx_tokenizer_v06_eos_id(const mmx_tokenizer_v06*);     /* 248046 */
int32_t mmx_tokenizer_v06_pad_id(const mmx_tokenizer_v06*);     /* 248044 */
```

- Encode supports query mode (`ids==NULL` or `cap` too small → `MMX_E_RANGE` with required count in `n_out`) and bounded append; no unbounded allocations.
- Full streaming detokenizer state for generation can sit in the session (incremental UTF-8 buffer) while this API offers stateless `decode` for complete ID spans.
- Tokenizer is loaded once by `mmx_model_v06_open` (or `mmx_tokenizer_v06_create(path, budget, &err)` separately for unit tests); immutable and shareable read-only.

### 3.3 Session and eval

```c
typedef struct mmx_session_v06 mmx_session_v06;

typedef struct {
    uint32_t prefill_chunk;   /* 1..16, default 16 */
    int32_t* cancel_flag;     /* optional aligned int32 */
    uint32_t flags;           /* reserved, 0 */
} mmx_session_v06_config;

int mmx_session_v06_create(mmx_model_v06*, void* budget,
                           const mmx_session_v06_config*, mmx_session_v06** out, int* err);
void mmx_session_v06_destroy(mmx_session_v06*);
int mmx_session_v06_reset(mmx_session_v06*);   /* zero all 18 rec states + 6 KV caches, length=0 */

typedef struct {
    uint64_t wall_ns;
    uint64_t tokenizer_ns;
    uint64_t io_ns;
    uint64_t io_wait_ns;
    uint64_t compute_ns;
    uint64_t weights_bytes_read;      /* logical bytes streamed by kernels */
    uint64_t tokens_evaluated;        /* new positions in this call */
    uint64_t prefill_chunks;
    uint64_t context_length_after;    /* valid after success */
    uint64_t budget_peak_bytes;       /* managed engine-owned peak */
    uint64_t budget_rejected;
    int32_t  error;
} mmx_session_v06_eval_stats;

int mmx_session_v06_eval(mmx_session_v06*,
                         const int32_t* token_ids, size_t n_tokens,
                         float* logits_out, size_t logits_capacity,
                         mmx_session_v06_eval_stats* stats);
```

**Eval semantics:**
- `n_tokens ≥ 1`, each id in `0..248319`; `length + n_tokens ≤ context_capacity`; if `logits_out != NULL`, `logits_capacity ≥ 248320`. Logits are returned for the **final token position only**; pass `NULL` for intermediate prefill calls.
- Internally splits tokens into chunks of `prefill_chunk` (≤16) and runs all 24 layers per chunk. Only the last token of the entire call computes final RMSNorm + tied LM head; earlier positions still run all blocks.
- **Absolute positions:** positions are `old_length .. old_length+n_tokens-1`; recurrent blocks advance state sequentially across chunks; attention blocks append K/V at those absolute positions and attend causally over `0..pos`.

**Transaction/lifetime design:**
- Session owns: 18 recurrent states `[conv (3×6144 f32), rec (16×128×128 f32)]`; 6 attention K/V caches each `K[capacity,2,256] f32` + `V[capacity,2,256] f32`; double-buffered hidden `[2, P,2048] f32`; per-block working activation buffers; logits `[248320] f32`; tokenizer pointer (read-only).
- During `eval`, recurrent state updates go into a **shadow copy of all 18 recurrent states** (`20,201,472 B`, ~19.3 MiB). Attention K/V writes go only to indices `[old_length, old_length+n_tokens)` in each of the 6 caches; the committed prefix `[0, old_length)` is never modified. The KV tail beyond the new length is unspecified/untouched except that old valid prefix stays intact.
- On full success after a final cancellation poll, session commits by swapping recurrent state buffers, setting `length = old_length + n_tokens`, and copying logits to caller if requested. On any error/cancel before that commit, shadow states are discarded, KV writes beyond `old_length` are ignored, `length` stays `old_length`, and caller `logits_out` is left untouched (sentinel verified in tests). Session remains consistent and immediately usable for a retry from the committed prefix.
- No fallible operations after the final cancellation poll/commit point. Cancellation polls occur before any read/write, between layers, within streaming tile loops, between heads/positions in attention, and before final commit; commit is not interruptible.
- `reset` zeroes all states/caches and length; must be called before reusing a session for a new conversation or after context exhaustion. Destruction frees all state and budget reservations; zero leak expected.

### 3.4 Sampler and generation

```c
typedef struct {
    float temperature;      /* <=0 => greedy argmax; >0 softmax temperature */
    uint32_t top_k;         /* 0 => disabled; else keep k highest logits */
    float top_p;            /* 1.0 => disabled; else nucleus threshold */
    uint64_t seed;          /* used for stochastic sampling */
    uint32_t flags;         /* reserved, 0 */
} mmx_sampler_v06_params;

int mmx_sample_v06(const float* logits, size_t vocab,
                   const mmx_sampler_v06_params*, uint64_t* rng_state,
                   int32_t* token_out);

typedef struct {
    const mmx_tokenizer_v06* tokenizer;
    const char* prompt_utf8; size_t prompt_len;  /* OR prompt_ids_utf8 */
    const int32_t* prompt_ids; size_t n_prompt_ids;
    uint32_t max_new_tokens;    /* >=1 */
    uint32_t prefill_chunk;     /* 1..16 */
    int32_t eos_token_id;       /* default 248046 when <0 */
    const int32_t* stop_token_ids; size_t n_stop_ids;
    mmx_sampler_v06_params sampling;
    int32_t* cancel_flag;       /* optional aligned int32 */
} mmx_generate_v06_params;

typedef int (*mmx_token_callback)(void* user, int32_t token_id,
                                  const char* utf8_piece, size_t piece_len);
/* return 0 to continue, non-zero to request stop; callback output is caller-owned */

typedef struct {
    uint64_t wall_ns;
    uint32_t prompt_tokens;
    uint32_t generated_tokens;   /* committed tokens */
    uint32_t context_length;     /* committed length */
    uint32_t finish_reason;      /* EOS, STOP_ID, MAX_NEW, CONTEXT_FULL, CANCELLED, CALLBACK */
    int32_t  error;
} mmx_generate_v06_stats;

int mmx_session_v06_generate(mmx_session_v06*, const mmx_generate_v06_params*,
                             mmx_token_callback cb, void* user,
                             mmx_generate_v06_stats* stats);
```

Generation flow: encode prompt (if given as UTF-8) → `eval` prefill in ≤16-token chunks with `logits_out=NULL` until the last prompt token (last prompt token eval returns logits) → sample next token (greedy default) → callback/detokenizer emit → if EOS/stop/callback stop/max_new/context full, finish → else `eval(session, &token, 1, logits, ...)` and repeat. Each successful eval commits its token step; if a later step fails/cancels, prior committed tokens remain in session state and `stats` reports actual committed count and finish reason; the caller can inspect or reset. Sampling deterministic for greedy and for fixed seed with the specified RNG; tie-breaking = lowest token ID. `top_p`/`top_k` operate on sorted or thresholded logits in finite F32; NaN/Inf logits rejected with an error rather than sampled.

### 3.5 Introspection/telemetry

- Model info returns verified counts/constants (above). Session eval stats aggregate timing, bytes read, tokens, chunks, context length, managed peak and errors; block/layer phase timing can follow v0.5 `phase_ns` arrays. Optional callback/trace API is not required for first full inference.
- CLI exposes JSON stats and supports `MMX_FORCE_SCALAR=1` for scalar parity; logs clearly label measured values vs calculated limits.

## 4. Execution pipeline inside `eval`

1. **Validate** arguments, token range, context capacity, logits buffer, cancellation before any state/IO change. Count `old_length`.
2. **Reserve/initialize** scratch once per eval call: shadow recurrent states (copy of committed states if `old_length > 0`, else zeros), hidden ping-pong buffers for up to `prefill_chunk` positions, logits scratch. Budget accounting covers shadow state + working activations + staging + any kernel workspace + logits; check budget rejection early.
3. **For each chunk of `P ≤ prefill_chunk` tokens:**
   - Validate each token id; decode embedding row from Q6_K `token_embd` into first hidden buffer: 8 blocks × 210 B = 1,680 B per token (no LM-head read here).
   - For layer `i = 0..23`:
     - Recurrent layer (`i not in {3,7,11,15,19,23}`): run layer-general gated DeltaNet + SwiGLU block using that layer's 14 tensor descriptors (schema validated at open), reading/writing its shadow conv/rec state for positions in this chunk. Q4_0/Q4_1 matrix rows streamed via existing batch kernels; F32 small weights loaded once per layer call as in v0.5 (or cached per layer only if budget allows; baseline reload each time like v0.5).
     - Attention layer: run layer-general full-attention + SwiGLU block using that layer's 11 descriptors; use its dedicated K/V cache slice at absolute positions `old_length + chunk_offset + t`; write new K/V rows beyond committed length, attend over `[0, pos]`; never read rows beyond current position.
     - Poll cancellation between layers/heads/positions; on cancel/error abort without commit.
   - Swap hidden ping-pong output; continue next chunk using updated shadow recurrent states and appended KV rows.
   - Only after the final token of the final chunk: final RMSNorm `output_norm.weight` → tied Q6_K LM head GEMV over all 248,320 rows → F32 logits scratch.
4. **Final poll; commit** shadow recurrent states ↔ session states, update `length`, `memcpy` logits to caller if requested, populate stats, release/retain scratch per design.
5. Return `MMX_OK`; errors leave committed state prefix unchanged.

**Weight bytes read per cold decode token (calculated):**

| Component | Bytes |
|---|---:|
| 18 recurrent blocks (3×33,968,768 + 15×33,182,336) | 599,641,344 |
| 6 full-attention blocks (6×29,509,632) | 177,057,792 |
| Tied Q6_K LM head (full `token_embd.weight`) | 417,177,600 |
| Embedding row for the next token (8 Q6_K blocks × 210 B) | 1,680 |
| **Subtotal per decode step** | **1,193,878,416** |
| Final `output_norm.weight` (cached after first read; 8,192 B) | 0..8,192 |
| **Total tensor storage (all 320 tensors)** | **1,193,884,928** |

The 1,193,878,416 B subtotal is 1,680 B less than total tensor storage because total storage counts the full embedding matrix once while a decode step reads one embedding row plus the full tied matrix. Prefill over `P` positions reads each layer and the LM head once for the last position only; the embedding rows add `P × 1,680` B. These are calculated logical bytes, not measured I/O.

## 5. Correctness and independent-oracle strategy

- **Oracle independence:** test-only C++/Python double-precision implementations read GGUF bytes directly and implement formulas independently; they never include engine headers or ggml. Existing v0.5 oracles for recurrent/attention blocks remain unchanged.
- **Q6_K oracle:** direct block decode (`block_q6_K` layout) in double precision; compare scalar and AVX2 Q6_K dot/GEMV/embedding-row outputs elementwise with float/tolerance semantics similar to v0.5 (`abs(got-ref) ≤ atol + rtol*abs(ref)`, explicit tolerances chosen per kernel test and reported).
- **Layer-general coverage:** test recurrent blocks 0/1/2 (Q4_1 down) and at least one of 4/5/6/12/… (Q4_0 down) plus attention blocks 3,7,11,15,19,23 against existing/independent layer oracles by supplying deterministic hidden vectors/states; verify block index and tensor offsets select the right weights.
- **State continuity:** prefill a sequence in chunks of 1, 2, 4, 16 and compare final state, KV prefixes and logits against an unchunked reference where feasible; verify append-only KV prefix is immutable, tail untouched, reset returns zero states, and retry after injected IO/range fault produces identical results to a clean run.
- **End-to-end:** fixed token IDs (bypass tokenizer) for a small fixed prompt and greedy continuation checked against an independent full-graph oracle or precomputed external reference vectors (consulted offline; never linked/called by engine or required at runtime); ensure the same output with AVX2 and `MMX_FORCE_SCALAR=1` within tolerance and deterministic greedy tokens.
- **Failure-path tests:** bad token IDs, zero/oversized tokens, context overflow, `logits_capacity` too small, malformed/missing/extra/unsupported tensor GGUF copies, wrong constants (eps, rope base, block count), tied-head-only check, budget tiny limit, cancel before/during/between layers, callback stop, budget stats leak check.
- **Tokenizer tests:** as listed in `results/v06-tokenizer-analysis.md`.

## 6. Implementation order (with gates)

| Stage | Work | Exit gates |
|---|---|---|
| 0 | This audit: inventory, graphs, tokenizer facts, kernel gaps, memory plan, design | Eight `results/v06-*` artifacts; unchanged v0.5 baseline; JSON validates; no model modification |
| 1 | Native Q6_K: descriptor, scalar/AVX2 row+batch kernels, embedding row decode, tied LM-head GEMV; oracle; model-wide GGUF/tensor validator skeleton | Q6_K synthetic + real-row tests vs independent oracle at scalar+AVX2; all 320 tensor descriptors validated; unsupported formats fail closed; no full-model run needed yet |
| 2 | Layer-general recurrent + attention wrappers; 18-state + 6-KV allocation; final RMSNorm; tied LM head; minimal session eval driven by explicit token IDs | Layer tests for both recurrent variants and all 6 attention layers vs oracles; state reset/continuity/transaction tests; full 24-layer single-token logits vs golden fixture; budget accounting/leak tests |
| 3 | Tokenizer module: array loader, byte map, Qwen3.5 pre-tokenizer Unicode tables, BPE, special tokens, decode; memory ≤16 MiB | All tokenizer round-trip/golden vector tests; malformed-array fail-closed; memory accounting |
| 4 | Sampler (greedy then temperature/top-k/top-p, seeded RNG); `mmx_session_v06_generate`; callback/stop/EOS/context/cancel paths; CLI | Determinism tests; end-to-end prompt→text on fixed inputs; failure-path transaction tests; ASan/UBSan clean; Release/scalar/scalar-force parity |
| 5 | Serialized benchmarking/memory validation on real model under safe harness: prefill chunks, decode at contexts 128/512/1024/4096, cold-ish vs warm, Q6_K microbench; docs/report | Recorded measurements with memory caps/swap off; no OOM; scalar/AVX2 tests pass; all gates from `v06-stage0-final-report.md` documented |

## 7. Key risks carried by the design

- **Q6_K is both new and the largest single tensor** (417 MB, tied head): implementation risk in correctness and performance; mitigated by independent oracle, synthetic edge blocks, real-row tests, and scalar fallback.
- **Memory ceiling:** engine working/state is calculated at ~137 MiB at N=4096/P=16 plus ~19.3 MiB shadow recurrent states (~156 MiB) before process overhead; with the 1.205 GB file cached, total is ~1.27 GiB. The host showed only ~1.56 GiB `MemAvailable` during v0.5 measurements, so full-page-cache residency is not guaranteed and cold streaming degrades to a ~37 s/token HDD arithmetic lower bound at 32.3 MB/s. Tests must enforce caps/swap off and measure, not assume.
- **Tokenizer equivalence** depends on complete Unicode property tables and exact `qwen35` split rules; golden vectors must be locked before acceptance.
- **Golden full-model logits:** Stage 0 has not executed full-model inference; an independent golden fixture for a fixed prompt is required in Stage 2 before declaring correctness. llama.cpp may be consulted only offline as an independent reference, never called or linked by engine/tests at runtime.
- **Context capacity:** default/test cap 4096; metadata 262,144 is infeasible (6 GiB KV). Larger contexts require explicit future work (KV compression is out of scope).
