# MicroMaxxer v0.9 Stage 2A — Native Synchronous INT8 Cold-Block KV Storage

**Date:** 2027-01-01
**Repository:** `/home/aakaa/Projects/micromaxxer-v0.1`
**Baseline commit:** `15558117aa7467ecd9c929ddf9829ce4f1175dd0` (HEAD preserved)
**Status:** Stage 2A implemented and validated; all changes and results remain
**uncommitted**. Stage 2B was **not** started.
**Scope:** Stage 1 preflight injection of a real codec encoder error, native
synchronous INT8 cold-block KV storage primitive, deterministic fault tests,
memory accounting, block-size and I/O measurements, and Stage 2B integration
recommendation. No cold-block attention integration, eviction, prefetch,
scheduler, weight residency, or online attention change was made.

---

## 1. Result summary

- Stage 1 preflight gap is closed: deterministic injection of a real
  `encode_token` failure (`MMX_E_IO`, distinct from cancellation) proves the
  repaired shared transaction leaves earlier appends visible, rolls back
  exactly, preserves budget state, and matches a clean reference afterward.
- New Stage 2A storage primitive: `include/mmx_kv_cold_store.h` and
  `src/kv_cold_store.cpp`, built into `mmx-tensor` and registered as the 19th
  CTest entry (`v09-cold-store-correctness`).
- Reuses the v0.8 per-head symmetric INT8 representation and `[layer][pos]`
  layout without a new quantization scheme. Payload is
  1,040 bytes/token/layer (1,024 INT8 code bytes + 16 float32 scale bytes).
- Versioned portable little-endian on-disk format with explicit fields, CRC-64
  checksums, append-only records, and atomic commit-marker publication.
- All required deterministic fault/corruption/transaction/reopen/budget cases
  pass under Release AVX2, forced scalar, ASan+UBSan, and TSan on the storage
  suite (6/6 each) and the v0.8/Stage 1 KV synthetic suite (10/10 each).
- Memory accounting, block-size tradeoffs, and warm vs best-effort
  post-`fadvise` I/O are measured and separated below. Cold-block attention is
  unmeasured by design because Stage 2B is out of scope.
- **Recommendation:** the primitive is **safe enough to use as the storage
  layer for bounded Stage 2B cold-block attention integration**, with the
  limits in §13 (no crash/power-loss durability claim, synchronous read cost,
  no RAM-savings claim without measured eviction, and full-descriptor marker
  write amplification for many small commits).

---

## 2. Stage 1 preflight — deterministic real codec encoder error

**Files changed/touched:** `include/mmx_fault_v09.h`,
`src/kv_codec_runtime.cpp`, `tests/test_kv_cache_v08.py`.

- `mmx_kv_codec_inject_encode_error(int32_t countdown)` is a one-shot atomic
  test-only hook. `countdown < 0` disables it; `countdown N` allows `N`
  successful `encode_token` calls and returns `MMX_E_IO` on the next call
  before encoding. It is never enabled by default.
- Added `KVBackendTests.test_shared_transaction_injected_encoder_error_atomicity`:
  1. commit prefix 7, snapshot full 6-layer attention output and budget tuple;
  2. begin tx, valid append A of 2 tokens (visible, snapshot taken);
  3. arm `countdown=1`, append B of 3 tokens: first token encodes, next fails
     with `MMX_E_IO` (`!= MMX_E_CANCELLED`); length stays 9 and full attention
     output equals append-A snapshot before rollback;
  4. rollback returns exact prefix length 7 and prefix attention snapshot;
     repeated rollback/commit return `MMX_E_STATE`; budget tuple is unchanged;
  5. next valid tx of 5 tokens matches an independent clean reference cache
     within `1e-7`;
  6. an injected error outside a transaction also leaves state usable and the
     following append matches the reference.

**Measured:** 1/1 passed in Release AVX2 (`0.553 s`, cgroup peak `52.3 MB`) —
log `results/v09-stage2a-preflight-encoder-fault-release.log`. Also included in
the 10-test suites below under Release, forced scalar, ASan+UBSan, and TSan.

---

## 3. Existing v0.8 INT8 layout inspection and reuse

Inspected `src/kv_cache.cpp` / `src/kv_cache_internal.hpp` before designing
records. Actual resident INT8 layout (unchanged):

| Array | Type | Indexing / stride | Bytes per token across 6 layers |
|---|---|---|---|
| `kq8` | `int8_t` | `[layer][pos][512]` | `6 * 512 = 3072` |
| `vq8` | `int8_t` | `[layer][pos][512]` | `6 * 512 = 3072` |
| `kscale` | `float` | `[layer][pos][2]` (2 heads) | `6 * 2 * 4 = 48` |
| `vscale` | `float` | `[layer][pos][2]` | `6 * 2 * 4 = 48` |
| **Total** | | | **6240 bytes/token** |

A single layer block `[start, start+count)` is therefore a contiguous slice of
`kq8/Vq8` (`count*512` bytes each) and `kscale/vscale` (`count*2` floats each),
totaling `count * 1040` bytes. The Stage 2A record payload is exactly that
existing encoding (no new quantization). The test helper
`tests/helper_int8_v09.cpp` dumps these arrays from a real v0.8 INT8 cache; the
storage test appends them and compares committed readback and reopened readback
byte-for-byte (codes, scales) plus identity/positions.

---

## 4. Architecture and portable on-disk format

Single file, explicit fixed-width little-endian fields, no raw C++ structs:

```
[0, 4096)      4096-byte superblock (magic "MMXCOLD1", version, backend,
               quantization, geometry, block_tokens, CRC-64)
[4096, EOF)    append-only stream of:
               - data record: 144-byte header + K codes + V codes
                 + K scales + V scales, CRC-64 over header(zeroed checksum)+payload
               - commit marker: 64-byte header + N * 64-byte descriptor
                 snapshot, CRC-64 over header(zeroed checksum)+descriptors
```

### 4.1 Superblock (4096 B)

| Offset | Size | Field | Value/meaning |
|---:|---:|---|---|
| 0 | 8 | magic | `MMXCOLD1` |
| 8 | 4 | format_version | `1` (unsupported version → `MMX_E_UNSUPPORTED`) |
| 12 | 4 | header_bytes | `4096` |
| 16 | 4 | backend | `1` = INT8 |
| 20 | 4 | quantization | `1` = per-head symmetric INT8 |
| 24 | 4 | layers | `6` |
| 28 | 4 | heads | `2` |
| 32 | 4 | head_dim | `256` |
| 36 | 4 | width (K/V dim) | `512` |
| 40 | 4 | block_tokens | configured max tokens per record (`1..256`) |
| 44 | 4 | scales_per_token | `4` (2 K heads + 2 V heads) |
| 48 | 4 | scale_encoding | `1` = float32 little-endian |
| 52 | 4 | flags | `0` |
| 56 | 8 | reserved | `0` |
| 64 | 8 | checksum | CRC-64/XZ over bytes `[0,4096)` with this field zeroed |
| 72 | 4024 | padding | zero |

### 4.2 Data record header (144 B) + payload

| Offset | Size | Field | Meaning |
|---:|---:|---|---|
| 0 | 8 | magic | `MMXREC01` |
| 8 | 4 | header_bytes | `144` |
| 12 | 4 | format_version | `1` |
| 16 | 4 | kind | `1` = block |
| 20 | 4 | layer | `0..5` |
| 24 | 4 | backend | `1` = INT8 |
| 28 | 4 | quantization | `1` = per-head symmetric INT8 |
| 32 | 8 | start_token | first token position in layer |
| 40 | 8 | token_count | `1..block_tokens` |
| 48 | 4 | k_dim | `512` |
| 52 | 4 | v_dim | `512` |
| 56 | 4 | heads | `2` |
| 60 | 4 | head_dim | `256` |
| 64 | 4 | scales_per_token | `4` |
| 68 | 4 | scale_encoding | `1` = f32 LE |
| 72 | 8 | k_codes_bytes | `count * 512` |
| 80 | 8 | v_codes_bytes | `count * 512` |
| 88 | 8 | k_scales_bytes | `count * 8` |
| 96 | 8 | v_scales_bytes | `count * 8` |
| 104 | 8 | payload_bytes | `count * 1040` |
| 112 | 8 | record_id | 1-based monotonic record identity |
| 120 | 8 | record_length | `144 + payload_bytes` |
| 128 | 8 | checksum | CRC-64/XZ over header with checksum zeroed + payload |
| 136 | 8 | reserved | `0` |
| 144 | `count*512` | K INT8 codes | `[token][512]` raw `int8_t` |
| ... | `count*512` | V INT8 codes | `[token][512]` raw `int8_t` |
| ... | `count*8` | K scales | `[token][head 0, head 1]` f32 LE |
| ... | `count*8` | V scales | `[token][head 0, head 1]` f32 LE |

### 4.3 Commit marker header (64 B) + descriptor snapshot

| Offset | Size | Field | Meaning |
|---:|---:|---|---|
| 0 | 8 | magic | `MMXCMT01` |
| 8 | 4 | header_bytes | `64` |
| 12 | 4 | format_version | `1` |
| 16 | 8 | generation | 1-based commit generation |
| 24 | 8 | committed_token_end | max `start_token + token_count` over committed blocks |
| 32 | 4 | descriptor_count | total committed blocks in snapshot |
| 36 | 4 | descriptor_bytes | `64` |
| 40 | 8 | descriptors_bytes | `descriptor_count * 64` |
| 48 | 8 | prev_marker_offset | previous marker file offset (`0` first) |
| 56 | 8 | checksum | CRC-64/XZ over header(zeroed)+descriptor snapshot bytes |

Each 64-byte descriptor: `record_offset u64`, `record_length u64`,
`record_id u64`, `payload_bytes u64`, `checksum u64`, `start_token u64`,
`token_count u32`, `layer u32`, `reserved u64=0`.

CRC-64 is CRC-64/XZ (reflected polynomial `0xC96C5795D7870F42`, init
`~0`, xorout `~0`), independently reimplemented in the Python test helper to
validate on-disk bytes.

### 4.4 Block-size choice

All four candidate sizes `16/32/64/128` tokens are supported by the format
(`block_tokens` stored in the superblock, `1..256`). Measurements in §10:
128 tokens minimizes wire overhead (0.156%) and maximizes throughput
(257.8 MiB/s read / 238.2 MiB/s write) but requires 141,504 B scratch and
445 µs median block read; 64 tokens gives 74,944 B scratch, 0.312% overhead,
254.9 MiB/s post-fadvise read, 237.7 MiB/s write; 16 tokens uses only
25,024 B scratch but costs 1.235% wire overhead, 193.2 MiB/s write, and
1,536 blocks/descriptors per layer set. The default is therefore **64 tokens**
(balanced scratch/latency/overhead); 32 is the tighter-scratch option, 128 the
throughput/overhead option. This is a measured recommendation, not a fixed
format requirement.

---

## 5. API proposal and implementation

Public header: `include/mmx_kv_cold_store.h` (opaque `mmx_cold_store`,
`mmx_cold_store_config`, `mmx_cold_store_info`). Implementation:
`src/kv_cold_store.cpp` (1,210 lines; synchronous POSIX `pread`/`pwrite` only;
no `O_DIRECT`, no `mmap`, no async/`io_uring`, no worker threads, no CUDA/Metal
or NVMe path).

| Function | Contract / errors |
|---|---|
| `mmx_cold_store_create(path, budget, cfg, out, err)` | Explicit non-empty `path` only; `O_CREAT|O_EXCL`, exclusive `flock(LOCK_EX|LOCK_NB)`; writes superblock; existing path → `STATE`; invalid config → `INVALID`/`RANGE`; budget failure → `BUDGET`, unlinks newly created file; never writes any model directory. |
| `mmx_cold_store_open(path, budget, max_blocks, out, err)` | Opens existing explicit path, exclusive lock (second handle/process → `BUSY`), validates superblock (bad magic/CRC/dims → `INVALID`; bad version → `UNSUPPORTED`), scans backward for latest valid commit marker, loads/validates descriptor snapshot (identity order, layer, bounds, non-overlap, `committed_token_end`), reconstructs committed state; failed open releases budget. |
| `mmx_cold_store_close(store)` | Releases fd/lock, buffers, budget holds; active uncommitted tx is discarded in memory, committed data untouched. Null → `INVALID`. |
| `mmx_cold_store_begin_tx(store)` | Requires no active tx; resets pending descriptors; `STATE` if nested/active. |
| `mmx_cold_store_rollback_tx(store)` | Requires active tx; drops pending descriptors, restores in-memory metadata/budget state, never truncates committed data or unreachable bytes; `STATE` if inactive. |
| `mmx_cold_store_append_block(store, layer, start_token, token_count, k_codes, v_codes, k_scales, v_scales, cancel)` | Active tx only. Validates layer/dims/count/overflow/cancel, descriptor capacity, overlap against committed and pending blocks (same layer overlap → `STATE`). Serializes explicit LE record into fixed scratch buffer, CRC-64, synchronous `pwrite` with short-I/O/EINTR loops and cancel polling; queues tentative descriptor only after full write. On failure no descriptor is queued; partial bytes are unreachable and `append_off` advances past the attempted record (append-only); returns `IO`/`CANCELLED`/`RANGE`/`STATE`/`INVALID`. |
| `mmx_cold_store_commit_tx(store)` | Active tx only. If no pending, clears tx and returns OK. Otherwise writes marker header + full descriptor snapshot in batched synchronous `pwrite`s. Only after all marker bytes are written does it copy pending → committed, advance generation/committed_token_end/last_marker_offset/tx_active. On failure committed state and budget are unchanged; pending remains active for retry or rollback; partial marker bytes are unreachable. No `fsync` is issued. |
| `mmx_cold_store_read_block(store, layer, start, count, k_codes, k_codes_bytes, v_codes, v_codes_bytes, k_scales, k_scales_bytes, v_scales, v_scales_bytes)` | Searches committed descriptors only (pending invisible); requires exact descriptor match and exact output byte sizes; reads record synchronously into fixed scratch, validates magic/version/kind/layer/backend/quant/dims/start/count/record_id/length/header CRC vs descriptor CRC; copies decoded arrays; mismatch/checksum/dimension → `INVALID`; missing/uncommitted → `STATE`; read error/short → `IO`. Output buffers untouched on failure. |
| `mmx_cold_store_inspect(store, &info)` | Returns committed token end, file bytes, scratch/metadata/committed-record bytes, generation, bytes written/read, checksum/io ns, write/read calls, format/geometry/block_tokens, committed/pending blocks, tx_active. |

Error constants reuse v0.6/v0.8 public codes (`INVALID=-1`, `RANGE=-2`,
`BUDGET=-3`, `IO=-4`, `CANCELLED=-6`, `UNSUPPORTED=-9`, `BUSY=-11`,
`STATE=-12`). Public ABI is C-callable; tests load via ctypes.

**Scratch and budget accounting:** one fixed `io_buf` of
`align64(144 + block_tokens*1040)` bytes (max record size) plus one fixed
`aux_buf` of `align64(8192)` bytes for marker scans; both charged to budget
category `kCache` (2). Metadata is `align64(sizeof(mmx_cold_store)) +
2 * align64(max_blocks * 64)` bytes (committed + pending descriptor arrays),
charged to `kSchedulerMetadata` (3). No operation loads the whole cold cache;
scratch and metadata stay constant while committed file bytes grow (verified in
`test_bounded_scratch_metadata_and_block_sizes`).

---

## 6. Minimal diff / changed files

| File | Status | Purpose |
|---|---|---|
| `include/mmx_fault_v09.h` | new (Stage 2A) | Encoder fault hook + I/O fault hook ABI |
| `include/mmx_kv_cold_store.h` | new | Stage 2A cold-store public header |
| `src/kv_cold_store.cpp` | new | Portable format, synchronous I/O, transactions, budget, faults |
| `src/kv_codec_runtime.cpp` | modified | Stage 1 two-phase append fix (already present) + atomic encoder error injection |
| `src/kv_cache.cpp` | modified | Stage 1 defensive begin/rollback error propagation (already present) |
| `tests/test_kv_cache_v08.py` | modified | Stage 1 regression + Stage 2A preflight encoder-error test; no change to INT8 attention math/tolerances |
| `tests/v09_common.py` | new | ctypes bindings, CRC-64/XZ, block fixtures, budget helpers |
| `tests/test_cold_store_v09.py` | new | 6-test deterministic storage/fault/transaction/budget/format suite |
| `tests/helper_int8_v09.cpp` | new | Test-only dump of actual v0.8 INT8 arrays for byte-exact comparison |
| `scripts/bench_cold_store_v09.py` | new | Block-size/memory/IO benchmark |
| `CMakeLists.txt` | modified | Adds `src/kv_cold_store.cpp`, `mmx-int8-dump-v09` test helper, 19th CTest entry `v09-cold-store-correctness` |

No model file was modified, copied, or downloaded. No existing benchmark
artifact or Stage 1 log/report was overwritten.

---

## 7. Deterministic test coverage

Test suite `tests/test_cold_store_v09.py` (6 tests; 6/6 pass in all four
builds). Required cases mapped:

| Required case | Test / exact scenario | Evidence class |
|---|---|---|
| Invalid header | Bad superblock magic; file truncated below 4096; bad marker magic/descriptor byte | Measured |
| Unsupported version | Version field 2 → `MMX_E_UNSUPPORTED` | Measured |
| Invalid layer ID | Marker descriptor layer 99 → `INVALID`; read/append layer 6 → `INVALID` | Measured |
| Wrong dimensions | Superblock width/head_dim mutated with valid recomputed CRC; record `k_dim` mutated with valid rec+marker CRC → read `INVALID` | Measured |
| Integer overflow | `max_blocks=0xFFFFFFFF`, `start_token=2^64-1`, config edge values; append/read reject `RANGE`/`INVALID`; no overflow passed to syscall | Measured |
| Truncated file | Superblock below 4096 → `INVALID`; external `truncate()` after open → read `IO`, other committed data intact | Measured |
| Corrupt checksum | Superblock CRC, marker header CRC, marker descriptor byte, payload byte read CRC, record dimensions; superblock/marker detection at open, payload/dim detection at read with other blocks still readable | Measured |
| Short read/write | `SHORT` fault on `pwrite` loops to completion; `SHORT` on `pread` loops to completion; `SHORT_THEN_ERROR` on read/write fails atomically | Measured |
| EINTR | `EINTR` repeat on `pwrite` (append) and `pread` (read) retried to success | Measured |
| Read/write failure | `ERROR` pwrite append leaves no pending descriptor; `ERROR` read returns `IO` and leaves caller output buffers byte-identical to sentinels | Measured |
| Cancel before append | Cancel flag pre-set → `CANCELLED`, zero bytes written, no descriptor | Measured |
| Cancel during append | `SHORT_SET_CANCEL` partial write sets flag → `CANCELLED`, 64 partial bytes written, no descriptor, rollback/next tx works | Measured |
| Commit after success | Generation 1 published, pending 0, all committed blocks read back byte-for-byte | Measured |
| Rollback after partial append | Tentative partial bytes/writes followed by rollback; committed records and budget restored, no truncation, repeated rollback/commit `STATE` | Measured |
| Reopen committed store | Close/reopen reconstructs descriptors, generation/token end/file bytes, byte-exact reads | Measured |
| Reopen with unreachable tentative records | Close mid-transaction / after failed marker write; reopen scans to previous valid marker, ignores torn/partial trailing marker and records, committed-only reads | Measured |
| MemoryBudget restoration after failure/close | Budget tuple unchanged after encoder error, append/commit failures; failed create/open restores reservations; close returns total_current to 0; descriptor overflow and budget-limit failures tested | Measured |
| Ordering / non-overlap ranges | Same-layer overlapping append (committed or pending) → `STATE`; adjacent non-overlapping ranges accepted; loader rejects non-increasing `record_id` or overlap | Measured |
| Byte-for-byte vs in-memory INT8 | Real v0.8 INT8 cache capacity 48 filled, each layer/16-token block dumped via helper, appended, committed, read back and reopened; K/V codes and scales byte-identical; identity/positions verified | Measured |
| Exclusive writer ownership | Second `open` on same path in same and separate fd context → `BUSY`; `create` on existing path → `STATE` | Measured |
| Bounded scratch/metadata | 16 commits growing file; scratch/metadata/budget remain constant; partial last block accepted and exact | Measured |
| File format fields/layout | Test independently parses superblock, every record header/payload CRC, marker header/descriptor snapshot, alignment/contiguity/layer-major fixture order and verifies on-disk offsets/fields | Measured |
| Crash/power-loss durability | Not simulated; see §11 | Unverified (explicitly out of scope) |

Additional observed edge behavior (measured): failed commit marker write moves
`append_off` past the attempted marker; retry succeeds and writes a later valid
marker, leaving a gap of unreachable bytes that reopen ignores; failed partial
append leaves unreachable bytes that reopen ignores; open/marker scan rejects
hard-corrupt (full-length bad-CRC) markers rather than silently falling back.

---

## 8. Transaction atomicity results

- **Two-phase visibility:** pending records are stored on disk but only in the
  in-memory `pending[]` array; `read_block` searches `committed[]` only.
  Before commit, a pending block read returns `STATE` while earlier committed
  blocks remain readable (measured).
- **Commit:** marker header + descriptor snapshot are written synchronously;
  only after all marker writes return OK does the store publish pending
  descriptors, increment generation, and clear `tx_active` (measured; normal
  commits and retry-after-failure).
- **Rollback:** drops pending descriptors, clears `tx_active`, leaves file
  size and committed records untouched, restores budget tuple exactly
  (measured).
- **Failed transaction:** injected I/O failures leave committed state, budget,
  and generation unchanged; pending transaction remains active for retry or
  rollback; retry commit publishes cleanly; rollback after failed commit then
  reopen sees previous committed generation only (measured).
- **Reopen recovery:** backward marker scan from EOF tolerates trailing
  unreachable records/torn marker bytes; loads latest valid snapshot; checks
  descriptor identity/order/overlap/dimensions/range and
  `committed_token_end` (measured). A full-length marker with corrupt checksum
  is reported as corruption (`INVALID`) rather than silently ignored
  (measured).
- **Preflight Stage 1 behavior:** real codec encoder error during a later
  transaction append preserves earlier append visibility, rolls back exactly,
  restores budget, and matches a clean reference (measured, §2).

---

## 9. Memory accounting report

All values from `results/v09-stage2a-benchmarks-final.json`
(3 repeated safe runs per block size, 6 layers × 4096 tokens/layer dataset,
1 GiB memory budget, safe-run cgroup limit 768 MiB).

### 9.1 Resident INT8 cache accounting (same capacity)

| Metric | Value | Class |
|---|---:|---|
| Capacity per layer | 4096 tokens | Measured config |
| `bytes_per_token` inspect | 6240 B | Measured |
| Resident INT8 `data_bytes` | 25,559,040 B (24.38 MiB) | Measured (allocated/accounted; equal to 6×4096×6240) |
| Resident `metadata_bytes` / `scratch_bytes` | 672 B / 16,384 B | Measured |
| Resident `persistent_bytes` | 25,559,712 B | Measured |
| Budget categories after create | `attentionKv=25,559,040`, `metadata=672`, `cache scratch=16,384` | Measured |

### 9.2 Storage accounting per block size (median over 3 runs)

| block_tokens | Cold file bytes | `committed_record_bytes` | Wire overhead bytes / % of file | Scratch bytes | Metadata bytes | Budget current = peak after write | Budget limit |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 25,882,688 | 25,780,224 | 319,552 / 1.2346% | 25,024 | 262,400 | 287,424 | 1,073,741,824 |
| 32 | 25,722,944 | 25,669,632 | 159,808 / 0.6213% | 41,664 | 262,400 | 304,064 | 1,073,741,824 |
| 64 | 25,643,072 | 25,614,336 | 79,936 / 0.3117% | 74,944 | 262,400 | 337,344 | 1,073,741,824 |
| 128 | 25,603,136 | 25,586,688 | 40,000 / 0.1562% | 141,504 | 262,400 | 403,904 | 1,073,741,824 |

Payload total is constant 25,559,040 B (6 layers × 4096 tokens × 1040 B).
Wire overhead = record headers (`144 B/block`) + marker header (`64 B`) +
descriptor snapshot (`64 B/block`); file also includes fixed 4096 B superblock.
Budget final current after closing all stores = 0; final peak = 403,904 B
(max block size); rejected reservations = 0. Metadata is constant because
descriptor capacity `max_blocks=2048` is fixed at open/create and arrays are
accounted in full; scratch is constant for a chosen `block_tokens` and
independent of committed context size.

### 9.3 System memory snapshots (measured separately)

| Metric | Value | Note |
|---|---:|---|
| Benchmark process RSS at start / after write / end | 19,464 KiB / 20,272–21,156 KiB / 21,160 KiB | Python + store scratch/metadata; does not include untouched resident cache |
| Benchmark process VmHWM | 44,480 KiB | Includes temporary Python arrays/setup |
| Safe-run cgroup memory after write | ~35.9–36.5 MB | Includes ~25.6 MB tmpfs page cache from the cold file |
| Safe-run cgroup memory peak | 36,462,592 B (~36.5 MB) | cgroup limit 768 MiB, swap current 0 B |
| Host `MemAvailable` start → end | 1,277,860 KiB → 1,246,600 KiB | ~30.5 MB drop; host also has other activity/cache |
| Host memory PSI at end | `some avg10=0.00`; `full avg10=0.00` | No measured pressure; 4 GB host |
| Host `Dirty` at end | 700 KiB | No fsync in primitive; benchmark files unlinked |

**Interpretation:** cold file bytes are on disk/tmpfs and accounted in cgroup
page cache (~25.6 MB), not in process RSS (~20–21 MB). The storage primitive's
own process/budget cost is bounded (scratch + metadata, ~287–404 KB in this
benchmark) independent of context length. The resident INT8 accounting shows
25.56 MB for the same 4096-token-per-layer capacity, but Stage 2A does **not**
perform eviction or measure freeing resident cache during attention, so this
report makes **no claim** that disk storage equals RAM savings in a running
model; that will require measured Stage 2B integration and system memory
measurement.

---

## 10. Block-size and I/O measurements

Environment: Linux 6.18.71-2-lts x86_64, Intel Core i5-5200U (4 logical CPUs),
4 GB RAM, `/tmp` is **tmpfs** (measured with `df`). Benchmark files under
`/tmp` were removed after each run. All results are Release AVX2; per-block
latency/timing from synchronous `pread`/`pwrite` wrapped by the API; 3 repeated
safe runs per block size; values below are medians over runs. Because `/tmp` is
tmpfs, "post-fadvise" is a best-effort cache-drop attempt (benchmark-only
`fsync` + `POSIX_FADV_DONTNEED` on a separate fd after reopen), and the observed
difference from warm is within noise. **Raw HDD cold-cache performance is
unverified**; these numbers must not be generalized to real disk cold reads.

| block_tokens | blocks | Append median / p95 (µs) | Commit full tx (ms) | Reopen (ms) | Write total (ms) | Write throughput (MiB/s) | Post-fadvise read median / p95 (µs) | Post-fadvise read throughput (MiB/s) | Warm read median / p95 (µs) | Warm read throughput (MiB/s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1536 | 73.8 / 111.7 | 0.391 | 2.043 | 127.8 | 193.2 | 69.5 / 105.0 | 204.4 | 68.8 / 104.4 | 208.9 |
| 32 | 768 | 129.2 / 189.5 | 0.202 | 0.689 | 109.7 | 223.5 | 121.3 / 183.4 | 239.2 | 121.2 / 171.0 | 239.5 |
| 64 | 384 | 241.6 / 379.7 | 0.108 | 0.343 | 102.8 | 237.7 | 228.7 / 321.7 | 254.9 | 231.1 / 368.6 | 245.7 |
| 128 | 192 | 474.0 / 869.0 | 0.061 | 0.208 | 102.5 | 238.2 | 445.2 / 801.8 | 257.8 | 445.1 / 775.4 | 258.5 |

Additional measured overheads (median over runs):

| block_tokens | Checksum fraction of block-read wall time (post-fadvise / warm) | Wire overhead % | Scratch B | Notes |
|---:|---:|---:|---:|---|
| 16 | 68.7% / 68.9% | 1.235% | 25,024 | 8× more blocks/syscalls/descriptors than 128; lowest scratch |
| 32 | 78.8% / 78.7% | 0.621% | 41,664 | balanced small-block option |
| 64 | 83.6% / 82.7% | 0.312% | 74,944 | default recommendation |
| 128 | 85.1% / 85.3% | 0.156% | 141,504 | highest throughput, largest scratch/latency |

Observations (measured unless noted): write/read throughput rises from ~193/210
MiB/s at 16 tokens to ~238/258 MiB/s at 128 as per-record overhead and syscalls
amortize; per-block latency scales roughly linearly with payload bytes
(16→128 = 8× bytes, ~6.4× read latency). Bytewise CRC-64 validation is the
dominant share of block-read wall time on tmpfs (69–85%), so optimizing CRC
(slicing-by-8) would be an **inferred** opportunity; real-disk I/O cost is
**unverified**. These are storage-only measurements, not tokens/sec and not
attention latency.

---

## 11. Atomicity, crash recovery, and durability boundaries

- **In-process atomicity: measured, yes.** Uncommitted records are invisible
  to committed reads; rollback removes tentative descriptors and budget state
  without truncating committed data; commit publishes only after the full
  marker write returns; failed commit/append leaves prior committed state and
  budget intact, allowing retry/rollback. Tested with deterministic I/O faults
  (short, EINTR, error, short-then-error, mid-write cancel) and reopen tests.
- **Process-crash recovery: partially supported by design, deterministic
  partial-write behavior measured, real process-kill/power-loss unverified.**
  Record payloads are written before the marker that references them; open
  scans backwards for the latest complete valid marker, ignoring incomplete
  trailing bytes/tentatives. Tested: closing mid-tx/failed marker write and
  reopening recovers previous committed generation; full-length corrupt marker
  or checksum is rejected as `INVALID`. No actual SIGKILL/power-loss
  filesystem test was performed; filesystem metadata ordering and torn-sector
  behavior are unverified.
- **Power-loss durability: not claimed.** The primitive issues no
  `fsync`/`fdatasync`; commit succeeds when the synchronous `pwrite` calls
  return. For strict power-loss durability, a caller would need to flush data
  records before publishing the marker, flush the marker after publishing, and
  flush the parent directory after create; Stage 2A deliberately omits this
  and does not claim it. `fsync` is **not required for in-process atomicity or
  same-kernel reopen**, but **is required for strict crash/power-loss
  durability**; this boundary is explicit.
- **I/O rules:** only synchronous `pread`/`pwrite`; offsets/lengths bounded
  against `off_t` max and overflow before each syscall; short reads/writes
  loop; `EINTR` retried; exclusive `flock` rejects a second writer/open.

---

## 12. Test matrix and results

All commands were run through `scripts/v06-safe-run.sh` with cgroup memory
caps; logs preserved under `results/`.

| Test target | Build/variant | Result | Test process time | Service runtime / cgroup peak | Log |
|---|---|---:|---:|---:|---|
| Preflight encoder-error test (1 test) | Release AVX2 | 1/1 passed | 0.553 s | 3.046 s / 52.3 M | `v09-stage2a-preflight-encoder-fault-release.log` |
| `test_cold_store_v09.py` (6 tests) | Release AVX2 | 6/6 passed | 0.987 s | 1.156 s / 29.0 M | `v09-stage2a-cold-store-release.log` |
| `test_cold_store_v09.py` (6 tests) | Forced scalar `MMX_FORCE_SCALAR=1` | 6/6 passed | 0.962 s | 2.391 s / 35.5 M | `v09-stage2a-cold-store-scalar.log` |
| `test_cold_store_v09.py` (6 tests) | ASan+UBSan | 6/6 passed, zero diagnostics | 1.347 s | 1.743 s / 105.2 M | `v09-stage2a-cold-store-asan-ubsan.log` |
| `test_cold_store_v09.py` (6 tests) | TSan | 6/6 passed, zero diagnostics | 1.452 s | 1.785 s / 91.7 M | `v09-stage2a-cold-store-tsan.log` |
| `test_kv_cache_v08.py` (10 tests incl. v0.8 INT8, Stage 1 regression + preflight) | Release AVX2 | 10/10 passed | 3.219 s | 3.478 s / 51.8 M | `v09-stage2a-kv-v08-synth-release.log` |
| `test_kv_cache_v08.py` (10 tests) | Forced scalar | 10/10 passed | 3.175 s | 3.365 s / 51.3 M | `v09-stage2a-kv-v08-synth-scalar.log` |
| `test_kv_cache_v08.py` (10 tests) | ASan+UBSan | 10/10 passed, zero diagnostics | 6.458 s | 6.838 s / 397.3 M | `v09-stage2a-kv-v08-synth-asan-ubsan.log` |
| `test_kv_cache_v08.py` (10 tests) | TSan | 10/10 passed, zero diagnostics | 18.853 s | 20.635 s / 166.1 M | `v09-stage2a-kv-v08-synth-tsan.log` |
| Microbenchmark (12 store runs) | Release AVX2 | completed | — | 5.386 s / 34.7 M | `v09-stage2a-benchmark-final.log` + `v09-stage2a-benchmarks-final.json` |

Forced scalar uses `MMX_FORCE_SCALAR=1` inside the safe-run wrapped command;
sanitizer builds use inner `LD_PRELOAD` for libasan/libtsan as in Stage 1. No
skipped/aborted tests; no ASan/UBSan/TSan diagnostics.

### 12.0 Exact commands and exit codes

All commands run from `/home/aakaa/Projects/micromaxxer-v0.1`; all exited
code `0`; logs include safe-run safety gate and systemd cgroup result lines.

1. `MMX_TEST_MEMORY_MAX=512M bash -c 'timeout 300 scripts/v06-safe-run.sh python3 tests/test_kv_cache_v08.py /tmp/mmx-v09-build/libmmx-tensor.so KVBackendTests.test_shared_transaction_injected_encoder_error_atomicity'` (preflight)
2. `MMX_TEST_MEMORY_MAX=512M bash -c 'timeout 300 scripts/v06-safe-run.sh python3 tests/test_cold_store_v09.py /tmp/mmx-v09-build/libmmx-tensor.so /tmp/mmx-v09-build/libmmx-int8-dump-v09.so'` (cold Release)
3. `MMX_TEST_MEMORY_MAX=1024M bash -c 'timeout 300 scripts/v06-safe-run.sh bash -c "MMX_FORCE_SCALAR=1 python3 tests/test_cold_store_v09.py /tmp/mmx-v09-build/libmmx-tensor.so /tmp/mmx-v09-build/libmmx-int8-dump-v09.so"'` (cold scalar)
4. `MMX_TEST_MEMORY_MAX=512M bash -c 'timeout 300 scripts/v06-safe-run.sh bash -c "LD_PRELOAD=$(gcc -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=1 python3 tests/test_cold_store_v09.py /tmp/mmx-v09-asan/libmmx-tensor.so /tmp/mmx-v09-asan/libmmx-int8-dump-v09.so"'` (cold ASan+UBSan)
5. `MMX_TEST_MEMORY_MAX=1024M bash -c 'timeout 300 scripts/v06-safe-run.sh bash -c "LD_PRELOAD=$(gcc -print-file-name=libtsan.so) TSAN_OPTIONS=halt_on_error=1 python3 tests/test_cold_store_v09.py /tmp/mmx-v09-tsan/libmmx-tensor.so /tmp/mmx-v09-tsan/libmmx-int8-dump-v09.so"'` (cold TSan)
6. `MMX_TEST_MEMORY_MAX=512M bash -c 'timeout 300 scripts/v06-safe-run.sh python3 tests/test_kv_cache_v08.py /tmp/mmx-v09-build/libmmx-tensor.so'` (KV/v0.8/Stage 1 Release)
7. `MMX_TEST_MEMORY_MAX=512M bash -c 'timeout 300 scripts/v06-safe-run.sh bash -c "MMX_FORCE_SCALAR=1 python3 tests/test_kv_cache_v08.py /tmp/mmx-v09-build/libmmx-tensor.so"'` (KV scalar)
8. `MMX_TEST_MEMORY_MAX=512M bash -c 'timeout 300 scripts/v06-safe-run.sh bash -c "LD_PRELOAD=$(gcc -print-file-name=libasan.so) ASAN_OPTIONS=detect_leaks=1 python3 tests/test_kv_cache_v08.py /tmp/mmx-v09-asan/libmmx-tensor.so"'` (KV ASan+UBSan)
9. `MMX_TEST_MEMORY_MAX=1024M bash -c 'timeout 300 scripts/v06-safe-run.sh bash -c "LD_PRELOAD=$(gcc -print-file-name=libtsan.so) TSAN_OPTIONS=halt_on_error=1 python3 tests/test_kv_cache_v08.py /tmp/mmx-v09-tsan/libmmx-tensor.so"'` (KV TSan)
10. `MMX_TEST_MEMORY_MAX=768M bash -c 'timeout 500 scripts/v06-safe-run.sh python3 scripts/bench_cold_store_v09.py /tmp/mmx-v09-build/libmmx-tensor.so results/v09-stage2a-benchmarks-final.json 3'` (benchmark)
11. CTest batches via `/tmp/mmx-v09-stage2a-run-ctest.sh`:
`MMX_TEST_MEMORY_MAX=1280M bash scripts/v06-safe-run.sh bash -c "MMX_V07_TASK1_JSON=/tmp/mmx-v09-stage2a-v07-task1.json ctest --test-dir /tmp/mmx-v09-build -I <start>,<end>,1 --output-on-failure"` for ranges 1–11, 12–13, 14–14, 15–15, 16–19.

### 12.1 Complete CTest suite (19 entries, Release build)

Final Release AVX2 build `/tmp/mmx-v09-build`; 19/19 tests passed, exit code 0
for every batch (`results/v09-stage2a-ctest-driver.log`,
`OVERALL_RC=0`). Host `MemAvailable` remained above the 1 GiB safe-run gate
for every batch; swap disabled.

| Batch | Tests | Result | CTest real time | Service runtime / cgroup peak | Log |
|---|---|---|---:|---:|---|
| 1–11 | v02 through v06 attention-full | 11/11 passed | 156.18 s | 2m36.5s / 444.4 M | `results/v09-stage2a-ctest-1-11.log` |
| 12–13 | v06-session, v07-tokenizer | 2/2 passed | 115.97 s | 1m56.6s / 1.2 G | `results/v09-stage2a-ctest-12-13.log` |
| 14 | v07-generate | 1/1 passed | 85.18 s | 1m26.1s / 1.1 G | `results/v09-stage2a-ctest-14.log` |
| 15 | v07-fullgraph | 1/1 passed | 208.41 s | 3m29.9s / 1.2 G | `results/v09-stage2a-ctest-15.log` |
| 16–19 | v08-kv, v08-session, v08-shared-codec, **v09-cold-store** | 4/4 passed | 164.82 s | 2m46.0s / 1 G | `results/v09-stage2a-ctest-16-19.log` |

Total CTest real time: 730.56 s (12 min 11 s); driver wall time
`15:39:02Z → 15:51:18Z` (736 s including batch overhead). New
`v09-cold-store-correctness` passed in 1.49 s. `MMX_V07_TASK1_JSON` was
redirected to `/tmp/mmx-v09-stage2a-v07-task1.json` so historical
`results/v07-task1-verification.json` was not overwritten.

---

## 13. Stage 2B integration recommendation

**Recommendation: yes — the Stage 2A primitive is safe enough to integrate as
a storage layer into real autoregressive attention in Stage 2B, with an
explicit bounded scope; not safe to present as crash-durable or as a proven
RAM-saving tier.**

Rationale and conditions:

1. **Security of state transitions is demonstrated, not assumed.** Two-phase
   in-memory descriptors + commit marker + strict validation + deterministic
   fault tests cover cancellation, short I/O, EINTR, errors, partial writes,
   failed commit/retry/rollback, corrupted headers/checksums/dimensions, and
   reopen with unreachable tentatives. Attention integration in Stage 2B should
   still add block-read correctness tests comparing cold-block attention output
   against the resident INT8 backend and avoid changing INT8 math/tolerances.
2. **Bounded memory is enforced.** Scratch is fixed by `block_tokens` and
   metadata by `max_blocks`; both are charged to `MemoryBudget` and restore on
   close/failure. Stage 2B must keep cold-block reads through this API and
   never load the whole cold cache into RAM.
3. **Performance is bounded and measured only on tmpfs.** Block read latency is
   ~69 µs (16 tokens) to ~445 µs (128 tokens) with bytewise CRC validation
   dominating (69–85%); real HDD cold latency remains **unverified**. Stage 2B
   should select block size deliberately (64 default; 32 for tighter scratch)
   and should not claim tokens/sec improvement until measured end-to-end.
4. **Do not claim RAM savings yet.** Stage 2A proves storage exists and is
   byte-exact; Stage 2B must implement eviction/replacement and measure
   process RSS/cgroup/system memory before claiming disk storage reduces RAM.
5. **Known limitation to watch (inferred from format, not yet benchmarked as
   a workload):** each commit writes a full descriptor snapshot of all
   committed blocks, so many single-block transactions grow marker bytes
   superlinearly in commit count. Benchmarked commits were full-dataset
   transactions. Stage 2B should batch multiple block appends per transaction
   or plan a delta-marker/index optimization if per-block commits become hot.
6. **No crash durability.** Keep Stage 2A explicitly non-durable; if Stage 2B
   or later needs power-loss durability, add `fsync` ordering and crash tests
   rather than assuming current reopen behavior covers it.
7. **Resident-read path compatibility.** Keep block size/config explicit;
   storage path is explicit and separate from the read-only model; single
   exclusive handle per store; no model directory touched.

---

## 14. Explicit stop-condition compliance

- No cold-block attention integration; no Stage 2B changes started.
- No online/streaming softmax, six-layer attention, INT8 quantization math, or
  attention tolerance changes.
- No eviction, prefetch, scheduler, weight residency, or UAIM work.
- No claim that longer context is supported or that storage automatically
  yields RAM savings; system memory was measured and reported separately.
- No model modification/download; no commits, resets, rebases, stashes, or
  sudo/system configuration changes; all disposable test files stayed under
  `/tmp`.
