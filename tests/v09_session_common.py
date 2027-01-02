#!/usr/bin/env python3
"""Shared ctypes bindings/helpers for Stage 2B2 hot/cold session tests and
benchmarks. Layered on v08_common.V08Harness; expected values are computed in
Python or via independent resident caches, never from engine internals."""
import ctypes as c
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    EvalStats, F32P, MMX_E_BUDGET, MMX_E_CANCELLED, MMX_E_INVALID,
    MMX_E_IO, MMX_E_RANGE, MMX_E_STATE, MMX_OK, VOCAB,
)
from v08_common import KVConfig, KIND_INT8, V08Harness  # noqa: E402
from v09_common import (  # noqa: E402
    ColdBlockDesc, ColdStoreConfig, ColdStoreInfo, IoFault, IO_FAULT_OP_PREAD,
    IO_FAULT_OP_PWRITE, IO_FAULT_MODE_ERROR, IO_FAULT_MODE_SHORT,
    IO_FAULT_MODE_SHORT_SET_CANCEL, MMX_E_BUSY, MMX_E_UNSUPPORTED,
    STORE_HEADER_BYTES, ctypes_bytes,
)

MMX_COLD_STORE_MAX_BLOCKS = 1048576
IO_FAULT_OP_FTRUNCATE = 3


class V09Config(c.Structure):
    _fields_ = [
        ('prefill_chunk', c.c_uint32),
        ('cancel_flag', c.POINTER(c.c_int32)),
        ('kv', KVConfig),
        ('hot_capacity', c.c_uint64),
        ('block_tokens', c.c_uint32),
        ('evict_tokens', c.c_uint32),
        ('cold_max_blocks', c.c_uint64),
        ('cold_path', c.c_char_p),
        ('flags', c.c_uint32),
    ]


V09_INFO_U64 = [
    'hot_capacity', 'cold_max_blocks', 'context_capacity', 'logical_length',
    'cold_tokens', 'hot_tokens', 'poisoned', 'savepoint_active',
    'eval_tx_active', 'demotions', 'demoted_tokens', 'evals_committed',
    'hot_attention_calls', 'demotion_failures', 'savepoint_abort_failures',
    'undo_records_max', 'undo_bytes_current', 'undo_bytes_peak',
    'undo_bytes_last_eval', 'coordinator_meta_bytes',
    'cold_store_meta_bytes', 'cold_store_scratch_bytes', 'cold_file_bytes',
    'cold_committed_blocks', 'cold_pending_blocks', 'cold_generation',
    'cold_committed_token_end', 'cold_record_bytes', 'cold_marker_bytes',
    'cold_bytes_written', 'cold_bytes_read', 'cold_bytes_truncated',
    'cold_write_calls', 'cold_read_calls', 'cold_savepoint_aborts',
    'cold_resets', 'cold_checksum_ns', 'cold_io_ns',
    'cold_attention_meta_bytes', 'cold_attention_scratch_bytes',
    'decode_calls', 'chunk_decode_calls', 'cold_blocks_read',
    'cold_attention_bytes_read', 'cold_attention_ns',
    'cold_attention_checksum_ns', 'cold_attention_io_ns',
    'cold_attention_read_io_ns', 'cold_attention_last_blocks',
    'cold_attention_last_positions', 'cold_tokens_processed',
    'hot_tokens_processed', 'hot_data_bytes', 'hot_metadata_bytes',
    'hot_scratch_bytes', 'hot_attention_ns', 'hot_append_count',
]


class V09Info(c.Structure):
    _fields_ = [
        ('prefill_chunk', c.c_uint32), ('block_tokens', c.c_uint32),
        ('evict_tokens', c.c_uint32), ('flags', c.c_uint32),
        ('max_positions', c.c_uint32), ('poison_error', c.c_int32),
    ] + [(n, c.c_uint64) for n in V09_INFO_U64]


class ColdAttentionInfoV2(c.Structure):
    _fields_ = [(n, c.c_uint64) for n in (
        'metadata_bytes', 'scratch_bytes', 'block_buffer_bytes',
        'state_bytes', 'output_bytes', 'block_tokens', 'decode_calls',
        'blocks_read', 'block_read_calls', 'cold_tokens_processed',
        'hot_tokens_processed', 'bytes_read', 'read_io_ns', 'checksum_ns',
        'store_io_ns', 'attention_ns', 'last_decode_ns', 'last_blocks',
        'last_cold_tokens', 'last_hot_tokens', 'max_positions',
        'chunk_decode_calls', 'last_positions')]


class ExtStats(c.Structure):
    _fields_ = [(n, c.c_uint64) for n in (
        'committed_token_end', 'file_bytes', 'committed_record_bytes',
        'marker_bytes_committed', 'bytes_written', 'bytes_read',
        'bytes_truncated', 'checksum_ns', 'io_ns', 'write_calls',
        'read_calls', 'generation', 'savepoint_aborts', 'reset_count',
        'meta_bytes', 'scratch_bytes')] + [(n, c.c_uint32) for n in (
        'committed_blocks', 'pending_blocks', 'max_blocks', 'block_tokens',
        'tx_active', 'savepoint_active')]


def align64(x):
    return (x + 63) & ~63


def mk_kv_int8(kind=KIND_INT8, flags=0):
    return KVConfig(kind=kind, flags=flags, int4_group=0, reserved=0,
                    recent_window=0, sinks=0, codec_path=None)


class V09Harness(V08Harness):
    def __init__(self, *paths):
        super().__init__(*paths)
        L = self.lib
        L.mmx_session_v09_create.argtypes = [
            c.c_void_p, c.c_void_p, c.POINTER(V09Config),
            c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
        L.mmx_session_v09_create.restype = c.c_int
        L.mmx_session_v09_inspect.argtypes = [
            c.c_void_p, c.POINTER(V09Info)]
        L.mmx_session_v09_inspect.restype = c.c_int
        L.mmx_test_session_v09_hot_cache.argtypes = [c.c_void_p]
        L.mmx_test_session_v09_hot_cache.restype = c.c_void_p
        L.mmx_cold_store_create.argtypes = [
            c.c_char_p, c.c_void_p, c.POINTER(ColdStoreConfig),
            c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
        L.mmx_cold_store_create.restype = c.c_int
        L.mmx_cold_store_open.argtypes = [
            c.c_char_p, c.c_void_p, c.c_uint32,
            c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
        L.mmx_cold_store_open.restype = c.c_int
        L.mmx_cold_store_close.argtypes = [c.c_void_p]
        L.mmx_cold_store_close.restype = c.c_int
        L.mmx_cold_store_inspect.argtypes = [
            c.c_void_p, c.POINTER(ColdStoreInfo)]
        L.mmx_cold_store_inspect.restype = c.c_int
        L.mmx_cold_store_count_blocks.argtypes = [
            c.c_void_p, c.c_uint32, c.POINTER(c.c_uint32)]
        L.mmx_cold_store_count_blocks.restype = c.c_int
        L.mmx_cold_store_enumerate_blocks.argtypes = [
            c.c_void_p, c.c_uint32, c.POINTER(ColdBlockDesc),
            c.c_uint32, c.POINTER(c.c_uint32), c.POINTER(c.c_int32)]
        L.mmx_cold_store_enumerate_blocks.restype = c.c_int
        L.mmx_cold_store_fault_set.argtypes = [c.POINTER(IoFault)]
        L.mmx_cold_store_fault_set.restype = c.c_int
        L.mmx_cold_store_reset_fault_set.argtypes = [c.c_int32]
        L.mmx_cold_store_reset_fault_set.restype = c.c_int
        L.mmx_cold_attention_create_ex.argtypes = [
            c.c_void_p, c.c_uint32, c.c_uint32, c.POINTER(c.c_void_p),
            c.POINTER(c.c_int)]
        L.mmx_cold_attention_create_ex.restype = c.c_int
        L.mmx_cold_attention_destroy.argtypes = [c.c_void_p]
        L.mmx_cold_attention_destroy.restype = None
        L.mmx_cold_attention_decode.argtypes = [
            c.c_void_p, c.c_void_p, c.c_uint32, c.c_uint64, c.c_void_p,
            c.c_void_p, c.c_uint64, c.c_void_p, c.c_void_p, c.c_void_p,
            c.POINTER(c.c_int32)]
        L.mmx_cold_attention_decode.restype = c.c_int
        L.mmx_cold_attention_decode_chunk.argtypes = [
            c.c_void_p, c.c_void_p, c.c_uint32, c.c_uint64, c.c_void_p,
            c.c_void_p, c.c_uint64, c.c_void_p, c.c_void_p, c.c_uint32,
            c.c_void_p, c.POINTER(c.c_int32)]
        L.mmx_cold_attention_decode_chunk.restype = c.c_int
        L.mmx_cold_attention_inspect_v2.argtypes = [
            c.c_void_p, c.POINTER(ColdAttentionInfoV2)]
        L.mmx_cold_attention_inspect_v2.restype = c.c_int
        L.mmx_cold_store_read_block.argtypes = [
            c.c_void_p, c.c_uint32, c.c_uint64, c.c_uint32,
            c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t,
            c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t]
        L.mmx_cold_store_read_block.restype = c.c_int
        L.mmx_kv_cache_append.argtypes = [
            c.c_void_p, c.c_uint64, c.c_uint64, c.c_void_p,
            c.c_void_p, c.POINTER(c.c_int32)]
        L.mmx_kv_cache_append.restype = c.c_int
        L.mmx_kv_cache_attention.argtypes = [
            c.c_void_p, c.c_uint32, c.c_void_p, c.c_uint64, c.c_void_p,
            c.c_void_p, c.c_uint64, c.c_void_p, c.POINTER(c.c_int32)]
        L.mmx_kv_cache_attention.restype = c.c_int
        L.mmx_kv_cache_reset.argtypes = [c.c_void_p]
        L.mmx_kv_cache_reset.restype = c.c_int
        L.mmx_cold_store_begin_tx.argtypes = [c.c_void_p]
        L.mmx_cold_store_begin_tx.restype = c.c_int
        L.mmx_cold_store_commit_tx.argtypes = [c.c_void_p]
        L.mmx_cold_store_commit_tx.restype = c.c_int
        L.mmx_cold_store_rollback_tx.argtypes = [c.c_void_p]
        L.mmx_cold_store_rollback_tx.restype = c.c_int
        L.mmx_cold_store_append_block.argtypes = [
            c.c_void_p, c.c_uint32, c.c_uint64, c.c_uint32,
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.POINTER(c.c_int32)]
        L.mmx_cold_store_append_block.restype = c.c_int
        self._keep = []

    # ---- v0.9 session ------------------------------------------------
    def create_session_v09(self, model, budget, cold_path,
                           prefill_chunk=16, hot_capacity=512,
                           block_tokens=64, evict_tokens=256,
                           cold_max_blocks=0, kind=KIND_INT8, kv_flags=0,
                           flags=0, cancel=None):
        cfg = V09Config(
            prefill_chunk=prefill_chunk,
            cancel_flag=(c.cast(cancel, c.POINTER(c.c_int32))
                         if cancel is not None else None),
            kv=mk_kv_int8(kind, kv_flags),
            hot_capacity=hot_capacity,
            block_tokens=block_tokens,
            evict_tokens=evict_tokens,
            cold_max_blocks=cold_max_blocks,
            cold_path=os.fsencode(str(cold_path)) if cold_path is not None else None,
            flags=flags)
        sess = c.c_void_p()
        err = c.c_int(-999)
        rc = self.lib.mmx_session_v09_create(model, budget, c.byref(cfg),
                                             c.byref(sess), c.byref(err))
        return rc, sess, err.value

    def info_v09(self, session):
        st = V09Info()
        rc = self.lib.mmx_session_v09_inspect(session, c.byref(st))
        return rc, st

    def session_hot_cache(self, session):
        p = self.lib.mmx_test_session_v09_hot_cache(session)
        return c.c_void_p(p) if p else None

    # ---- cold store public ops on same lib ---------------------------
    def cold_open(self, budget, path, max_blocks=0):
        s = c.c_void_p()
        err = c.c_int(-999)
        rc = self.lib.mmx_cold_store_open(
            os.fsencode(str(path)), budget, max_blocks, c.byref(s),
            c.byref(err))
        return rc, s, err.value

    def cold_close(self, store):
        return self.lib.mmx_cold_store_close(store)

    def cold_inspect(self, store):
        st = ColdStoreInfo()
        rc = self.lib.mmx_cold_store_inspect(store, c.byref(st))
        assert rc == MMX_OK
        return st

    def cold_count_blocks(self, store, layer=0xFFFFFFFF):
        n = c.c_uint32(0xDEADBEEF)
        rc = self.lib.mmx_cold_store_count_blocks(store, layer, c.byref(n))
        return rc, n.value

    def cold_enumerate(self, store, layer=0xFFFFFFFF):
        rc, req = self.cold_count_blocks(store, layer)
        if rc != MMX_OK:
            return rc, req, []
        buf = (ColdBlockDesc * max(req, 1))()
        n = c.c_uint32(0xDEADBEEF)
        rc = self.lib.mmx_cold_store_enumerate_blocks(
            store, layer, buf, req, c.byref(n), None)
        descs = []
        if rc == MMX_OK:
            descs = [dict(start_token=buf[i].start_token,
                          record_offset=buf[i].record_offset,
                          record_length=buf[i].record_length,
                          record_id=buf[i].record_id,
                          checksum=buf[i].checksum,
                          token_count=buf[i].token_count,
                          layer=buf[i].layer)
                     for i in range(min(n.value, req))]
        return rc, n.value, descs

    def cold_read(self, store, layer, start, count):
        kc = (c.c_int8 * (count * 512))()
        vc = (c.c_int8 * (count * 512))()
        ks = (c.c_float * (count * 2))()
        vs = (c.c_float * (count * 2))()
        rc = self.lib.mmx_cold_store_read_block(
            store, layer, start, count,
            c.cast(kc, c.c_void_p), count * 512,
            c.cast(vc, c.c_void_p), count * 512,
            c.cast(ks, c.c_void_p), count * 8,
            c.cast(vs, c.c_void_p), count * 8)
        return rc, ctypes_bytes(kc), ctypes_bytes(vc), ctypes_bytes(ks), ctypes_bytes(vs)

    def fault_set(self, cfg=None):
        if cfg is None:
            return self.lib.mmx_cold_store_fault_set(None)
        return self.lib.mmx_cold_store_fault_set(c.byref(cfg))

    def reset_fault_set(self, countdown):
        return self.lib.mmx_cold_store_reset_fault_set(countdown)

    # ---- synthetic cache helpers -------------------------------------
    def kv_append(self, cache, past, n_positions, k_layers, v_layers,
                  cancel=None):
        kp = (c.c_void_p * 6)(*[c.cast(a, c.c_void_p) for a in k_layers])
        vp = (c.c_void_p * 6)(*[c.cast(a, c.c_void_p) for a in v_layers])
        cp = (c.cast(cancel, c.POINTER(c.c_int32))
              if cancel is not None else None)
        return self.lib.mmx_kv_cache_append(cache, past, n_positions, kp, vp,
                                            cp)

    def kv_attention(self, cache, layer, q_rope, past, local_k, local_v,
                     n_positions, out, cancel=None):
        cp = (c.cast(cancel, c.POINTER(c.c_int32))
              if cancel is not None else None)
        return self.lib.mmx_kv_cache_attention(
            cache, layer, c.cast(q_rope, c.c_void_p), past,
            c.cast(local_k, c.c_void_p), c.cast(local_v, c.c_void_p),
            n_positions, c.cast(out, c.c_void_p), cp)

    def cold_begin(self, store):
        return self.lib.mmx_cold_store_begin_tx(store)

    def cold_commit(self, store):
        return self.lib.mmx_cold_store_commit_tx(store)

    def cold_rollback(self, store):
        return self.lib.mmx_cold_store_rollback_tx(store)

    def cold_append(self, store, layer, start, count, kc, vc, ks, vs,
                    cancel=None):
        return self.lib.mmx_cold_store_append_block(
            store, layer, start, count, c.cast(kc, c.c_void_p),
            c.cast(vc, c.c_void_p), c.cast(ks, c.c_void_p),
            c.cast(vs, c.c_void_p),
            c.cast(cancel, c.POINTER(c.c_int32)) if cancel is not None else None)

    def cold_stat(self, store):
        st = ExtStats()
        rc = self._shim.L.mmx_test_cold_ext_stats(store, c.byref(st))
        return rc, st


class InternalShim:
    def __init__(self, helper_path):
        self.L = c.CDLL(str(helper_path))
        L = self.L
        L.mmx_test_cold_savepoint_begin.argtypes = [c.c_void_p]
        L.mmx_test_cold_savepoint_begin.restype = c.c_int
        L.mmx_test_cold_savepoint_commit.argtypes = [c.c_void_p]
        L.mmx_test_cold_savepoint_commit.restype = c.c_int
        L.mmx_test_cold_savepoint_abort.argtypes = [c.c_void_p]
        L.mmx_test_cold_savepoint_abort.restype = c.c_int
        L.mmx_test_cold_savepoint_active.argtypes = [c.c_void_p]
        L.mmx_test_cold_savepoint_active.restype = c.c_int
        L.mmx_test_cold_reset_empty.argtypes = [c.c_void_p]
        L.mmx_test_cold_reset_empty.restype = c.c_int
        L.mmx_test_cold_ext_stats.argtypes = [c.c_void_p, c.POINTER(ExtStats)]
        L.mmx_test_cold_ext_stats.restype = c.c_int
        L.mmx_test_crc64.argtypes = [c.c_void_p, c.c_uint64]
        L.mmx_test_crc64.restype = c.c_uint64
        L.mmx_test_hc_create.argtypes = [
            c.c_void_p, c.c_uint64, c.c_uint64, c.c_uint32, c.c_uint32,
            c.c_uint32, c.c_uint32, c.c_char_p, c.POINTER(c.c_void_p)]
        L.mmx_test_hc_create.restype = c.c_int
        L.mmx_test_hc_destroy.argtypes = [c.c_void_p]
        L.mmx_test_hc_destroy.restype = None
        L.mmx_test_hc_hot.argtypes = [c.c_void_p]
        L.mmx_test_hc_hot.restype = c.c_void_p
        L.mmx_test_hc_store.argtypes = [c.c_void_p]
        L.mmx_test_hc_store.restype = c.c_void_p
        L.mmx_test_hc_info.argtypes = [
            c.c_void_p, c.c_uint64, c.c_int32, c.POINTER(V09Info)]
        L.mmx_test_hc_info.restype = c.c_int
        L.mmx_test_hc_begin.argtypes = [c.c_void_p, c.c_uint64]
        L.mmx_test_hc_begin.restype = c.c_int
        L.mmx_test_hc_commit.argtypes = [c.c_void_p]
        L.mmx_test_hc_commit.restype = c.c_int
        L.mmx_test_hc_abort.argtypes = [c.c_void_p]
        L.mmx_test_hc_abort.restype = c.c_int
        L.mmx_test_hc_tx_active.argtypes = [c.c_void_p]
        L.mmx_test_hc_tx_active.restype = c.c_int
        L.mmx_test_hc_attention.argtypes = [
            c.c_void_p, c.c_uint32, c.c_void_p, c.c_uint64, c.c_void_p,
            c.c_void_p, c.c_uint32, c.c_void_p, c.POINTER(c.c_int32)]
        L.mmx_test_hc_attention.restype = c.c_int
        L.mmx_test_hc_append.argtypes = [
            c.c_void_p, c.c_uint64, c.c_uint64, c.c_void_p, c.c_void_p,
            c.POINTER(c.c_int32)]
        L.mmx_test_hc_append.restype = c.c_int
        L.mmx_test_hc_reset.argtypes = [c.c_void_p]
        L.mmx_test_hc_reset.restype = c.c_int
        L.mmx_test_hc_cold_tokens.argtypes = [c.c_void_p]
        L.mmx_test_hc_cold_tokens.restype = c.c_uint64
        L.mmx_test_hc_max_undo_records.argtypes = [c.c_void_p]
        L.mmx_test_hc_max_undo_records.restype = c.c_uint64
        L.mmx_test_hc_undo_peak.argtypes = [c.c_void_p]
        L.mmx_test_hc_undo_peak.restype = c.c_uint64
        L.mmx_test_hot_dump_rows.argtypes = [
            c.c_void_p, c.c_uint32, c.c_uint64, c.c_uint64,
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p]
        L.mmx_test_hot_dump_rows.restype = c.c_int

    def ext_stats(self, store):
        st = ExtStats()
        rc = self.L.mmx_test_cold_ext_stats(store, c.byref(st))
        return rc, st

    def hc_append(self, hc, chunk_start, n_positions, k_layers, v_layers,
                  cancel=None):
        kp = (c.c_void_p * 6)(*[c.cast(a, c.c_void_p) for a in k_layers])
        vp = (c.c_void_p * 6)(*[c.cast(a, c.c_void_p) for a in v_layers])
        cp = (c.cast(cancel, c.POINTER(c.c_int32))
              if cancel is not None else None)
        return self.L.mmx_test_hc_append(hc, chunk_start, n_positions, kp,
                                         vp, cp)

    def hc_attention(self, hc, layer, q_rope, global_past, local_k, local_v,
                     n_positions, out, cancel=None):
        cp = (c.cast(cancel, c.POINTER(c.c_int32))
              if cancel is not None else None)
        return self.L.mmx_test_hc_attention(
            hc, layer, c.cast(q_rope, c.c_void_p), global_past,
            c.cast(local_k, c.c_void_p), c.cast(local_v, c.c_void_p),
            n_positions, c.cast(out, c.c_void_p), cp)

    def dump_rows(self, hot, layer, start, count):
        kc = (c.c_int8 * (count * 512))()
        vc = (c.c_int8 * (count * 512))()
        ks = (c.c_float * (count * 2))()
        vs = (c.c_float * (count * 2))()
        rc = self.L.mmx_test_hot_dump_rows(
            hot, layer, start, count, c.cast(kc, c.c_void_p),
            c.cast(vc, c.c_void_p), c.cast(ks, c.c_void_p),
            c.cast(vs, c.c_void_p))
        return rc, ctypes_bytes(kc), ctypes_bytes(vc), ctypes_bytes(ks), ctypes_bytes(vs)
