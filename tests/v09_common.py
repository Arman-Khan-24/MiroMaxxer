#!/usr/bin/env python3
"""Shared ctypes bindings/helpers for MicroMaxxer v0.9 Stage 2A cold-store
tests and measurements. No engine code is used for expected values."""
import ctypes as c
import os
import struct

MMX_OK = 0
MMX_E_INVALID = -1
MMX_E_RANGE = -2
MMX_E_BUDGET = -3
MMX_E_IO = -4
MMX_E_EOF = -5
MMX_E_CANCELLED = -6
MMX_E_UNSUPPORTED = -9
MMX_E_SHORT = -10
MMX_E_BUSY = -11
MMX_E_STATE = -12

F32P = c.POINTER(c.c_float)
U64 = c.c_uint64

STORE_FORMAT_VERSION = 1
STORE_HEADER_BYTES = 4096
STORE_LAYERS = 6
STORE_HEADS = 2
STORE_HEAD_DIM = 256
STORE_WIDTH = 512
STORE_CODES_BYTES_PER_TOKEN = 2 * STORE_WIDTH       # 1024
STORE_SCALES_BYTES_PER_TOKEN = 2 * 2 * 4            # 16
STORE_PAYLOAD_BYTES_PER_TOKEN = (
    STORE_CODES_BYTES_PER_TOKEN + STORE_SCALES_BYTES_PER_TOKEN)  # 1040
STORE_RECORD_HEADER_BYTES = 144
STORE_MARKER_HEADER_BYTES = 64
STORE_DESCRIPTOR_BYTES = 64
STORE_AUX_BYTES = 8192

IO_FAULT_OP_PREAD = 1
IO_FAULT_OP_PWRITE = 2
IO_FAULT_MODE_ERROR = 1
IO_FAULT_MODE_SHORT = 2
IO_FAULT_MODE_EINTR = 3
IO_FAULT_MODE_SHORT_THEN_ERROR = 4
IO_FAULT_MODE_SHORT_SET_CANCEL = 5


class BudgetCfgV04(c.Structure):
    _fields_ = [('total_limit', c.c_uint64),
                ('category_limit', c.c_uint64 * 9)]


class BudgetStatsV04(c.Structure):
    _fields_ = [('current', c.c_uint64 * 9), ('peak', c.c_uint64 * 9),
                ('total_current', c.c_uint64), ('total_peak', c.c_uint64),
                ('total_limit', c.c_uint64), ('rejected_reservations', c.c_uint64)]


class KVInspect(c.Structure):
    _fields_ = [(n, c.c_uint64) for n in (
        'persistent_bytes', 'data_bytes', 'metadata_bytes', 'scratch_bytes',
        'bytes_per_token', 'capacity', 'length', 'quantize_ns',
        'attention_ns', 'encode_ops', 'attention_ops', 'query_count',
        'append_count', 'scratch_peak', 'codec_bytes', 'scratch_used_peak')]


class ColdStoreConfig(c.Structure):
    _fields_ = [('block_tokens', c.c_uint32), ('max_blocks', c.c_uint32),
                ('flags', c.c_uint32), ('reserved', c.c_uint32)]


class ColdStoreInfo(c.Structure):
    _fields_ = [
        ('committed_token_end', c.c_uint64), ('file_bytes', c.c_uint64),
        ('scratch_bytes', c.c_uint64), ('metadata_bytes', c.c_uint64),
        ('committed_record_bytes', c.c_uint64), ('generation', c.c_uint64),
        ('bytes_written', c.c_uint64), ('bytes_read', c.c_uint64),
        ('checksum_ns', c.c_uint64), ('io_ns', c.c_uint64),
        ('write_calls', c.c_uint64), ('read_calls', c.c_uint64),
        ('format_version', c.c_uint32), ('block_tokens', c.c_uint32),
        ('layers', c.c_uint32), ('heads', c.c_uint32),
        ('head_dim', c.c_uint32), ('width', c.c_uint32),
        ('max_blocks', c.c_uint32), ('committed_blocks', c.c_uint32),
        ('pending_blocks', c.c_uint32), ('tx_active', c.c_uint32),
        ('reserved', c.c_uint32), ('reserved2', c.c_uint32),
    ]


class ColdBlockDesc(c.Structure):
    _fields_ = [
        ('start_token', c.c_uint64), ('record_offset', c.c_uint64),
        ('record_length', c.c_uint64), ('record_id', c.c_uint64),
        ('checksum', c.c_uint64), ('token_count', c.c_uint32),
        ('layer', c.c_uint32),
    ]


class ColdAttentionInfo(c.Structure):
    _fields_ = [(n, c.c_uint64) for n in (
        'metadata_bytes', 'scratch_bytes', 'block_buffer_bytes',
        'state_bytes', 'output_bytes', 'block_tokens', 'decode_calls',
        'blocks_read', 'block_read_calls', 'cold_tokens_processed',
        'hot_tokens_processed', 'bytes_read', 'read_io_ns', 'checksum_ns',
        'store_io_ns', 'attention_ns', 'last_decode_ns', 'last_blocks',
        'last_cold_tokens', 'last_hot_tokens')]


class IoFault(c.Structure):
    _fields_ = [
        ('op', c.c_uint32), ('mode', c.c_uint32), ('err_no', c.c_int32),
        ('skip', c.c_uint32), ('repeat', c.c_uint32),
        ('short_bytes', c.c_uint32),
        ('cancel_flag', c.POINTER(c.c_int32)),
    ]


class KVConfig(c.Structure):
    _fields_ = [
        ('kind', c.c_uint32), ('flags', c.c_uint32),
        ('int4_group', c.c_uint32), ('reserved', c.c_uint32),
        ('recent_window', c.c_uint64), ('sinks', c.c_uint64),
        ('codec_path', c.c_char_p),
    ]


def _crc_table():
    poly = 0xC96C5795D7870F42
    table = []
    for i in range(256):
        cval = i
        for _ in range(8):
            cval = (cval >> 1) ^ poly if (cval & 1) else (cval >> 1)
        table.append(cval)
    return table


_CRC_TABLE = _crc_table()
CRC_INIT = 0xFFFFFFFFFFFFFFFF
CRC_XOROUT = 0xFFFFFFFFFFFFFFFF


def crc64_update(state, data):
    for b in bytes(data):
        state = _CRC_TABLE[(state ^ b) & 0xFF] ^ (state >> 8)
    return state


def crc64_final(state):
    return state ^ CRC_XOROUT


def crc64(data):
    return crc64_final(crc64_update(CRC_INIT, data))


def put_u32(buf, off, val):
    struct.pack_into('<I', buf, off, val & 0xFFFFFFFF)


def put_u64(buf, off, val):
    struct.pack_into('<Q', buf, off, val & 0xFFFFFFFFFFFFFFFF)


def get_u32(buf, off):
    return struct.unpack_from('<I', buf, off)[0]


def get_u64(buf, off):
    return struct.unpack_from('<Q', buf, off)[0]


def recompute_superblock_crc(sb):
    assert len(sb) == STORE_HEADER_BYTES
    tmp = bytearray(sb)
    put_u64(tmp, 64, 0)
    crc = crc64(tmp)
    put_u64(tmp, 64, crc)
    return bytes(tmp)


def make_block_codearrays(count, seed=0, layer=0, start=0):
    """Deterministic arbitrary valid encoded INT8 block arrays for fault tests.
    Layout matches v0.8: k/v codes int8 [count][512], k/v scales float32
    [count][2]. Tests that need exact in-memory-backend comparison use the
    real INT8 cache + dump helper instead."""
    import random
    rng = random.Random(seed * 1000003 + layer * 9176 + start)
    kcodes = (c.c_int8 * (count * STORE_WIDTH))()
    vcodes = (c.c_int8 * (count * STORE_WIDTH))()
    for i in range(count * STORE_WIDTH):
        kcodes[i] = rng.randint(-127, 127)
        vcodes[i] = rng.randint(-127, 127)
    ks = (c.c_float * (count * 2))()
    vs = (c.c_float * (count * 2))()
    for i in range(count * 2):
        ks[i] = (rng.randint(1, 10000) / 1000.0) * 0.01
        vs[i] = (rng.randint(1, 10000) / 1000.0) * 0.01
    return kcodes, vcodes, ks, vs


def ctypes_bytes(arr):
    return bytes(memoryview(arr).cast('B'))


class ColdStoreHarness:
    def __init__(self, lib_path):
        self.L = c.CDLL(str(lib_path))
        L = self.L
        L.mmx_budget_v04_create.argtypes = [c.POINTER(BudgetCfgV04)]
        L.mmx_budget_v04_create.restype = c.c_void_p
        L.mmx_budget_destroy.argtypes = [c.c_void_p]
        L.mmx_budget_destroy.restype = None
        L.mmx_budget_v04_get_stats.argtypes = [
            c.c_void_p, c.POINTER(BudgetStatsV04)]
        L.mmx_budget_v04_get_stats.restype = c.c_int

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
        L.mmx_cold_store_begin_tx.argtypes = [c.c_void_p]
        L.mmx_cold_store_begin_tx.restype = c.c_int
        L.mmx_cold_store_rollback_tx.argtypes = [c.c_void_p]
        L.mmx_cold_store_rollback_tx.restype = c.c_int
        L.mmx_cold_store_commit_tx.argtypes = [c.c_void_p]
        L.mmx_cold_store_commit_tx.restype = c.c_int
        L.mmx_cold_store_append_block.argtypes = [
            c.c_void_p, c.c_uint32, c.c_uint64, c.c_uint32,
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p,
            c.POINTER(c.c_int32)]
        L.mmx_cold_store_append_block.restype = c.c_int
        L.mmx_cold_store_read_block.argtypes = [
            c.c_void_p, c.c_uint32, c.c_uint64, c.c_uint32,
            c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t,
            c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t]
        L.mmx_cold_store_read_block.restype = c.c_int
        L.mmx_cold_store_inspect.argtypes = [
            c.c_void_p, c.POINTER(ColdStoreInfo)]
        L.mmx_cold_store_inspect.restype = c.c_int
        L.mmx_cold_store_count_blocks.argtypes = [
            c.c_void_p, c.c_uint32, c.POINTER(c.c_uint32)]
        L.mmx_cold_store_count_blocks.restype = c.c_int
        L.mmx_cold_store_enumerate_blocks.argtypes = [
            c.c_void_p, c.c_uint32, c.POINTER(ColdBlockDesc),
            c.c_uint32, c.POINTER(c.c_uint32),
            c.POINTER(c.c_int32)]
        L.mmx_cold_store_enumerate_blocks.restype = c.c_int
        L.mmx_cold_attention_create.argtypes = [
            c.c_void_p, c.c_uint32, c.POINTER(c.c_void_p),
            c.POINTER(c.c_int)]
        L.mmx_cold_attention_create.restype = c.c_int
        L.mmx_cold_attention_destroy.argtypes = [c.c_void_p]
        L.mmx_cold_attention_destroy.restype = None
        L.mmx_cold_attention_inspect.argtypes = [
            c.c_void_p, c.POINTER(ColdAttentionInfo)]
        L.mmx_cold_attention_inspect.restype = c.c_int
        L.mmx_cold_attention_decode.argtypes = [
            c.c_void_p, c.c_void_p, c.c_uint32, c.c_uint64,
            c.c_void_p, c.c_void_p, c.c_uint64,
            c.c_void_p, c.c_void_p, c.c_void_p,
            c.POINTER(c.c_int32)]
        L.mmx_cold_attention_decode.restype = c.c_int
        L.mmx_kv_cache_attention.argtypes = [
            c.c_void_p, c.c_uint32, c.c_void_p, c.c_uint64,
            c.c_void_p, c.c_void_p, c.c_uint64, c.c_void_p,
            c.POINTER(c.c_int32)]
        L.mmx_kv_cache_attention.restype = c.c_int
        L.mmx_cold_store_fault_set.argtypes = [c.POINTER(IoFault)]
        L.mmx_cold_store_fault_set.restype = c.c_int
        L.mmx_kv_codec_inject_encode_error.argtypes = [c.c_int32]
        L.mmx_kv_codec_inject_encode_error.restype = c.c_int
        L.mmx_kv_cache_create.argtypes = [
            c.c_void_p, c.POINTER(KVConfig), c.c_uint64,
            c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
        L.mmx_kv_cache_create.restype = c.c_int
        L.mmx_kv_cache_destroy.argtypes = [c.c_void_p]
        L.mmx_kv_cache_destroy.restype = None
        L.mmx_kv_cache_append.argtypes = [
            c.c_void_p, c.c_uint64, c.c_uint64,
            c.POINTER(F32P), c.POINTER(F32P), c.POINTER(c.c_int32)]
        L.mmx_kv_cache_append.restype = c.c_int
        L.mmx_kv_cache_inspect.argtypes = [
            c.c_void_p, c.POINTER(KVInspect)]
        L.mmx_kv_cache_inspect.restype = c.c_int

    def budget(self, total=512 << 20, limits=None):
        if limits is None:
            limits = [(128 << 20)] * 9
        cfg = BudgetCfgV04(total, (c.c_uint64 * 9)(*limits))
        h = self.L.mmx_budget_v04_create(c.byref(cfg))
        assert h
        return h

    def stats(self, budget):
        st = BudgetStatsV04()
        assert self.L.mmx_budget_v04_get_stats(budget, c.byref(st)) == MMX_OK
        return st

    def create(self, budget, path, block_tokens=64, max_blocks=64,
               flags=0, reserved=0):
        cfg = ColdStoreConfig(block_tokens, max_blocks, flags, reserved)
        s = c.c_void_p()
        err = c.c_int(-999)
        rc = self.L.mmx_cold_store_create(
            os.fsencode(str(path)), budget, c.byref(cfg), c.byref(s),
            c.byref(err))
        return rc, s, err.value

    def open(self, budget, path, max_blocks=64):
        s = c.c_void_p()
        err = c.c_int(-999)
        rc = self.L.mmx_cold_store_open(
            os.fsencode(str(path)), budget, max_blocks, c.byref(s),
            c.byref(err))
        return rc, s, err.value

    def close(self, store):
        return self.L.mmx_cold_store_close(store if store else None)

    def begin(self, store):
        return self.L.mmx_cold_store_begin_tx(store)

    def rollback(self, store):
        return self.L.mmx_cold_store_rollback_tx(store)

    def commit(self, store):
        return self.L.mmx_cold_store_commit_tx(store)

    def append(self, store, layer, start, count, kcodes, vcodes, ks, vs,
               cancel=None):
        def ptr(a):
            if a is None:
                return None
            return c.cast(a, c.c_void_p) if not isinstance(a, int) else a
        kptr, vptr = ptr(kcodes), ptr(vcodes)
        ksptr, vsptr = ptr(ks), ptr(vs)
        rc = self.L.mmx_cold_store_append_block(
            store, layer, start, count, kptr, vptr, ksptr, vsptr,
            c.byref(cancel) if cancel is not None else None)
        return rc

    def read_into(self, store, layer, start, count, kcodes, vcodes, ks, vs,
                  kc_bytes=None, vc_bytes=None, ks_bytes=None, vs_bytes=None):
        if kc_bytes is None:
            kc_bytes = count * STORE_WIDTH
        if vc_bytes is None:
            vc_bytes = count * STORE_WIDTH
        if ks_bytes is None:
            ks_bytes = count * 2 * 4
        if vs_bytes is None:
            vs_bytes = count * 2 * 4
        return self.L.mmx_cold_store_read_block(
            store, layer, start, count,
            c.cast(kcodes, c.c_void_p), kc_bytes,
            c.cast(vcodes, c.c_void_p), vc_bytes,
            c.cast(ks, c.c_void_p), ks_bytes,
            c.cast(vs, c.c_void_p), vs_bytes)

    def read(self, store, layer, start, count):
        kc = (c.c_int8 * (count * STORE_WIDTH))()
        vc = (c.c_int8 * (count * STORE_WIDTH))()
        ks = (c.c_float * (count * 2))()
        vs = (c.c_float * (count * 2))()
        rc = self.read_into(store, layer, start, count, kc, vc, ks, vs)
        return rc, ctypes_bytes(kc), ctypes_bytes(vc), ctypes_bytes(ks), ctypes_bytes(vs)

    def inspect(self, store):
        st = ColdStoreInfo()
        rc = self.L.mmx_cold_store_inspect(store, c.byref(st))
        assert rc == MMX_OK
        return st

    def fault_set(self, op=None, mode=None, err_no=0, skip=0, repeat=0,
                  short_bytes=0, cancel_flag=None):
        if op is None:
            return self.L.mmx_cold_store_fault_set(None)
        flag_ptr = None
        if cancel_flag is not None:
            flag_ptr = c.cast(c.byref(cancel_flag), c.POINTER(c.c_int32))
        cfg = IoFault(op, mode, err_no, skip, repeat, short_bytes, flag_ptr)
        return self.L.mmx_cold_store_fault_set(c.byref(cfg))

    def kv_create_int8(self, budget, capacity):
        cfg = KVConfig(kind=1, flags=0, int4_group=0, reserved=0,
                       recent_window=0, sinks=0, codec_path=None)
        cache = c.c_void_p()
        err = c.c_int(-999)
        rc = self.L.mmx_kv_cache_create(
            budget, c.byref(cfg), capacity, c.byref(cache), c.byref(err))
        return rc, cache, err.value

    def kv_inspect(self, cache):
        st = KVInspect()
        assert self.L.mmx_kv_cache_inspect(cache, c.byref(st)) == MMX_OK
        return st

    def count_blocks(self, store, layer=0xFFFFFFFF):
        n = c.c_uint32(0xDEADBEEF)
        rc = self.L.mmx_cold_store_count_blocks(store, layer, c.byref(n))
        return rc, n.value

    def enumerate_blocks(self, store, layer=0xFFFFFFFF, capacity=None,
                         out_null=False, cancel=None):
        if out_null:
            n = c.c_uint32(0xDEADBEEF)
            rc = self.L.mmx_cold_store_enumerate_blocks(
                store, layer, None, 0, c.byref(n),
                c.byref(cancel) if cancel is not None else None)
            return rc, n.value, []
        if capacity is None:
            rc, req = self.count_blocks(store, layer)
            if rc != MMX_OK:
                return rc, req, []
            capacity = req
        buf = (ColdBlockDesc * max(capacity, 1))()
        n = c.c_uint32(0xDEADBEEF)
        rc = self.L.mmx_cold_store_enumerate_blocks(
            store, layer, buf, capacity, c.byref(n),
            c.byref(cancel) if cancel is not None else None)
        descs = []
        if rc == MMX_OK:
            descs = [
                dict(start_token=buf[i].start_token,
                     record_offset=buf[i].record_offset,
                     record_length=buf[i].record_length,
                     record_id=buf[i].record_id,
                     checksum=buf[i].checksum,
                     token_count=buf[i].token_count, layer=buf[i].layer)
                for i in range(min(n.value, capacity))
            ]
        return rc, n.value, descs

    def cold_attention_create(self, budget, block_tokens):
        ctx = c.c_void_p()
        err = c.c_int(-999)
        rc = self.L.mmx_cold_attention_create(
            budget, block_tokens, c.byref(ctx), c.byref(err))
        return rc, ctx, err.value

    def cold_attention_destroy(self, ctx):
        self.L.mmx_cold_attention_destroy(ctx)

    def cold_attention_inspect(self, ctx):
        st = ColdAttentionInfo()
        rc = self.L.mmx_cold_attention_inspect(ctx, c.byref(st))
        assert rc == MMX_OK
        return st

    @staticmethod
    def _f32_arr(x, n):
        if x is None or isinstance(x, c.Array):
            return x
        return (c.c_float * n)(*x)

    def cold_attention_decode(self, ctx, store, layer, cold_tokens, q_rope,
                              hot_kv, hot_tokens, local_k, local_v,
                              out=None, cancel=None):
        if out is None:
            out = (c.c_float * 2048)()
        qa = self._f32_arr(q_rope, 2048)
        lka = self._f32_arr(local_k, 512)
        lva = self._f32_arr(local_v, 512)
        rc = self.L.mmx_cold_attention_decode(
            ctx, store if store else None, layer, cold_tokens,
            c.cast(qa, c.c_void_p), hot_kv if hot_kv else None,
            hot_tokens, c.cast(lka, c.c_void_p), c.cast(lva, c.c_void_p),
            c.cast(out, c.c_void_p),
            c.byref(cancel) if cancel is not None else None)
        return rc, out

    def kv_attention(self, cache, layer, q_rope, past, local_k, local_v,
                     n_positions=1, out=None, cancel=None):
        if out is None:
            out = (c.c_float * (n_positions * 2048))()
        qa = self._f32_arr(q_rope, n_positions * 2048)
        lka = self._f32_arr(local_k, n_positions * 512)
        lva = self._f32_arr(local_v, n_positions * 512)
        rc = self.L.mmx_kv_cache_attention(
            cache, layer, c.cast(qa, c.c_void_p), past,
            c.cast(lka, c.c_void_p), c.cast(lva, c.c_void_p),
            n_positions, c.cast(out, c.c_void_p),
            c.byref(cancel) if cancel is not None else None)
        return rc, out

    def kv_destroy(self, cache):
        self.L.mmx_kv_cache_destroy(cache)

    def kv_append(self, cache, past, k_layers, v_layers):
        n = len(k_layers[0]) // STORE_WIDTH
        kptrs = (F32P * STORE_LAYERS)()
        vptrs = (F32P * STORE_LAYERS)()
        keep = []
        for l in range(STORE_LAYERS):
            ka = (c.c_float * (n * STORE_WIDTH))(*k_layers[l])
            va = (c.c_float * (n * STORE_WIDTH))(*v_layers[l])
            keep += [ka, va]
            kptrs[l] = c.cast(ka, F32P)
            vptrs[l] = c.cast(va, F32P)
        return self.L.mmx_kv_cache_append(cache, past, n, kptrs, vptrs, None)


class Int8Dump:
    def __init__(self, lib_path):
        self.L = c.CDLL(str(lib_path))
        self.L.mmx_test_int8_dump_block.argtypes = [
            c.c_void_p, c.c_uint32, c.c_uint64, c.c_uint64,
            c.c_void_p, c.c_void_p, c.c_void_p, c.c_void_p]
        self.L.mmx_test_int8_dump_block.restype = c.c_int

    def dump(self, cache, layer, start, count):
        kc = (c.c_int8 * (count * STORE_WIDTH))()
        vc = (c.c_int8 * (count * STORE_WIDTH))()
        ks = (c.c_float * (count * 2))()
        vs = (c.c_float * (count * 2))()
        rc = self.L.mmx_test_int8_dump_block(
            cache, layer, start, count,
            c.cast(kc, c.c_void_p), c.cast(vc, c.c_void_p),
            c.cast(ks, c.c_void_p), c.cast(vs, c.c_void_p))
        return rc, kc, vc, ks, vs
