#!/usr/bin/env python3
"""MicroMaxxer v0.6 Q6_K native kernel and tensor tests.

Independent double-precision oracle reads packed Q6_K bytes directly (no
engine headers, no ggml). Covers synthetic edge blocks/rows, real selected
rows from the local GGUF (read-only), streamed matvec, embedding lookup,
tied-head projection on a reduced synthetic vocabulary, and fault/cancel/
transactional rollback behavior. Uses no unbounded allocations.
"""
import contextlib
import ctypes as c
import math
import os
from pathlib import Path
import random
import struct
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from mmx_gguf import GGUF  # noqa: E402

REAL_MODEL = Path('/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf')

MMX_OK = 0
MMX_E_INVALID = -1
MMX_E_RANGE = -2
MMX_E_BUDGET = -3
MMX_E_IO = -4
MMX_E_EOF = -5
MMX_E_CANCELLED = -6
MMX_E_THREAD = -8
MMX_E_UNSUPPORTED = -9
MMX_E_SHORT = -10

SENTINEL = 12345.0
Q6K_BLOCK_ELEMS = 256
Q6K_BLOCK_BYTES = 210
Q6K_HEADER_FORMAT = '<128s64s16sH'


class BudgetConfig(c.Structure):
    _fields_ = [('total_limit', c.c_uint64), ('category_limit', c.c_uint64 * 9)]


class BudgetStats(c.Structure):
    _fields_ = [('current', c.c_uint64 * 9), ('peak', c.c_uint64 * 9),
                ('total_current', c.c_uint64), ('total_peak', c.c_uint64),
                ('total_limit', c.c_uint64), ('rejected', c.c_uint64)]


class MatvecParams(c.Structure):
    _fields_ = [('cols', c.c_uint64), ('rows', c.c_uint64),
                ('x', c.POINTER(c.c_float)), ('y', c.POINTER(c.c_float)),
                ('positions', c.c_uint32), ('range_offset', c.c_uint64),
                ('range_length', c.c_uint64), ('tile_size', c.c_uint64),
                ('buffer_count', c.c_uint32), ('workers', c.c_uint32),
                ('cancel_flag', c.POINTER(c.c_int32))]


class EmbedParams(c.Structure):
    _fields_ = [('cols', c.c_uint64), ('rows', c.c_uint64),
                ('tile_size', c.c_uint64), ('buffer_count', c.c_uint32),
                ('reserved', c.c_uint32), ('cancel_flag', c.POINTER(c.c_int32))]


class HeadParams(c.Structure):
    _fields_ = [('cols', c.c_uint64), ('rows', c.c_uint64),
                ('tile_size', c.c_uint64), ('buffer_count', c.c_uint32),
                ('workers', c.c_uint32), ('cancel_flag', c.POINTER(c.c_int32))]


class Q6KStats(c.Structure):
    _fields_ = [(n, c.c_uint64) for n in (
        'wall_ns', 'compute_ns', 'io_wait_ns', 'io_ns', 'backpressure_wait_ns',
        'tiles', 'bytes_read', 'rows_processed', 'tile_size',
        'staging_bytes_peak_sum', 'caller_owned_input_bytes',
        'caller_owned_output_bytes', 'embedding_output_bytes',
        'logits_staging_bytes', 'budget_peak_staging',
        'budget_peak_reader_workspace', 'budget_peak_cache',
        'budget_peak_scheduler_metadata', 'budget_peak_kernel_workspace',
        'budget_peak_activations', 'budget_peak_hidden_io',
        'budget_total_peak_bytes', 'budget_rejected')]
    _fields_ += [(n, c.c_uint32) for n in
                 ('workers', 'buffer_count', 'staging_slots_peak_sum')]
    _fields_ += [('error', c.c_int32)]


U8P = c.POINTER(c.c_uint8)
F32P = c.POINTER(c.c_float)
F64P = c.POINTER(c.c_double)


def half_to_float_exact(h):
    """Python reference half decode matching IEEE binary16 bit semantics."""
    sign = -1.0 if (h & 0x8000) else 1.0
    exp = (h >> 10) & 31
    frac = h & 1023
    if exp == 0:
        val = math.ldexp(frac, -24)
    elif exp == 31:
        val = float('nan') if frac else float('inf')
    else:
        val = math.ldexp(1024 + frac, exp - 25)
    return sign * val


def decode_block_python(block):
    """Direct packed Q6_K reference decoder in double precision."""
    ql = block[:128]
    qh = block[128:192]
    scales = struct.unpack('<16b', block[192:208])
    d = half_to_float_exact(struct.unpack_from('<H', block, 208)[0])
    out = [0.0] * 256
    for half in range(2):
        qlh = ql[half * 64:(half + 1) * 64]
        qhh = qh[half * 32:(half + 1) * 32]
        sch = scales[half * 8:(half + 1) * 8]
        o = half * 128
        for l in range(32):
            is_ = l // 16
            q1 = ((qlh[l] & 0xF) | ((qhh[l] & 3) << 4)) - 32
            q2 = ((qlh[l + 32] & 0xF) | (((qhh[l] >> 2) & 3) << 4)) - 32
            q3 = ((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32
            q4 = ((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32
            out[o + l] = d * sch[is_ + 0] * q1
            out[o + l + 32] = d * sch[is_ + 2] * q2
            out[o + l + 64] = d * sch[is_ + 4] * q3
            out[o + l + 96] = d * sch[is_ + 6] * q4
    return out


def pack_block(ql, qh, scales, d_bits_or_float):
    if isinstance(d_bits_or_float, int):
        d_bytes = struct.pack('<H', d_bits_or_float)
    else:
        d_bytes = struct.pack('<e', d_bits_or_float)
    return struct.pack(Q6K_HEADER_FORMAT, bytes(ql), bytes(qh), bytes(scales), 0)[:208] + d_bytes


def make_block(rng, mode='random', d=0.125):
    if mode == 'zero':
        return pack_block(bytes(128), bytes(64), bytes(16), 0.125)
    if mode == 'zero_d':
        ql = bytes(rng.randrange(256) for _ in range(128))
        qh = bytes(rng.randrange(256) for _ in range(64))
        sc = bytes(rng.randrange(256) for _ in range(16))
        return pack_block(ql, qh, sc, 0.0)
    if mode == 'neg_zero_d':
        ql = bytes(rng.randrange(256) for _ in range(128))
        qh = bytes(rng.randrange(256) for _ in range(64))
        sc = bytes(rng.randrange(256) for _ in range(16))
        return pack_block(ql, qh, sc, -0.0)
    if mode == 'extreme':
        ql = b'\xff' * 128
        qh = b'\xff' * 64
        sc = bytes([127, 128, 127, 128, 0, 1, 255, 2, 127, 128, 3, 254, 64, 192, 127, 128])
        return pack_block(ql, qh, sc, 4.0)
    if mode == 'min_denorm':
        ql = bytes([0x00, 0xFF] * 64)
        qh = bytes([0x00, 0x55, 0xAA, 0xFF] * 16)
        sc = bytes([0, 1, 255, 127, 128, 2, 254, 100,
                    127, 128, 1, 255, 3, 253, 64, 192])
        return pack_block(ql, qh, sc, 1)  # smallest positive half subnormal bits
    if mode == 'mixed':
        ql = bytes((i * 37 + 11) & 0xFF for i in range(128))
        qh = bytes((i * 73 + 5) & 0xFF for i in range(64))
        sc = bytes([127, 255, 0, 1, 128, 126, 2, 254, 64, 192, 10, 246, 33, 223, 100, 156])
        return pack_block(ql, qh, sc, d)
    ql = bytes(rng.randrange(256) for _ in range(128))
    qh = bytes(rng.randrange(256) for _ in range(64))
    sc = bytes(rng.randrange(256) for _ in range(16))
    return pack_block(ql, qh, sc, d)


def make_matrix(cols, rows, seed=1, modes=True):
    """Synthetic row-major Q6_K matrix with varied block modes."""
    rng = random.Random(seed)
    blocks_per_row = cols // 256
    special = ['zero', 'zero_d', 'neg_zero_d', 'extreme', 'min_denorm',
               'mixed']
    d_values = [0.0, 2**-24, -2**-24, 0.125, -0.5, 1.0, 2.0, -1.5, -65504.0]
    out = bytearray()
    for r in range(rows):
        for b in range(blocks_per_row):
            idx = r * blocks_per_row + b
            if modes and idx < len(special):
                blk = make_block(rng, special[idx])
            else:
                d = d_values[idx % len(d_values)]
                if d == 0.0:
                    d = 0.125
                blk = make_block(rng, 'random', d=d)
            assert len(blk) == Q6K_BLOCK_BYTES
            out.extend(blk)
    return bytes(out)


def py_decode_row(row, cols):
    vals = []
    for b in range(cols // 256):
        vals.extend(decode_block_python(row[b * 210:(b + 1) * 210]))
    return vals


def py_row_dot(vals, x):
    products = [w * xi for w, xi in zip(vals, x)]
    return math.fsum(products), math.fsum(abs(p) for p in products)


def assert_decoded_close(tc, actual, expected, label=''):
    tc.assertEqual(len(actual), len(expected))
    for i, (a, b) in enumerate(zip(actual, expected)):
        if b == 0.0:
            if a != 0.0:
                tc.fail(f'{label} element {i}: {a} != 0')
        elif not math.isclose(a, b, rel_tol=2e-6, abs_tol=0.0):
            tc.fail(f'{label} element {i}: {a} vs {b} (rel {abs(a-b)/abs(b):.3e})')


def assert_dot_close(tc, actual, expected, abs_sum, label=''):
    tol = 3e-6 * abs_sum + 2e-6 * abs(expected) + 1e-12
    if not (abs(actual - expected) <= tol):
        tc.fail(f'{label}: dot {actual} vs {expected}, diff {abs(actual-expected):.3e} > tol {tol:.3e}')


def mem_available_kib():
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


class Oracle:
    def __init__(self, path):
        self.lib = c.CDLL(str(path))
        self.lib.oracle_q6k_decode_blocks.argtypes = [U8P, c.c_uint64, F64P, c.c_uint64]
        self.lib.oracle_q6k_decode_blocks.restype = c.c_int
        self.lib.oracle_q6k_decode_row.argtypes = [U8P, c.c_uint64, F64P, c.c_uint64]
        self.lib.oracle_q6k_decode_row.restype = c.c_int
        self.lib.oracle_q6k_row_dot.argtypes = [U8P, c.c_uint64, F32P, F64P]
        self.lib.oracle_q6k_row_dot.restype = c.c_int

    @staticmethod
    def buffer(data):
        return (c.c_uint8 * len(data)).from_buffer_copy(data)

    def decode_blocks(self, raw, n_blocks):
        src = self.buffer(raw)
        out = (c.c_double * (n_blocks * 256))()
        rc = self.lib.oracle_q6k_decode_blocks(src, n_blocks, out, n_blocks * 256)
        assert rc == 0, rc
        return list(out)

    def decode_row(self, row, cols):
        src = self.buffer(row)
        out = (c.c_double * cols)()
        rc = self.lib.oracle_q6k_decode_row(src, cols, out, cols)
        assert rc == 0, rc
        return list(out)

    def row_dot(self, row, cols, x):
        src = self.buffer(row)
        xa = (c.c_float * cols)(*x)
        out = c.c_double(0.0)
        rc = self.lib.oracle_q6k_row_dot(src, cols, xa, c.byref(out))
        assert rc == 0, rc
        return out.value


class Engine:
    def __init__(self, path, oracle_path):
        self.lib = c.CDLL(str(path))
        self.oracle = Oracle(oracle_path)
        L = self.lib
        L.mmx_budget_v04_create.argtypes = [c.POINTER(BudgetConfig)]
        L.mmx_budget_v04_create.restype = c.c_void_p
        L.mmx_budget_destroy.argtypes = [c.c_void_p]
        L.mmx_budget_v04_get_stats.argtypes = [c.c_void_p, c.POINTER(BudgetStats)]
        L.mmx_budget_v04_get_stats.restype = c.c_int
        for name in ('mmx_q6k_avx2_available', 'mmx_q6k_avx2_selected'):
            getattr(L, name).argtypes = []
            getattr(L, name).restype = c.c_int
        L.mmx_q6k_supported.argtypes = [c.c_int]
        L.mmx_q6k_supported.restype = c.c_int
        L.mmx_q6k_layout.argtypes = [c.c_int, c.c_uint64,
                                     c.POINTER(c.c_uint64), c.POINTER(c.c_uint64)]
        L.mmx_q6k_layout.restype = c.c_int
        dec = [U8P, c.c_uint64, F32P, c.c_uint64]
        for base in ('mmx_q6k_decode_blocks_scalar', 'mmx_q6k_decode_blocks_avx2',
                     'mmx_q6k_decode_blocks', 'mmx_q6k_decode_row_scalar',
                     'mmx_q6k_decode_row_avx2', 'mmx_q6k_decode_row'):
            getattr(L, base).argtypes = dec
            getattr(L, base).restype = c.c_int
        dot = [U8P, c.c_uint64, F32P, F32P]
        for base in ('mmx_q6k_row_dot_scalar', 'mmx_q6k_row_dot_avx2', 'mmx_q6k_row_dot'):
            getattr(L, base).argtypes = dot
            getattr(L, base).restype = c.c_int
        L.mmx_q6k_stream_matvec.argtypes = [c.c_char_p, c.c_uint64, c.c_uint64,
                                            c.c_void_p, c.POINTER(MatvecParams),
                                            c.POINTER(Q6KStats)]
        L.mmx_q6k_stream_matvec.restype = c.c_int
        L.mmx_q6k_embed_row.argtypes = [c.c_char_p, c.c_uint64, c.c_uint64,
                                        c.c_void_p, c.POINTER(EmbedParams),
                                        c.c_uint64, F32P, c.POINTER(Q6KStats)]
        L.mmx_q6k_embed_row.restype = c.c_int
        L.mmx_q6k_tied_head.argtypes = [c.c_char_p, c.c_uint64, c.c_uint64,
                                        c.c_void_p, c.POINTER(HeadParams),
                                        F32P, F32P, c.POINTER(Q6KStats)]
        L.mmx_q6k_tied_head.restype = c.c_int
        L.mmx_fault_reset.argtypes = []
        L.mmx_fault_set_io.argtypes = [c.c_int, c.c_int, c.c_int]
        L.mmx_fault_set_thread_fail.argtypes = [c.c_int, c.c_int]
        L.mmx_kernel_supported.argtypes = [c.c_int]
        L.mmx_kernel_supported.restype = c.c_int
        L.mmx_kernel_supported_v04.argtypes = [c.c_int]
        L.mmx_kernel_supported_v04.restype = c.c_int

    # ---- budget helpers -------------------------------------------------
    def budget(self, staging=8 << 20, hidden=8 << 20, activations=2 << 20,
               kernel=64 << 10, total=64 << 20):
        limits = [staging, 1 << 20, 1 << 20, 1 << 20, kernel,
                  activations, 1 << 20, 1 << 20, hidden]
        cfg = BudgetConfig(total, (c.c_uint64 * 9)(*limits))
        h = self.lib.mmx_budget_v04_create(c.byref(cfg))
        if not h:
            raise RuntimeError('budget create failed')
        return h

    def check_budget_clean(self, h):
        bs = BudgetStats()
        assert self.lib.mmx_budget_v04_get_stats(h, c.byref(bs)) == 0
        assert bs.total_current == 0, f'budget leaked: {bs.total_current}'
        assert all(v == 0 for v in bs.current), f'category leak: {list(bs.current)}'
        return bs

    # ---- direct kernel wrappers ----------------------------------------
    @staticmethod
    def env_scalar(scalar):
        prev = os.environ.get('MMX_FORCE_SCALAR')
        os.environ['MMX_FORCE_SCALAR'] = '1' if scalar else '0'
        return prev

    @staticmethod
    def env_restore(prev):
        if prev is None:
            os.environ.pop('MMX_FORCE_SCALAR', None)
        else:
            os.environ['MMX_FORCE_SCALAR'] = prev

    def decode_blocks(self, fn_name, raw, n_blocks, capacity=None, unaligned=0):
        if capacity is None:
            capacity = n_blocks * 256
        buf = (c.c_uint8 * (len(raw) + unaligned))()
        c.memmove(c.addressof(buf) + unaligned, raw, len(raw))
        src = c.cast(c.addressof(buf) + unaligned, U8P)
        out = (c.c_float * max(capacity, 1))()
        rc = getattr(self.lib, fn_name)(src, n_blocks, out,
                                        capacity if capacity >= 0 else 0)
        return rc, list(out[:max(capacity, 0)])

    def decode_row(self, fn_name, row, cols, capacity=None, unaligned=0):
        if capacity is None:
            capacity = cols
        buf = (c.c_uint8 * (len(row) + unaligned))()
        c.memmove(c.addressof(buf) + unaligned, row, len(row))
        src = c.cast(c.addressof(buf) + unaligned, U8P)
        out = (c.c_float * max(capacity, 1))()
        rc = getattr(self.lib, fn_name)(src, cols, out,
                                        capacity if capacity >= 0 else 0)
        return rc, list(out[:max(capacity, 0)])

    def row_dot(self, fn_name, row, cols, x, unaligned=0):
        buf = (c.c_uint8 * (len(row) + unaligned))()
        c.memmove(c.addressof(buf) + unaligned, row, len(row))
        src = c.cast(c.addressof(buf) + unaligned, U8P)
        xa = (c.c_float * len(x))(*x)
        out = c.c_float(12345.0)
        rc = getattr(self.lib, fn_name)(src, cols, xa, c.byref(out))
        return rc, out.value

    # ---- stream wrappers ------------------------------------------------
    def stream_matvec(self, path, offset, tensor_bytes, cols, rows, x, positions,
                      scalar=False, tile=4096, buffers=2, workers=2,
                      range_offset=0, range_length=None, cancel_flag=None,
                      budget=None, check_budget=True):
        prev = self.env_scalar(scalar)
        h = budget or self.budget()
        own_budget = budget is None
        try:
            if range_length is None:
                range_length = tensor_bytes - range_offset
            xa = (c.c_float * len(x))(*x)
            ya = (c.c_float * (rows * positions))(*([SENTINEL] * (rows * positions)))
            flag = cancel_flag if cancel_flag is not None else c.c_int32(0)
            p = MatvecParams(cols, rows, xa, ya, positions, range_offset,
                             range_length, tile, buffers, workers, c.pointer(flag))
            st = Q6KStats()
            rc = self.lib.mmx_q6k_stream_matvec(
                os.fsencode(path), offset, tensor_bytes, h, c.byref(p), c.byref(st))
            if check_budget:
                self.check_budget_clean(h)
            return rc, list(ya), st
        finally:
            if own_budget:
                self.lib.mmx_budget_destroy(h)
            self.env_restore(prev)

    def embed_row(self, path, offset, tensor_bytes, cols, rows, token_id,
                  scalar=False, tile=0, buffers=2, cancel_flag=None,
                  budget=None, check_budget=True):
        prev = self.env_scalar(scalar)
        h = budget or self.budget()
        own_budget = budget is None
        try:
            out = (c.c_float * cols)(*([SENTINEL] * cols))
            flag = cancel_flag if cancel_flag is not None else c.c_int32(0)
            p = EmbedParams(cols, rows, tile, buffers, 0, c.pointer(flag))
            st = Q6KStats()
            rc = self.lib.mmx_q6k_embed_row(
                os.fsencode(path), offset, tensor_bytes, h, c.byref(p),
                token_id, out, c.byref(st))
            if check_budget:
                self.check_budget_clean(h)
            return rc, list(out), st
        finally:
            if own_budget:
                self.lib.mmx_budget_destroy(h)
            self.env_restore(prev)

    def tied_head(self, path, offset, tensor_bytes, cols, rows, hidden,
                  scalar=False, tile=4096, buffers=2, workers=2,
                  cancel_flag=None, budget=None, check_budget=True):
        prev = self.env_scalar(scalar)
        h = budget or self.budget()
        own_budget = budget is None
        try:
            xa = (c.c_float * cols)(*hidden)
            out = (c.c_float * rows)(*([SENTINEL] * rows))
            flag = cancel_flag if cancel_flag is not None else c.c_int32(0)
            p = HeadParams(cols, rows, tile, buffers, workers, c.pointer(flag))
            st = Q6KStats()
            rc = self.lib.mmx_q6k_tied_head(
                os.fsencode(path), offset, tensor_bytes, h, c.byref(p),
                xa, out, c.byref(st))
            if check_budget:
                self.check_budget_clean(h)
            return rc, list(out), st
        finally:
            if own_budget:
                self.lib.mmx_budget_destroy(h)
            self.env_restore(prev)


ENGINE = None
MODEL_INFO = None


def real_model_info():
    global MODEL_INFO
    if MODEL_INFO is None:
        with GGUF(REAL_MODEL) as g:
            tensor = next(t for t in g.tensors if t['name'] == 'token_embd.weight')
            MODEL_INFO = {
                'offset': tensor['absolute'],
                'bytes': tensor['bytes'],
                'cols': tensor['dims'][0],
                'rows': tensor['dims'][1],
                'type': tensor['type'],
            }
    return MODEL_INFO


def read_model_rows(offset, row_bytes, indices):
    chunks = []
    with open(REAL_MODEL, 'rb') as f:
        for idx in indices:
            f.seek(offset + idx * row_bytes)
            data = f.read(row_bytes)
            assert len(data) == row_bytes
            chunks.append(data)
    return chunks


class LayoutTests(unittest.TestCase):
    def test_layout_invariants_and_legacy_freeze(self):
        L = ENGINE.lib
        self.assertEqual(L.mmx_q6k_supported(14), 1)
        self.assertEqual(L.mmx_q6k_supported(2), 0)
        self.assertEqual(L.mmx_q6k_supported(15), 0)
        blocks, row_bytes = c.c_uint64(0), c.c_uint64(0)
        self.assertEqual(L.mmx_q6k_layout(14, 2048, c.byref(blocks), c.byref(row_bytes)), 0)
        self.assertEqual((blocks.value, row_bytes.value), (8, 1680))
        self.assertEqual(L.mmx_q6k_layout(14, 256, c.byref(blocks), c.byref(row_bytes)), 0)
        self.assertEqual((blocks.value, row_bytes.value), (1, 210))
        self.assertEqual(L.mmx_q6k_layout(14, 0, c.byref(blocks), c.byref(row_bytes)),
                         MMX_E_INVALID)
        self.assertEqual(L.mmx_q6k_layout(14, 2000, c.byref(blocks), c.byref(row_bytes)),
                         MMX_E_INVALID)
        self.assertEqual(L.mmx_q6k_layout(2, 256, c.byref(blocks), c.byref(row_bytes)),
                         MMX_E_UNSUPPORTED)
        # Null outputs are permitted.
        self.assertEqual(L.mmx_q6k_layout(14, 256, None, None), 0)
        # Legacy registry untouched: Q6_K stays unsupported there.
        self.assertEqual(L.mmx_kernel_supported(14), 0)
        self.assertEqual(L.mmx_kernel_supported_v04(14), 0)

    def test_avx2_availability_selection(self):
        L = ENGINE.lib
        avail = L.mmx_q6k_avx2_available()
        self.assertIn(avail, (0, 1))
        prev = os.environ.get('MMX_FORCE_SCALAR')
        try:
            os.environ['MMX_FORCE_SCALAR'] = '1'
            self.assertEqual(L.mmx_q6k_avx2_selected(), 0)
            os.environ['MMX_FORCE_SCALAR'] = '0'
            self.assertEqual(L.mmx_q6k_avx2_selected(), avail)
            os.environ.pop('MMX_FORCE_SCALAR', None)
            self.assertEqual(L.mmx_q6k_avx2_selected(), avail)
        finally:
            if prev is None:
                os.environ.pop('MMX_FORCE_SCALAR', None)
            else:
                os.environ['MMX_FORCE_SCALAR'] = prev
        if not avail:
            raw = make_block(random.Random(1), 'random')
            rc, _ = ENGINE.decode_blocks('mmx_q6k_decode_blocks_avx2', raw, 1)
            self.assertEqual(rc, MMX_E_UNSUPPORTED)

    def test_real_gguf_tensor_invariants(self):
        if not REAL_MODEL.exists():
            self.skipTest('real GGUF absent')
        info = real_model_info()
        self.assertEqual(info['type'], 14)
        self.assertEqual(info['cols'], 2048)
        self.assertEqual(info['rows'], 248320)
        self.assertEqual(info['cols'] % Q6K_BLOCK_ELEMS, 0)
        self.assertEqual(info['cols'] // Q6K_BLOCK_ELEMS, 8)
        self.assertEqual((info['cols'] // Q6K_BLOCK_ELEMS) * Q6K_BLOCK_BYTES, 1680)
        self.assertEqual(info['bytes'], 417177600)
        self.assertEqual(info['bytes'], info['rows'] * 1680)
        self.assertEqual(info['bytes'] // Q6K_BLOCK_BYTES, 1986560)
        # Verify the tensor region fits in the real file and file is untouched.
        actual_size = REAL_MODEL.stat().st_size
        self.assertLessEqual(info['offset'] + info['bytes'], actual_size)


class DecodeTests(unittest.TestCase):
    def test_oracle_matches_python_reference(self):
        rng = random.Random(7)
        modes = ['zero', 'zero_d', 'neg_zero_d', 'extreme', 'min_denorm', 'mixed', 'random']
        blocks = [make_block(rng, m) for m in modes]
        raw = b''.join(blocks)
        oref = ENGINE.oracle.decode_blocks(raw, len(blocks))
        pref = []
        for blk in blocks:
            pref.extend(decode_block_python(blk))
        assert_decoded_close(self, oref, pref, 'oracle-vs-python')

    def test_block_decode_special_and_random(self):
        rng = random.Random(11)
        modes = ['zero', 'zero_d', 'neg_zero_d', 'extreme', 'min_denorm', 'mixed',
                 'random', 'random', 'random']
        blocks = [make_block(rng, m, d=(2**-24 if m in ('mixed', 'random') else 0.125))
                  for m in modes]
        raw = b''.join(blocks)
        n = len(blocks)
        oref = ENGINE.oracle.decode_blocks(raw, n)
        # zero block must decode exactly to zeros
        self.assertTrue(all(v == 0.0 for v in oref[:256]))
        for fn in ('mmx_q6k_decode_blocks_scalar', 'mmx_q6k_decode_blocks_avx2'):
            if fn.endswith('avx2') and not ENGINE.lib.mmx_q6k_avx2_available():
                continue
            for unaligned in (0, 1, 3):
                rc, out = ENGINE.decode_blocks(fn, raw, n, unaligned=unaligned)
                self.assertEqual(rc, MMX_OK)
                assert_decoded_close(self, out, oref, f'{fn} unaligned={unaligned}')
        # dispatch obeys MMX_FORCE_SCALAR
        for scalar in (True, False):
            prev = ENGINE.env_scalar(scalar)
            try:
                rc, out = ENGINE.decode_blocks('mmx_q6k_decode_blocks', raw, n)
            finally:
                ENGINE.env_restore(prev)
            self.assertEqual(rc, MMX_OK)
            assert_decoded_close(self, out, oref, f'dispatch scalar={scalar}')

    def test_row_decode_and_unaligned(self):
        rng = random.Random(13)
        for cols in (256, 512, 2048):
            raw = make_matrix(cols, 3, seed=cols)
            for r in range(3):
                row = raw[r * (cols // 256) * 210:(r + 1) * (cols // 256) * 210]
                oref = ENGINE.oracle.decode_row(row, cols)
                pref = py_decode_row(row, cols)
                assert_decoded_close(self, oref, pref, f'row{cols} oracle')
                for fn in ('mmx_q6k_decode_row_scalar', 'mmx_q6k_decode_row_avx2'):
                    if fn.endswith('avx2') and not ENGINE.lib.mmx_q6k_avx2_available():
                        continue
                    rc, out = ENGINE.decode_row(fn, row, cols, unaligned=2)
                    self.assertEqual(rc, MMX_OK)
                    assert_decoded_close(self, out, oref, f'{fn} cols={cols}')

    def test_decode_invalid_inputs(self):
        L = ENGINE.lib
        raw = make_block(random.Random(1))
        src = Oracle.buffer(raw)
        out = (c.c_float * 256)()
        for fn in ('mmx_q6k_decode_blocks_scalar', 'mmx_q6k_decode_blocks_avx2'):
            if fn.endswith('avx2') and not L.mmx_q6k_avx2_available():
                continue
            f = getattr(L, fn)
            self.assertEqual(f(None, 1, out, 256), MMX_E_INVALID)
            self.assertEqual(f(src, 1, None, 256), MMX_E_INVALID)
            self.assertEqual(f(src, 0, out, 256), MMX_E_INVALID)
            self.assertEqual(f(src, 1, out, 255), MMX_E_RANGE)
            self.assertEqual(f(src, 1 << 60, out, 256), MMX_E_RANGE)
        for fn in ('mmx_q6k_decode_row_scalar', 'mmx_q6k_decode_row_avx2'):
            if fn.endswith('avx2') and not L.mmx_q6k_avx2_available():
                continue
            f = getattr(L, fn)
            self.assertEqual(f(None, 256, out, 256), MMX_E_INVALID)
            self.assertEqual(f(src, 256, None, 256), MMX_E_INVALID)
            self.assertEqual(f(src, 0, out, 256), MMX_E_INVALID)
            self.assertEqual(f(src, 100, out, 256), MMX_E_INVALID)
            self.assertEqual(f(src, 256, out, 255), MMX_E_RANGE)


class DotTests(unittest.TestCase):
    def test_row_dot_synthetic(self):
        rng = random.Random(17)
        for cols in (256, 512, 1024, 2048):
            raw = make_matrix(cols, 2, seed=cols + 5)
            row_bytes = (cols // 256) * 210
            for r in range(2):
                row = raw[r * row_bytes:(r + 1) * row_bytes]
                vals = ENGINE.oracle.decode_row(row, cols)
                for xkind in ('unit', 'random', 'signed', 'sparse'):
                    if xkind == 'unit':
                        x = [1.0] * cols
                    elif xkind == 'random':
                        x = [c.c_float(rng.uniform(-2, 2)).value for _ in range(cols)]
                    elif xkind == 'signed':
                        x = [c.c_float((-1.0) ** i * (i % 7) * 0.125).value for i in range(cols)]
                    else:
                        x = [0.0] * cols
                        x[0] = 1.0
                        x[cols // 2] = -0.5
                        x[-1] = 0.25
                    expected, abs_sum = py_row_dot(vals, x)
                    # oracle row dot agrees independently
                    oref = ENGINE.oracle.row_dot(row, cols, x)
                    assert_dot_close(self, oref, expected, abs_sum, 'oracle row dot')
                    for fn in ('mmx_q6k_row_dot_scalar', 'mmx_q6k_row_dot_avx2'):
                        if fn.endswith('avx2') and not ENGINE.lib.mmx_q6k_avx2_available():
                            continue
                        rc, y = ENGINE.row_dot(fn, row, cols, x, unaligned=1)
                        self.assertEqual(rc, MMX_OK)
                        assert_dot_close(self, y, expected, abs_sum, f'{fn} {cols} {xkind}')
                    prev = ENGINE.env_scalar(True)
                    try:
                        rc, y = ENGINE.row_dot('mmx_q6k_row_dot', row, cols, x)
                    finally:
                        ENGINE.env_restore(prev)
                    self.assertEqual(rc, MMX_OK)
                    assert_dot_close(self, y, expected, abs_sum, 'dispatch dot')

    def test_row_dot_invalid(self):
        L = ENGINE.lib
        raw = make_matrix(256, 1, seed=3)
        src = Oracle.buffer(raw)
        x = (c.c_float * 256)(*([1.0] * 256))
        out = c.c_float(0.0)
        for fn in ('mmx_q6k_row_dot_scalar', 'mmx_q6k_row_dot_avx2'):
            if fn.endswith('avx2') and not L.mmx_q6k_avx2_available():
                continue
            f = getattr(L, fn)
            self.assertEqual(f(None, 256, x, c.byref(out)), MMX_E_INVALID)
            self.assertEqual(f(src, 256, None, c.byref(out)), MMX_E_INVALID)
            self.assertEqual(f(src, 256, x, None), MMX_E_INVALID)
            self.assertEqual(f(src, 200, x, c.byref(out)), MMX_E_INVALID)
            self.assertEqual(f(src, 0, x, c.byref(out)), MMX_E_INVALID)


class EmbedTests(unittest.TestCase):
    def test_embed_synthetic(self):
        cols, rows = 512, 9
        raw = make_matrix(cols, rows, seed=23)
        row_bytes = (cols // 256) * 210
        prefix = b'PAD!'
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'emb.bin'
            path.write_bytes(prefix + raw + b'TAIL')
            offset = len(prefix)
            for token_id in (0, 1, 4, 7, rows - 1):
                row = raw[token_id * row_bytes:(token_id + 1) * row_bytes]
                expected = ENGINE.oracle.decode_row(row, cols)
                for scalar in (True, False):
                    for tile in (0, 1, 7, 209, 210, 1000, row_bytes):
                        with self.subTest(token=token_id, scalar=scalar, tile=tile):
                            rc, out, st = ENGINE.embed_row(
                                path, offset, len(raw), cols, rows, token_id,
                                scalar=scalar, tile=tile, buffers=2)
                            self.assertEqual(rc, MMX_OK)
                            assert_decoded_close(self, out, expected, 'embed synthetic')
                            self.assertEqual(st.error, 0)
                            self.assertEqual(st.rows_processed, 1)
                            self.assertEqual(st.bytes_read, row_bytes)
                            self.assertEqual(st.workers, 1)
                            self.assertEqual(st.caller_owned_output_bytes, cols * 4)
                            self.assertEqual(st.embedding_output_bytes, cols * 4)
                            self.assertGreaterEqual(st.tiles, 1)
                            self.assertEqual(st.budget_peak_activations, cols * 4)
                            self.assertLessEqual(st.budget_peak_kernel_workspace, 512)

    def test_embed_errors_and_rollback(self):
        cols, rows = 256, 3
        raw = make_matrix(cols, rows, seed=29)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'emb.bin'
            path.write_bytes(raw)
            # out-of-range token: sentinel preserved, budget clean
            for bad in (rows, rows + 1, 1 << 40):
                rc, out, _ = ENGINE.embed_row(path, 0, len(raw), cols, rows, bad)
                self.assertEqual(rc, MMX_E_RANGE)
                self.assertEqual(out, [SENTINEL] * cols)
            # missing file
            rc, out, _ = ENGINE.embed_row(Path(d) / 'missing.bin', 0, len(raw),
                                          cols, rows, 0)
            self.assertEqual(rc, MMX_E_IO)
            self.assertEqual(out, [SENTINEL] * cols)
            # file shorter than tensor_bytes
            short = Path(d) / 'short.bin'
            short.write_bytes(raw[:-10])
            rc, out, _ = ENGINE.embed_row(short, 0, len(raw), cols, rows, 0)
            self.assertIn(rc, (MMX_E_RANGE, MMX_E_EOF, MMX_E_IO))
            self.assertEqual(out, [SENTINEL] * cols)
            # invalid buffer count / reserved / cancellation
            h = ENGINE.budget()
            try:
                out = (c.c_float * cols)()
                xa = c.c_int32(0)
                for buffers in (0, 3):
                    p = EmbedParams(cols, rows, 0, buffers, 0, c.pointer(xa))
                    rc = ENGINE.lib.mmx_q6k_embed_row(
                        os.fsencode(path), 0, len(raw), h, c.byref(p), 0, out, None)
                    self.assertEqual(rc, MMX_E_INVALID)
                p = EmbedParams(cols, rows, 0, 2, 1, c.pointer(xa))
                rc = ENGINE.lib.mmx_q6k_embed_row(
                    os.fsencode(path), 0, len(raw), h, c.byref(p), 0, out, None)
                self.assertEqual(rc, MMX_E_INVALID)
                ENGINE.check_budget_clean(h)
            finally:
                ENGINE.lib.mmx_budget_destroy(h)
            cancel = c.c_int32(1)
            rc, out, _ = ENGINE.embed_row(path, 0, len(raw), cols, rows, 1,
                                          cancel_flag=cancel)
            self.assertEqual(rc, MMX_E_CANCELLED)
            self.assertEqual(out, [SENTINEL] * cols)

    def test_embed_fault_injection(self):
        cols, rows = 512, 4
        raw = make_matrix(cols, rows, seed=31)
        L = ENGINE.lib
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'emb.bin'
            path.write_bytes(raw)
            try:
                # EINTR and short reads must be retried to success.
                for mode, count in ((2, 4), (1, 5)):
                    L.mmx_fault_set_io(mode, count, 0)
                    rc, out, _ = ENGINE.embed_row(path, 0, len(raw), cols, rows, 2,
                                                  tile=333)
                    L.mmx_fault_reset()
                    self.assertEqual(rc, MMX_OK)
                    expected = ENGINE.oracle.decode_row(
                        raw[2 * 420:3 * 420], cols)
                    assert_decoded_close(self, out, expected, f'embed fault {mode}')
                # EIO / EOF roll back outputs.
                for mode, code in ((3, MMX_E_IO), (4, MMX_E_EOF)):
                    L.mmx_fault_set_io(mode, 1, 0)
                    rc, out, _ = ENGINE.embed_row(path, 0, len(raw), cols, rows, 2,
                                                  tile=333)
                    L.mmx_fault_reset()
                    self.assertIn(rc, (code, MMX_E_SHORT, MMX_E_IO))
                    self.assertNotEqual(rc, MMX_OK)
                    self.assertEqual(out, [SENTINEL] * cols)
                # Producer thread start failure.
                L.mmx_fault_set_thread_fail(1, 1)
                rc, out, _ = ENGINE.embed_row(path, 0, len(raw), cols, rows, 2)
                L.mmx_fault_reset()
                self.assertEqual(rc, MMX_E_THREAD)
                self.assertEqual(out, [SENTINEL] * cols)
                # Cancel during an in-flight read.
                flag = c.c_int32(0)
                L.mmx_fault_set_io(5, 1, 400000)
                timer = threading.Timer(0.05, lambda: setattr(flag, 'value', 1))
                timer.start()
                try:
                    rc, out, _ = ENGINE.embed_row(path, 0, len(raw), cols, rows, 2,
                                                  tile=333, cancel_flag=flag)
                finally:
                    timer.join()
                    L.mmx_fault_reset()
                self.assertEqual(rc, MMX_E_CANCELLED)
                self.assertEqual(out, [SENTINEL] * cols)
            finally:
                L.mmx_fault_reset()

    def test_embed_budget_rejection(self):
        cols, rows = 512, 2
        raw = make_matrix(cols, rows, seed=37)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'emb.bin'
            path.write_bytes(raw)
            h = ENGINE.budget(activations=16)
            try:
                rc, out, st = ENGINE.embed_row(path, 0, len(raw), cols, rows, 0,
                                               budget=h, check_budget=False)
                self.assertEqual(rc, MMX_E_BUDGET)
                self.assertEqual(out, [SENTINEL] * cols)
                self.assertEqual(st.error, MMX_E_BUDGET)
                bs = ENGINE.check_budget_clean(h)
                self.assertGreaterEqual(bs.rejected, 1)
            finally:
                ENGINE.lib.mmx_budget_destroy(h)


class StreamMatvecTests(unittest.TestCase):
    def test_full_and_ranged_matvec(self):
        cols, rows = 512, 11
        raw = make_matrix(cols, rows, seed=41)
        row_bytes = (cols // 256) * 210
        rng = random.Random(43)
        x = [c.c_float(rng.uniform(-1, 1)).value for _ in range(cols * 2)]
        values = [ENGINE.oracle.decode_row(raw[r * row_bytes:(r + 1) * row_bytes], cols)
                  for r in range(rows)]
        expected = []
        abs_sums = []
        for p in range(2):
            xp = x[p * cols:(p + 1) * cols]
            for r in range(rows):
                s, ab = py_row_dot(values[r], xp)
                expected.append(s)
                abs_sums.append(ab)
        prefix = b'PAD!'
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'mat.bin'
            path.write_bytes(prefix + raw + b'TAIL')
            offset = len(prefix)
            for scalar in (True, False):
                for workers in (1, 2):
                    for buffers in (1, 2):
                        for tile in (1, 7, 209, 210, 419, 1024, row_bytes,
                                     row_bytes * 3 + 1, 1 << 20):
                            with self.subTest(scalar=scalar, workers=workers,
                                              buffers=buffers, tile=tile):
                                rc, y, st = ENGINE.stream_matvec(
                                    path, offset, len(raw), cols, rows, x, 2,
                                    scalar=scalar, tile=tile, buffers=buffers,
                                    workers=workers)
                                self.assertEqual(rc, MMX_OK)
                                self.assertEqual(st.error, 0)
                                self.assertEqual(st.rows_processed, rows * 2)
                                self.assertEqual(st.bytes_read, len(raw))
                                self.assertEqual(st.workers, workers)
                                self.assertEqual(st.buffer_count, buffers)
                                self.assertEqual(st.tile_size, tile)
                                self.assertEqual(st.caller_owned_input_bytes, cols * 2 * 4)
                                self.assertEqual(st.caller_owned_output_bytes, rows * 2 * 4)
                                self.assertEqual(st.logits_staging_bytes, rows * 2 * 4)
                                self.assertLessEqual(st.budget_peak_kernel_workspace,
                                                     512 * workers)
                                self.assertGreater(st.budget_peak_staging, 0)
                                self.assertEqual(st.budget_peak_reader_workspace, 0)
                                self.assertEqual(st.budget_peak_cache, 0)
                                for i in range(rows * 2):
                                    assert_dot_close(self, y[i], expected[i], abs_sums[i],
                                                     f'matvec[{i}] scalar={scalar}')

    def test_ranged_and_sentinel(self):
        cols, rows = 256, 8
        raw = make_matrix(cols, rows, seed=47)
        row_bytes = cols // 256 * 210
        rng = random.Random(53)
        x = [c.c_float(rng.uniform(-1, 1)).value for _ in range(cols)]
        values = [ENGINE.oracle.decode_row(raw[r * row_bytes:(r + 1) * row_bytes], cols)
                  for r in range(rows)]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'm.bin'
            path.write_bytes(raw)
            for start, count in ((0, 1), (1, 3), (5, 3), (7, 1), (0, 8)):
                for scalar in (True, False):
                    for workers in (1, 2):
                        rc, y, st = ENGINE.stream_matvec(
                            path, 0, len(raw), cols, rows, x, 1, scalar=scalar,
                            tile=137, buffers=2, workers=workers,
                            range_offset=start * row_bytes,
                            range_length=count * row_bytes)
                        self.assertEqual(rc, MMX_OK)
                        self.assertEqual(st.rows_processed, count)
                        self.assertEqual(st.bytes_read, count * row_bytes)
                        self.assertEqual(st.caller_owned_output_bytes, rows * 4)
                        for r in range(rows):
                            if start <= r < start + count:
                                exp, ab = py_row_dot(values[r], x)
                                assert_dot_close(self, y[r], exp, ab, f'range row {r}')
                            else:
                                self.assertEqual(y[r], SENTINEL)

    def test_invalid_params_and_rollback(self):
        cols, rows = 256, 4
        raw = make_matrix(cols, rows, seed=59)
        row_bytes = 210
        x = [0.5] * cols
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'm.bin'
            path.write_bytes(raw)
            bpath = os.fsencode(path)
            h = ENGINE.budget()
            try:
                xa = (c.c_float * cols)(*x)
                ya = (c.c_float * rows)(*([SENTINEL] * rows))
                flag = c.c_int32(0)
                base = dict(cols=cols, rows=rows, x=xa, y=ya, positions=1,
                            range_offset=0, range_length=len(raw), tile_size=210,
                            buffer_count=2, workers=1, cancel_flag=c.pointer(flag))

                def call(**over):
                    kw = dict(base)
                    kw.update(over)
                    p = MatvecParams(kw['cols'], kw['rows'], kw['x'], kw['y'],
                                     kw['positions'], kw['range_offset'],
                                     kw['range_length'], kw['tile_size'],
                                     kw['buffer_count'], kw['workers'],
                                     kw['cancel_flag'])
                    rc = ENGINE.lib.mmx_q6k_stream_matvec(
                        bpath, 0, len(raw), h, c.byref(p), None)
                    return rc

                bad_cases = [
                    dict(positions=0), dict(positions=17),
                    dict(buffer_count=0), dict(buffer_count=3),
                    dict(workers=0), dict(workers=3),
                    dict(tile_size=0),
                    dict(range_length=0),
                    dict(range_offset=1), dict(range_length=209), dict(range_length=200),
                    dict(range_offset=len(raw)),
                    dict(range_length=len(raw) + 210),
                    dict(cols=200), dict(cols=0),
                    dict(rows=0), dict(x=None), dict(y=None),
                ]
                for over in bad_cases:
                    rc = call(**over)
                    self.assertNotEqual(rc, 0, over)
                    self.assertIn(rc, (MMX_E_INVALID, MMX_E_RANGE), over)
                    self.assertEqual(list(ya), [SENTINEL] * rows, over)
                    ENGINE.check_budget_clean(h)
                # Tensor bytes mismatch / overflow.
                p = MatvecParams(cols, rows, xa, ya, 1, 0, len(raw), 210, 2, 1,
                                 c.pointer(flag))
                self.assertEqual(ENGINE.lib.mmx_q6k_stream_matvec(
                    bpath, 0, len(raw) - 1, h, c.byref(p), None), MMX_E_RANGE)
                self.assertEqual(ENGINE.lib.mmx_q6k_stream_matvec(
                    bpath, (1 << 64) - 4, 1, h, c.byref(p), None), MMX_E_RANGE)
                self.assertEqual(list(ya), [SENTINEL] * rows)
                # Null args.
                st = Q6KStats()
                self.assertEqual(ENGINE.lib.mmx_q6k_stream_matvec(
                    None, 0, len(raw), h, c.byref(p), c.byref(st)), MMX_E_INVALID)
                self.assertEqual(st.error, MMX_E_INVALID)
                ENGINE.check_budget_clean(h)
            finally:
                ENGINE.lib.mmx_budget_destroy(h)

    def test_faults_cancel_thread_fail_and_budget(self):
        cols, rows = 256, 6
        raw = make_matrix(cols, rows, seed=61)
        x = [0.25] * cols
        L = ENGINE.lib
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'm.bin'
            path.write_bytes(raw)
            try:
                # EINTR (mode 2) and short reads (mode 1) succeed with retries.
                expected_rc, expected_y, _ = ENGINE.stream_matvec(
                    path, 0, len(raw), cols, rows, x, 1, tile=331)
                self.assertEqual(expected_rc, MMX_OK)
                for mode, count in ((2, 6), (1, 8)):
                    L.mmx_fault_set_io(mode, count, 0)
                    rc, y, st = ENGINE.stream_matvec(
                        path, 0, len(raw), cols, rows, x, 1, tile=331,
                        buffers=2, workers=2)
                    L.mmx_fault_reset()
                    self.assertEqual(rc, MMX_OK)
                    for a, b in zip(y, expected_y):
                        self.assertTrue(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-5))
                # EIO and EOF roll back all outputs.
                for mode in (3, 4):
                    for workers in (1, 2):
                        L.mmx_fault_set_io(mode, 1, 0)
                        rc, y, st = ENGINE.stream_matvec(
                            path, 0, len(raw), cols, rows, x, 1, tile=331,
                            buffers=2, workers=workers)
                        L.mmx_fault_reset()
                        self.assertIn(rc, (MMX_E_IO, MMX_E_EOF, MMX_E_SHORT))
                        self.assertNotEqual(rc, MMX_OK)
                        self.assertEqual(y, [SENTINEL] * rows)
                        self.assertEqual(st.error, rc)
                # Thread start failures: stream producer and worker executor.
                for kind in (1, 2):
                    L.mmx_fault_set_thread_fail(kind, 1)
                    rc, y, st = ENGINE.stream_matvec(
                        path, 0, len(raw), cols, rows, x, 1, tile=331,
                        buffers=2, workers=2)
                    L.mmx_fault_reset()
                    self.assertEqual(rc, MMX_E_THREAD)
                    self.assertEqual(y, [SENTINEL] * rows)
                # Pre-set cancellation.
                flag = c.c_int32(1)
                rc, y, st = ENGINE.stream_matvec(
                    path, 0, len(raw), cols, rows, x, 1, tile=331,
                    cancel_flag=flag)
                self.assertEqual(rc, MMX_E_CANCELLED)
                self.assertEqual(y, [SENTINEL] * rows)
                # Cancel during an in-flight read.
                flag = c.c_int32(0)
                L.mmx_fault_set_io(5, 1, 400000)
                timer = threading.Timer(0.05, lambda: setattr(flag, 'value', 1))
                timer.start()
                try:
                    rc, y, st = ENGINE.stream_matvec(
                        path, 0, len(raw), cols, rows, x, 1, tile=331,
                        buffers=2, workers=2, cancel_flag=flag)
                finally:
                    timer.join()
                    L.mmx_fault_reset()
                self.assertEqual(rc, MMX_E_CANCELLED)
                self.assertEqual(y, [SENTINEL] * rows)
                # Budget rejection (staging too small) leaves outputs untouched.
                h = ENGINE.budget(staging=200)
                try:
                    rc, y, st = ENGINE.stream_matvec(
                        path, 0, len(raw), cols, rows, x, 1, tile=331,
                        buffers=2, workers=2, budget=h, check_budget=False)
                    self.assertEqual(rc, MMX_E_BUDGET)
                    self.assertEqual(y, [SENTINEL] * rows)
                    bs = ENGINE.check_budget_clean(h)
                    self.assertGreaterEqual(bs.rejected, 1)
                finally:
                    L.mmx_budget_destroy(h)
                # Hidden-io staging rejection leaves outputs untouched.
                h = ENGINE.budget(hidden=8)
                try:
                    rc, y, st = ENGINE.stream_matvec(
                        path, 0, len(raw), cols, rows, x, 1, tile=331,
                        budget=h, check_budget=False)
                    self.assertEqual(rc, MMX_E_BUDGET)
                    self.assertEqual(y, [SENTINEL] * rows)
                    ENGINE.check_budget_clean(h)
                finally:
                    L.mmx_budget_destroy(h)
            finally:
                L.mmx_fault_reset()


class TiedHeadTests(unittest.TestCase):
    def test_tied_head_synthetic_reduced_vocab(self):
        cols, rows = 512, 41
        raw = make_matrix(cols, rows, seed=67)
        row_bytes = (cols // 256) * 210
        rng = random.Random(71)
        hidden = [c.c_float(rng.uniform(-1.5, 1.5)).value for _ in range(cols)]
        values = [ENGINE.oracle.decode_row(raw[r * row_bytes:(r + 1) * row_bytes], cols)
                  for r in range(rows)]
        expected = []
        abs_sums = []
        for r in range(rows):
            s, ab = py_row_dot(values[r], hidden)
            expected.append(s)
            abs_sums.append(ab)
        prefix = b'HEAD'
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'head.bin'
            path.write_bytes(prefix + raw)
            offset = len(prefix)
            for scalar in (True, False):
                for workers in (1, 2):
                    for buffers in (1, 2):
                        for tile in (1, 17, 209, 210, 1000, row_bytes,
                                     row_bytes * 5 + 7, 1 << 20):
                            with self.subTest(scalar=scalar, workers=workers,
                                              buffers=buffers, tile=tile):
                                rc, logits, st = ENGINE.tied_head(
                                    path, offset, len(raw), cols, rows, hidden,
                                    scalar=scalar, tile=tile, buffers=buffers,
                                    workers=workers)
                                self.assertEqual(rc, MMX_OK)
                                self.assertEqual(st.error, 0)
                                self.assertEqual(st.rows_processed, rows)
                                self.assertEqual(st.bytes_read, len(raw))
                                self.assertEqual(st.caller_owned_input_bytes, cols * 4)
                                self.assertEqual(st.caller_owned_output_bytes, rows * 4)
                                self.assertEqual(st.logits_staging_bytes, rows * 4)
                                self.assertEqual(st.budget_peak_hidden_io, rows * 4)
                                self.assertGreater(st.budget_peak_staging, 0)
                                self.assertEqual(st.budget_peak_reader_workspace, 0)
                                self.assertEqual(st.budget_peak_cache, 0)
                                self.assertEqual(len(logits), rows)
                                for r in range(rows):
                                    assert_dot_close(self, logits[r], expected[r],
                                                     abs_sums[r], f'logit {r}')

    def test_tied_head_errors_cancel_rollback(self):
        cols, rows = 256, 5
        raw = make_matrix(cols, rows, seed=73)
        hidden = [0.125] * cols
        L = ENGINE.lib
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'head.bin'
            path.write_bytes(raw)
            try:
                flag = c.c_int32(1)
                rc, logits, _ = ENGINE.tied_head(
                    path, 0, len(raw), cols, rows, hidden, tile=210,
                    cancel_flag=flag)
                self.assertEqual(rc, MMX_E_CANCELLED)
                self.assertEqual(logits, [SENTINEL] * rows)
                for mode in (3, 4):
                    L.mmx_fault_set_io(mode, 1, 0)
                    rc, logits, _ = ENGINE.tied_head(
                        path, 0, len(raw), cols, rows, hidden, tile=210)
                    L.mmx_fault_reset()
                    self.assertNotEqual(rc, MMX_OK)
                    self.assertEqual(logits, [SENTINEL] * rows)
                L.mmx_fault_set_thread_fail(2, 1)
                rc, logits, _ = ENGINE.tied_head(
                    path, 0, len(raw), cols, rows, hidden, tile=210, workers=2)
                L.mmx_fault_reset()
                self.assertEqual(rc, MMX_E_THREAD)
                self.assertEqual(logits, [SENTINEL] * rows)
                rc, logits, _ = ENGINE.tied_head(
                    path, 0, len(raw), cols, rows, hidden, tile=210,
                    workers=3)
                self.assertEqual(rc, MMX_E_INVALID)
                self.assertEqual(logits, [SENTINEL] * rows)
                rc, logits, _ = ENGINE.tied_head(
                    path, 0, len(raw), cols, rows, hidden, tile=210,
                    buffers=0)
                self.assertEqual(rc, MMX_E_INVALID)
                self.assertEqual(logits, [SENTINEL] * rows)
                # Budget rejection for hidden-i/o staging.
                h = ENGINE.budget(hidden=4)
                try:
                    rc, logits, st = ENGINE.tied_head(
                        path, 0, len(raw), cols, rows, hidden, tile=210,
                        budget=h, check_budget=False)
                    self.assertEqual(rc, MMX_E_BUDGET)
                    self.assertEqual(logits, [SENTINEL] * rows)
                    ENGINE.check_budget_clean(h)
                finally:
                    L.mmx_budget_destroy(h)
            finally:
                L.mmx_fault_reset()


class RealModelTests(unittest.TestCase):
    def setUp(self):
        if not REAL_MODEL.exists():
            self.skipTest('real GGUF absent')

    def test_real_selected_rows_decode_and_dot(self):
        info = real_model_info()
        cols, rows = info['cols'], info['rows']
        row_bytes = cols // 256 * 210
        indices = [0, 1, 12345, rows // 2, 248046, rows - 2, rows - 1]
        rng = random.Random(79)
        x = [c.c_float(rng.uniform(-1.0, 1.0)).value for _ in range(cols)]
        chunks = read_model_rows(info['offset'], row_bytes, indices)
        for idx, row in zip(indices, chunks):
            oref = ENGINE.oracle.decode_row(row, cols)
            if idx in (0, rows // 2, rows - 1):
                pref = py_decode_row(row, cols)
                assert_decoded_close(self, oref, pref, f'python real row {idx}')
            for fn in ('mmx_q6k_decode_row_scalar', 'mmx_q6k_decode_row_avx2'):
                if fn.endswith('avx2') and not ENGINE.lib.mmx_q6k_avx2_available():
                    continue
                rc, out = ENGINE.decode_row(fn, row, cols)
                self.assertEqual(rc, MMX_OK)
                assert_decoded_close(self, out, oref, f'{fn} real row {idx}')
            expected, abs_sum = py_row_dot(oref, x)
            for fn in ('mmx_q6k_row_dot_scalar', 'mmx_q6k_row_dot_avx2'):
                if fn.endswith('avx2') and not ENGINE.lib.mmx_q6k_avx2_available():
                    continue
                rc, y = ENGINE.row_dot(fn, row, cols, x)
                self.assertEqual(rc, MMX_OK)
                assert_dot_close(self, y, expected, abs_sum, f'{fn} real dot {idx}')

    def test_real_embed_lookup_selected_tokens(self):
        info = real_model_info()
        cols, rows = info['cols'], info['rows']
        row_bytes = cols // 256 * 210
        tokens = [0, 1, 12345, 248046, rows - 1]
        chunks = read_model_rows(info['offset'], row_bytes, tokens)
        for token, row in zip(tokens, chunks):
            expected = ENGINE.oracle.decode_row(row, cols)
            for scalar in (True, False):
                for tile in (0, 209, 419, 1680):
                    with self.subTest(token=token, scalar=scalar, tile=tile):
                        rc, out, st = ENGINE.embed_row(
                            REAL_MODEL, info['offset'], info['bytes'], cols, rows,
                            token, scalar=scalar, tile=tile, buffers=2)
                        self.assertEqual(rc, MMX_OK)
                        assert_decoded_close(self, out, expected, f'real embed {token}')
                        self.assertEqual(st.rows_processed, 1)
                        self.assertEqual(st.bytes_read, row_bytes)
                        self.assertEqual(st.tiles, (row_bytes + (tile or row_bytes) - 1) //
                                         (tile or row_bytes))

    def test_real_selected_rows_stream_matvec(self):
        info = real_model_info()
        cols, rows = info['cols'], info['rows']
        row_bytes = cols // 256 * 210
        rng = random.Random(83)
        x = [c.c_float(rng.uniform(-1.0, 1.0)).value for _ in range(cols)]
        ranges = [
            (0, 1),
            (rows // 2 - 2, 5),
            (rows - 2, 2),
            (0, 4),
        ]
        # Compute oracle on only the selected rows; never read the full tensor.
        for start, count in ranges:
            chunks = read_model_rows(info['offset'], row_bytes,
                                     list(range(start, start + count)))
            expected, abs_sums = [], []
            for row in chunks:
                vals = ENGINE.oracle.decode_row(row, cols)
                s, ab = py_row_dot(vals, x)
                expected.append(s)
                abs_sums.append(ab)
            for scalar in (True, False):
                for workers in (1, 2):
                    for buffers in (1, 2):
                        with self.subTest(start=start, count=count, scalar=scalar,
                                          workers=workers, buffers=buffers):
                            rc, y, st = ENGINE.stream_matvec(
                                REAL_MODEL, info['offset'], info['bytes'], cols,
                                rows, x, 1, scalar=scalar, tile=4096,
                                buffers=buffers, workers=workers,
                                range_offset=start * row_bytes,
                                range_length=count * row_bytes)
                            self.assertEqual(rc, MMX_OK)
                            self.assertEqual(st.rows_processed, count)
                            self.assertEqual(st.bytes_read, count * row_bytes)
                            self.assertEqual(y[:start], [SENTINEL] * start)
                            self.assertEqual(y[start + count:],
                                             [SENTINEL] * (rows - start - count))
                            for i in range(count):
                                assert_dot_close(self, y[start + i], expected[i],
                                                 abs_sums[i],
                                                 f'real row {start + i} scalar={scalar}')

    def test_optional_full_tied_head_smoke(self):
        if os.environ.get('MMX_Q6K_FULL_HEAD') != '1':
            self.skipTest('full-head smoke test requires MMX_Q6K_FULL_HEAD=1')
        avail = mem_available_kib()
        if avail < 1024 * 1024:
            self.skipTest(f'MemAvailable {avail} KiB < 1 GiB guard')
        info = real_model_info()
        cols, rows = info['cols'], info['rows']
        row_bytes = cols // 256 * 210
        rng = random.Random(89)
        hidden = [c.c_float(rng.uniform(-1.0, 1.0)).value for _ in range(cols)]
        sample = sorted(set([0, 1, 12345, rows // 2, 248046, rows - 1] +
                            [rng.randrange(rows) for _ in range(24)]))
        rc, logits, st = ENGINE.tied_head(
            REAL_MODEL, info['offset'], info['bytes'], cols, rows, hidden,
            scalar=False, tile=4 << 20, buffers=2, workers=2,
            budget=ENGINE.budget(staging=32 << 20, hidden=8 << 20,
                                 activations=8 << 20, total=128 << 20))
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(st.rows_processed, rows)
        self.assertEqual(st.bytes_read, info['bytes'])
        self.assertEqual(len(logits), rows)
        self.assertTrue(all(math.isfinite(v) for v in logits))
        chunks = read_model_rows(info['offset'], row_bytes, sample)
        for idx, row in zip(sample, chunks):
            vals = ENGINE.oracle.decode_row(row, cols)
            exp, ab = py_row_dot(vals, hidden)
            assert_dot_close(self, logits[idx], exp, ab, f'full head sample {idx}')


def main():
    global ENGINE
    library = sys.argv.pop(1) if len(sys.argv) > 1 else str(ROOT / 'build-v06/libmmx-tensor.so')
    oracle = sys.argv.pop(1) if len(sys.argv) > 1 else str(ROOT / 'build-v06/libmmx-oracle-q6k-v06.so')
    ENGINE = Engine(library, oracle)
    unittest.main()


if __name__ == '__main__':
    main()
