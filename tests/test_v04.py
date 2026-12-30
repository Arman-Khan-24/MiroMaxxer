#!/usr/bin/env python3
"""MicroMaxxer v0.4 tests: native Qwen3.5 block-0 executor.

Owned* classes exercise MicroMaxxer-owned libmmx-tensor.so and python/mmx_gguf.py.
ReferenceBlockTests validates every block intermediate and final output against
the independent test-only double-precision oracle (tests/oracle_v04.cpp),
which is a separate shared library linked to neither libmmx-tensor nor ggml.
"""
import ctypes as c
import math
import os
import random
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from mmx_gguf import GGUF  # noqa: E402

LIB_PATH = sys.argv.pop(1) if len(sys.argv) > 1 else str(ROOT / 'build-codex/libmmx-tensor.so')
ORACLE_PATH = sys.argv.pop(1) if len(sys.argv) > 1 else str(ROOT / 'build-codex/libmmx-oracle-v04.so')
lib = c.CDLL(LIB_PATH)
oracle = c.CDLL(ORACLE_PATH)

REAL_MODEL = Path('/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf')

MMX_OK = 0
MMX_E_INVALID, MMX_E_RANGE, MMX_E_BUDGET, MMX_E_IO = -1, -2, -3, -4
MMX_E_EOF, MMX_E_CANCELLED, MMX_E_BAD_LEASE = -5, -6, -7
MMX_E_THREAD, MMX_E_UNSUPPORTED, MMX_E_SHORT, MMX_E_BUSY = -8, -9, -10, -11

CAT_STAGING, CAT_READER, CAT_CACHE, CAT_META, CAT_KERNEL = 0, 1, 2, 3, 4
CAT_ACT, CAT_STATE, CAT_KV, CAT_HIDDEN = 5, 6, 7, 8

HIDDEN, FFN, HEADS, HEAD_DIM, CONV_CH = 2048, 6144, 16, 128, 6144
CONV_STATE_FLOATS = 3 * CONV_CH
REC_STATE_FLOATS = HEADS * HEAD_DIM * HEAD_DIM
STATE_BYTES = (CONV_STATE_FLOATS + REC_STATE_FLOATS) * 4
ACT_FLOATS_PER_POS = 55328
SMALL_BYTES = 115328
MATRIX_BYTES = 33853440
TOTAL_BYTES = SMALL_BYTES + MATRIX_BYTES
MATRIX_ROWS = 24608

Q35_NAMES = [
    'attn_norm.weight', 'attn_qkv.weight', 'attn_gate.weight',
    'ssm_beta.weight', 'ssm_alpha.weight', 'ssm_conv1d.weight',
    'ssm_dt.bias', 'ssm_a', 'ssm_norm.weight', 'ssm_out.weight',
    'post_attention_norm.weight', 'ffn_gate.weight', 'ffn_up.weight',
    'ffn_down.weight',
]
TRACE_FIELDS = [
    'attn_norm', 'qkv', 'z', 'beta', 'gate', 'conv_out', 'q_norm', 'k_norm',
    'v', 'gdn_out', 'gated_norm', 'attn_out', 'residual1', 'post_norm',
    'ffn_gate', 'ffn_up', 'ffn_act', 'ffn_down', 'block_out',
]
TRACE_WIDTH = {n: 2048 for n in TRACE_FIELDS}
for n in ('qkv', 'conv_out', 'ffn_gate', 'ffn_up', 'ffn_act'):
    TRACE_WIDTH[n] = 6144
for n in ('beta', 'gate'):
    TRACE_WIDTH[n] = 16


class TensorDesc(c.Structure):
    _fields_ = [('file_offset', c.c_uint64), ('bytes', c.c_uint64),
                ('ne0', c.c_uint64), ('ne1', c.c_uint64),
                ('type', c.c_int32), ('reserved', c.c_int32)]


class BlockParams(c.Structure):
    _fields_ = [
        ('path', c.c_char_p), ('tensors', TensorDesc * 14),
        ('block_index', c.c_uint32), ('n_positions', c.c_uint32),
        ('tile_size', c.c_uint64), ('buffer_count', c.c_uint32),
        ('workers', c.c_uint32), ('rms_eps', c.c_float),
        ('cancel_flag', c.POINTER(c.c_int32)),
    ]


class Inputs(c.Structure):
    _fields_ = [('x', c.POINTER(c.c_float)),
                ('conv_state_init', c.POINTER(c.c_float)),
                ('rec_state_init', c.POINTER(c.c_float))]


class Outputs(c.Structure):
    _fields_ = [('block_out', c.POINTER(c.c_float)),
                ('conv_state_out', c.POINTER(c.c_float)),
                ('rec_state_out', c.POINTER(c.c_float))]


class Trace(c.Structure):
    _fields_ = [(n, c.POINTER(c.c_float)) for n in TRACE_FIELDS]


class BlockStats(c.Structure):
    _fields_ = [
        ('wall_ns', c.c_uint64), ('phase_ns', c.c_uint64 * 8),
        ('io_ns', c.c_uint64), ('io_wait_ns', c.c_uint64),
        ('compute_ns', c.c_uint64), ('backpressure_ns', c.c_uint64),
        ('stream_calls', c.c_uint64), ('matvec_calls', c.c_uint64),
        ('tiles', c.c_uint64), ('weight_bytes_read', c.c_uint64),
        ('matrix_bytes_read', c.c_uint64), ('small_weight_bytes_read', c.c_uint64),
        ('rows_processed', c.c_uint64), ('staging_slots_peak', c.c_uint64),
        ('staging_bytes_peak', c.c_uint64),
        ('caller_owned_input_bytes', c.c_uint64),
        ('caller_owned_output_bytes', c.c_uint64),
        ('caller_owned_initial_state_bytes', c.c_uint64),
        ('caller_owned_final_state_bytes', c.c_uint64),
        ('caller_owned_trace_bytes', c.c_uint64),
        ('runtime_owned_activation_bytes', c.c_uint64),
        ('runtime_owned_state_bytes', c.c_uint64),
        ('runtime_owned_small_weight_cache_bytes', c.c_uint64),
        ('runtime_total_peak_bytes', c.c_uint64),
        ('runtime_budget_rejected', c.c_uint64),
        ('tile_size', c.c_uint64), ('n_positions', c.c_uint32),
        ('workers', c.c_uint32), ('buffer_count', c.c_uint32),
        ('error', c.c_int32),
    ]


class BudgetCfgV04(c.Structure):
    _fields_ = [('total_limit', c.c_uint64), ('category_limit', c.c_uint64 * 9)]


class BudgetStatsV04(c.Structure):
    _fields_ = [('current', c.c_uint64 * 9), ('peak', c.c_uint64 * 9),
                ('total_current', c.c_uint64), ('total_peak', c.c_uint64),
                ('total_limit', c.c_uint64), ('rejected_reservations', c.c_uint64)]


class BudgetCfgLegacy(c.Structure):
    _fields_ = [('total_limit', c.c_uint64), ('category_limit', c.c_uint64 * 5)]


class BudgetStatsLegacy(c.Structure):
    _fields_ = [('current', c.c_uint64 * 5), ('peak', c.c_uint64 * 5),
                ('total_current', c.c_uint64), ('total_peak', c.c_uint64),
                ('total_limit', c.c_uint64), ('rejected_reservations', c.c_uint64)]


class StreamBatchParams(c.Structure):
    _fields_ = [
        ('type', c.c_int32), ('cols', c.c_uint64), ('rows', c.c_uint64),
        ('x', c.POINTER(c.c_float)), ('y', c.POINTER(c.c_float)),
        ('n_positions', c.c_uint32), ('range_offset', c.c_uint64),
        ('range_length', c.c_uint64), ('tile_size', c.c_uint64),
        ('buffer_count', c.c_uint32), ('workers', c.c_uint32),
        ('cancel_flag', c.POINTER(c.c_int32)),
    ]


class ExecStats(c.Structure):
    _fields_ = [
        ('wall_ns', c.c_uint64), ('compute_ns', c.c_uint64),
        ('io_wait_ns', c.c_uint64), ('io_ns', c.c_uint64),
        ('backpressure_wait_ns', c.c_uint64), ('tiles', c.c_uint64),
        ('bytes_read', c.c_uint64), ('rows_processed', c.c_uint64),
        ('tile_size', c.c_uint64), ('workers', c.c_uint32),
        ('buffer_count', c.c_uint32), ('staging_slots_peak_sum', c.c_uint32),
        ('staging_bytes_peak_sum', c.c_uint64), ('error', c.c_int32),
    ]


class OracleDesc(c.Structure):
    _fields_ = [('file_offset', c.c_uint64), ('bytes', c.c_uint64),
                ('ne0', c.c_uint64), ('ne1', c.c_uint64),
                ('type', c.c_int32), ('reserved', c.c_int32)]


class OracleParams(c.Structure):
    _fields_ = [('path', c.c_char_p), ('tensors', OracleDesc * 14),
                ('n_positions', c.c_uint32), ('rms_eps', c.c_float)]


class OracleIo(c.Structure):
    _fields_ = [('x', c.POINTER(c.c_float)),
                ('conv_in', c.POINTER(c.c_float)),
                ('rec_in', c.POINTER(c.c_float)),
                ('conv_out_state', c.POINTER(c.c_float)),
                ('rec_out_state', c.POINTER(c.c_float))] + \
               [(n, c.POINTER(c.c_float)) for n in TRACE_FIELDS]


# --- C ABI prototypes -------------------------------------------------------
lib.mmx_budget_v04_create.argtypes = [c.POINTER(BudgetCfgV04)]
lib.mmx_budget_v04_create.restype = c.c_void_p
lib.mmx_budget_create.argtypes = [c.POINTER(BudgetCfgLegacy)]
lib.mmx_budget_create.restype = c.c_void_p
lib.mmx_budget_destroy.argtypes = [c.c_void_p]
lib.mmx_budget_v04_reserve.argtypes = [c.c_void_p, c.c_int, c.c_uint64]
lib.mmx_budget_v04_reserve.restype = c.c_int
lib.mmx_budget_v04_release.argtypes = [c.c_void_p, c.c_int, c.c_uint64]
lib.mmx_budget_v04_release.restype = c.c_int
lib.mmx_budget_v04_get_stats.argtypes = [c.c_void_p, c.POINTER(BudgetStatsV04)]
lib.mmx_budget_v04_get_stats.restype = c.c_int
lib.mmx_budget_get_stats_v04.argtypes = [c.c_void_p, c.POINTER(BudgetStatsV04)]
lib.mmx_budget_get_stats_v04.restype = c.c_int
lib.mmx_budget_reserve.argtypes = [c.c_void_p, c.c_int, c.c_uint64]
lib.mmx_budget_reserve.restype = c.c_int
lib.mmx_budget_release.argtypes = [c.c_void_p, c.c_int, c.c_uint64]
lib.mmx_budget_release.restype = c.c_int
lib.mmx_budget_get_stats.argtypes = [c.c_void_p, c.POINTER(BudgetStatsLegacy)]
lib.mmx_budget_get_stats.restype = c.c_int
lib.mmx_kernel_supported.argtypes = [c.c_int]
lib.mmx_kernel_supported.restype = c.c_int
lib.mmx_kernel_supported_v04.argtypes = [c.c_int]
lib.mmx_kernel_supported_v04.restype = c.c_int
lib.mmx_kernel_row_bytes.argtypes = [c.c_int, c.c_uint64, c.POINTER(c.c_uint64)]
lib.mmx_kernel_row_bytes.restype = c.c_int
lib.mmx_kernel_row_bytes_v04.argtypes = [c.c_int, c.c_uint64, c.POINTER(c.c_uint64)]
lib.mmx_kernel_row_bytes_v04.restype = c.c_int
lib.mmx_stream_matvec_batch.argtypes = [
    c.c_char_p, c.c_uint64, c.c_uint64, c.c_void_p,
    c.POINTER(StreamBatchParams), c.POINTER(ExecStats)]
lib.mmx_stream_matvec_batch.restype = c.c_int
lib.mmx_qwen35_block_run.argtypes = [
    c.POINTER(BlockParams), c.POINTER(Inputs), c.POINTER(Outputs),
    c.POINTER(Trace), c.c_void_p, c.POINTER(BlockStats)]
lib.mmx_qwen35_block_run.restype = c.c_int
lib.mmx_fault_reset.argtypes = []
lib.mmx_fault_reset.restype = None
lib.mmx_fault_set_io.argtypes = [c.c_int, c.c_int, c.c_int]
lib.mmx_fault_set_io.restype = None
lib.mmx_fault_set_thread_fail.argtypes = [c.c_int, c.c_int]
lib.mmx_fault_set_thread_fail.restype = None
oracle.oracle_qwen35_block.argtypes = [c.POINTER(OracleParams), c.POINTER(OracleIo)]
oracle.oracle_qwen35_block.restype = c.c_int


class BudgetV04:
    def __init__(self, total, limits=None):
        if limits is None:
            limits = [total] * 9
        assert len(limits) == 9
        self.cfg = BudgetCfgV04(total, (c.c_uint64 * 9)(*limits))
        self.handle = lib.mmx_budget_v04_create(c.byref(self.cfg))
        if not self.handle:
            raise RuntimeError('budget v04 create failed')

    def stats(self):
        s = BudgetStatsV04()
        if lib.mmx_budget_v04_get_stats(self.handle, c.byref(s)) != 0:
            raise RuntimeError('stats failed')
        return s

    def close(self):
        if self.handle:
            lib.mmx_budget_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def array_bytes(arr, start_elem=0, count=None):
    if count is None:
        count = len(arr) - start_elem
    return c.string_at(c.addressof(arr) + start_elem * 4, count * 4)


def fd_count():
    return len(os.listdir('/proc/self/fd'))


def thread_count():
    # /proc/self/task can briefly list joined-but-dead TIDs; only count live tasks.
    n = 0
    for tid in os.listdir('/proc/self/task'):
        try:
            status = Path(f'/proc/self/task/{tid}/status').read_text()
        except OSError:
            continue
        state = None
        for line in status.splitlines():
            if line.startswith('State:'):
                state = line.split()[1]
                break
        if state is not None and not state.startswith(('X', 'Z')):
            n += 1
    return n


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def make_block_limits(P, tile, buffers, workers, total=64 << 20):
    return [
        workers * buffers * tile,          # staging
        1 << 20,                           # reader workspace (pread direct)
        1 << 20,                           # cache
        1 << 20,                           # scheduler metadata
        1 << 20,                           # kernel workspace
        8 << 20,                           # activations
        8 << 20,                           # recurrent/conv state
        1 << 20,                           # attention kv (unused block 0)
        1 << 20,                           # hidden io
    ]


def expected_block_peak(P, tile, buffers, workers):
    return (SMALL_BYTES + P * ACT_FLOATS_PER_POS * 4 + STATE_BYTES +
            workers * buffers * tile + workers * 4096 + workers * 512)


def call_batch(path, offset, tbytes, budget, ptype, cols, rows, x, y, P,
               roff=0, rlen=None, tile=4096, buffers=2, workers=1,
               cancel_flag=None):
    if rlen is None:
        rlen = tbytes
    params = StreamBatchParams()
    params.type = ptype
    params.cols = cols
    params.rows = rows
    params.x = c.cast(x, c.POINTER(c.c_float))
    params.y = c.cast(y, c.POINTER(c.c_float))
    params.n_positions = P
    params.range_offset = roff
    params.range_length = rlen
    params.tile_size = tile
    params.buffer_count = buffers
    params.workers = workers
    params.cancel_flag = None if cancel_flag is None else c.cast(cancel_flag, c.POINTER(c.c_int32))
    st = ExecStats()
    rc = lib.mmx_stream_matvec_batch(str(path).encode(), offset, tbytes, budget.handle,
                                     c.byref(params), c.byref(st))
    return rc, st


# --- synthetic formats ------------------------------------------------------
def pack_half(x):
    return struct.pack('<e', x)


def make_q4_1_payload(cols, rows, seed=1):
    assert cols % 32 == 0
    rnd = random.Random(seed)
    out = bytearray()
    for r in range(rows):
        for b in range(cols // 32):
            d = 0.0625 + 0.03125 * ((r * 3 + b) % 5)
            m = -0.25 + 0.125 * ((r + b * 7) % 4)
            out += pack_half(d) + pack_half(m)
            for j in range(16):
                lo = (r * 5 + b * 3 + j * 7 + rnd.randrange(1, 7)) % 16
                hi = (r * 11 + b * 5 + j * 3 + rnd.randrange(0, 5)) % 16
                out.append(lo | (hi << 4))
    return bytes(out)


def make_q4_0_payload(cols, rows, seed=2):
    assert cols % 32 == 0
    rnd = random.Random(seed)
    out = bytearray()
    for r in range(rows):
        for b in range(cols // 32):
            d = 0.0625 + 0.03125 * ((r + b * 2) % 5)
            out += pack_half(d)
            for j in range(16):
                lo = (r * 7 + b + j * 5 + rnd.randrange(0, 9)) % 16
                hi = (r * 3 + b * 9 + j * 11 + rnd.randrange(0, 9)) % 16
                out.append(lo | (hi << 4))
    return bytes(out)


def make_f32_payload(cols, rows, seed=3):
    rnd = random.Random(seed)
    vals = [f32(rnd.uniform(-1.5, 1.5)) for _ in range(cols * rows)]
    return struct.pack(f'<{len(vals)}f', *vals)


def decode_rows(ptype, payload, cols, rows):
    row_bytes = {0: cols * 4, 2: (cols // 32) * 18, 3: (cols // 32) * 20}[ptype]
    all_rows = []
    for r in range(rows):
        raw = payload[r * row_bytes:(r + 1) * row_bytes]
        if ptype == 0:
            vals = list(struct.unpack(f'<{cols}f', raw))
        elif ptype == 2:
            vals = []
            for b in range(cols // 32):
                p = raw[b * 18:(b + 1) * 18]
                d = struct.unpack('<e', p[:2])[0]
                qs = p[2:]
                vals.extend(d * ((qs[j] & 15) - 8) for j in range(16))
                vals.extend(d * ((qs[j] >> 4) - 8) for j in range(16))
        else:
            vals = []
            for b in range(cols // 32):
                p = raw[b * 20:(b + 1) * 20]
                d, m = struct.unpack('<ee', p[:4])
                qs = p[4:]
                vals.extend(d * (qs[j] & 15) + m for j in range(16))
                vals.extend(d * (qs[j] >> 4) + m for j in range(16))
        all_rows.append(vals)
    return all_rows


def ref_batch_matvec(ptype, payload, cols, rows, x, P):
    rows_vals = decode_rows(ptype, payload, cols, rows)
    out = [0.0] * (P * rows)
    for k in range(P):
        xp = x[k * cols:(k + 1) * cols]
        for r in range(rows):
            w = rows_vals[r]
            out[k * rows + r] = f32(sum(w[i] * xp[i] for i in range(cols)))
    return out


def write_payload(payload, pad=64):
    fd, path = tempfile.mkstemp(prefix='mmx_v04_', dir='/tmp/opencode')
    with os.fdopen(fd, 'wb') as f:
        f.write(b'\xa5' * pad)
        f.write(payload)
    return path, pad


def assert_close_seq(got, ref, atol, rtol, label):
    assert len(got) == len(ref), (label, len(got), len(ref))
    ma = 0.0
    mr = 0.0
    for i, (a, b) in enumerate(zip(got, ref)):
        if not (math.isfinite(a) and math.isfinite(b)):
            raise AssertionError(f'{label}[{i}] non-finite got={a} ref={b}')
        d = abs(a - b)
        thr = atol + rtol * abs(b)
        if d > thr:
            raise AssertionError(f'{label}[{i}] got={a!r} ref={b!r} abs={d:.3e} thr={thr:.3e}')
        ma = max(ma, d)
        mr = max(mr, d / max(1e-12, abs(b)))
    return ma, mr


class OwnedV04KernelTests(unittest.TestCase):
    def setUp(self):
        lib.mmx_fault_reset()

    def test_v04_kernel_registry_and_row_bytes(self):
        print('\n[MicroMaxxer-OWNED] v0.4 native kernel registry (F32/Q4_0/Q4_1)', flush=True)
        self.assertEqual(lib.mmx_kernel_supported(3), 0)  # legacy unchanged
        self.assertEqual(lib.mmx_kernel_supported_v04(3), 1)
        for t, exp in ((0, 1), (2, 1), (3, 1), (1, 0), (8, 0), (14, 0), (999, 0)):
            self.assertEqual(lib.mmx_kernel_supported_v04(t), exp, t)
        rb = c.c_uint64()
        self.assertEqual(lib.mmx_kernel_row_bytes_v04(3, 6144, c.byref(rb)), 0)
        self.assertEqual(rb.value, 6144 // 32 * 20)
        self.assertEqual(lib.mmx_kernel_row_bytes_v04(2, 6144, c.byref(rb)), 0)
        self.assertEqual(rb.value, 6144 // 32 * 18)
        self.assertEqual(lib.mmx_kernel_row_bytes_v04(0, 33, c.byref(rb)), 0)
        self.assertEqual(rb.value, 33 * 4)
        self.assertEqual(lib.mmx_kernel_row_bytes_v04(2, 33, c.byref(rb)), MMX_E_INVALID)
        self.assertEqual(lib.mmx_kernel_row_bytes_v04(0, 0, c.byref(rb)), MMX_E_INVALID)
        self.assertEqual(lib.mmx_kernel_row_bytes_v04(0, 4, None), MMX_E_INVALID)
        for t in (1, 8, 14, 999):
            self.assertEqual(lib.mmx_kernel_row_bytes_v04(t, 64, c.byref(rb)), MMX_E_UNSUPPORTED)
        # Legacy gate remains F32/Q4_0 only.
        self.assertEqual(lib.mmx_kernel_row_bytes(3, 6144, c.byref(rb)), MMX_E_UNSUPPORTED)
        self.assertEqual(lib.mmx_kernel_row_bytes(2, 64, c.byref(rb)), 0)
        self.assertEqual(rb.value, 2 * 18)


class OwnedV04BudgetTests(unittest.TestCase):
    def test_v04_budget_9_categories_and_legacy_compat(self):
        print('\n[MicroMaxxer-OWNED] 9-category MemoryBudget ABI', flush=True)
        with BudgetV04(2000, [200] * 9) as b:
            for cat in range(9):
                self.assertEqual(lib.mmx_budget_v04_reserve(b.handle, cat, 200), 0, cat)
                s = b.stats()
                self.assertEqual(s.current[cat], 200)
                self.assertEqual(s.peak[cat], 200)
                self.assertEqual(s.total_current, 200 * (cat + 1))
                self.assertEqual(lib.mmx_budget_v04_reserve(b.handle, cat, 1), MMX_E_BUDGET)
            s = b.stats()
            self.assertEqual(s.total_current, 1800)
            self.assertEqual(s.total_peak, 1800)
            self.assertGreaterEqual(s.rejected_reservations, 9)
            # total limit enforcement
            self.assertEqual(lib.mmx_budget_v04_reserve(b.handle, 0, 201), MMX_E_BUDGET)
            for cat in range(9):
                self.assertEqual(lib.mmx_budget_v04_release(b.handle, cat, 200), 0)
            self.assertEqual(b.stats().total_current, 0)
            self.assertEqual(b.stats().total_peak, 1800)
            self.assertEqual(lib.mmx_budget_v04_reserve(b.handle, 9, 1), MMX_E_INVALID)
            self.assertEqual(lib.mmx_budget_v04_reserve(b.handle, -1, 1), MMX_E_INVALID)
            self.assertEqual(lib.mmx_budget_v04_release(b.handle, 0, 1), MMX_E_INVALID)
            # Legacy reserve wrapper only accepts legacy 0..4.
            self.assertEqual(lib.mmx_budget_reserve(b.handle, 5, 1), MMX_E_INVALID)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, 4, 10), 0)
            self.assertEqual(lib.mmx_budget_release(b.handle, 4, 10), 0)
            sl = BudgetStatsLegacy()
            self.assertEqual(lib.mmx_budget_get_stats(b.handle, c.byref(sl)), 0)
            self.assertEqual(sl.total_limit, 2000)
            # Total-limit-only rejection: category limit allows it, total does not.
        with BudgetV04(250, [250] * 9) as b:
            self.assertEqual(lib.mmx_budget_v04_reserve(b.handle, CAT_STATE, 200), 0)
            self.assertEqual(lib.mmx_budget_v04_reserve(b.handle, CAT_ACT, 100), MMX_E_BUDGET)
            s = b.stats()
            self.assertEqual(s.total_current, 200)
            self.assertEqual(s.total_peak, 200)
            self.assertEqual(s.rejected_reservations, 1)
            self.assertEqual(lib.mmx_budget_v04_release(b.handle, CAT_STATE, 200), 0)
            self.assertEqual(b.stats().total_current, 0)

        # Legacy-created budget: extended categories default to total_limit.
        cfg = BudgetCfgLegacy(1000, (c.c_uint64 * 5)(100, 100, 100, 100, 100))
        h = lib.mmx_budget_create(c.byref(cfg))
        self.assertTrue(h)
        try:
            s = BudgetStatsV04()
            self.assertEqual(lib.mmx_budget_get_stats_v04(h, c.byref(s)), 0)
            self.assertEqual(s.total_limit, 1000)
            self.assertEqual(lib.mmx_budget_v04_reserve(h, CAT_STATE, 600), 0)
            self.assertEqual(lib.mmx_budget_v04_reserve(h, CAT_HIDDEN, 500), MMX_E_BUDGET)
            self.assertEqual(lib.mmx_budget_v04_release(h, CAT_STATE, 600), 0)
            self.assertEqual(lib.mmx_budget_v04_get_stats(h, c.byref(s)), 0)
            self.assertEqual(s.total_peak, 600)
            self.assertEqual(s.rejected_reservations, 1)
        finally:
            lib.mmx_budget_destroy(h)
        self.assertIsNone(lib.mmx_budget_v04_create(None))
        cfg0 = BudgetCfgV04(0, (c.c_uint64 * 9)())
        self.assertIsNone(lib.mmx_budget_v04_create(c.byref(cfg0)))


class OwnedV04BatchMatvecTests(unittest.TestCase):
    def setUp(self):
        lib.mmx_fault_reset()
        self.tmp_paths = []

    def tearDown(self):
        for p in self.tmp_paths:
            try:
                os.unlink(p)
            except OSError:
                pass
        lib.mmx_fault_reset()

    def _tmp(self, payload):
        p, pad = write_payload(payload)
        self.tmp_paths.append(p)
        return p, pad

    def test_q4_1_batch_all_tile_worker_buffer_configs(self):
        print('\n[MicroMaxxer-OWNED] native Q4_1 + multi-position batch matvec vs double ref', flush=True)
        cols, rows = 64, 7
        payload = make_q4_1_payload(cols, rows, seed=11)
        path, pad = self._tmp(payload)
        rnd = random.Random(7)
        P = 4
        xlist = [f32(rnd.uniform(-1.0, 1.0)) for _ in range(P * cols)]
        ref = ref_batch_matvec(3, payload, cols, rows, xlist, P)
        expected_peak = rows * ((cols // 32) * 20)
        self.assertEqual(len(payload), expected_peak)
        with BudgetV04(1 << 20) as b:
            baselines = {}
            for p in (1, 2, 3, 4):
                xa = (c.c_float * (p * cols))(*xlist[:p * cols])
                refp = ref_batch_matvec(3, payload, cols, rows, xlist[:p * cols], p)
                for tile in (1, 7, 19, 20, 40, 41, 280, 4096):
                    for buffers in (1, 2):
                        for workers in (1, 2):
                            y = (c.c_float * (p * rows))()
                            rc, st = call_batch(path, pad, len(payload), b, 3, cols, rows,
                                                xa, y, p, 0, len(payload), tile,
                                                buffers, workers)
                            tag = (p, tile, buffers, workers)
                            self.assertEqual(rc, 0, (tag, st.error))
                            self.assertEqual(st.error, 0, tag)
                            self.assertEqual(st.rows_processed, rows * p, tag)
                            self.assertEqual(st.bytes_read, len(payload), tag)
                            self.assertEqual(st.tile_size, tile, tag)
                            self.assertEqual(st.workers, workers, tag)
                            self.assertEqual(st.buffer_count, buffers, tag)
                            self.assertEqual(b.stats().total_current, 0, tag)
                            self.assertLessEqual(st.staging_slots_peak_sum,
                                                 workers * buffers, tag)
                            assert_close_seq(list(y), refp, 2e-5, 1e-4, str(tag))
                            if p not in baselines:
                                baselines[p] = bytes(y)
                            else:
                                self.assertEqual(bytes(y), baselines[p], tag)
            # Row-aligned subset: selected rows are written per position, other rows untouched.
            for p in (1, 3):
                xa = (c.c_float * (p * cols))(*xlist[:p * cols])
                refp = ref_batch_matvec(3, payload, cols, rows, xlist[:p * cols], p)
                roff = 2 * ((cols // 32) * 20)
                rlen = 3 * ((cols // 32) * 20)
                for workers in (1, 2):
                    for buffers in (1, 2):
                        y = (c.c_float * (p * rows))(*([-99.0] * (p * rows)))
                        rc, st = call_batch(path, pad, len(payload), b, 3, cols, rows,
                                            xa, y, p, roff, rlen, 17, buffers, workers)
                        self.assertEqual(rc, 0, (p, workers, st.error))
                        self.assertEqual(st.bytes_read, rlen)
                        self.assertEqual(st.rows_processed, 3 * p)
                        for k in range(p):
                            for r in range(rows):
                                got = y[k * rows + r]
                                if 2 <= r < 5:
                                    exp = refp[k * rows + r]
                                    self.assertLessEqual(abs(got - exp), 2e-5 + 1e-4 * abs(exp))
                                else:
                                    self.assertEqual(got, -99.0, (p, k, r))
                        self.assertEqual(b.stats().total_current, 0)

    def test_f32_and_q4_0_batch_paths(self):
        print('\n[MicroMaxxer-OWNED] F32/Q4_0 multi-position batch path', flush=True)
        cols, rows, P = 64, 5, 3
        rnd = random.Random(21)
        xlist = [f32(rnd.uniform(-1.0, 1.0)) for _ in range(P * cols)]
        xa = (c.c_float * (P * cols))(*xlist)
        with BudgetV04(1 << 20) as b:
            for ptype, payload in ((0, make_f32_payload(cols, rows)),
                                   (2, make_q4_0_payload(cols, rows))):
                path, pad = self._tmp(payload)
                ref = ref_batch_matvec(ptype, payload, cols, rows, xlist, P)
                baseline = None
                for tile in (1, 4, 7, 36, 64, 4096):
                    for buffers in (1, 2):
                        for workers in (1, 2):
                            y = (c.c_float * (P * rows))()
                            rc, st = call_batch(path, pad, len(payload), b, ptype, cols,
                                                rows, xa, y, P, 0, len(payload), tile,
                                                buffers, workers)
                            self.assertEqual(rc, 0, (ptype, tile, buffers, workers, st.error))
                            self.assertEqual(st.bytes_read, len(payload))
                            self.assertEqual(st.rows_processed, rows * P)
                            assert_close_seq(list(y), ref, 2e-5, 1e-4, f'type{ptype}')
                            if baseline is None:
                                baseline = bytes(y)
                            else:
                                self.assertEqual(bytes(y), baseline)
                            self.assertEqual(b.stats().total_current, 0)

    def test_batch_validation_unsupported_and_budget(self):
        print('\n[MicroMaxxer-OWNED] batch matvec validation, unsupported formats, budget cleanup', flush=True)
        cols, rows, P = 64, 4, 2
        payload = make_q4_1_payload(cols, rows)
        path, pad = self._tmp(payload)
        x = (c.c_float * (P * cols))(*([0.25] * (P * cols)))
        y = (c.c_float * (P * rows))(*([123.0] * (P * rows)))
        with BudgetV04(1 << 20) as b:
            # Unsupported Q6_K type rejected before any read.
            before = b.stats()
            rc, st = call_batch(path, pad, len(payload), b, 14, cols, rows, x, y, P,
                                0, len(payload), 64, 1, 1)
            self.assertEqual(rc, MMX_E_UNSUPPORTED)
            self.assertEqual(st.error, MMX_E_UNSUPPORTED)
            self.assertEqual(st.bytes_read, 0)
            self.assertEqual(list(y), [123.0] * (P * rows))
            self.assertEqual(list(b.stats().current), list(before.current))
            # Bad n_positions / tile / buffers / workers / unaligned / sizes.
            for kwargs, code in [
                (dict(P=0), MMX_E_INVALID), (dict(P=17), MMX_E_INVALID),
                (dict(tile=0), MMX_E_INVALID), (dict(buffers=0), MMX_E_INVALID),
                (dict(buffers=3), MMX_E_INVALID), (dict(workers=0), MMX_E_INVALID),
                (dict(workers=3), MMX_E_INVALID), (dict(roff=1), MMX_E_RANGE),
                (dict(rlen=1), MMX_E_RANGE), (dict(rlen=len(payload) + 1), MMX_E_RANGE),
            ]:
                rc, st = call_batch(path, pad, len(payload), b, 3, cols, rows, x, y,
                                    kwargs.get('P', P), kwargs.get('roff', 0),
                                    kwargs.get('rlen', len(payload)),
                                    kwargs.get('tile', 64), kwargs.get('buffers', 1),
                                    kwargs.get('workers', 1))
                self.assertEqual(rc, code, kwargs)
                self.assertEqual(st.error, code, kwargs)
                self.assertEqual(b.stats().total_current, 0, kwargs)
            # budgets: total too small and category too small reject and release.
            for total, limits in ((1, [1] * 9),
                                  (1 << 20, [1] + [1 << 20] * 8)):
                with BudgetV04(total, limits) as small:
                    rc, st = call_batch(path, pad, len(payload), small, 3, cols, rows,
                                        x, y, P, 0, len(payload), 64, 1, 1)
                    self.assertEqual(rc, MMX_E_BUDGET)
                    self.assertEqual(st.error, MMX_E_BUDGET)
                    ss = small.stats()
                    self.assertGreater(ss.rejected_reservations, 0)
                    self.assertEqual(ss.total_current, 0)
            self.assertEqual(list(y), [123.0] * (P * rows))

    def test_batch_cancellation_and_fault_cleanup(self):
        print('\n[MicroMaxxer-OWNED] batch matvec cancellation, I/O and thread-start fault cleanup', flush=True)
        cols, rows, P = 64, 4, 2
        payload = make_q4_1_payload(cols, rows)
        path, pad = self._tmp(payload)
        x = (c.c_float * (P * cols))(*([0.25] * (P * cols)))
        y = (c.c_float * (P * rows))(*([77.0] * (P * rows)))
        with BudgetV04(1 << 20) as b:
            # pre-cancelled
            flag = c.c_int32(1)
            rc, st = call_batch(path, pad, len(payload), b, 3, cols, rows, x, y, P,
                                0, len(payload), 64, 2, 2, c.byref(flag))
            self.assertEqual(rc, MMX_E_CANCELLED)
            self.assertEqual(st.error, MMX_E_CANCELLED)
            self.assertEqual(b.stats().total_current, 0)
            self.assertEqual(list(y), [77.0] * (P * rows))
            # mid-run cancellation with delayed I/O
            flag = c.c_int32(0)
            lib.mmx_fault_set_io(5, -1, 100000)  # 100 ms per pread slice
            timer = threading.Timer(0.03, lambda: setattr(flag, 'value', 1))
            timer.start()
            t0 = time.monotonic()
            rc, st = call_batch(path, pad, len(payload), b, 3, cols, rows, x, y, P,
                                0, len(payload), 16, 2, 2, c.byref(flag))
            elapsed = time.monotonic() - t0
            timer.cancel()
            timer.join(timeout=1.0)
            lib.mmx_fault_reset()
            self.assertEqual(rc, MMX_E_CANCELLED)
            self.assertEqual(st.error, MMX_E_CANCELLED)
            self.assertLess(elapsed, 2.0)
            self.assertEqual(b.stats().total_current, 0)
            # I/O error injected once
            fdb, thb = fd_count(), thread_count()
            lib.mmx_fault_set_io(3, 1, 0)
            rc, st = call_batch(path, pad, len(payload), b, 3, cols, rows, x, y, P,
                                0, len(payload), 64, 2, 2)
            lib.mmx_fault_reset()
            self.assertEqual(rc, MMX_E_IO)
            self.assertEqual(st.error, MMX_E_IO)
            self.assertEqual(b.stats().total_current, 0)
            self.assertEqual((fd_count(), thread_count()), (fdb, thb))
            # Worker thread start failure
            fdb, thb = fd_count(), thread_count()
            lib.mmx_fault_set_thread_fail(2, 1)
            rc, st = call_batch(path, pad, len(payload), b, 3, cols, rows, x, y, P,
                                0, len(payload), 64, 2, 2)
            lib.mmx_fault_reset()
            self.assertEqual(rc, MMX_E_THREAD)
            self.assertEqual(b.stats().total_current, 0)
            self.assertEqual((fd_count(), thread_count()), (fdb, thb))


_DEFAULT = object()


class ReferenceBlockTests(unittest.TestCase):
    """Owned native block contrasted with independent double oracle."""

    @classmethod
    def setUpClass(cls):
        if not REAL_MODEL.exists():
            raise unittest.SkipTest('real 2B GGUF model not present')
        cls.model = GGUF(REAL_MODEL)
        cls.eps = cls.model.metadata['qwen35.attention.layer_norm_rms_epsilon']
        cls.specs = []
        for name in Q35_NAMES:
            t = next(x for x in cls.model.tensors if x['name'] == 'blk.0.' + name)
            dims = t['dims']
            ne0 = dims[0]
            ne1 = dims[1] if len(dims) > 1 else 1
            cls.specs.append((t['absolute'], t['bytes'], ne0, ne1, t['type'], name))
        assert sum(s[1] for s in cls.specs) == TOTAL_BYTES
        rnd = random.Random(404)
        cls.x4_list = [f32(math.sin(0.013 * i + 0.7) * 0.5) for i in range(4 * HIDDEN)]
        cls.conv_init_list = [f32(0.01 * math.sin(0.011 * i + 0.3)) for i in range(CONV_STATE_FLOATS)]
        cls.rec_init_list = [f32(0.002 * math.sin(0.007 * i + 0.5)) for i in range(REC_STATE_FLOATS)]
        cls.x4 = (c.c_float * (4 * HIDDEN))(*cls.x4_list)
        cls.conv_init = (c.c_float * CONV_STATE_FLOATS)(*cls.conv_init_list)
        cls.rec_init = (c.c_float * REC_STATE_FLOATS)(*cls.rec_init_list)
        cls._oracle_cache = {}

    @classmethod
    def tearDownClass(cls):
        cls.model.close()

    def setUp(self):
        lib.mmx_fault_reset()
        print(f'\n[MicroMaxxer-OWNED+INDEPENDENT-DOUBLE-ORACLE] {self.id()}', flush=True)

    def _desc(self, overrides=None):
        td = (TensorDesc * 14)()
        od = (OracleDesc * 14)()
        for i, (off, nb, ne0, ne1, typ, _name) in enumerate(self.specs):
            vals = [off, nb, ne0, ne1, typ]
            if overrides and i in overrides:
                for k, v in overrides[i].items():
                    vals[k] = v
            td[i] = TensorDesc(vals[0], vals[1], vals[2], vals[3], vals[4], 0)
            od[i] = OracleDesc(vals[0], vals[1], vals[2], vals[3], vals[4], 0)
        return td, od

    def _call_block(self, budget, P=4, x=None, conv0=_DEFAULT, rec0=_DEFAULT,
                    tile=1 << 20, buffers=2, workers=2, cancel=None, trace=True,
                    out=None, conv_out=None, rec_out=None, trace_arrays=None,
                    path=None, block_index=0, eps=None, tensor_overrides=None,
                    out_stats=True):
        if conv0 is _DEFAULT:
            conv0 = self.conv_init
        if rec0 is _DEFAULT:
            rec0 = self.rec_init
        if x is None:
            x = self.x4 if P == 4 else (c.c_float * (P * HIDDEN))(
                *self.x4_list[:P * HIDDEN])
        td, _ = self._desc(tensor_overrides)
        if out is None:
            out = (c.c_float * (P * HIDDEN))()
        if conv_out is None:
            conv_out = (c.c_float * CONV_STATE_FLOATS)()
        if rec_out is None:
            rec_out = (c.c_float * (REC_STATE_FLOATS))()
        if trace_arrays is None:
            trace_arrays = {}
            if trace is True:
                trace = list(TRACE_FIELDS)
            elif trace is None:
                trace = []
            for name in trace:
                trace_arrays[name] = (c.c_float * (P * TRACE_WIDTH[name]))()
        tptr = [c.cast(trace_arrays[n], c.POINTER(c.c_float)) if n in trace_arrays else None
                for n in TRACE_FIELDS]
        tr = Trace(*tptr)
        params = BlockParams()
        params.path = str(path if path is not None else REAL_MODEL).encode()
        params.tensors = td
        params.block_index = block_index
        params.n_positions = P
        params.tile_size = tile
        params.buffer_count = buffers
        params.workers = workers
        params.rms_eps = eps if eps is not None else self.eps
        params.cancel_flag = None if cancel is None else c.cast(cancel, c.POINTER(c.c_int32))
        inp = Inputs(
            c.cast(x, c.POINTER(c.c_float)),
            None if conv0 is None else c.cast(conv0, c.POINTER(c.c_float)),
            None if rec0 is None else c.cast(rec0, c.POINTER(c.c_float)),
        )
        outp = Outputs(
            c.cast(out, c.POINTER(c.c_float)),
            c.cast(conv_out, c.POINTER(c.c_float)),
            c.cast(rec_out, c.POINTER(c.c_float)),
        )
        st = BlockStats()
        tsp = c.byref(st) if out_stats else None
        rc = lib.mmx_qwen35_block_run(c.byref(params), c.byref(inp), c.byref(outp),
                                      c.byref(tr), budget.handle, tsp)
        return {'rc': rc, 'stats': st, 'out': out, 'conv': conv_out, 'rec': rec_out,
                'trace': trace_arrays, 'params': params, 'td': td, 'x': x,
                'conv0': conv0, 'rec0': rec0}

    def _oracle_block(self, P=4, x=None, conv0=None, rec0=None, zero_state=False):
        if zero_state:
            key = (P, 'zero')
        else:
            key = (P, 'nonzero')
        if key in self._oracle_cache:
            return self._oracle_cache[key]
        if x is None:
            x = self.x4 if P == 4 else (c.c_float * (P * HIDDEN))(
                *self.x4_list[:P * HIDDEN])
        if zero_state:
            conv0 = None
            rec0 = None
        else:
            conv0 = self.conv_init if conv0 is None else conv0
            rec0 = self.rec_init if rec0 is None else rec0
        _, od = self._desc()
        tr_arrays = {n: (c.c_float * (P * TRACE_WIDTH[n]))() for n in TRACE_FIELDS}
        conv_out = (c.c_float * CONV_STATE_FLOATS)()
        rec_out = (c.c_float * (REC_STATE_FLOATS))()
        block_out = tr_arrays['block_out']
        oio = OracleIo(
            c.cast(x, c.POINTER(c.c_float)),
            None if conv0 is None else c.cast(conv0, c.POINTER(c.c_float)),
            None if rec0 is None else c.cast(rec0, c.POINTER(c.c_float)),
            c.cast(conv_out, c.POINTER(c.c_float)),
            c.cast(rec_out, c.POINTER(c.c_float)),
            *[c.cast(tr_arrays[n], c.POINTER(c.c_float)) for n in TRACE_FIELDS])
        oparams = OracleParams(str(REAL_MODEL).encode(), od, P, self.eps)
        orc = oracle.oracle_qwen35_block(c.byref(oparams), c.byref(oio))
        self.assertEqual(orc, 0)
        res = {'trace': tr_arrays, 'conv': conv_out, 'rec': rec_out, 'out': block_out}
        self._oracle_cache[key] = res
        return res

    def _assert_block_matches_oracle(self, res, ref, P, atol=2e-5, rtol=1e-3):
        max_abs = 0.0
        max_rel = 0.0
        for name in TRACE_FIELDS:
            w = TRACE_WIDTH[name]
            got = res['trace'].get(name)
            if got is None:
                continue
            exp = ref['trace'][name]
            # Per sequence position, per operator trace.
            for t in range(P):
                g = list(got[t * w:(t + 1) * w])
                r = list(exp[t * w:(t + 1) * w])
                ma, mr = assert_close_seq(g, r, atol, rtol, f'{name}[pos={t}]')
                max_abs = max(max_abs, ma)
                max_rel = max(max_rel, mr)
        # Final states are also per-position delivered (end-of-sequence) state.
        ma, mr = assert_close_seq(list(res['conv']), list(ref['conv']), atol, rtol,
                                  'conv_state_out')
        max_abs = max(max_abs, ma)
        ma, mr = assert_close_seq(list(res['rec']), list(ref['rec']), atol, rtol,
                                  'rec_state_out')
        max_abs = max(max_abs, ma)
        print(f'  oracle comparison: max_abs={max_abs:.3e} max_rel={max_rel:.3e} '
              f'P={P} atol={atol} rtol={rtol}', flush=True)
        return max_abs, max_rel

    def _assert_all_traces_bitwise(self, a, b, P):
        for name in TRACE_FIELDS:
            if name in a['trace'] and name in b['trace']:
                self.assertEqual(bytes(a['trace'][name]), bytes(b['trace'][name]), name)
        self.assertEqual(bytes(a['out']), bytes(b['out']))
        self.assertEqual(bytes(a['conv']), bytes(b['conv']))
        self.assertEqual(bytes(a['rec']), bytes(b['rec']))

    def test_block_4pos_every_intermediate_vs_oracle(self):
        print('\n[MicroMaxxer-OWNED] real GGUF block-0, P=4, nonzero state, all traces', flush=True)
        P, tile, buffers, workers = 4, 1 << 20, 2, 2
        limits = make_block_limits(P, tile, buffers, workers)
        limits = [64 << 20] * 9
        ref = self._oracle_block(P)
        fdb, thb = fd_count(), thread_count()
        with BudgetV04(64 << 20, limits) as b:
            res = self._call_block(b, P=P, tile=tile, buffers=buffers, workers=workers)
            st = res['stats']
            self.assertEqual(res['rc'], 0, st.error)
            self.assertEqual(st.error, 0)
            self.assertEqual(st.n_positions, P)
            self.assertEqual(st.tile_size, tile)
            self.assertEqual(st.workers, workers)
            self.assertEqual(st.buffer_count, buffers)
            self.assertEqual(st.weight_bytes_read, TOTAL_BYTES)
            self.assertEqual(st.matrix_bytes_read, MATRIX_BYTES)
            self.assertEqual(st.small_weight_bytes_read, SMALL_BYTES)
            self.assertEqual(st.matvec_calls, 8)
            self.assertEqual(st.stream_calls, 6 + 8 * workers)
            self.assertEqual(st.rows_processed, P * MATRIX_ROWS)
            self.assertEqual(st.runtime_owned_small_weight_cache_bytes, SMALL_BYTES)
            self.assertEqual(st.runtime_owned_state_bytes, STATE_BYTES)
            self.assertEqual(st.runtime_owned_activation_bytes, P * ACT_FLOATS_PER_POS * 4)
            self.assertEqual(st.caller_owned_input_bytes, P * HIDDEN * 4)
            self.assertEqual(st.caller_owned_output_bytes, P * HIDDEN * 4)
            self.assertEqual(st.caller_owned_initial_state_bytes, STATE_BYTES)
            self.assertEqual(st.caller_owned_final_state_bytes, STATE_BYTES)
            self.assertEqual(st.caller_owned_trace_bytes, P * ACT_FLOATS_PER_POS * 4)
            self.assertEqual(st.runtime_budget_rejected, 0)
            self.assertEqual(st.runtime_total_peak_bytes,
                             expected_block_peak(P, tile, buffers, workers))
            self.assertGreater(st.wall_ns, 0)
            self.assertEqual(sum(st.phase_ns) > 0, True)
            self.assertGreater(st.compute_ns, 0)
            self.assertGreater(st.io_ns, 0)
            self.assertGreater(st.tiles, 0)
            self.assertGreater(st.staging_slots_peak, 0)
            self.assertLessEqual(st.staging_slots_peak, workers * buffers)
            self.assertGreater(st.staging_bytes_peak, 0)
            self.assertEqual(b.stats().total_current, 0)
            bs = b.stats()
            self.assertEqual(bs.peak[CAT_STAGING], workers * buffers * tile)
            self.assertEqual(bs.peak[CAT_CACHE], SMALL_BYTES)
            self.assertEqual(bs.peak[CAT_META], workers * 4096)
            self.assertEqual(bs.peak[CAT_KERNEL], workers * 512)
            self.assertEqual(bs.peak[CAT_ACT], P * ACT_FLOATS_PER_POS * 4)
            self.assertEqual(bs.peak[CAT_STATE], STATE_BYTES)
            self.assertEqual(bs.peak[CAT_READER], 0)
            self.assertEqual(bs.peak[CAT_KV], 0)
            self.assertEqual(bs.peak[CAT_HIDDEN], 0)
            self.assertGreater(max(abs(v) for v in res['out']), 1e-4)
            self._assert_block_matches_oracle(res, ref, P)
            self.assertEqual((fd_count(), thread_count()), (fdb, thb))
        # out_stats=NULL is allowed.
        with BudgetV04(64 << 20, limits) as b:
            res = self._call_block(b, P=P, tile=tile, buffers=buffers, workers=workers,
                                   trace=None, out_stats=False)
            self.assertEqual(res['rc'], 0)
            self.assertEqual(b.stats().total_current, 0)

    def test_block_multiple_configs_deterministic(self):
        print('\n[MicroMaxxer-OWNED] tile sizes x worker counts x buffers, bitwise deterministic', flush=True)
        P = 4
        ref = self._oracle_block(P)
        configs = [
            (65536, 2, 1), (65536, 2, 2), (262144, 1, 1), (262144, 1, 2),
            (1048576, 2, 2),
        ]
        baseline = None
        for tile, buffers, workers in configs:
            # Fresh budget per configuration so total_peak reflects this config
            # only (the same Budget object retains its historical peak).
            with BudgetV04(64 << 20, [64 << 20] * 9) as b:
                res = self._call_block(b, P=P, tile=tile, buffers=buffers, workers=workers)
                tag = (tile, buffers, workers)
                self.assertEqual(res['rc'], 0, (tag, res['stats'].error))
                st = res['stats']
                self.assertEqual(st.weight_bytes_read, TOTAL_BYTES, tag)
                self.assertEqual(st.stream_calls, 6 + 8 * workers, tag)
                self.assertEqual(st.runtime_total_peak_bytes,
                                 expected_block_peak(P, tile, buffers, workers), tag)
                self.assertEqual(st.runtime_budget_rejected, 0, tag)
                self.assertEqual(b.stats().total_current, 0, tag)
                self._assert_block_matches_oracle(res, ref, P)
                if baseline is None:
                    baseline = res
                else:
                    self._assert_all_traces_bitwise(baseline, res, P)

    def test_block_state_updates_incremental_chain_bitwise(self):
        print('\n[MicroMaxxer-OWNED] state updates: P=4 vs chained P=1 and P=2+2', flush=True)
        P = 4
        ref = self._oracle_block(P)
        with BudgetV04(64 << 20, [64 << 20] * 9) as b:
            full = self._call_block(b, P=4, tile=262144, buffers=2, workers=2)
            self.assertEqual(full['rc'], 0, full['stats'].error)
            self._assert_block_matches_oracle(full, ref, 4)
            fdb, thb = fd_count(), thread_count()

            def chain(step):
                cstate = (c.c_float * CONV_STATE_FLOATS)(*self.conv_init_list)
                rstate = (c.c_float * (REC_STATE_FLOATS))(*self.rec_init_list)
                outputs = []
                traces = []
                for start in range(0, 4, step):
                    xseg = (c.c_float * (step * HIDDEN))(
                        *self.x4_list[start * HIDDEN:(start + step) * HIDDEN])
                    r = self._call_block(b, P=step, x=xseg, conv0=cstate, rec0=rstate,
                                         tile=262144, buffers=2, workers=2)
                    self.assertEqual(r['rc'], 0, (step, start, r['stats'].error))
                    outputs.append(r['out'])
                    traces.append({n: r['trace'][n] for n in TRACE_FIELDS})
                    cstate = r['conv']
                    rstate = r['rec']
                return outputs, traces, cstate, rstate

            for step in (1, 2):
                outputs, traces, cstate, rstate = chain(step)
                self.assertEqual(array_bytes(cstate), array_bytes(full['conv']), f'step={step} conv')
                self.assertEqual(array_bytes(rstate), array_bytes(full['rec']), f'step={step} rec')
                for t in range(4):
                    chunk_idx = t // step
                    local = t % step
                    self.assertEqual(
                        array_bytes(outputs[chunk_idx], local * HIDDEN, HIDDEN),
                        array_bytes(full['out'], t * HIDDEN, HIDDEN),
                        f'step={step} out token={t}')
                    for name in TRACE_FIELDS:
                        w = TRACE_WIDTH[name]
                        got = array_bytes(traces[chunk_idx][name], local * w, w)
                        exp = array_bytes(full['trace'][name], t * w, w)
                        self.assertEqual(got, exp, f'step={step} {name} token={t}')
                self.assertEqual(b.stats().total_current, 0)
            self.assertEqual((fd_count(), thread_count()), (fdb, thb))

    def test_block_zero_initial_state_and_partial_trace(self):
        print('\n[MicroMaxxer-OWNED] NULL initial state = zeros; partial trace pointers', flush=True)
        P = 4
        ref_zero = self._oracle_block(P, zero_state=True)
        names = ['attn_norm', 'conv_out', 'gdn_out', 'ffn_act']
        with BudgetV04(64 << 20, [64 << 20] * 9) as b:
            res = self._call_block(b, P=P, conv0=None, rec0=None, tile=262144,
                                   buffers=2, workers=1, trace=names)
            self.assertEqual(res['rc'], 0, res['stats'].error)
            st = res['stats']
            self.assertEqual(st.caller_owned_initial_state_bytes, 0)
            self.assertEqual(st.caller_owned_final_state_bytes, STATE_BYTES)
            self.assertEqual(st.caller_owned_trace_bytes,
                             sum(TRACE_WIDTH[n] for n in names) * P * 4)
            self.assertEqual(sorted(res['trace'].keys()), sorted(names))
            self._assert_block_matches_oracle(res, ref_zero, P)
            # Zero-state outputs differ from nonzero-state baseline.
            full = self._call_block(b, P=P, tile=262144, buffers=2, workers=1, trace=None)
            self.assertEqual(full['rc'], 0)
            self.assertTrue(array_bytes(res['out']) != array_bytes(full['out']))
            # With P=4 the three initial conv columns shift fully out of the
            # conv state window, so final conv_state_out is init-independent.
            self.assertEqual(array_bytes(res['conv']), array_bytes(full['conv']))
            self.assertEqual(b.stats().total_current, 0)

    def test_block_budget_enforcement_and_output_untouched(self):
        print('\n[MicroMaxxer-OWNED] exact budget peak, one-byte-short rejection, untouched outputs', flush=True)
        P, tile, buffers, workers = 4, 1 << 20, 2, 2
        exact_peak = expected_block_peak(P, tile, buffers, workers)
        exact_limits = [
            workers * buffers * tile, 0, SMALL_BYTES, workers * 4096, workers * 512,
            P * ACT_FLOATS_PER_POS * 4, STATE_BYTES, 0, 0,
        ]
        with BudgetV04(exact_peak, exact_limits) as b:
            res = self._call_block(b, P=P, tile=tile, buffers=buffers, workers=workers,
                                   trace=None)
            self.assertEqual(res['rc'], 0, res['stats'].error)
            self.assertEqual(res['stats'].runtime_total_peak_bytes, exact_peak)
            self.assertEqual(res['stats'].runtime_budget_rejected, 0)
            self.assertEqual(b.stats().total_current, 0)
            baseline_out = bytes(res['out'])
        # total one byte short
        with BudgetV04(exact_peak - 1, exact_limits) as b:
            sentinel_out = (c.c_float * (P * HIDDEN))(*([-321.0] * (P * HIDDEN)))
            sentinel_conv = (c.c_float * CONV_STATE_FLOATS)(*([-321.0] * CONV_STATE_FLOATS))
            sentinel_rec = (c.c_float * (REC_STATE_FLOATS))(*([-321.0] * REC_STATE_FLOATS))
            sentinel_tr = {n: (c.c_float * (P * TRACE_WIDTH[n]))(*([-321.0] * (P * TRACE_WIDTH[n])))
                           for n in ('attn_norm', 'gdn_out', 'block_out')}
            fdb, thb = fd_count(), thread_count()
            res = self._call_block(b, P=P, tile=tile, buffers=buffers, workers=workers,
                                   trace=('attn_norm', 'gdn_out', 'block_out'),
                                   out=sentinel_out, conv_out=sentinel_conv,
                                   rec_out=sentinel_rec, trace_arrays=sentinel_tr)
            self.assertEqual(res['rc'], MMX_E_BUDGET)
            self.assertEqual(res['stats'].error, MMX_E_BUDGET)
            self.assertGreater(res['stats'].runtime_budget_rejected, 0)
            self.assertEqual(b.stats().total_current, 0)
            self.assertEqual(list(res['out']), [-321.0] * (P * HIDDEN))
            self.assertEqual(list(res['conv']), [-321.0] * CONV_STATE_FLOATS)
            self.assertEqual(list(res['rec']), [-321.0] * REC_STATE_FLOATS)
            for n in sentinel_tr:
                self.assertEqual(set(res['trace'][n]), {-321.0}, n)
            self.assertEqual((fd_count(), thread_count()), (fdb, thb))
        # category-level shortfall (activation category) with total plenty
        bad = [64 << 20] * 9
        bad[CAT_ACT] = P * ACT_FLOATS_PER_POS * 4 - 1
        with BudgetV04(64 << 20, bad) as b:
            sentinel_out = (c.c_float * (P * HIDDEN))(*([-55.0] * (P * HIDDEN)))
            res = self._call_block(b, P=P, trace=None, out=sentinel_out)
            self.assertEqual(res['rc'], MMX_E_BUDGET)
            self.assertGreater(res['stats'].runtime_budget_rejected, 0)
            self.assertEqual(b.stats().total_current, 0)
            self.assertEqual(list(res['out']), [-55.0] * (P * HIDDEN))
        # budget object reusable at exact peak on repeat
        with BudgetV04(exact_peak, exact_limits) as b:
            for _ in range(2):
                res = self._call_block(b, P=P, tile=tile, buffers=buffers, workers=workers,
                                       trace=None)
                self.assertEqual(res['rc'], 0)
                self.assertEqual(bytes(res['out']), baseline_out)
                self.assertEqual(b.stats().total_current, 0)

    def test_block_failure_injection_cleanup_and_retry(self):
        print('\n[MicroMaxxer-OWNED] I/O fault, producer/worker thread fault cleanup, retry', flush=True)
        P = 4
        with BudgetV04(64 << 20, [64 << 20] * 9) as b:
            clean = self._call_block(b, P=P, trace=None)
            self.assertEqual(clean['rc'], 0, clean['stats'].error)
            clean_out = bytes(clean['out'])
            clean_conv = bytes(clean['conv'])
            clean_rec = bytes(clean['rec'])
            fdb, thb = fd_count(), thread_count()

            def sentinel_call():
                out = (c.c_float * (P * HIDDEN))(*([-777.0] * (P * HIDDEN)))
                conv = (c.c_float * CONV_STATE_FLOATS)(*([-777.0] * CONV_STATE_FLOATS))
                rec = (c.c_float * (REC_STATE_FLOATS))(*([-777.0] * REC_STATE_FLOATS))
                res = self._call_block(b, P=P, trace=None, out=out, conv_out=conv,
                                       rec_out=rec)
                self.assertEqual(list(res['out']), [-777.0] * (P * HIDDEN))
                self.assertEqual(list(res['conv']), [-777.0] * CONV_STATE_FLOATS)
                self.assertEqual(list(res['rec']), [-777.0] * REC_STATE_FLOATS)
                self.assertEqual(b.stats().total_current, 0)
                return res

            # I/O error once (first small tensor pread)
            lib.mmx_fault_set_io(3, 1, 0)
            res = sentinel_call()
            lib.mmx_fault_reset()
            self.assertEqual(res['rc'], MMX_E_IO)
            self.assertEqual(res['stats'].error, MMX_E_IO)
            self.assertEqual((fd_count(), thread_count()), (fdb, thb))

            # Producer thread start failure (first TileStream open)
            lib.mmx_fault_set_thread_fail(1, 1)
            res = sentinel_call()
            lib.mmx_fault_reset()
            self.assertEqual(res['rc'], MMX_E_THREAD)
            self.assertEqual(res['stats'].error, MMX_E_THREAD)
            self.assertEqual((fd_count(), thread_count()), (fdb, thb))

            # Worker thread start failure (first batch matvec after small loads)
            lib.mmx_fault_set_thread_fail(2, 1)
            res = sentinel_call()
            lib.mmx_fault_reset()
            self.assertEqual(res['rc'], MMX_E_THREAD)
            self.assertEqual(res['stats'].error, MMX_E_THREAD)
            self.assertEqual((fd_count(), thread_count()), (fdb, thb))

            # Short-read / EINTR injected I/O still succeeds correctly.
            lib.mmx_fault_set_io(1, 40, 0)
            faulted = self._call_block(b, P=P, trace=None)
            lib.mmx_fault_reset()
            self.assertEqual(faulted['rc'], 0, faulted['stats'].error)
            self.assertEqual(bytes(faulted['out']), clean_out)
            self.assertEqual(bytes(faulted['conv']), clean_conv)
            self.assertEqual(bytes(faulted['rec']), clean_rec)
            self.assertEqual((fd_count(), thread_count()), (fdb, thb))

            # Retry succeeds and matches.
            retry = self._call_block(b, P=P, trace=None)
            self.assertEqual(retry['rc'], 0)
            self.assertEqual(bytes(retry['out']), clean_out)
            self.assertEqual(b.stats().total_current, 0)

    def test_block_cancellation_and_cleanup(self):
        print('\n[MicroMaxxer-OWNED] external cancel flag: pre-cancel and mid-run cancel', flush=True)
        P = 4
        with BudgetV04(64 << 20, [64 << 20] * 9) as b:
            out = (c.c_float * (P * HIDDEN))(*([42.0] * (P * HIDDEN)))
            conv = (c.c_float * CONV_STATE_FLOATS)(*([42.0] * CONV_STATE_FLOATS))
            rec = (c.c_float * (REC_STATE_FLOATS))(*([42.0] * REC_STATE_FLOATS))
            flag = c.c_int32(1)
            res = self._call_block(b, P=P, cancel=c.byref(flag), trace=None,
                                   out=out, conv_out=conv, rec_out=rec)
            self.assertEqual(res['rc'], MMX_E_CANCELLED)
            self.assertEqual(res['stats'].error, MMX_E_CANCELLED)
            self.assertEqual(b.stats().total_current, 0)
            self.assertEqual(list(res['out']), [42.0] * (P * HIDDEN))
            self.assertEqual(list(res['conv']), [42.0] * CONV_STATE_FLOATS)
            self.assertEqual(list(res['rec']), [42.0] * REC_STATE_FLOATS)

            fdb, thb = fd_count(), thread_count()
            flag = c.c_int32(0)
            lib.mmx_fault_set_io(5, -1, 100000)  # 100 ms per pread slice
            timer = threading.Timer(0.03, lambda: setattr(flag, 'value', 1))
            timer.start()
            t0 = time.monotonic()
            res = self._call_block(b, P=P, cancel=c.byref(flag), trace=None,
                                   out=out, conv_out=conv, rec_out=rec)
            elapsed = time.monotonic() - t0
            timer.cancel()
            timer.join(timeout=1.0)
            lib.mmx_fault_reset()
            self.assertEqual(res['rc'], MMX_E_CANCELLED)
            self.assertEqual(res['stats'].error, MMX_E_CANCELLED)
            self.assertLess(elapsed, 2.5)
            self.assertEqual(b.stats().total_current, 0)
            self.assertEqual(list(res['out']), [42.0] * (P * HIDDEN))
            self.assertEqual(list(res['conv']), [42.0] * CONV_STATE_FLOATS)
            self.assertEqual(list(res['rec']), [42.0] * REC_STATE_FLOATS)
            self.assertEqual((fd_count(), thread_count()), (fdb, thb))

    def test_block_schema_validation_unsupported_and_missing_file(self):
        print('\n[MicroMaxxer-OWNED] block schema validation, unsupported type, bad inputs', flush=True)
        P = 4
        with BudgetV04(64 << 20, [64 << 20] * 9) as b:
            def expect_invalid(res, code=MMX_E_INVALID):
                self.assertEqual(res['rc'], code)
                self.assertEqual(res['stats'].error, code)
                self.assertEqual(b.stats().total_current, 0)
                self.assertEqual(res['stats'].weight_bytes_read, 0)

            sentinel = (c.c_float * (P * HIDDEN))(*([9.0] * (P * HIDDEN)))
            res = self._call_block(b, P=P, trace=None, out=sentinel, block_index=1)
            expect_invalid(res)
            self.assertEqual(list(res['out']), [9.0] * (P * HIDDEN))
            # unsupported Q6_K type for ffn_down (dims/bytes left as Q4_1 values)
            res = self._call_block(b, P=P, trace=None, out=sentinel,
                                   tensor_overrides={13: {4: 14}})
            expect_invalid(res, MMX_E_UNSUPPORTED)
            self.assertEqual(list(res['out']), [9.0] * (P * HIDDEN))
            # supported but wrong type -> invalid
            res = self._call_block(b, P=P, trace=None, out=sentinel,
                                   tensor_overrides={13: {4: 0}})
            expect_invalid(res, MMX_E_INVALID)
            # wrong dims / bytes / negative-ish eps / zero eps
            res = self._call_block(b, P=P, trace=None, out=sentinel,
                                   tensor_overrides={0: {2: 2047}})
            expect_invalid(res)
            res = self._call_block(b, P=P, trace=None, out=sentinel,
                                   tensor_overrides={0: {1: 8191}})
            expect_invalid(res)
            for eps in (0.0, -1.0, float('nan'), float('inf')):
                res = self._call_block(b, P=P, trace=None, out=sentinel, eps=eps)
                expect_invalid(res)
            # bad execution parameters
            for kw in (dict(P=0), dict(P=17), dict(tile=0), dict(buffers=0),
                       dict(buffers=3), dict(workers=0), dict(workers=3)):
                P_bad = kw.get('P', P)
                res = self._call_block(b, P=P_bad, trace=None,
                                       tile=kw.get('tile', 1 << 20),
                                       buffers=kw.get('buffers', 2),
                                       workers=kw.get('workers', 2))
                expect_invalid(res)
            # unaligned cancel flag pointer
            buf = c.create_string_buffer(8)
            unaligned = c.cast(c.addressof(buf) + 1, c.POINTER(c.c_int32))
            res = self._call_block(b, P=P, trace=None, cancel=unaligned)
            self.assertEqual(res['rc'], MMX_E_INVALID)
            # missing file -> I/O error, outputs untouched
            res = self._call_block(b, P=P, trace=None, out=sentinel,
                                   path='/nonexistent/mmx_model.gguf')
            self.assertEqual(res['rc'], MMX_E_IO)
            self.assertEqual(res['stats'].error, MMX_E_IO)
            self.assertEqual(list(res['out']), [9.0] * (P * HIDDEN))
            self.assertEqual(b.stats().total_current, 0)
            # C ABI null args and null outputs
            st = BlockStats()
            rc = lib.mmx_qwen35_block_run(None, None, None, None, None, c.byref(st))
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertEqual(st.error, MMX_E_INVALID)
            # null block_out pointer
            td, _ = self._desc()
            x = self.x4
            params = BlockParams(str(REAL_MODEL).encode(), td, 0, P, 1 << 20, 2, 2,
                                 self.eps, None)
            inp = Inputs(c.cast(x, c.POINTER(c.c_float)),
                         c.cast(self.conv_init, c.POINTER(c.c_float)),
                         c.cast(self.rec_init, c.POINTER(c.c_float)))
            conv = (c.c_float * CONV_STATE_FLOATS)()
            rec = (c.c_float * (REC_STATE_FLOATS))()
            outp = Outputs(None, c.cast(conv, c.POINTER(c.c_float)),
                           c.cast(rec, c.POINTER(c.c_float)))
            st = BlockStats()
            rc = lib.mmx_qwen35_block_run(c.byref(params), c.byref(inp), c.byref(outp),
                                          None, b.handle, c.byref(st))
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertEqual(st.error, MMX_E_INVALID)
            self.assertEqual(b.stats().total_current, 0)

    def test_block_repeated_runs_no_fd_thread_leak(self):
        print('\n[MicroMaxxer-OWNED] repeated block execution, leak check, determinism', flush=True)
        P = 2
        x2 = (c.c_float * (P * HIDDEN))(*self.x4_list[:P * HIDDEN])
        with BudgetV04(64 << 20, [64 << 20] * 9) as b:
            fdb, thb = fd_count(), thread_count()
            baseline = None
            for i in range(4):
                res = self._call_block(b, P=P, x=x2, tile=262144, buffers=2,
                                       workers=(1 if i % 2 == 0 else 2), trace=None)
                self.assertEqual(res['rc'], 0, (i, res['stats'].error))
                st = res['stats']
                self.assertEqual(st.weight_bytes_read, TOTAL_BYTES)
                self.assertEqual(st.rows_processed, P * MATRIX_ROWS)
                self.assertEqual(b.stats().total_current, 0)
                if baseline is None:
                    baseline = (bytes(res['out']), bytes(res['conv']), bytes(res['rec']))
                else:
                    self.assertEqual((bytes(res['out']), bytes(res['conv']),
                                      bytes(res['rec'])), baseline, i)
                self.assertEqual((fd_count(), thread_count()), (fdb, thb), i)


if __name__ == '__main__':
    unittest.main(verbosity=2)
