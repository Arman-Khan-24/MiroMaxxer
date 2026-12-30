#!/usr/bin/env python3
"""MicroMaxxer v0.3 tests.

Test classes named Owned* exercise MicroMaxxer-owned code (libmmx-tensor.so,
python/mmx_gguf.py). Test classes named Reference* compare against the locally
installed third-party ggml library (numerical oracle only). Every reference
test prints a [THIRD-PARTY REFERENCE] marker; owned tests print
[MicroMaxxer-OWNED].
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
from mmx_gguf import GGUF, TYPES  # noqa: E402

LIB_PATH = sys.argv.pop(1) if len(sys.argv) > 1 else str(ROOT / 'build-codex/libmmx-tensor.so')
lib = c.CDLL(LIB_PATH)

REAL_MODEL = Path('/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf')
GGML_LIB = Path('/home/aakaa/opt/local-9b/runtime/llama-b13759/libggml-base.so.1.3.0')

MMX_OK, MMX_E_INVALID, MMX_E_RANGE, MMX_E_BUDGET = 0, -1, -2, -3
MMX_E_IO, MMX_E_EOF, MMX_E_CANCELLED, MMX_E_BAD_LEASE = -4, -5, -6, -7
MMX_E_THREAD, MMX_E_UNSUPPORTED, MMX_E_SHORT, MMX_E_BUSY = -8, -9, -10, -11
CAT_STAGING, CAT_READER, CAT_CACHE, CAT_META, CAT_KERNEL = 0, 1, 2, 3, 4


class BudgetConfig(c.Structure):
    _fields_ = [('total_limit', c.c_uint64), ('category_limit', c.c_uint64 * 5)]


class BudgetStats(c.Structure):
    _fields_ = [
        ('current', c.c_uint64 * 5), ('peak', c.c_uint64 * 5),
        ('total_current', c.c_uint64), ('total_peak', c.c_uint64),
        ('total_limit', c.c_uint64), ('rejected_reservations', c.c_uint64),
    ]


class StreamRange(c.Structure):
    _fields_ = [('offset', c.c_uint64), ('length', c.c_uint64),
                ('tile_size', c.c_uint64), ('buffer_count', c.c_uint32)]


class TileView(c.Structure):
    _fields_ = [('data', c.c_void_p), ('size', c.c_uint64), ('file_offset', c.c_uint64),
                ('tile_index', c.c_uint64), ('token', c.c_uint64)]


class StreamStats(c.Structure):
    _fields_ = [
        ('tiles_total', c.c_uint64), ('tiles_consumed', c.c_uint64),
        ('bytes_total', c.c_uint64), ('bytes_consumed', c.c_uint64),
        ('io_ns', c.c_uint64), ('io_wait_ns', c.c_uint64),
        ('backpressure_wait_ns', c.c_uint64), ('tile_size', c.c_uint64),
        ('buffer_count', c.c_uint32), ('max_occupied_slots', c.c_uint32),
        ('max_occupied_bytes', c.c_uint64), ('error', c.c_int),
    ]


class MatvecParams(c.Structure):
    _fields_ = [
        ('type', c.c_int), ('cols', c.c_uint64), ('rows', c.c_uint64),
        ('x', c.POINTER(c.c_float)), ('y', c.POINTER(c.c_float)),
        ('range_offset', c.c_uint64), ('range_length', c.c_uint64),
        ('tile_size', c.c_uint64), ('buffer_count', c.c_uint32), ('workers', c.c_uint32),
    ]


class ExecStats(c.Structure):
    _fields_ = [
        ('wall_ns', c.c_uint64), ('compute_ns', c.c_uint64), ('io_wait_ns', c.c_uint64),
        ('io_ns', c.c_uint64), ('backpressure_wait_ns', c.c_uint64),
        ('tiles', c.c_uint64), ('bytes_read', c.c_uint64), ('rows_processed', c.c_uint64),
        ('tile_size', c.c_uint64), ('workers', c.c_uint32), ('buffer_count', c.c_uint32),
        ('staging_slots_peak_sum', c.c_uint32), ('staging_bytes_peak_sum', c.c_uint64),
        ('error', c.c_int),
    ]


lib.mmx_budget_create.argtypes = [c.POINTER(BudgetConfig)]
lib.mmx_budget_create.restype = c.c_void_p
lib.mmx_budget_destroy.argtypes = [c.c_void_p]
lib.mmx_budget_reserve.argtypes = [c.c_void_p, c.c_int, c.c_uint64]
lib.mmx_budget_reserve.restype = c.c_int
lib.mmx_budget_release.argtypes = [c.c_void_p, c.c_int, c.c_uint64]
lib.mmx_budget_release.restype = c.c_int
lib.mmx_budget_get_stats.argtypes = [c.c_void_p, c.POINTER(BudgetStats)]
lib.mmx_budget_get_stats.restype = c.c_int
lib.mmx_stream_open.argtypes = [c.c_char_p, c.c_uint64, c.c_uint64, c.POINTER(StreamRange), c.c_void_p]
lib.mmx_stream_open.restype = c.c_void_p
lib.mmx_stream_next.argtypes = [c.c_void_p, c.POINTER(TileView)]
lib.mmx_stream_next.restype = c.c_int
lib.mmx_stream_release.argtypes = [c.c_void_p, c.c_uint64]
lib.mmx_stream_release.restype = c.c_int
lib.mmx_stream_cancel.argtypes = [c.c_void_p]
lib.mmx_stream_close.argtypes = [c.c_void_p]
lib.mmx_stream_close.restype = c.c_int
lib.mmx_stream_get_stats.argtypes = [c.c_void_p, c.POINTER(StreamStats)]
lib.mmx_stream_get_stats.restype = c.c_int
lib.mmx_stream_matvec.argtypes = [c.c_char_p, c.c_uint64, c.c_uint64, c.c_void_p,
                                  c.POINTER(MatvecParams), c.POINTER(ExecStats)]
lib.mmx_stream_matvec.restype = c.c_int
lib.mmx_kernel_supported.argtypes = [c.c_int]
lib.mmx_kernel_supported.restype = c.c_int
lib.mmx_kernel_row_bytes.argtypes = [c.c_int, c.c_uint64, c.POINTER(c.c_uint64)]
lib.mmx_kernel_row_bytes.restype = c.c_int
lib.mmx_fault_reset.argtypes = []
lib.mmx_fault_reset.restype = None
lib.mmx_fault_set_io.argtypes = [c.c_int, c.c_int, c.c_int]
lib.mmx_fault_set_io.restype = None
lib.mmx_fault_set_thread_fail.argtypes = [c.c_int, c.c_int]
lib.mmx_fault_set_thread_fail.restype = None


def make_cfg(total=1 << 30, staging=1 << 28, reader=1 << 20, cache=0, meta=1 << 20, kernel=1 << 20):
    cfg = BudgetConfig()
    cfg.total_limit = total
    for i, v in enumerate([staging, reader, cache, meta, kernel]):
        cfg.category_limit[i] = v
    return cfg


class Budget:
    def __init__(self, **kw):
        self.cfg = make_cfg(**kw)
        self.handle = lib.mmx_budget_create(c.byref(self.cfg))
        if not self.handle:
            raise RuntimeError('budget create failed')

    def stats(self):
        s = BudgetStats()
        assert lib.mmx_budget_get_stats(self.handle, c.byref(s)) == 0
        return s

    def current_total(self):
        return self.stats().total_current

    def close(self):
        if self.handle:
            lib.mmx_budget_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def open_stream(path, tensor_offset, tensor_bytes, offset, length, tile, buffers, budget):
    rng = StreamRange(offset, length, tile, buffers)
    return lib.mmx_stream_open(str(path).encode(), tensor_offset, tensor_bytes, c.byref(rng), budget.handle)


def read_view(tv):
    return c.string_at(tv.data, tv.size)


def fd_count():
    return len(os.listdir('/proc/self/fd'))


def thread_count():
    return len(os.listdir('/proc/self/task'))


def call_matvec(path, tensor_offset, tensor_bytes, budget, typ, cols, rows, xvals,
                range_offset, range_length, tile, buffers, workers, out_rows, x_override=None):
    xa = x_override if x_override is not None else (c.c_float * len(xvals))(*xvals)
    y = (c.c_float * out_rows)()
    params = MatvecParams()
    params.type = typ
    params.cols = cols
    params.rows = rows
    params.x = xa
    params.y = y
    params.range_offset = range_offset
    params.range_length = range_length
    params.tile_size = tile
    params.buffer_count = buffers
    params.workers = workers
    st = ExecStats()
    rc = lib.mmx_stream_matvec(str(path).encode(), tensor_offset, tensor_bytes,
                               budget.handle, c.byref(params), c.byref(st))
    return rc, [float(v) for v in y], st


class OwnedBudgetAndKernelTests(unittest.TestCase):
    """MicroMaxxer-owned budget accountant and kernel registry."""

    def setUp(self):
        print('\n[MicroMaxxer-OWNED]', self.id(), flush=True)
        lib.mmx_fault_reset()

    def test_kernel_registry(self):
        self.assertEqual(lib.mmx_kernel_supported(0), 1)   # F32
        self.assertEqual(lib.mmx_kernel_supported(2), 1)   # Q4_0
        for unsupported in (1, 3, 10, 12, 13, 14, 16, 999):
            self.assertEqual(lib.mmx_kernel_supported(unsupported), 0)
        rb = c.c_uint64()
        self.assertEqual(lib.mmx_kernel_row_bytes(0, 10, c.byref(rb)), 0)
        self.assertEqual(rb.value, 40)
        self.assertEqual(lib.mmx_kernel_row_bytes(2, 64, c.byref(rb)), 0)
        self.assertEqual(rb.value, 36)
        self.assertEqual(lib.mmx_kernel_row_bytes(2, 33, c.byref(rb)), MMX_E_INVALID)
        self.assertEqual(lib.mmx_kernel_row_bytes(14, 256, c.byref(rb)), MMX_E_UNSUPPORTED)
        self.assertEqual(lib.mmx_kernel_row_bytes(14, 256, None), MMX_E_INVALID)

    def test_budget_accounting(self):
        with Budget(total=1000, staging=500, reader=100, cache=0, meta=200, kernel=100) as b:
            s = b.stats()
            self.assertEqual(s.total_current, 0)
            self.assertEqual(s.total_limit, 1000)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, CAT_STAGING, 400), 0)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, CAT_STAGING, 101), MMX_E_BUDGET)
            s = b.stats()
            self.assertEqual(s.current[CAT_STAGING], 400)
            self.assertEqual(s.peak[CAT_STAGING], 400)
            self.assertEqual(s.rejected_reservations, 1)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, CAT_META, 200), 0)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, CAT_KERNEL, 100), 0)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, CAT_READER, 101), MMX_E_BUDGET)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, CAT_CACHE, 1), MMX_E_BUDGET)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, CAT_STAGING, 0), 0)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, -1, 1), MMX_E_INVALID)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, 5, 1), MMX_E_INVALID)
            self.assertEqual(lib.mmx_budget_release(b.handle, CAT_STAGING, 401), MMX_E_INVALID)
            self.assertEqual(lib.mmx_budget_release(b.handle, CAT_STAGING, 400), 0)
            self.assertEqual(lib.mmx_budget_release(b.handle, CAT_STAGING, 1), MMX_E_INVALID)
            s = b.stats()
            self.assertEqual(s.total_current, 300)
            self.assertEqual(s.total_peak, 700)
            self.assertEqual(s.current[CAT_STAGING], 0)
            self.assertEqual(s.peak[CAT_STAGING], 400)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, CAT_STAGING, 300), 0)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, CAT_STAGING, 200), 0)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, CAT_STAGING, 1), MMX_E_BUDGET)  # category > 500
            self.assertEqual(b.stats().total_current, 800)
        # Total limit is enforced independently of per-category limits.
        with Budget(total=650, staging=500, reader=0, cache=0, meta=500, kernel=0) as b:
            self.assertEqual(lib.mmx_budget_reserve(b.handle, CAT_STAGING, 500), 0)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, CAT_META, 150), 0)
            self.assertEqual(lib.mmx_budget_reserve(b.handle, CAT_META, 1), MMX_E_BUDGET)
            s = b.stats()
            self.assertEqual(s.total_peak, 650)
            self.assertEqual(s.rejected_reservations, 1)
            self.assertEqual(lib.mmx_budget_release(b.handle, CAT_STAGING, 500), 0)
            self.assertEqual(b.stats().total_current, 150)
        self.assertIsNone(lib.mmx_budget_create(None))


class OwnedTileStreamTests(unittest.TestCase):
    """MicroMaxxer-owned TileStream lifecycle, ownership, faults, cancellation."""

    def setUp(self):
        print('\n[MicroMaxxer-OWNED]', self.id(), flush=True)
        lib.mmx_fault_reset()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        rnd = random.Random(303)
        self.data = rnd.randbytes(4096)
        self.path = self.dir / 'blob.bin'
        self.path.write_bytes(self.data)

    def tearDown(self):
        lib.mmx_fault_reset()
        self.tmp.cleanup()

    def test_stream_order_bounds_leases_and_cleanup(self):
        with Budget(total=1 << 20, staging=1 << 18, meta=1 << 16, kernel=1 << 16) as b:
            offset, length, tile = 5, 1000, 64
            toff, tbytes = 13, 2000
            h = open_stream(self.path, toff, tbytes, offset, length, tile, 2, b)
            self.assertTrue(h)
            s = b.stats()
            self.assertEqual(s.current[CAT_STAGING], tile * 2)
            self.assertEqual(s.current[CAT_META], 4096)
            self.assertEqual(s.peak[CAT_STAGING], tile * 2)
            tokens = []
            total_tiles = (length + tile - 1) // tile
            for i in range(total_tiles):
                tv = TileView()
                self.assertEqual(lib.mmx_stream_next(h, c.byref(tv)), 0)
                self.assertEqual(tv.tile_index, i)
                self.assertEqual(tv.file_offset, toff + offset + i * tile)
                expect_len = min(tile, length - i * tile)
                self.assertEqual(tv.size, expect_len)
                self.assertEqual(read_view(tv), self.data[tv.file_offset:tv.file_offset + expect_len])
                tokens.append(tv.token)
                # Lease exclusivity and ownership enforcement.
                tv2 = TileView()
                self.assertEqual(lib.mmx_stream_next(h, c.byref(tv2)), MMX_E_BUSY)
                self.assertEqual(lib.mmx_stream_close(h), MMX_E_BUSY)
                self.assertEqual(lib.mmx_stream_release(h, tv.token + 999), MMX_E_BAD_LEASE)
                self.assertEqual(lib.mmx_stream_release(h, tv.token), 0)
                self.assertEqual(lib.mmx_stream_release(h, tv.token), MMX_E_BAD_LEASE)
            self.assertEqual(tokens, sorted(set(tokens)))
            tv = TileView()
            self.assertEqual(lib.mmx_stream_next(h, c.byref(tv)), 1)
            st = StreamStats()
            self.assertEqual(lib.mmx_stream_get_stats(h, c.byref(st)), 0)
            self.assertEqual(st.tiles_total, total_tiles)
            self.assertEqual(st.tiles_consumed, total_tiles)
            self.assertEqual(st.bytes_consumed, length)
            self.assertLessEqual(st.max_occupied_slots, 2)
            self.assertEqual(st.max_occupied_bytes, tile * 2)
            self.assertEqual(st.buffer_count, 2)
            self.assertEqual(st.error, 0)
            self.assertEqual(lib.mmx_stream_close(h), 0)
            s = b.stats()
            self.assertEqual(s.total_current, 0)
            self.assertEqual(s.current[CAT_STAGING], 0)
            self.assertEqual(s.current[CAT_META], 0)

    def test_invalid_opens_do_not_leak_or_touch_budget(self):
        with Budget(total=1 << 20, staging=1024, meta=1 << 15) as b:
            fds = fd_count()
            cases = [
                (13, 500, 1, 1000, 64, 2),        # range past tensor
                (5000, 100, 0, 10, 64, 2),        # tensor past file
                (0, 4096, 0, 0, 64, 2),           # zero length
                (0, 4096, 0, 10, 0, 2),           # zero tile
                (0, 4096, 0, 10, 64, 0),          # bad buffers
                (0, 4096, 0, 10, 64, 3),          # bad buffers
                (0, 1 << 40, 0, 10, 64, 2),       # overflowed tensor size
                (0, 4096, 0, 10, 600, 2),         # staging budget exceeded
            ]
            for toff, tbytes, off, length, tile, buffers in cases:
                self.assertIsNone(open_stream(self.path, toff, tbytes, off, length, tile, buffers, b))
                self.assertEqual(b.current_total(), 0)
            # Nonexistent path and directory.
            rng = StreamRange(0, 10, 8, 2)
            self.assertIsNone(lib.mmx_stream_open(str(self.dir / 'nope').encode(), 0, 10, c.byref(rng), b.handle))
            self.assertIsNone(lib.mmx_stream_open(str(self.dir).encode(), 0, 10, c.byref(rng), b.handle))
            self.assertEqual(b.current_total(), 0)
            self.assertEqual(fd_count(), fds)
            self.assertGreaterEqual(b.stats().rejected_reservations, 1)

    def test_prefetch_async_and_backpressure_occupancy(self):
        with Budget(total=1 << 20, staging=4096, meta=1 << 15) as b:
            lib.mmx_fault_set_io(5, -1, 15000)  # delay per pread so producer lags
            h = open_stream(self.path, 0, 512, 0, 500, 100, 2, b)
            self.assertTrue(h)
            tv = TileView()
            self.assertEqual(lib.mmx_stream_next(h, c.byref(tv)), 0)
            time.sleep(0.06)  # producer prefetches next tile while this lease is held
            tv2 = TileView()
            self.assertEqual(lib.mmx_stream_next(h, c.byref(tv2)), MMX_E_BUSY)
            st = StreamStats()
            self.assertEqual(lib.mmx_stream_get_stats(h, c.byref(st)), 0)
            self.assertEqual(st.max_occupied_slots, 2)
            self.assertEqual(st.max_occupied_bytes, 200)
            self.assertEqual(lib.mmx_stream_release(h, tv.token), 0)
            lib.mmx_fault_reset()
            # drain remaining with normal speed
            while True:
                rc = lib.mmx_stream_next(h, c.byref(tv))
                if rc == 1:
                    break
                self.assertEqual(rc, 0)
                self.assertEqual(lib.mmx_stream_release(h, tv.token), 0)
            st2 = StreamStats()
            lib.mmx_stream_get_stats(h, c.byref(st2))
            self.assertEqual(st2.max_occupied_slots, 2)
            self.assertGreater(st2.io_wait_ns, 0)
            self.assertEqual(lib.mmx_stream_close(h), 0)
            self.assertEqual(b.current_total(), 0)
            lib.mmx_fault_reset()
            # Single buffer: occupancy never exceeds 1.
            h1 = open_stream(self.path, 0, 512, 0, 500, 100, 1, b)
            while True:
                rc = lib.mmx_stream_next(h1, c.byref(tv))
                if rc == 1:
                    break
                self.assertEqual(rc, 0)
                self.assertEqual(lib.mmx_stream_release(h1, tv.token), 0)
            st1 = StreamStats()
            lib.mmx_stream_get_stats(h1, c.byref(st1))
            self.assertEqual(st1.max_occupied_slots, 1)
            self.assertEqual(lib.mmx_stream_close(h1), 0)

    def test_fault_io_short_reads_and_eintr_still_correct(self):
        with Budget(total=1 << 20, staging=4096, meta=1 << 15) as b:
            for mode, label in [(1, 'short reads'), (2, 'EINTR')]:
                lib.mmx_fault_reset()
                lib.mmx_fault_set_io(mode, 12, 0)
                h = open_stream(self.path, 0, 1024, 0, 1024, 128, 2, b)
                self.assertTrue(h, label)
                got = bytearray()
                while True:
                    tv = TileView()
                    rc = lib.mmx_stream_next(h, c.byref(tv))
                    if rc == 1:
                        break
                    self.assertEqual(rc, 0, f'{label}: next rc={rc}')
                    got.extend(read_view(tv))
                    self.assertEqual(lib.mmx_stream_release(h, tv.token), 0)
                self.assertEqual(bytes(got), self.data[:1024], label)
                self.assertEqual(lib.mmx_stream_close(h), 0, label)
                self.assertEqual(b.current_total(), 0, label)
        lib.mmx_fault_reset()

    def test_fault_io_errors_propagate(self):
        with Budget(total=1 << 20, staging=4096, meta=1 << 15) as b:
            for mode, expected in [(3, MMX_E_IO), (4, MMX_E_EOF)]:
                lib.mmx_fault_reset()
                lib.mmx_fault_set_io(mode, 1, 0)
                h = open_stream(self.path, 0, 1024, 0, 1024, 128, 2, b)
                self.assertTrue(h)
                tv = TileView()
                rc = lib.mmx_stream_next(h, c.byref(tv))
                self.assertEqual(rc, expected)
                st = StreamStats()
                lib.mmx_stream_get_stats(h, c.byref(st))
                self.assertEqual(st.error, expected)
                self.assertEqual(lib.mmx_stream_close(h), expected)
                self.assertEqual(b.current_total(), 0)
        lib.mmx_fault_reset()
        # Truncate file after opening and consuming the first tile.
        tpath = self.dir / 'trunc.bin'
        tpath.write_bytes(random.Random(9).randbytes(1024))
        with Budget(total=1 << 20, staging=4096, meta=1 << 15) as b:
            h = open_stream(tpath, 0, 1024, 0, 1024, 100, 2, b)
            tv = TileView()
            self.assertEqual(lib.mmx_stream_next(h, c.byref(tv)), 0)
            self.assertEqual(lib.mmx_stream_release(h, tv.token), 0)
            os.truncate(tpath, 0)
            saw_error = None
            while True:
                rc = lib.mmx_stream_next(h, c.byref(tv))
                if rc < 0:
                    saw_error = rc
                    break
                if rc == 1:
                    break
                lib.mmx_stream_release(h, tv.token)
            self.assertEqual(saw_error, MMX_E_EOF)
            self.assertEqual(lib.mmx_stream_close(h), MMX_E_EOF)
            self.assertEqual(b.current_total(), 0)
        # Short-read fault mode also surfaces EOF on a pre-truncated file.
        with Budget(total=1 << 20, staging=4096, meta=1 << 15) as b:
            h = open_stream(tpath, 0, 0, 0, 0, 64, 2, b)
            self.assertIsNone(h)

    def test_cancellation_during_prefetch_and_shutdown(self):
        with Budget(total=1 << 20, staging=1 << 16, meta=1 << 15) as b:
            lib.mmx_fault_set_io(5, -1, 40000)
            h = open_stream(self.path, 0, 4096, 0, 4096, 512, 2, b)
            self.assertTrue(h)
            result = {}

            def consume_one():
                tv = TileView()
                result['rc'] = lib.mmx_stream_next(h, c.byref(tv))
                result['tv'] = tv

            t = threading.Thread(target=consume_one)
            t.start()
            time.sleep(0.02)
            t0 = time.monotonic()
            lib.mmx_stream_cancel(h)
            t.join(timeout=2.0)
            elapsed = time.monotonic() - t0
            self.assertFalse(t.is_alive())
            self.assertEqual(result['rc'], MMX_E_CANCELLED)
            self.assertLess(elapsed, 1.5)
            self.assertEqual(lib.mmx_stream_close(h), 0)
            self.assertEqual(b.current_total(), 0)
            lib.mmx_fault_reset()

            # Cancel while holding a lease while producer is prefetching next tile.
            lib.mmx_fault_set_io(5, -1, 200000)
            h = open_stream(self.path, 0, 4096, 0, 4096, 512, 2, b)
            tv = TileView()
            self.assertEqual(lib.mmx_stream_next(h, c.byref(tv)), 0)
            time.sleep(0.05)  # producer is now inside the delayed prefetch of tile 1
            lib.mmx_stream_cancel(h)
            t0 = time.monotonic()
            self.assertEqual(lib.mmx_stream_release(h, tv.token), 0)
            st = StreamStats()
            self.assertEqual(lib.mmx_stream_get_stats(h, c.byref(st)), 0)
            self.assertEqual(st.max_occupied_slots, 2)
            tv2 = TileView()
            self.assertEqual(lib.mmx_stream_next(h, c.byref(tv2)), MMX_E_CANCELLED)
            self.assertLess(time.monotonic() - t0, 1.0)
            self.assertEqual(lib.mmx_stream_close(h), 0)
            self.assertEqual(b.current_total(), 0)
            lib.mmx_fault_reset()

            # Clean shutdown mid-stream with slow producer: close cancels/joins fast.
            lib.mmx_fault_set_io(5, -1, 25000)
            h = open_stream(self.path, 0, 4096, 0, 4096, 64, 2, b)
            tv = TileView()
            self.assertEqual(lib.mmx_stream_next(h, c.byref(tv)), 0)
            self.assertEqual(lib.mmx_stream_release(h, tv.token), 0)
            t0 = time.monotonic()
            self.assertEqual(lib.mmx_stream_close(h), 0)
            self.assertLess(time.monotonic() - t0, 0.5)
            self.assertEqual(b.current_total(), 0)
            lib.mmx_fault_reset()

    def test_repeated_open_close_no_fd_or_thread_leak(self):
        fds = fd_count()
        threads = thread_count()
        with Budget(total=1 << 20, staging=1 << 16, meta=1 << 15) as b:
            for i in range(80):
                h = open_stream(self.path, 0, 4096, 0, 4096, 128, 1 + (i % 2), b)
                self.assertTrue(h)
                tv = TileView()
                self.assertEqual(lib.mmx_stream_next(h, c.byref(tv)), 0)
                if i % 3 == 0:
                    lib.mmx_stream_cancel(h)
                self.assertEqual(lib.mmx_stream_release(h, tv.token), 0)
                rc = lib.mmx_stream_close(h)
                self.assertEqual(rc, 0)
                self.assertEqual(b.current_total(), 0)
        self.assertEqual(fd_count(), fds)
        self.assertLessEqual(thread_count(), threads + 1)

    def test_thread_start_failure_cleanup(self):
        fds = fd_count()
        with Budget(total=1 << 20, staging=1 << 16, meta=1 << 15) as b:
            lib.mmx_fault_set_thread_fail(1, 1)
            h = open_stream(self.path, 0, 1024, 0, 1024, 128, 2, b)
            self.assertIsNone(h)
            self.assertEqual(b.current_total(), 0)
            self.assertEqual(fd_count(), fds)
            lib.mmx_fault_reset()
            h = open_stream(self.path, 0, 1024, 0, 1024, 128, 2, b)
            self.assertTrue(h)
            self.assertEqual(lib.mmx_stream_close(h), 0)
            self.assertEqual(b.current_total(), 0)


class OwnedMatvecTests(unittest.TestCase):
    """MicroMaxxer-owned streamed matvec kernels and executor (synthetic data)."""

    def setUp(self):
        print('\n[MicroMaxxer-OWNED]', self.id(), flush=True)
        lib.mmx_fault_reset()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        lib.mmx_fault_reset()
        self.tmp.cleanup()

    def _q4_payload_and_expected(self, cols, rows, seed):
        rnd = random.Random(seed)
        blocks_per_row = cols // 32
        raw = bytearray()
        for _ in range(rows * blocks_per_row):
            scale = f32(rnd.choice([0.015625, 0.03125, 0.125, -0.0625, 0.0]))
            raw += struct.pack('<e', scale)
            raw += rnd.randbytes(16)
        x = [f32(((i % 13) - 6) / 8.0) for i in range(cols)]
        row_floats = []
        for r in range(rows):
            vals = []
            for b in range(blocks_per_row):
                off = (r * blocks_per_row + b) * 18
                d = f32(struct.unpack('<e', raw[off:off + 2])[0])
                block = [0.0] * 32
                for j in range(16):
                    block[j] = f32(((raw[off + 2 + j] & 15) - 8) * d)
                    block[16 + j] = f32(((raw[off + 2 + j] >> 4) - 8) * d)
                vals.extend(block)
            row_floats.append(vals)
        expected = [f32(sum(v * xv for v, xv in zip(row_vals, x))) for row_vals in row_floats]
        return bytes(raw), x, expected

    def test_f32_all_tile_worker_buffer_configs(self):
        cols, rows = 40, 12
        rnd = random.Random(11)
        values = [f32(rnd.uniform(-2, 2)) for _ in range(cols * rows)]
        raw = struct.pack(f'<{len(values)}f', *values)
        prefix = bytes(range(11))  # arbitrary unaligned tensor offset
        path = self.dir / 'f32.bin'
        path.write_bytes(prefix + raw)
        toff = len(prefix)
        tbytes = len(raw)
        x = [f32(rnd.uniform(-1, 1)) for _ in range(cols)]
        expected = [f32(sum(values[r * cols + c] * x[c] for c in range(cols))) for r in range(rows)]
        row_bytes = cols * 4
        baseline = None
        for tile in (1, 3, 7, 17, row_bytes, row_bytes + 1, 5000):
            for buffers in (1, 2):
                for workers in (1, 2):
                    with Budget(total=1 << 22, staging=1 << 20, meta=1 << 16, kernel=1 << 16) as b:
                        rc, y, st = call_matvec(path, toff, tbytes, b, 0, cols, rows, x,
                                                0, tbytes, tile, buffers, workers, rows)
                        self.assertEqual(rc, 0, (tile, buffers, workers))
                        self.assertEqual(st.error, 0)
                        self.assertEqual(st.rows_processed, rows)
                        self.assertEqual(st.bytes_read, tbytes)
                        self.assertEqual(st.workers, workers)
                        self.assertEqual(st.buffer_count, buffers)
                        self.assertLessEqual(st.staging_slots_peak_sum, workers * buffers)
                        self.assertGreaterEqual(st.staging_slots_peak_sum, workers)
                        self.assertEqual(b.current_total(), 0)
                        bs = b.stats()
                        self.assertLessEqual(bs.peak[CAT_STAGING], tile * buffers * workers)
                        self.assertGreaterEqual(bs.peak[CAT_STAGING], tile * buffers)
                        self.assertLessEqual(bs.peak[CAT_META], 4096 * workers)
                        self.assertGreaterEqual(bs.peak[CAT_META], 4096)
                        self.assertLessEqual(bs.peak[CAT_KERNEL], 512 * workers)
                        self.assertGreaterEqual(bs.peak[CAT_KERNEL], 512)
                        for i, (got, exp) in enumerate(zip(y, expected)):
                            self.assertLessEqual(abs(got - exp), 1e-5 * max(1.0, abs(exp)), (tile, buffers, workers, i))
                        if baseline is None:
                            baseline = y
                        self.assertEqual(y, baseline, 'deterministic output across configs')

    def test_q4_0_all_tile_worker_buffer_configs(self):
        cols, rows = 64, 10
        raw, x, expected = self._q4_payload_and_expected(cols, rows, 22)
        prefix = bytes(range(11))
        path = self.dir / 'q4.bin'
        path.write_bytes(prefix + raw)
        toff = len(prefix)
        tbytes = len(raw)
        row_bytes = cols // 32 * 18
        baseline = None
        for tile in (1, 7, 17, 18, 19, 35, row_bytes, row_bytes + 1, 1000):
            for buffers in (1, 2):
                for workers in (1, 2):
                    with Budget(total=1 << 22, staging=1 << 20, meta=1 << 16, kernel=1 << 16) as b:
                        rc, y, st = call_matvec(path, toff, tbytes, b, 2, cols, rows, x,
                                                0, tbytes, tile, buffers, workers, rows)
                        self.assertEqual(rc, 0, (tile, buffers, workers))
                        self.assertEqual(st.rows_processed, rows)
                        self.assertEqual(st.bytes_read, tbytes)
                        self.assertEqual(b.current_total(), 0)
                        self.assertLessEqual(b.stats().peak[CAT_STAGING], tile * buffers * workers)
                        self.assertGreaterEqual(b.stats().peak[CAT_STAGING], tile * buffers)
                        for i, (got, exp) in enumerate(zip(y, expected)):
                            self.assertLessEqual(abs(got - exp), 1e-5 * max(1.0, abs(exp)),
                                                 (tile, buffers, workers, i))
                        if baseline is None:
                            baseline = y
                        self.assertEqual(y, baseline, 'deterministic output across configs')
        # Sub-range of rows: range_offset / range_length are row-aligned bytes.
        roff = row_bytes * 3
        rlen = row_bytes * 4
        for workers in (1, 2):
            with Budget(total=1 << 22, staging=1 << 20, meta=1 << 16, kernel=1 << 16) as b:
                rc, y, st = call_matvec(path, toff, tbytes, b, 2, cols, rows, x,
                                        roff, rlen, 13, 2, workers, 4)
                self.assertEqual(rc, 0)
                self.assertEqual(st.rows_processed, 4)
                for got, exp in zip(y, expected[3:7]):
                    self.assertLessEqual(abs(got - exp), 1e-5 * max(1.0, abs(exp)))
                self.assertEqual(b.current_total(), 0)

    def test_invalid_matvec_params_and_unsupported_formats(self):
        cols, rows = 64, 4
        raw, x, _ = self._q4_payload_and_expected(cols, rows, 33)
        path = self.dir / 'bad.bin'
        path.write_bytes(raw)
        tbytes = len(raw)
        row_bytes = 36
        with Budget(total=1 << 22, staging=1 << 20, meta=1 << 16, kernel=1 << 16) as b:
            # Unsupported type must not read or write; y untouched.
            rc, y, st = call_matvec(path, 0, tbytes, b, 14, 256, rows, [0.0] * 256,
                                    0, tbytes, 128, 2, 1, rows)
            self.assertEqual(rc, MMX_E_UNSUPPORTED)
            self.assertEqual(st.error, MMX_E_UNSUPPORTED)
            self.assertEqual(st.bytes_read, 0)
            self.assertEqual(y, [0.0] * rows)
            # Unknown type.
            rc, _, _ = call_matvec(path, 0, tbytes, b, 999, 64, rows, x, 0, tbytes, 128, 2, 1, rows)
            self.assertEqual(rc, MMX_E_UNSUPPORTED)
            # tensor_bytes mismatch.
            rc, _, _ = call_matvec(path, 0, tbytes - 1, b, 2, cols, rows, x, 0, tbytes, 128, 2, 1, rows)
            self.assertEqual(rc, MMX_E_RANGE)
            # range not row aligned / outside tensor / zero length.
            for roff, rlen in [(1, row_bytes), (row_bytes * 3, row_bytes * 2), (0, row_bytes * 5)]:
                rc, _, _ = call_matvec(path, 0, tbytes, b, 2, cols, rows, x, roff, rlen, 128, 2, 1, 4)
                self.assertEqual(rc, MMX_E_RANGE)
            rc, _, _ = call_matvec(path, 0, tbytes, b, 2, cols, rows, x, 0, 0, 128, 2, 1, 4)
            self.assertEqual(rc, MMX_E_INVALID)
            # cols not a multiple of the Q4_0 block.
            rc, _, _ = call_matvec(path, 0, tbytes, b, 2, 33, rows, x, 0, tbytes, 128, 2, 1, rows)
            self.assertIn(rc, (MMX_E_INVALID, MMX_E_RANGE))
            # bad tile / buffers / workers.
            for tile, buffers, workers in [(0, 2, 1), (128, 0, 1), (128, 3, 1), (128, 2, 0), (128, 2, 3)]:
                rc, _, _ = call_matvec(path, 0, tbytes, b, 2, cols, rows, x, 0, tbytes, tile, buffers, workers, rows)
                self.assertEqual(rc, MMX_E_INVALID, (tile, buffers, workers))
            # null x / y
            rc, _, st = call_matvec(path, 0, tbytes, b, 2, cols, rows, x, 0, tbytes, 128, 2, 1, rows, x_override=c.cast(0, c.POINTER(c.c_float)))
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertEqual(b.current_total(), 0)

    def test_memory_budget_enforcement_and_worker_failure(self):
        cols, rows = 64, 8
        raw, x, expected = self._q4_payload_and_expected(cols, rows, 44)
        path = self.dir / 'm.bin'
        path.write_bytes(raw)
        tbytes = len(raw)
        fds = fd_count()
        # Exact-fit budget succeeds.
        need = 128 * 2 * 2 + 2 * 4096 + 2 * 512
        with Budget(total=need, staging=128 * 2 * 2, meta=2 * 4096, kernel=2 * 512) as b:
            rc, y, st = call_matvec(path, 0, tbytes, b, 2, cols, rows, x, 0, tbytes, 128, 2, 2, rows)
            self.assertEqual(rc, 0)
            self.assertEqual(b.stats().total_peak, need)
            self.assertEqual(b.current_total(), 0)
        # Total limit too small: rejected before any output.
        with Budget(total=need - 1, staging=need, meta=need, kernel=need) as b:
            rc, y, st = call_matvec(path, 0, tbytes, b, 2, cols, rows, x, 0, tbytes, 128, 2, 2, rows)
            self.assertEqual(rc, MMX_E_BUDGET)
            self.assertEqual(st.error, MMX_E_BUDGET)
            self.assertEqual(st.bytes_read, 0)
            self.assertEqual(y, [0.0] * rows)
            self.assertEqual(b.current_total(), 0)
        # Category budget failure in worker: kernel workspace limit 0.
        with Budget(total=1 << 20, staging=1 << 16, meta=1 << 16, kernel=0) as b:
            rc, y, st = call_matvec(path, 0, tbytes, b, 2, cols, rows, x, 0, tbytes, 128, 2, 1, rows)
            self.assertEqual(rc, MMX_E_BUDGET)
            self.assertEqual(b.current_total(), 0)
        self.assertEqual(fd_count(), fds)
        # Worker thread-start failure (second worker fails to start).
        with Budget(total=1 << 20, staging=1 << 16, meta=1 << 16, kernel=1 << 16) as b:
            lib.mmx_fault_set_thread_fail(2, 1)
            rc, y, st = call_matvec(path, 0, tbytes, b, 2, cols, rows, x, 0, tbytes, 128, 2, 2, rows)
            self.assertEqual(rc, MMX_E_THREAD)
            self.assertEqual(st.error, MMX_E_THREAD)
            self.assertEqual(b.current_total(), 0)
            self.assertEqual(fd_count(), fds)
            lib.mmx_fault_reset()
            # One worker hits an I/O error: executor reports I/O error, cleans up.
            lib.mmx_fault_set_io(3, 1, 0)
            rc, y, st = call_matvec(path, 0, tbytes, b, 2, cols, rows, x, 0, tbytes, 64, 2, 2, rows)
            self.assertEqual(rc, MMX_E_IO)
            self.assertEqual(st.error, MMX_E_IO)
            self.assertEqual(b.current_total(), 0)
            self.assertEqual(fd_count(), fds)
            lib.mmx_fault_reset()
            # Recovers cleanly after failures.
            rc, y, st = call_matvec(path, 0, tbytes, b, 2, cols, rows, x, 0, tbytes, 128, 2, 2, rows)
            self.assertEqual(rc, 0)
            for got, exp in zip(y, expected):
                self.assertLessEqual(abs(got - exp), 1e-5 * max(1.0, abs(exp)))
            self.assertEqual(b.current_total(), 0)


class ReferenceRealModelTests(unittest.TestCase):
    """Third-party ggml is only the numerical oracle; MicroMaxxer does the work."""

    @classmethod
    def setUpClass(cls):
        if not REAL_MODEL.exists():
            raise unittest.SkipTest('real 2B model not present')
        if not GGML_LIB.exists():
            raise unittest.SkipTest('local ggml reference library not present')
        cls.model = GGUF(REAL_MODEL)
        cls.ggml = c.CDLL(str(GGML_LIB))
        cls.ggml.dequantize_row_q4_0.argtypes = [c.c_void_p, c.c_void_p, c.c_int64]
        cls.fd = os.open(REAL_MODEL, os.O_RDONLY | os.O_CLOEXEC)

    @classmethod
    def tearDownClass(cls):
        os.close(cls.fd)
        cls.model.close()

    def setUp(self):
        print('\n[THIRD-PARTY REFERENCE: ggml dequantize_row_q4_0] vs [MicroMaxxer-OWNED stream+Q4_0 kernel]', self.id(), flush=True)
        lib.mmx_fault_reset()

    def _tensor(self, name):
        return next(t for t in self.model.tensors if t['name'] == name)

    def _read_file(self, off, n):
        return os.pread(self.fd, n, off)

    def _q4_reference_rows(self, tensor, first_row, count, x):
        cols = tensor['dims'][0]
        row_bytes = cols // 32 * 18
        out = []
        for r in range(first_row, first_row + count):
            raw = self._read_file(tensor['absolute'] + r * row_bytes, row_bytes)
            buf = c.create_string_buffer(raw, len(raw))
            floats = (c.c_float * cols)()
            self.ggml.dequantize_row_q4_0(buf, floats, cols)
            out.append(f32(sum(float(floats[i]) * x[i] for i in range(cols))))
        return out

    def test_real_q4_0_multiple_rows_multiple_configs(self):
        t = self._tensor('blk.0.attn_gate.weight')
        self.assertEqual(t['type'], 2)
        self.assertEqual(t['type_name'], 'Q4_0')
        cols = t['dims'][0]
        rows = t['dims'][1]
        row_bytes = cols // 32 * 18
        rnd = random.Random(55)
        x = [f32(((i % 17) - 8) / 16.0) for i in range(cols)]
        first_row, count = 7, 5
        ref = self._q4_reference_rows(t, first_row, count, x)
        ref2 = self._q4_reference_rows(t, rows - 3, 3, x)
        roff = first_row * row_bytes
        rlen = count * row_bytes
        with Budget(total=16 << 20, staging=8 << 20, meta=1 << 16, kernel=1 << 16) as b:
            baseline = None
            for tile in (1000, row_bytes, 65536, 1048576, rlen + 17):
                for buffers in (1, 2):
                    for workers in (1, 2):
                        rc, y, st = call_matvec(REAL_MODEL, t['absolute'], t['bytes'], b, 2,
                                                cols, rows, x, roff, rlen, tile, buffers, workers, count)
                        self.assertEqual(rc, 0, (tile, buffers, workers))
                        self.assertEqual(st.rows_processed, count)
                        self.assertEqual(st.bytes_read, rlen)
                        self.assertEqual(b.current_total(), 0)
                        self.assertLessEqual(st.staging_slots_peak_sum, workers * buffers)
                        for got, exp in zip(y, ref):
                            self.assertLessEqual(abs(got - exp), 1e-5 * max(1.0, abs(exp)),
                                                 (tile, buffers, workers))
                        if baseline is None:
                            baseline = y
                        self.assertEqual(y, baseline)
            # Tail rows of the same tensor.
            roff2 = (rows - 3) * row_bytes
            rc, y2, st = call_matvec(REAL_MODEL, t['absolute'], t['bytes'], b, 2, cols, rows, x,
                                     roff2, 3 * row_bytes, 777, 2, 2, 3)
            self.assertEqual(rc, 0)
            for got, exp in zip(y2, ref2):
                self.assertLessEqual(abs(got - exp), 1e-5 * max(1.0, abs(exp)))
            # Larger Q4_0 tensor, rows crossing many 1 MiB / odd tiles.
            t2 = self._tensor('blk.0.attn_qkv.weight')
            self.assertEqual(t2['type'], 2)
            cols2 = t2['dims'][0]
            row_bytes2 = cols2 // 32 * 18
            x2 = [f32(((i % 7) - 3) / 8.0) for i in range(cols2)]
            ref3 = self._q4_reference_rows(t2, 6139, 5, x2)
            for tile in (1000, 65536, 1048576):
                for workers in (1, 2):
                    rc, y3, st = call_matvec(REAL_MODEL, t2['absolute'], t2['bytes'], b, 2,
                                             cols2, t2['dims'][1], x2, 6139 * row_bytes2,
                                             5 * row_bytes2, tile, 2, workers, 5)
                    self.assertEqual(rc, 0, (tile, workers))
                    self.assertEqual(st.rows_processed, 5)
                    for got, exp in zip(y3, ref3):
                        self.assertLessEqual(abs(got - exp), 1e-5 * max(1.0, abs(exp)))
                    self.assertEqual(b.current_total(), 0)

    def test_real_f32_tensor_rows(self):
        t = self._tensor('blk.0.ssm_conv1d.weight')
        self.assertEqual(t['type'], 0)
        cols, rows = t['dims'][0], t['dims'][1]
        self.assertEqual(cols, 4)
        row_bytes = cols * 4
        first, count = 1000, 8
        raw = self._read_file(t['absolute'] + first * row_bytes, count * row_bytes)
        vals = struct.unpack(f'<{cols * count}f', raw)
        x = [f32(0.5), f32(-0.25), f32(1.25), f32(0.125)]
        ref = [f32(sum(vals[r * cols + c] * x[c] for c in range(cols))) for r in range(count)]
        with Budget(total=4 << 20, staging=2 << 20, meta=1 << 16, kernel=1 << 16) as b:
            for tile in (4, 5, 16, 17, 4096):
                for buffers in (1, 2):
                    for workers in (1, 2):
                        rc, y, st = call_matvec(REAL_MODEL, t['absolute'], t['bytes'], b, 0,
                                                cols, rows, x, first * row_bytes, count * row_bytes,
                                                tile, buffers, workers, count)
                        self.assertEqual(rc, 0, (tile, buffers, workers))
                        self.assertEqual(st.rows_processed, count)
                        self.assertEqual(st.bytes_read, count * row_bytes)
                        for got, exp in zip(y, ref):
                            self.assertLessEqual(abs(got - exp), 1e-5 * max(1.0, abs(exp)))
                        self.assertEqual(b.current_total(), 0)

    def test_real_unsupported_formats_not_routed_through_ggml(self):
        t = next(x for x in self.model.tensors if x['type'] in (3, 14) and len(x['dims']) == 2)
        cols, rows = t['dims'][0], t['dims'][1]
        xfull = (c.c_float * cols)(*([0.25] * cols))
        y = (c.c_float * 1)()
        params = MatvecParams()
        params.type = t['type']
        params.cols = cols
        params.rows = rows
        params.x = xfull
        params.y = y
        params.range_offset = 0
        params.range_length = (cols // TYPES[t['type']][1]) * TYPES[t['type']][2] if cols % TYPES[t['type']][1] == 0 else 1
        params.tile_size = 4096
        params.buffer_count = 2
        params.workers = 1
        st = ExecStats()
        with Budget(total=8 << 20, staging=4 << 20, meta=1 << 16, kernel=1 << 16) as b:
            rc = lib.mmx_stream_matvec(str(REAL_MODEL).encode(), t['absolute'], t['bytes'],
                                       b.handle, c.byref(params), c.byref(st))
            self.assertEqual(rc, MMX_E_UNSUPPORTED)
            self.assertEqual(st.bytes_read, 0)
            self.assertEqual(st.error, MMX_E_UNSUPPORTED)
            self.assertEqual(list(y), [0.0])
            self.assertEqual(b.current_total(), 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
