#!/usr/bin/env python3
"""Synthetic-only kernel checks; no compilation, models, or inference.

Also provides fixtures and ctypes bindings for the repeated benchmark harness.
"""
import ctypes as c
import math
import os
from pathlib import Path
import random
import struct
import sys
import tempfile
import unittest


class BudgetConfig(c.Structure):
    _fields_ = [('total', c.c_uint64), ('limits', c.c_uint64 * 9)]


class Params(c.Structure):
    _fields_ = [('type', c.c_int32), ('cols', c.c_uint64), ('rows', c.c_uint64),
                ('x', c.POINTER(c.c_float)), ('y', c.POINTER(c.c_float)),
                ('positions', c.c_uint32), ('offset', c.c_uint64),
                ('length', c.c_uint64), ('tile', c.c_uint64),
                ('buffers', c.c_uint32), ('workers', c.c_uint32),
                ('cancel', c.POINTER(c.c_int32))]


class Stats(c.Structure):
    _fields_ = [(n, c.c_uint64) for n in
                ('wall_ns', 'compute_ns', 'io_wait_ns', 'io_ns', 'backpressure_ns',
                 'tiles', 'bytes_read', 'rows_processed', 'tile_size')]
    _fields_ += [(n, c.c_uint32) for n in ('workers', 'buffers', 'slots')]
    _fields_ += [('staging_bytes', c.c_uint64), ('error', c.c_int32)]


class BudgetStats(c.Structure):
    _fields_ = [('current', c.c_uint64 * 9), ('peak', c.c_uint64 * 9)]
    _fields_ += [(n, c.c_uint64) for n in ('total_current', 'total_peak', 'limit', 'rejected')]


def f32(x):
    return c.c_float(x).value


def fixture(kind, cols, rows, positions, seed=354):
    """Encode and independently decode GGUF nibble order, with signed scales."""
    rng = random.Random(seed)
    raw = bytearray()
    weights = []
    for row in range(rows):
        decoded = []
        if kind == 0:
            decoded = [f32(rng.uniform(-2, 2)) for _ in range(cols)]
            raw.extend(struct.pack('<' + 'f' * cols, *decoded))
        else:
            for block in range(cols // 32):
                d = (0.0, 2**-24, -0.125, 0.5, 2.0)[(row + block) % 5]
                m = (-0.75, 0.0, 0.25)[block % 3]
                q = bytes(rng.randrange(256) for _ in range(16))
                raw.extend(struct.pack('<e', d))
                if kind == 3:
                    raw.extend(struct.pack('<e', m))
                raw.extend(q)
                integers = [v & 15 for v in q] + [v >> 4 for v in q]
                decoded.extend(f32(f32(d * (v - 8))) if kind == 2 else
                               f32(f32(d * v) + m) for v in integers)
        weights.append(decoded)
    x = [f32(rng.uniform(-1, 1)) for _ in range(cols * positions)]
    expected = [f32(math.fsum(w * x[k * cols + j] for j, w in enumerate(row)))
                for k in range(positions) for row in weights]
    return bytes(raw), x, expected


def check_close(actual, expected):
    for i, (a, b) in enumerate(zip(actual, expected)):
        if not math.isclose(a, b, rel_tol=2e-6, abs_tol=2e-5):
            raise AssertionError(f'element {i}: {a} != {b}')


class Engine:
    def __init__(self, path):
        self.lib = c.CDLL(str(path))
        self.lib.mmx_budget_v04_create.argtypes = [c.POINTER(BudgetConfig)]
        self.lib.mmx_budget_v04_create.restype = c.c_void_p
        self.lib.mmx_budget_destroy.argtypes = [c.c_void_p]
        self.lib.mmx_budget_v04_get_stats.argtypes = [c.c_void_p, c.POINTER(BudgetStats)]
        self.lib.mmx_stream_matvec_batch.argtypes = [c.c_char_p, c.c_uint64, c.c_uint64,
                                                    c.c_void_p, c.POINTER(Params), c.POINTER(Stats)]
        for name in ('mmx_kernel_avx2_available_v05', 'mmx_kernel_avx2_selected_v05'):
            getattr(self.lib, name).argtypes = []
            getattr(self.lib, name).restype = c.c_int

    def run(self, path, byte_count, kind, cols, rows, positions, x,
            scalar=False, tile=4096, workers=1, offset=0, length=0, cancel=False):
        if length == 0 and offset == 0:
            length = byte_count
        previous = os.environ.get('MMX_FORCE_SCALAR')
        os.environ['MMX_FORCE_SCALAR'] = '1' if scalar else '0'
        budget = None
        try:
            selected = self.lib.mmx_kernel_avx2_selected_v05()
            assert selected == (0 if scalar else self.lib.mmx_kernel_avx2_available_v05())
            limit = 8 * 1024 * 1024
            config = BudgetConfig(limit, (c.c_uint64 * 9)(*([limit] * 9)))
            budget = self.lib.mmx_budget_v04_create(c.byref(config))
            if not budget:
                raise RuntimeError('budget creation failed')
            xa = (c.c_float * len(x))(*x)
            ya = (c.c_float * (rows * positions))(*([12345.0] * (rows * positions)))
            flag = c.c_int32(int(cancel))
            p = Params(kind, cols, rows, xa, ya, positions, offset, length, tile, 2, workers,
                       c.pointer(flag))
            stats = Stats()
            rc = self.lib.mmx_stream_matvec_batch(os.fsencode(path), 3, byte_count, budget,
                                                  c.byref(p), c.byref(stats))
            bs = BudgetStats()
            assert self.lib.mmx_budget_v04_get_stats(budget, c.byref(bs)) == 0
            assert bs.total_current == 0, 'budget leaked'
            return rc, list(ya), stats, selected
        finally:
            if budget:
                self.lib.mmx_budget_destroy(budget)
            if previous is None:
                os.environ.pop('MMX_FORCE_SCALAR', None)
            else:
                os.environ['MMX_FORCE_SCALAR'] = previous


class KernelTests(unittest.TestCase):
    def test_formats_positions_tails_and_tiles(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.bin'
            for kind, cols in ((0, 1), (0, 7), (0, 33), (0, 65), (2, 32), (2, 96), (3, 64)):
                for positions in (1, 2, 4, 16):
                    raw, x, expected = fixture(kind, cols, 5, positions)
                    path.write_bytes(b'pad' + raw)
                    for tile in (1, 7, 19, 4096):
                        for scalar in (True, False):
                            with self.subTest(kind=kind, cols=cols, p=positions, tile=tile, scalar=scalar):
                                rc, y, stats, _ = ENGINE.run(path, len(raw), kind, cols, 5,
                                    positions, x, scalar, tile, workers=2)
                                self.assertEqual(rc, 0)
                                self.assertEqual(stats.rows_processed, 5 * positions)
                                check_close(y, expected)

    def test_partial_row_range(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.bin'
            for kind in (0, 2, 3):
                raw, x, expected = fixture(kind, 64, 7, 4)
                path.write_bytes(b'pad' + raw)
                row_bytes = len(raw) // 7
                for scalar in (True, False):
                    rc, y, _, _ = ENGINE.run(path, len(raw), kind, 64, 7, 4, x, scalar,
                                             tile=23, workers=2, offset=row_bytes, length=3*row_bytes)
                    self.assertEqual(rc, 0)
                    for k in range(4):
                        check_close(y[k*7+1:k*7+4], expected[k*7+1:k*7+4])
                        self.assertEqual(y[k*7], 12345.0)
                        self.assertEqual(y[k*7+4:k*7+7], [12345.0]*3)

    def test_cancel_and_legacy_registry(self):
        self.assertEqual(ENGINE.lib.mmx_kernel_supported(3), 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'weights.bin'
            raw, x, _ = fixture(2, 64, 2, 1)
            path.write_bytes(b'pad' + raw)
            for scalar in (True, False):
                rc, y, _, _ = ENGINE.run(path, len(raw), 2, 64, 2, 1, x, scalar, cancel=True)
                self.assertEqual(rc, -6)
                self.assertEqual(y, [12345.0]*2)


if __name__ == '__main__':
    ENGINE = Engine(sys.argv.pop(1))
    unittest.main()
