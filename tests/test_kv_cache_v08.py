#!/usr/bin/env python3
"""MicroMaxxer v0.8 native KV-cache backend tests (no model weights needed):
exact oracle attention, INT8/INT4 quantized attention error, layouts and
bytes/token, transaction/rollback/cancel semantics, shared codec training +
direct code-space attention with exact sinks/recent window."""
import ctypes as c
import math
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    BudgetCfgV04, BudgetStatsV04, F32P, KV_BYTES_PER_TOKEN, MMX_E_BUDGET,
    MMX_E_CANCELLED, MMX_E_INVALID, MMX_E_IO, MMX_E_RANGE, MMX_E_STATE, MMX_OK,
)
from pathlib import Path as _P  # noqa: E402

ROOT = _P(__file__).resolve().parents[1]
DEFAULT_LIB = ROOT / 'build-v06' / 'libmmx-tensor.so'
LIB_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LIB
if len(sys.argv) > 1:
    del sys.argv[1]

LAYERS = 6
HEADS = 2
KD = 256
KW = 512
QH = 8
HIDDEN = 2048
EXACT_BPT = KV_BYTES_PER_TOKEN


class KVConfig(c.Structure):
    _fields_ = [
        ('kind', c.c_uint32), ('flags', c.c_uint32),
        ('int4_group', c.c_uint32), ('reserved', c.c_uint32),
        ('recent_window', c.c_uint64), ('sinks', c.c_uint64),
        ('codec_path', c.c_char_p),
    ]


class KVInspect(c.Structure):
    _fields_ = [(n, c.c_uint64) for n in (
        'persistent_bytes', 'data_bytes', 'metadata_bytes', 'scratch_bytes',
        'bytes_per_token', 'capacity', 'length', 'quantize_ns',
        'attention_ns', 'encode_ops', 'attention_ops', 'query_count',
        'append_count', 'scratch_peak', 'codec_bytes', 'scratch_used_peak')]


class CodecStats(c.Structure):
    _fields_ = [
        ('tokens', c.c_uint64), ('codec_bytes', c.c_uint64),
        ('pca_iters', c.c_uint64), ('relative_error', c.c_double),
        ('baseline_error', c.c_double), ('m_vars', c.c_uint32),
        ('levels', c.c_uint32), ('status', c.c_int32),
    ]


class KVLib:
    def __init__(self, path=DEFAULT_LIB):
        L = c.CDLL(str(path))
        self.L = L
        L.mmx_budget_v04_create.argtypes = [c.POINTER(BudgetCfgV04)]
        L.mmx_budget_v04_create.restype = c.c_void_p
        L.mmx_budget_destroy.argtypes = [c.c_void_p]
        L.mmx_budget_v04_get_stats.argtypes = [c.c_void_p, c.POINTER(BudgetStatsV04)]
        L.mmx_budget_v04_get_stats.restype = c.c_int
        L.mmx_kv_cache_create.argtypes = [
            c.c_void_p, c.POINTER(KVConfig), c.c_uint64,
            c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
        L.mmx_kv_cache_create.restype = c.c_int
        L.mmx_kv_cache_destroy.argtypes = [c.c_void_p]
        L.mmx_kv_cache_destroy.restype = None
        L.mmx_kv_cache_reset.argtypes = [c.c_void_p]
        L.mmx_kv_cache_reset.restype = c.c_int
        L.mmx_kv_cache_rollback.argtypes = [c.c_void_p, c.c_uint64]
        L.mmx_kv_cache_rollback.restype = c.c_int
        L.mmx_kv_cache_begin_tx.argtypes = [c.c_void_p]
        L.mmx_kv_cache_begin_tx.restype = c.c_int
        L.mmx_kv_cache_commit_tx.argtypes = [c.c_void_p]
        L.mmx_kv_cache_commit_tx.restype = c.c_int
        L.mmx_kv_cache_rollback_tx.argtypes = [c.c_void_p]
        L.mmx_kv_cache_rollback_tx.restype = c.c_int
        L.mmx_kv_cache_append.argtypes = [
            c.c_void_p, c.c_uint64, c.c_uint64,
            c.POINTER(F32P), c.POINTER(F32P), c.POINTER(c.c_int32)]
        L.mmx_kv_cache_append.restype = c.c_int
        L.mmx_kv_cache_attention.argtypes = [
            c.c_void_p, c.c_uint32, F32P, c.c_uint64, F32P, F32P,
            c.c_uint64, F32P, c.POINTER(c.c_int32)]
        L.mmx_kv_cache_attention.restype = c.c_int
        L.mmx_kv_cache_inspect.argtypes = [c.c_void_p, c.POINTER(KVInspect)]
        L.mmx_kv_cache_inspect.restype = c.c_int
        L.mmx_kv_codec_train.argtypes = [
            F32P, F32P, c.c_uint64, c.c_uint32, c.c_uint32, c.c_uint32,
            c.c_uint32, c.c_char_p, c.POINTER(CodecStats)]
        L.mmx_kv_codec_train.restype = c.c_int
        L.mmx_kv_codec_inject_encode_error.argtypes = [c.c_int32]
        L.mmx_kv_codec_inject_encode_error.restype = c.c_int

    def budget(self, total=256 << 20, limits=None):
        if limits is None:
            limits = [64 << 20, 8 << 20, 16 << 20, 8 << 20, 64 << 20,
                      64 << 20, 64 << 20, 64 << 20, 64 << 20]
        cfg = BudgetCfgV04(total, (c.c_uint64 * 9)(*limits))
        h = self.L.mmx_budget_v04_create(c.byref(cfg))
        assert h
        return h

    def stats(self, h):
        s = BudgetStatsV04()
        assert self.L.mmx_budget_v04_get_stats(h, c.byref(s)) == 0
        return s

    def create(self, budget, kind, capacity, **kw):
        cfg = KVConfig(kind=kind, flags=kw.get('flags', 0),
                       int4_group=kw.get('int4_group', 0), reserved=0,
                       recent_window=kw.get('recent_window', 0),
                       sinks=kw.get('sinks', 0),
                       codec_path=kw.get('codec_path'))
        cache = c.c_void_p()
        err = c.c_int(-999)
        rc = self.L.mmx_kv_cache_create(budget, c.byref(cfg), capacity,
                                        c.byref(cache), c.byref(err))
        return rc, cache, err.value

    def append(self, cache, past, k_layers, v_layers, cancel=None):
        n = len(k_layers[0]) // KW
        kptrs = (F32P * LAYERS)()
        vptrs = (F32P * LAYERS)()
        karr, varr = [], []
        for l in range(LAYERS):
            ka = (c.c_float * (n * KW))(*k_layers[l])
            va = (c.c_float * (n * KW))(*v_layers[l])
            karr.append(ka)
            varr.append(va)
            kptrs[l] = c.cast(ka, F32P)
            vptrs[l] = c.cast(va, F32P)
        rc = self.L.mmx_kv_cache_append(cache, past, n, kptrs, vptrs,
                                        c.byref(cancel) if cancel is not None else None)
        return rc

    def attention(self, cache, layer, q_rope, past, local_k, local_v,
                  cancel=None):
        n = len(q_rope) // HIDDEN
        qa = (c.c_float * (n * HIDDEN))(*q_rope)
        def _flat(x):
            if x and isinstance(x[0], (list, tuple)):
                return [v for row in x for v in row]
            return x
        lka = (c.c_float * (n * KW))(*_flat(local_k))
        lva = (c.c_float * (n * KW))(*_flat(local_v))
        out = (c.c_float * (n * HIDDEN))()
        rc = self.L.mmx_kv_cache_attention(
            cache, layer, c.cast(qa, F32P), past, c.cast(lka, F32P),
            c.cast(lva, F32P), n, c.cast(out, F32P),
            c.byref(cancel) if cancel is not None else None)
        return rc, list(out)

    def inspect(self, cache):
        st = KVInspect()
        assert self.L.mmx_kv_cache_inspect(cache, c.byref(st)) == MMX_OK
        return st


def rand_vec(rng, n, scale=1.0):
    return [rng.gauss(0.0, scale) for _ in range(n)]


def make_kv(rng, n):
    k = [[rng.gauss(0, 1.0) for _ in range(n * KW)] for _ in range(LAYERS)]
    v = [[rng.gauss(0, 1.0) for _ in range(n * KW)] for _ in range(LAYERS)]
    return k, v


def slice_layers(layers, start, count):
    return [layers[l][start * KW:(start + count) * KW] for l in range(LAYERS)]


def rope(x, pos, base=1e7, dims=64):
    y = list(x)
    step = base ** (-2.0 / dims)
    half = dims // 2
    for h in range(len(x) // KD):
        theta = float(pos)
        off = h * KD
        for j in range(half):
            co = math.cos(theta)
            si = math.sin(theta)
            a = x[off + j]
            b = x[off + j + half]
            y[off + j] = a * co - b * si
            y[off + j + half] = a * si + b * co
            theta *= step
    return y


def reference_attention(q_rows, k_rows, v_rows, past, n):
    """Double-precision causal GQA attention; q_rows[n][2048] post-RoPE,
    history k_rows/v_rows[past][512], new rows at indices past..past+n-1."""
    out = []
    for i in range(n):
        row = [0.0] * HIDDEN
        for h in range(QH):
            kh = h // 4
            q = q_rows[i][h * KD:(h + 1) * KD]
            valid = past + i + 1
            scores = []
            for j in range(valid):
                k = k_rows[j][kh * KD:(kh + 1) * KD]
                dot = sum(a * b for a, b in zip(q, k))
                scores.append(dot * 0.0625)
            mx = max(scores)
            ex = [math.exp(s - mx) for s in scores]
            den = sum(ex)
            probs = [e / den for e in ex]
            for d in range(KD):
                acc = 0.0
                for j in range(valid):
                    v = v_rows[j][kh * KD + d]
                    acc += probs[j] * v
                row[h * KD + d] = acc
        out.extend(row)
    return out


def rms_rel(a, b):
    num = sum((x - y) ** 2 for x, y in zip(a, b))
    den = sum(y * y for y in b)
    return math.sqrt(num / max(den, 1e-30))


def max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


class KVBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kv = KVLib(LIB_PATH)

    def setUp(self):
        self.budget = self.kv.budget()

    def tearDown(self):
        s = self.kv.stats(self.budget)
        self.assertEqual(s.total_current, 0, f'budget leak {s.total_current}')
        self.kv.L.mmx_budget_destroy(self.budget)

    def test_create_validation_and_budget_accounting(self):
        kv = self.kv
        rc, cache, err = kv.create(self.budget, 0, 16)
        self.assertEqual((rc, err), (MMX_OK, MMX_OK))
        st = kv.inspect(cache)
        exact_bpt = EXACT_BPT
        self.assertEqual(st.capacity, 16)
        self.assertEqual(st.bytes_per_token, exact_bpt)
        bs = kv.stats(self.budget)
        self.assertEqual(bs.current[7], st.data_bytes)
        self.assertEqual(bs.current[2], st.scratch_bytes)
        self.assertEqual(bs.current[3], st.metadata_bytes)
        self.assertEqual(st.persistent_bytes, st.data_bytes + st.metadata_bytes)
        kv.L.mmx_kv_cache_destroy(cache)
        self.assertEqual(kv.stats(self.budget).total_current, 0)

        cases = [
            dict(kind=99), dict(kind=0, flags=1), dict(kind=2, int4_group=7),
            dict(kind=3, codec_path=None),
            dict(kind=3, codec_path=b'/nonexistent/codec.bin'),
        ]
        for kw in cases:
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                rc, cache, err = kv.create(self.budget, kw.pop('kind'), 16,
                                           **kw)
                self.assertNotEqual(rc, MMX_OK)
                self.assertFalse(cache.value)
                self.assertEqual(kv.stats(self.budget).total_current, 0)

        rc, cache, _ = kv.create(self.budget, 0, 0)
        self.assertEqual(rc, MMX_E_INVALID)

    def test_bytes_per_token_int8_int4(self):
        kv = self.kv
        cap = 64
        rc, c8, _ = kv.create(self.budget, 1, cap)
        self.assertEqual(rc, MMX_OK)
        st = kv.inspect(c8)
        bpt = st.bytes_per_token
        # 2*6*512 codes + 2*6*2*4 scale bytes = 6240
        self.assertEqual(bpt, 6240)
        self.assertLess(bpt, EXACT_BPT / 3.9)
        kv.L.mmx_kv_cache_destroy(c8)

        rc, c4, _ = kv.create(self.budget, 2, cap, int4_group=32)
        self.assertEqual(rc, MMX_OK)
        bpt32 = kv.inspect(c4).bytes_per_token
        self.assertEqual(bpt32, 6 * (2 * 256 + 32 * 4))
        kv.L.mmx_kv_cache_destroy(c4)

        rc, c4h, _ = kv.create(self.budget, 2, cap, int4_group=256)
        self.assertEqual(rc, MMX_OK)
        bpth = kv.inspect(c4h).bytes_per_token
        self.assertEqual(bpth, 6 * (2 * 256 + 4 * 4))
        self.assertLess(bpth, bpt32)
        kv.L.mmx_kv_cache_destroy(c4h)

    def test_exact_attention_matches_independent_oracle(self):
        kv = self.kv
        rng = random.Random(1234)
        past, n = 5, 4
        k, v = make_kv(rng, past + n)
        q_raw = [rng.gauss(0, 0.5) for _ in range(n * HIDDEN)]
        q_rows = []
        for i in range(n):
            for h in range(QH):
                off = i * HIDDEN + h * KD
                q_rows.append(None)
            # rope per head on full row
        q_rope = []
        for i in range(n):
            src = q_raw[i * HIDDEN:(i + 1) * HIDDEN]
            row = []
            for h in range(QH):
                row.extend(rope(src[h * KD:(h + 1) * KD], past + i))
            q_rope.extend(row)

        rc, cache, _ = kv.create(self.budget, 0, 32)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(kv.append(cache, 0, slice_layers(k, 0, past),
                                  slice_layers(v, 0, past)), MMX_OK)
        # layer 2, local rows 5..8
        rc, out = kv.attention(cache, 2,
                               q_rope, past,
                               [k[2][j * KW:(j + 1) * KW] for j in range(past, past + n)],
                               [v[2][j * KW:(j + 1) * KW] for j in range(past, past + n)])
        self.assertEqual(rc, MMX_OK)
        k_rows = [k[2][j * KW:(j + 1) * KW] for j in range(past + n)]
        v_rows = [v[2][j * KW:(j + 1) * KW] for j in range(past + n)]
        ref = reference_attention(
            [q_rope[i * HIDDEN:(i + 1) * HIDDEN] for i in range(n)],
            k_rows, v_rows, past, n)
        self.assertLess(max_abs(out, ref), 2e-4, 'exact backend attention drift')
        kv.L.mmx_kv_cache_destroy(cache)

    def _quant_attention_error(self, kind, **kw):
        kv = self.kv
        rng = random.Random(99)
        past, n = 32, 4
        k, v = make_kv(rng, past + n)
        q_rope = []
        for i in range(n):
            src = [rng.gauss(0, 0.5) for _ in range(HIDDEN)]
            row = []
            for h in range(QH):
                row.extend(rope(src[h * KD:(h + 1) * KD], past + i))
            q_rope.extend(row)
        rc, ce, _ = kv.create(self.budget, 0, 64)
        self.assertEqual(rc, MMX_OK)
        rc, cq, _ = kv.create(self.budget, kind, 64, **kw)
        self.assertEqual(rc, MMX_OK)
        for c in (ce, cq):
            self.assertEqual(kv.append(c, 0, slice_layers(k, 0, past),
                                      slice_layers(v, 0, past)), MMX_OK)
        lk = [k[4][j * KW:(j + 1) * KW] for j in range(past, past + n)]
        lv = [v[4][j * KW:(j + 1) * KW] for j in range(past, past + n)]
        rc, oe = kv.attention(ce, 4, q_rope, past, lk, lv)
        self.assertEqual(rc, MMX_OK)
        rc, oq = kv.attention(cq, 4, q_rope, past, lk, lv)
        self.assertEqual(rc, MMX_OK)
        st = kv.inspect(cq)
        kv.L.mmx_kv_cache_destroy(ce)
        kv.L.mmx_kv_cache_destroy(cq)
        return rms_rel(oq, oe), max_abs(oq, oe), st

    def test_int8_attention_error_and_scalar_avx2_agreement(self):
        rel, worst, st = self._quant_attention_error(1)
        self.assertLess(rel, 0.02, f'INT8 attention rel error {rel}')
        self.assertLess(worst, 0.08, f'INT8 attention abs error {worst}')
        self.assertEqual(st.append_count, 1)
        self.assertGreater(st.quantize_ns, 0)
        self.assertGreater(st.attention_ns, 0)
        # scalar vs AVX2 must execute the same kernel math within float noise
        old = os.environ.get('MMX_FORCE_SCALAR')
        try:
            os.environ['MMX_FORCE_SCALAR'] = '1'
            rel_s, worst_s, _ = self._quant_attention_error(1)
        finally:
            if old is None:
                os.environ.pop('MMX_FORCE_SCALAR', None)
            else:
                os.environ['MMX_FORCE_SCALAR'] = old
        self.assertAlmostEqual(rel, rel_s, delta=2e-4)
        self.assertLess(worst_s, 0.08)

    def test_int4_group_and_per_head_layouts(self):
        rel32, worst32, st32 = self._quant_attention_error(2, int4_group=32)
        relh, worsth, sth = self._quant_attention_error(2, int4_group=256)
        self.assertLess(rel32, 0.12, f'INT4 group32 rel error {rel32}')
        self.assertLess(relh, 0.18, f'INT4 per-head rel error {relh}')
        self.assertLessEqual(rel32, relh + 1e-4,
                             f'group32 {rel32} should beat per-head {relh}')
        self.assertEqual(st32.bytes_per_token, 3840)
        self.assertEqual(sth.bytes_per_token, 6 * 528)

    def test_transaction_rollback_cancel_each_backend(self):
        kv = self.kv
        rng = random.Random(7)
        for kind in (0, 1, 2):
            with self.subTest(kind=kind):
                past, n1, n2 = 4, 3, 2
                k, v = make_kv(rng, past + n1 + n2)
                q_rope = []
                for i in range(1):
                    src = [rng.gauss(0, 0.5) for _ in range(HIDDEN)]
                    row = []
                    for h in range(QH):
                        row.extend(rope(src[h * KD:(h + 1) * KD], 0))
                    q_rope.extend(row)
                lk = [k[0][0:KW]]
                lv = [v[0][0:KW]]
                rc, cache, _ = kv.create(self.budget, kind, 12)
                self.assertEqual(rc, MMX_OK)
                self.assertEqual(kv.append(cache, 0, slice_layers(k, 0, past),
                                          slice_layers(v, 0, past)), MMX_OK)
                kq = [k[0][past * KW:(past + 1) * KW]]
                vq = [v[0][past * KW:(past + 1) * KW]]
                qsrc = [rng.gauss(0, 0.5) for _ in range(HIDDEN)]
                qrow = []
                for h in range(QH):
                    qrow.extend(rope(qsrc[h * KD:(h + 1) * KD], past))
                rc, out0 = kv.attention(cache, 0, qrow, past, kq, vq)
                self.assertEqual(rc, MMX_OK)
                self.assertEqual(kv.L.mmx_kv_cache_begin_tx(cache), MMX_OK)
                self.assertEqual(kv.append(cache, past,
                                          slice_layers(k, past, n1),
                                          slice_layers(v, past, n1)), MMX_OK)
                self.assertEqual(kv.inspect(cache).length, past + n1)
                self.assertEqual(kv.L.mmx_kv_cache_rollback_tx(cache), MMX_OK)
                self.assertEqual(kv.inspect(cache).length, past)
                rc, out1 = kv.attention(cache, 0, qrow, past, kq, vq)
                self.assertEqual(rc, MMX_OK)
                self.assertLess(max_abs(out0, out1), 2e-4,
                                f'rollback changed attention kind={kind}')
                # cancelled append inside a transaction leaves length/state intact
                self.assertEqual(kv.L.mmx_kv_cache_begin_tx(cache), MMX_OK)
                cancel = c.c_int32(1)
                self.assertEqual(kv.append(cache, past,
                                           slice_layers(k, past, n1),
                                           slice_layers(v, past, n1),
                                           cancel=cancel), MMX_E_CANCELLED)
                self.assertEqual(kv.inspect(cache).length, past)
                self.assertEqual(kv.L.mmx_kv_cache_rollback_tx(cache), MMX_OK)
                # out-of-range append does not mutate
                self.assertEqual(kv.append(cache, past,
                                           slice_layers(k, past, n1),
                                           slice_layers(v, past, n1)), MMX_OK)
                self.assertEqual(kv.append(cache, past + n1,
                                           slice_layers(k, 0, 40),
                                           slice_layers(v, 0, 40)), MMX_E_RANGE)
                # maybe tests
                self.assertEqual(kv.L.mmx_kv_cache_rollback(cache, 2), MMX_OK)
                self.assertEqual(kv.inspect(cache).length, 2)
                kv.L.mmx_kv_cache_destroy(cache)

    def test_shared_transaction_partial_failure_atomicity(self):
        """A failed/cancelled append inside a shared transaction must not
        corrupt earlier successful appends or the transaction undo state.
        Reproduces the v0.8 bug where the second append's cancel reverted all
        exact window rows to transaction start while leaving length after the
        first append, so attention at the current length returned INVALID."""
        kv = self.kv
        rng = random.Random(2027)
        n_train = 48
        k, v = make_kv(rng, n_train)
        for l in range(LAYERS):
            for t in range(n_train):
                base = t / n_train
                for d in range(KW):
                    v[l][t * KW + d] = (
                        0.25 * math.sin(0.02 * d + 4 * base) +
                        rng.gauss(0, 0.02))
        q_by_pos = {}
        for pos in range(n_train):
            src = [rng.gauss(0, 0.5) for _ in range(HIDDEN)]
            row = []
            for h in range(QH):
                row.extend(rope(src[h * KD:(h + 1) * KD], pos))
            q_by_pos[pos] = row
        with tempfile.TemporaryDirectory() as td:
            cpath = os.path.join(td, 'codec.bin')
            kf = (c.c_float * (LAYERS * n_train * KW))(
                *[x for l in range(LAYERS) for x in k[l]])
            vf = (c.c_float * (LAYERS * n_train * KW))(
                *[x for l in range(LAYERS) for x in v[l]])
            cst = CodecStats()
            rc = kv.L.mmx_kv_codec_train(
                c.cast(kf, F32P), c.cast(vf, F32P), n_train, 16, 8, 2, 17,
                cpath.encode(), c.byref(cst))
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(cst.status, MMX_OK)

            window, sinks, capacity = 4, 2, 32

            def new_cache():
                rc_, cache, _ = kv.create(
                    self.budget, 3, capacity, recent_window=window,
                    sinks=sinks, codec_path=cpath.encode())
                self.assertEqual(rc_, MMX_OK)
                return cache

            def attention_snapshot(cache, past):
                outs = []
                for l in range(LAYERS):
                    lk = k[l][past * KW:(past + 1) * KW]
                    lv = v[l][past * KW:(past + 1) * KW]
                    rc_, out = kv.attention(
                        cache, l, q_by_pos[past], past, lk, lv)
                    self.assertEqual(
                        rc_, MMX_OK,
                        f'shared attention layer={l} past={past} rc={rc_}')
                    outs.append(out)
                return outs

            def assert_same(a, b, label):
                for l in range(LAYERS):
                    self.assertEqual(len(a[l]), len(b[l]))
                    self.assertLessEqual(
                        max_abs(a[l], b[l]), 1e-7,
                        f'{label}: layer={l} max_abs={max_abs(a[l], b[l])}')

            shared = new_cache()
            ref = new_cache()
            try:
                prefix = 7  # sinks 0..1, coded token 2, window 3..6
                self.assertEqual(
                    kv.append(shared, 0, slice_layers(k, 0, prefix),
                              slice_layers(v, 0, prefix)), MMX_OK)
                self.assertEqual(
                    kv.append(ref, 0, slice_layers(k, 0, prefix),
                              slice_layers(v, 0, prefix)), MMX_OK)
                snap_prefix = attention_snapshot(shared, prefix)
                self.assertEqual(kv.inspect(shared).length, prefix)
                bs0 = kv.stats(self.budget)
                budget0 = (list(bs0.current), bs0.total_current,
                           bs0.total_peak, bs0.rejected_reservations)

                # Transaction: append A succeeds, mutating all 6 layers/window.
                self.assertEqual(kv.L.mmx_kv_cache_begin_tx(shared), MMX_OK)
                self.assertEqual(kv.L.mmx_kv_cache_begin_tx(shared), MMX_E_STATE)
                self.assertEqual(
                    kv.append(shared, prefix, slice_layers(k, prefix, 2),
                              slice_layers(v, prefix, 2)), MMX_OK)
                self.assertEqual(kv.inspect(shared).length, prefix + 2)
                snap_a = attention_snapshot(shared, prefix + 2)

                # Invalid/out-of-range appends inside the tx do not mutate.
                self.assertEqual(
                    kv.append(shared, prefix, slice_layers(k, prefix, 1),
                              slice_layers(v, prefix, 1)), MMX_E_STATE)
                self.assertEqual(
                    kv.append(shared, prefix + 2, slice_layers(k, 0, 40),
                              slice_layers(v, 0, 40)), MMX_E_RANGE)
                self.assertEqual(kv.inspect(shared).length, prefix + 2)

                # Later append B is cancelled. Before the fix this restored
                # all touched window slots to tx start while length stayed at
                # A's end, so attention at the current length returned INVALID.
                cancel = c.c_int32(1)
                rc = kv.append(shared, prefix + 2,
                               slice_layers(k, prefix + 2, 2),
                               slice_layers(v, prefix + 2, 2), cancel=cancel)
                self.assertEqual(rc, MMX_E_CANCELLED)
                self.assertEqual(kv.inspect(shared).length, prefix + 2)
                snap_after_cancel = attention_snapshot(shared, prefix + 2)
                assert_same(snap_a, snap_after_cancel,
                            'cancelled append changed visible state')

                # Rollback restores the exact transaction-start state.
                self.assertEqual(kv.L.mmx_kv_cache_rollback_tx(shared), MMX_OK)
                self.assertEqual(kv.inspect(shared).length, prefix)
                assert_same(snap_prefix, attention_snapshot(shared, prefix),
                            'rollback_tx did not restore prefix state')

                # Repeated rollback/cleanup stays rejected, state intact.
                self.assertEqual(
                    kv.L.mmx_kv_cache_rollback_tx(shared), MMX_E_STATE)
                self.assertEqual(
                    kv.L.mmx_kv_cache_commit_tx(shared), MMX_E_STATE)
                self.assertEqual(kv.inspect(shared).length, prefix)
                assert_same(snap_prefix, attention_snapshot(shared, prefix),
                            'repeated rollback changed state')
                bs1 = kv.stats(self.budget)
                self.assertEqual(
                    (list(bs1.current), bs1.total_current, bs1.total_peak,
                     bs1.rejected_reservations), budget0,
                    'transaction failure changed MemoryBudget state')

                # Multi-append tx whose window slots wrap and are overwritten
                # more than once, then a later append is cancelled.
                self.assertEqual(kv.L.mmx_kv_cache_begin_tx(shared), MMX_OK)
                self.assertEqual(
                    kv.append(shared, prefix, slice_layers(k, prefix, 2),
                              slice_layers(v, prefix, 2)), MMX_OK)
                self.assertEqual(
                    kv.append(shared, prefix + 2,
                              slice_layers(k, prefix + 2, 3),
                              slice_layers(v, prefix + 2, 3)), MMX_OK)
                self.assertEqual(kv.inspect(shared).length, prefix + 5)
                snap_wrap = attention_snapshot(shared, prefix + 5)
                rc = kv.append(shared, prefix + 5,
                               slice_layers(k, prefix + 5, 2),
                               slice_layers(v, prefix + 5, 2), cancel=cancel)
                self.assertEqual(rc, MMX_E_CANCELLED)
                assert_same(snap_wrap,
                            attention_snapshot(shared, prefix + 5),
                            'cancel after wrapped multi-append changed state')
                self.assertEqual(kv.L.mmx_kv_cache_rollback_tx(shared), MMX_OK)
                self.assertEqual(kv.inspect(shared).length, prefix)
                assert_same(snap_prefix, attention_snapshot(shared, prefix),
                            'wrapped multi-append rollback changed state')

                # A subsequent valid transaction matches a clean reference
                # cache that committed the same tokens in one append.
                self.assertEqual(kv.L.mmx_kv_cache_begin_tx(shared), MMX_OK)
                self.assertEqual(
                    kv.append(shared, prefix, slice_layers(k, prefix, 2),
                              slice_layers(v, prefix, 2)), MMX_OK)
                self.assertEqual(
                    kv.append(shared, prefix + 2,
                              slice_layers(k, prefix + 2, 3),
                              slice_layers(v, prefix + 2, 3)), MMX_OK)
                self.assertEqual(
                    kv.L.mmx_kv_cache_commit_tx(shared), MMX_OK)
                self.assertEqual(
                    kv.append(ref, prefix, slice_layers(k, prefix, 5),
                              slice_layers(v, prefix, 5)), MMX_OK)
                self.assertEqual(kv.inspect(shared).length, prefix + 5)
                snap_committed = attention_snapshot(shared, prefix + 5)
                assert_same(snap_committed,
                            attention_snapshot(ref, prefix + 5),
                            'valid tx differs from clean reference')
                self.assertEqual(
                    kv.L.mmx_kv_cache_rollback_tx(shared), MMX_E_STATE)
                assert_same(attention_snapshot(shared, prefix + 5),
                            snap_committed,
                            'rollback after commit changed committed state')

                # Cancelled append outside a transaction leaves state usable
                # and a following valid append matches the reference.
                past = prefix + 5
                rc = kv.append(shared, past, slice_layers(k, past, 2),
                               slice_layers(v, past, 2), cancel=cancel)
                self.assertEqual(rc, MMX_E_CANCELLED)
                self.assertEqual(kv.inspect(shared).length, past)
                assert_same(snap_committed,
                            attention_snapshot(shared, past),
                            'non-tx cancelled append changed state')
                self.assertEqual(
                    kv.append(shared, past, slice_layers(k, past, 2),
                              slice_layers(v, past, 2)), MMX_OK)
                self.assertEqual(
                    kv.append(ref, past, slice_layers(k, past, 2),
                              slice_layers(v, past, 2)), MMX_OK)
                assert_same(attention_snapshot(shared, past + 2),
                            attention_snapshot(ref, past + 2),
                            'append after non-tx cancel differs from reference')
            finally:
                kv.L.mmx_kv_cache_destroy(shared)
                kv.L.mmx_kv_cache_destroy(ref)

    def test_shared_transaction_injected_encoder_error_atomicity(self):
        """Stage 2A preflight: a genuine codec encoder error (MMX_E_IO from
        encode_token, not cancellation) injected partway through a later append
        in an active transaction must preserve earlier successful appends and
        rollback exactly, and the next valid transaction must match a clean
        reference cache."""
        kv = self.kv
        rng = random.Random(20270101)
        n_train = 40
        k, v = make_kv(rng, n_train)
        for l in range(LAYERS):
            for t in range(n_train):
                base = t / n_train
                for d in range(KW):
                    v[l][t * KW + d] = (
                        0.25 * math.sin(0.02 * d + 4 * base) +
                        rng.gauss(0, 0.02))
        q_by_pos = {}
        for pos in range(n_train):
            src = [rng.gauss(0, 0.5) for _ in range(HIDDEN)]
            row = []
            for h in range(QH):
                row.extend(rope(src[h * KD:(h + 1) * KD], pos))
            q_by_pos[pos] = row
        with tempfile.TemporaryDirectory() as td:
            cpath = os.path.join(td, 'codec.bin')
            kf = (c.c_float * (LAYERS * n_train * KW))(
                *[x for l in range(LAYERS) for x in k[l]])
            vf = (c.c_float * (LAYERS * n_train * KW))(
                *[x for l in range(LAYERS) for x in v[l]])
            cst = CodecStats()
            rc = kv.L.mmx_kv_codec_train(
                c.cast(kf, F32P), c.cast(vf, F32P), n_train, 16, 8, 2, 19,
                cpath.encode(), c.byref(cst))
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(cst.status, MMX_OK)
            window, sinks, capacity = 4, 2, 32

            def new_cache():
                rc_, cache, _ = kv.create(
                    self.budget, 3, capacity, recent_window=window,
                    sinks=sinks, codec_path=cpath.encode())
                self.assertEqual(rc_, MMX_OK)
                return cache

            def snapshot(cache, past):
                outs = []
                for l in range(LAYERS):
                    rc_, out = kv.attention(
                        cache, l, q_by_pos[past], past,
                        k[l][past * KW:(past + 1) * KW],
                        v[l][past * KW:(past + 1) * KW])
                    self.assertEqual(rc_, MMX_OK,
                                     f'layer={l} past={past} rc={rc_}')
                    outs.append(out)
                return outs

            def assert_same(a, b, label):
                for l in range(LAYERS):
                    self.assertLessEqual(
                        max_abs(a[l], b[l]), 1e-7, f'{label} layer={l}')

            shared, ref = new_cache(), new_cache()
            try:
                prefix = 7
                for c_ in (shared, ref):
                    self.assertEqual(
                        kv.append(c_, 0, slice_layers(k, 0, prefix),
                                  slice_layers(v, 0, prefix)), MMX_OK)
                snap_prefix = snapshot(shared, prefix)
                bs0 = kv.stats(self.budget)
                budget0 = (list(bs0.current), bs0.total_current,
                           bs0.total_peak, bs0.rejected_reservations)

                self.assertEqual(kv.L.mmx_kv_cache_begin_tx(shared), MMX_OK)
                self.assertEqual(
                    kv.append(shared, prefix, slice_layers(k, prefix, 2),
                              slice_layers(v, prefix, 2)), MMX_OK)
                self.assertEqual(kv.inspect(shared).length, prefix + 2)
                snap_a = snapshot(shared, prefix + 2)

                # Allow one token of append B to encode (invisible code rows
                # at >= length), then the real encoder returns MMX_E_IO.
                self.assertEqual(
                    kv.L.mmx_kv_codec_inject_encode_error(1), MMX_OK)
                rc = kv.append(shared, prefix + 2,
                               slice_layers(k, prefix + 2, 3),
                               slice_layers(v, prefix + 2, 3))
                self.assertEqual(rc, MMX_E_IO)
                self.assertNotEqual(rc, MMX_E_CANCELLED)
                self.assertEqual(kv.inspect(shared).length, prefix + 2)
                assert_same(snap_a, snapshot(shared, prefix + 2),
                            'injected encoder error changed visible state')

                self.assertEqual(
                    kv.L.mmx_kv_cache_rollback_tx(shared), MMX_OK)
                self.assertEqual(kv.inspect(shared).length, prefix)
                assert_same(snap_prefix, snapshot(shared, prefix),
                            'rollback after encoder error did not restore')
                self.assertEqual(
                    kv.L.mmx_kv_cache_rollback_tx(shared), MMX_E_STATE)
                self.assertEqual(
                    kv.L.mmx_kv_cache_commit_tx(shared), MMX_E_STATE)
                bs1 = kv.stats(self.budget)
                self.assertEqual(
                    (list(bs1.current), bs1.total_current, bs1.total_peak,
                     bs1.rejected_reservations), budget0,
                    'encoder failure changed MemoryBudget state')

                # Subsequent valid transaction must match a clean reference.
                self.assertEqual(kv.L.mmx_kv_cache_begin_tx(shared), MMX_OK)
                self.assertEqual(
                    kv.append(shared, prefix, slice_layers(k, prefix, 5),
                              slice_layers(v, prefix, 5)), MMX_OK)
                self.assertEqual(kv.L.mmx_kv_cache_commit_tx(shared), MMX_OK)
                self.assertEqual(
                    kv.append(ref, prefix, slice_layers(k, prefix, 5),
                              slice_layers(v, prefix, 5)), MMX_OK)
                self.assertEqual(kv.inspect(shared).length, prefix + 5)
                assert_same(snapshot(shared, prefix + 5),
                            snapshot(ref, prefix + 5),
                            'post-error transaction differs from reference')
                # Injected encoder error outside a transaction also leaves
                # state usable and the next append matches the reference.
                past = prefix + 5
                self.assertEqual(
                    kv.L.mmx_kv_codec_inject_encode_error(0), MMX_OK)
                self.assertEqual(
                    kv.append(shared, past, slice_layers(k, past, 2),
                              slice_layers(v, past, 2)), MMX_E_IO)
                self.assertEqual(kv.inspect(shared).length, past)
                self.assertEqual(
                    kv.append(shared, past, slice_layers(k, past, 2),
                              slice_layers(v, past, 2)), MMX_OK)
                self.assertEqual(
                    kv.append(ref, past, slice_layers(k, past, 2),
                              slice_layers(v, past, 2)), MMX_OK)
                assert_same(snapshot(shared, past + 2),
                            snapshot(ref, past + 2),
                            'post-error non-tx append differs from reference')
            finally:
                kv.L.mmx_kv_codec_inject_encode_error(-1)
                kv.L.mmx_kv_cache_destroy(shared)
                kv.L.mmx_kv_cache_destroy(ref)

    def test_shared_codec_train_window_exact_and_rollback(self):
        kv = self.kv
        rng = random.Random(2026)
        n_train = 40
        k, v = make_kv(rng, n_train)
        # make values smooth so a small PCA codec can reconstruct meaningful energy
        for l in range(LAYERS):
            for t in range(n_train):
                base = t / n_train
                for d in range(KW):
                    v[l][t * KW + d] = 0.3 * math.sin(0.01 * d + 3 * base) + \
                        rng.gauss(0, 0.02)
        with tempfile.TemporaryDirectory() as td:
            codec_path = os.path.join(td, 'codec.bin')
            kf = (c.c_float * (LAYERS * n_train * KW))(*[x for l in range(LAYERS) for x in k[l]])
            vf = (c.c_float * (LAYERS * n_train * KW))(*[x for l in range(LAYERS) for x in v[l]])
            st = CodecStats()
            rc = kv.L.mmx_kv_codec_train(
                c.cast(kf, F32P), c.cast(vf, F32P), n_train, 16, 8, 2, 5,
                codec_path.encode(), c.byref(st))
            self.assertEqual(rc, MMX_OK, f'train rc={rc}')
            self.assertEqual(st.status, MMX_OK)
            self.assertTrue(os.path.exists(codec_path))
            self.assertGreater(st.codec_bytes, 0)
            self.assertLess(st.relative_error, st.baseline_error + 1e-6)
            self.assertTrue(math.isfinite(st.relative_error))
            # deterministic: second run byte-identical
            p2 = os.path.join(td, 'codec2.bin')
            st2 = CodecStats()
            rc = kv.L.mmx_kv_codec_train(
                c.cast(kf, F32P), c.cast(vf, F32P), n_train, 16, 8, 2, 5,
                p2.encode(), c.byref(st2))
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(Path(codec_path).read_bytes(), Path(p2).read_bytes())

            # shared cache: sinks=2, window=6; all 8 history tokens are exact
            rc, shared, _ = kv.create(self.budget, 3, 32, recent_window=6,
                                      sinks=2, codec_path=codec_path.encode())
            self.assertEqual(rc, MMX_OK)
            rc, exact, _ = kv.create(self.budget, 0, 32)
            self.assertEqual(rc, MMX_OK)
            hist = 8
            self.assertEqual(kv.append(exact, 0, slice_layers(k, 0, hist),
                                       slice_layers(v, 0, hist)), MMX_OK)
            self.assertEqual(kv.append(shared, 0, slice_layers(k, 0, hist),
                                       slice_layers(v, 0, hist)), MMX_OK)
            # append a 2-token chunk to also test multi-token encode
            self.assertEqual(kv.append(exact, hist, slice_layers(k, hist, 2),
                                       slice_layers(v, hist, 2)), MMX_OK)
            self.assertEqual(kv.append(shared, hist, slice_layers(k, hist, 2),
                                       slice_layers(v, hist, 2)), MMX_OK)
            # two new queries at absolute positions 10, 11 with matching local rows
            qrow = []
            for i in (10, 11):
                qsrc = [rng.gauss(0, 0.5) for _ in range(HIDDEN)]
                for h in range(QH):
                    qrow.extend(rope(qsrc[h * KD:(h + 1) * KD], i))
            kq = [k[0][j * KW:(j + 1) * KW] for j in (10, 11)]
            vq = [v[0][j * KW:(j + 1) * KW] for j in (10, 11)]
            past_now = hist + 2
            rc, oe = kv.attention(exact, 0, qrow, past_now, kq, vq)
            self.assertEqual(rc, MMX_OK)
            rc, os_ = kv.attention(shared, 0, qrow, past_now, kq, vq)
            self.assertEqual(rc, MMX_OK)
            # history 10 > sinks+window 8, so positions 2..3 use shared codes
            self.assertTrue(all(math.isfinite(x) for x in os_))
            rc, pre = kv.attention(shared, 0, qrow, past_now, kq, vq)
            # transaction rollback restores exact pre-tx attention result
            self.assertEqual(kv.L.mmx_kv_cache_begin_tx(shared), MMX_OK)
            self.assertEqual(kv.append(shared, past_now,
                                       slice_layers(k, 12, 3),
                                       slice_layers(v, 12, 3)), MMX_OK)
            self.assertEqual(kv.inspect(shared).length, past_now + 3)
            self.assertEqual(kv.L.mmx_kv_cache_rollback_tx(shared), MMX_OK)
            self.assertEqual(kv.inspect(shared).length, past_now)
            rc, post = kv.attention(shared, 0, qrow, past_now, kq, vq)
            self.assertEqual(rc, MMX_OK)
            self.assertLess(max_abs(pre, post), 1e-5,
                            'shared rollback_tx leaked window state')
            # rollback to 8 then compare against fresh shared cache with 8 tokens
            self.assertEqual(kv.L.mmx_kv_cache_rollback(shared, hist), MMX_OK)
            rc, fresh, _ = kv.create(self.budget, 3, 32, recent_window=6,
                                     sinks=2, codec_path=codec_path.encode())
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(kv.append(fresh, 0, slice_layers(k, 0, hist),
                                       slice_layers(v, 0, hist)), MMX_OK)
            q8 = []
            for i in (8, 9):
                qsrc = [rng.gauss(0, 0.5) for _ in range(HIDDEN)]
                for h in range(QH):
                    q8.extend(rope(qsrc[h * KD:(h + 1) * KD], i))
            k8 = [k[0][j * KW:(j + 1) * KW] for j in (8, 9)]
            v8 = [v[0][j * KW:(j + 1) * KW] for j in (8, 9)]
            rc, o_rb = kv.attention(shared, 0, q8, hist, k8, v8)
            rc2, o_fr = kv.attention(fresh, 0, q8, hist, k8, v8)
            self.assertEqual((rc, rc2), (MMX_OK, MMX_OK))
            # After commit, slots overwritten by later tokens are re-decoded from
            # the shared code (documented lossy fill); slots still resident stay
            # exact. Result must stay close to a fresh exact-window encode.
            self.assertLess(max_abs(o_rb, o_fr), 0.1,
                            'shared rollback fill diverged beyond codec error')
            # reset returns length zero and inspect consistent
            self.assertEqual(kv.L.mmx_kv_cache_reset(shared), MMX_OK)
            self.assertEqual(kv.inspect(shared).length, 0)
            for cch in (shared, exact, fresh):
                kv.L.mmx_kv_cache_destroy(cch)

    def test_shared_all_exact_window_matches_exact_backend(self):
        kv = self.kv
        rng = random.Random(11)
        n_train = 24
        k, v = make_kv(rng, n_train)
        with tempfile.TemporaryDirectory() as td:
            cp = os.path.join(td, 'c.bin')
            kf = (c.c_float * (LAYERS * n_train * KW))(*[x for l in range(LAYERS) for x in k[l]])
            vf = (c.c_float * (LAYERS * n_train * KW))(*[x for l in range(LAYERS) for x in v[l]])
            st = CodecStats()
            rc = kv.L.mmx_kv_codec_train(c.cast(kf, F32P), c.cast(vf, F32P),
                                         n_train, 8, 4, 1, 1, cp.encode(),
                                         c.byref(st))
            self.assertEqual(rc, MMX_OK)
            rc, shared, _ = kv.create(self.budget, 3, 16, recent_window=6,
                                      sinks=2, codec_path=cp.encode())
            rc2, exact, _ = kv.create(self.budget, 0, 16)
            self.assertEqual((rc, rc2), (MMX_OK, MMX_OK))
            hist = 8  # 2 sinks + 6 recent covers every token
            kv.append(shared, 0, slice_layers(k, 0, hist), slice_layers(v, 0, hist))
            kv.append(exact, 0, slice_layers(k, 0, hist), slice_layers(v, 0, hist))
            qsrc = [rng.gauss(0, 0.5) for _ in range(HIDDEN)]
            qrow = []
            for h in range(QH):
                qrow.extend(rope(qsrc[h * KD:(h + 1) * KD], hist))
            kq = [k[0][hist * KW:(hist + 1) * KW]]
            vq = [v[0][hist * KW:(hist + 1) * KW]]
            rc, oe = kv.attention(exact, 0, qrow, hist, kq, vq)
            rc2, os_ = kv.attention(shared, 0, qrow, hist, kq, vq)
            self.assertEqual((rc, rc2), (MMX_OK, MMX_OK))
            self.assertLess(max_abs(oe, os_), 1e-5,
                            'all-exact window path differs from exact backend')
            kv.L.mmx_kv_cache_destroy(shared)
            kv.L.mmx_kv_cache_destroy(exact)


if __name__ == '__main__':
    unittest.main(verbosity=2)
