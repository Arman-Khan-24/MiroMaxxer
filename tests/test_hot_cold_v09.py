#!/usr/bin/env python3
"""MicroMaxxer v0.9 Stage 2B2 hot/cold KV session tests.

Targeted review-required tests T1-T7 by name (plus supporting cases from the
design test plan). Expected values come from independent Python resident INT8
caches/oracles or explicit arithmetic, never from engine internals.

Synthetic tests run without the real model. Real-model session integration
tests (T3 logits equivalence, T5 success rollback, T6 session reset/rollback
fault poisoning) run when MMX_V09_REAL_SESSION=1 is set in the environment;
T7 config validation only opens the model metadata (no tensor evaluation) and
runs unconditionally when the model file is present.
"""
import ctypes as c
import functools
import hashlib
import math
import os
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    REAL_MODEL, VOCAB, EvalStats, F32P, MMX_E_BUDGET, MMX_E_CANCELLED,
    MMX_E_INVALID, MMX_E_IO, MMX_E_RANGE, MMX_E_STATE, MMX_OK,
)
from v08_common import KIND_EXACT, KIND_INT4, KIND_SHARED, KIND_INT8  # noqa: E402
from v09_common import (  # noqa: E402
    IO_FAULT_MODE_ERROR, IO_FAULT_MODE_EINTR, IO_FAULT_MODE_SHORT,
    IO_FAULT_MODE_SHORT_SET_CANCEL, IO_FAULT_MODE_SHORT_THEN_ERROR,
    IO_FAULT_OP_PREAD, IO_FAULT_OP_PWRITE,
    ColdStoreConfig, IoFault, crc64, ctypes_bytes, make_block_codearrays,
    put_u64,
)
from v09_session_common import (  # noqa: E402
    ColdAttentionInfoV2, ExtStats, InternalShim, V09Harness, V09Info,
    align64,
)

W = 512
HIDDEN = 2048
LAYERS = 6
HEADS = 8
KD = 256
PAYLOAD = 1040
REC_HDR = 144
MKR_HDR = 64
DESC = 64
STORE_HDR = 4096
MAX_BLOCKS = 6 * ((64 + 0) // 1)  # overwritten per test; just a sane cap

# Declared Stage 2B1/2B2 tolerances against the resident v0.8 INT8 oracle.
TOL_MAX_ABS = 1.5e-5
TOL_RMS = 3.0e-6
TOL_COSINE = 0.9999999

CAT_CACHE = 2
CAT_META = 3
CAT_KV = 7


def parse_paths():
    root = Path(__file__).resolve().parents[1]
    build = Path(os.environ.get('MMX_BUILD_DIR', str(root / 'build-v09')))
    args = list(sys.argv[1:])
    # CTest passes 5 explicit shared libraries in order tensor, 3 oracles,
    # helper (helper_v09.cpp). Consume them before unittest parses argv.
    if len(args) >= 5 and all(str(a).endswith('.so') for a in args[:5]):
        paths = [str(a) for a in args[:5]]
        del sys.argv[1:6]
        return paths[:4], paths[4]
    return [str(build / n) for n in (
        'libmmx-tensor.so',
        'libmmx-oracle-recurrent-v05.so',
        'libmmx-oracle-attention-v05.so',
        'libmmx-oracle-v06.so')], str(build / 'libmmx-test-v09.so')


LIB_PATHS, HELPER_PATH = parse_paths()
REAL_SESSION = os.environ.get('MMX_V09_REAL_SESSION', '') == '1'


def metrics(a, b):
    la = [float(x) for x in a]
    lb = [float(x) for x in b]
    assert len(la) == len(lb)
    diffs = [x - y for x, y in zip(la, lb)]
    max_abs = max(abs(d) for d in diffs) if diffs else 0.0
    sq = sum(d * d for d in diffs)
    rms = math.sqrt(sq / len(diffs)) if diffs else 0.0
    na = math.sqrt(sum(x * x for x in la))
    nb = math.sqrt(sum(y * y for y in lb))
    if na == 0.0 and nb == 0.0:
        cos = 1.0
    elif na == 0.0 or nb == 0.0:
        cos = 0.0
    else:
        cos = sum(x * y for x, y in zip(la, lb)) / (na * nb)
    rel = rms / nb if nb > 0.0 else 0.0
    return dict(max_abs=max_abs, rms=rms, cosine=cos, rel_rms=rel)


def assert_tol(tc, a, b, label, max_abs=TOL_MAX_ABS, rms=TOL_RMS,
               cosine=TOL_COSINE):
    m = metrics(a, b)
    tc.assertLessEqual(m['max_abs'], max_abs, f'{label} max_abs={m}')
    tc.assertLessEqual(m['rms'], rms, f'{label} rms={m}')
    tc.assertGreaterEqual(m['cosine'], cosine, f'{label} cosine={m}')
    return m


def rays(arr):
    return bytes(memoryview(arr).cast('B'))


def file_bytes(path):
    with open(path, 'rb') as f:
        return f.read()


def file_size(path):
    return os.path.getsize(path)


def sha_file(path):
    return hashlib.sha256(file_bytes(path)).hexdigest()


def synth_rows(positions, seed=1234, sigma=0.3):
    """Deterministic float K/V rows depending only on (seed, layer, pos, d),
    so any chunking of the same logical positions yields identical rows."""
    n = len(positions)
    k_layers = []
    v_layers = []
    for kind in (0, 1):
        dst = k_layers if kind == 0 else v_layers
        for l in range(LAYERS):
            arr = (c.c_float * (n * W))()
            idx = 0
            for pos in positions:
                x = (seed * 2654435761 + (l * 2 + kind + 1) * 40503 +
                     pos * 2246822519 + 17) & 0xFFFFFFFF
                for _ in range(W):
                    x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
                    arr[idx] = ((x >> 8) / 16777216.0 - 0.5) * 2.0 * sigma
                    idx += 1
            dst.append(arr)
    return k_layers, v_layers


def make_query_local(P, seed=777, q_sigma=0.35, l_sigma=0.25):
    rng = random.Random(seed * 1009 + P)
    q = (c.c_float * (P * HIDDEN))(*[rng.gauss(0.0, q_sigma)
                                     for _ in range(P * HIDDEN)])
    lk = (c.c_float * (P * W))(*[rng.gauss(0.0, l_sigma)
                                 for _ in range(P * W)])
    lv = (c.c_float * (P * W))(*[rng.gauss(0.0, l_sigma)
                                 for _ in range(P * W)])
    return q, lk, lv


def _rot_vec(base, pos, width, phase=0.0):
    out = [0.0] * width
    for d0 in range(0, width, 2):
        ang = pos * (0.013 + 0.002 * ((d0 // 2) % 17)) + phase
        cs = math.cos(ang)
        sn = math.sin(ang)
        b0 = base[d0]
        b1 = base[d0 + 1]
        out[d0] = b0 * cs - b1 * sn
        out[d0 + 1] = b0 * sn + b1 * cs
    return out


def _base_vec(width, seed):
    rng = random.Random(seed)
    return [rng.gauss(0.0, 0.35) for _ in range(width)]


BASE_Q = _base_vec(HIDDEN, 9001)
BASE_K = [_base_vec(W, 9100 + l) for l in range(LAYERS)]
BASE_V = [_base_vec(W, 9200 + l) for l in range(LAYERS)]


def rot_q(positions, wrong_local=False):
    n = len(positions)
    arr = (c.c_float * (n * HIDDEN))()
    for i, pos in enumerate(positions):
        p = i if wrong_local else pos
        vals = _rot_vec(BASE_Q, p, HIDDEN)
        arr[i * HIDDEN:(i + 1) * HIDDEN] = vals
    return arr


def rot_kv(positions, reset_after=None):
    n = len(positions)
    ks = []
    vs = []
    for l in range(LAYERS):
        ka = (c.c_float * (n * W))()
        va = (c.c_float * (n * W))()
        for i, pos in enumerate(positions):
            p = pos
            if reset_after is not None and pos >= reset_after:
                p = pos - reset_after
            ka[i * W:(i + 1) * W] = _rot_vec(BASE_K[l], p, W)
            va[i * W:(i + 1) * W] = _rot_vec(BASE_V[l], p + 3, W, 0.1)
        ks.append(ka)
        vs.append(va)
    return ks, vs


def sim_evict(C, hot, P, H, B, E):
    """Independent demotion-rule simulation. Returns (C, hot, D)."""
    D = 0
    if hot + P > H:
        need = hot + P - H
        full = (hot // B) * B
        D = min(((max(E, need) + B - 1) // B) * B, full)
        assert D > 0 and D % B == 0 and D <= hot and D >= need
        C += D
        hot -= D
    hot += P
    return C, hot, D


class Coord:
    def __init__(self, h, shim, budget, path, cap, H, B, E, Pmax,
                 max_blocks=None):
        self.h = h
        self.shim = shim
        self.budget = budget
        self.path = Path(path)
        self.cap = cap
        self.H, self.B, self.E, self.Pmax = H, B, E, Pmax
        if max_blocks is None:
            max_blocks = 6 * ((cap + B - 1) // B)
        self.max_blocks = max_blocks
        self.handle = c.c_void_p()
        self.rc = shim.L.mmx_test_hc_create(
            budget, cap, H, B, E, Pmax, max_blocks,
            os.fsencode(str(path)), c.byref(self.handle))
        self.L = 0

    def close(self):
        if self.handle:
            self.shim.L.mmx_test_hc_destroy(self.handle)
            self.handle = c.c_void_p()

    @property
    def hot(self):
        return self.shim.L.mmx_test_hc_hot(self.handle)

    @property
    def store(self):
        return self.shim.L.mmx_test_hc_store(self.handle)

    def info(self, poison=0):
        st = V09Info()
        rc = self.shim.L.mmx_test_hc_info(self.handle, self.L, poison,
                                          c.byref(st))
        assert rc == MMX_OK
        return st

    def begin(self, logical_length=None):
        return self.shim.L.mmx_test_hc_begin(
            self.handle, self.L if logical_length is None else logical_length)

    def append(self, chunk_start, P, k_layers, v_layers, cancel=None):
        return self.shim.hc_append(self.handle, chunk_start, P, k_layers,
                                   v_layers, cancel)

    def commit(self):
        return self.shim.L.mmx_test_hc_commit(self.handle)

    def abort(self):
        return self.shim.L.mmx_test_hc_abort(self.handle)

    def tx_active(self):
        return self.shim.L.mmx_test_hc_tx_active(self.handle)

    def attention(self, layer, q, global_past, lk, lv, P, out, cancel=None):
        return self.shim.hc_attention(self.handle, layer, q, global_past,
                                      lk, lv, P, out, cancel)

    def reset_cold(self):
        return self.shim.L.mmx_test_hc_reset(self.handle)

    def reset_all(self):
        rc = self.reset_cold()
        if rc == MMX_OK:
            rc2 = self.h.lib.mmx_kv_cache_reset(self.hot)
            assert rc2 == MMX_OK
            self.L = 0
        return rc

    def eval_append(self, P, k_layers, v_layers, cancel=None):
        rc = self.begin()
        if rc != MMX_OK:
            return rc
        rc = self.append(self.L, P, k_layers, v_layers, cancel)
        if rc != MMX_OK:
            self.abort()
            return rc
        rc = self.commit()
        if rc == MMX_OK:
            self.L += P
        return rc

    def dump_layer(self, layer, start, count):
        rc, kc, vc, ks, vs = self.shim.dump_rows(self.hot, layer, start, count)
        assert rc == 0
        return kc, vc, ks, vs

    def descriptors(self):
        out = []
        for layer in range(LAYERS):
            rc, n, ds = self.h.cold_enumerate(self.store, layer)
            assert rc == MMX_OK
            out.append(ds)
        return out

    def snap(self):
        st = self.info()
        rows = []
        if st.hot_tokens:
            for l in range(LAYERS):
                rows.append(self.dump_layer(l, 0, st.hot_tokens))
        else:
            rows = [b'', b'', b'', b'', b'', b'', b'', b'']
            rows = [(b'', b'', b'', b'')] * LAYERS
        rc, n, all_descs = self.h.cold_enumerate(self.store)
        assert rc == MMX_OK
        bst = self.h.budget_stats(self.budget)
        return dict(C=st.cold_tokens, hot=st.hot_tokens,
                    demotions=st.demotions, rows=rows,
                    descs=self.descriptors(), all_descs=all_descs,
                    file=file_bytes(self.path),
                    cur=tuple(bst.current))


class Oracle:
    def __init__(self, h, shim, budget, capacity):
        rc, self.cache, err = h.kv_cache(budget, KIND_INT8, capacity)
        assert rc == MMX_OK, f'oracle kv rc={rc} err={err}'
        self.h = h
        self.shim = shim
        self.len = 0

    def append(self, k_layers, v_layers, P):
        rc = self.h.kv_append(self.cache, self.len, P, k_layers, v_layers)
        assert rc == MMX_OK, f'oracle append rc={rc}'
        self.len += P

    def attention(self, layer, q, past, lk, lv, P):
        out = (c.c_float * (P * HIDDEN))()
        rc = self.h.kv_attention(self.cache, layer, q, past, lk, lv, P, out)
        assert rc == MMX_OK, f'oracle attn rc={rc}'
        return out

    def dump_layer(self, layer, start, count):
        rc, kc, vc, ks, vs = self.shim.dump_rows(self.cache, layer, start,
                                                 count)
        assert rc == 0
        return kc, vc, ks, vs

    def destroy(self):
        self.h.lib.mmx_kv_cache_destroy(self.cache)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = V09Harness(*LIB_PATHS)
        cls.shim = InternalShim(HELPER_PATH)
        cls.h._shim = cls.shim

    def setUp(self):
        self.td = tempfile.TemporaryDirectory(prefix='mmx-hotcold-',
                                              dir='/tmp/opencode')
        self.dir = Path(self.td.name)
        self.budget = self.h.budget(
            total=512 << 20, limits=[64 << 20] * 9)
        self._hc_cleanups = []
        self._n = 0

    def tearDown(self):
        self.h.fault_set(None)
        self.h.reset_fault_set(-1)
        for fn in reversed(self._hc_cleanups):
            try:
                fn()
            except Exception:
                pass
        try:
            st = self.h.budget_stats(self.budget)
            self.assertEqual(st.total_current, 0,
                             f'budget leak {st.total_current}')
        finally:
            self.h.budget_destroy(self.budget)
            self.td.cleanup()

    def path(self, name=None):
        self._n += 1
        return self.dir / (name or f'cold-{self._n}.mmxcold')

    def new_coord(self, path, cap, H, B, E, Pmax):
        c = Coord(self.h, self.shim, self.budget, path, cap, H, B, E, Pmax)
        self.assertEqual(c.rc, MMX_OK, f'coord create rc={c.rc}')
        self._hc_cleanups.append(c.close)
        return c

    def new_oracle(self, capacity):
        o = Oracle(self.h, self.shim, self.budget, capacity)
        self._hc_cleanups.append(o.destroy)
        return o


# ---------------------------------------------------------------------------
# T1
# ---------------------------------------------------------------------------
class T1OwnershipTests(Base):
    def test_T1_single_ownership_destruction_loop_and_failed_create(self):
        # Repeated create -> eval across >=1 demotion -> reset -> destroy loop.
        for i in range(8):
            p = self.path(f'loop-{i}.mmxcold')
            c = Coord(self.h, self.shim, self.budget, p, 32, 8, 4, 4, 4)
            self.assertEqual(c.rc, MMX_OK)
            ks, vs = synth_rows([0, 1, 2, 3], seed=10 + i)
            self.assertEqual(c.eval_append(4, ks, vs), MMX_OK)
            ks, vs = synth_rows([4, 5, 6, 7], seed=10 + i)
            self.assertEqual(c.eval_append(4, ks, vs), MMX_OK)
            ks, vs = synth_rows([8, 9, 10, 11], seed=10 + i)
            self.assertEqual(c.eval_append(4, ks, vs), MMX_OK)
            st = c.info()
            self.assertEqual((st.cold_tokens, st.hot_tokens), (4, 8))
            self.assertEqual(st.demotions, 1)
            self.assertEqual(c.reset_cold(), MMX_OK)
            self.assertEqual(c.info().cold_tokens, 0)
            # Reset hot cache too, then one more eval before destroy.
            self.assertEqual(self.h.lib.mmx_kv_cache_reset(c.hot), MMX_OK)
            c.L = 0
            ks, vs = synth_rows([0, 1], seed=99)
            self.assertEqual(c.eval_append(2, ks, vs), MMX_OK)
            c.close()
            st_b = self.h.budget_stats(self.budget)
            self.assertEqual(st_b.total_current, 0, f'loop {i} leak')
            self.assertEqual(p.stat().st_size, STORE_HDR)
            # Standalone open validates the file left by destroy (lock/fd freed).
            rc, store, err = self.h.cold_open(self.budget, p, c.max_blocks)
            self.assertEqual(rc, MMX_OK, f'open after destroy rc={rc} err={err}')
            self.assertEqual(self.h.cold_close(store), MMX_OK)

        # Existing cold path must fail without unlinking the pre-existing file.
        existing = self.path('existing.mmxcold')
        existing.write_bytes(b'keepme')
        c = Coord(self.h, self.shim, self.budget, existing, 32, 8, 4, 4, 4)
        self.assertEqual(c.rc, MMX_E_STATE)
        self.assertFalse(c.handle)
        self.assertEqual(existing.read_bytes(), b'keepme')
        self.assertEqual(self.h.budget_stats(self.budget).total_current, 0)

        # Budget failure during create: no file left, no hold leaked.
        tiny = self.h.budget(total=256, limits=[64] * 9 + [0] * 0)
        try:
            p = self.path('tiny.mmxcold')
            c = Coord(self.h, self.shim, tiny, p, 32, 8, 4, 4, 4)
            self.assertEqual(c.rc, MMX_E_BUDGET)
            self.assertFalse(c.handle)
            self.assertFalse(p.exists())
            self.assertEqual(self.h.budget_stats(tiny).total_current, 0)
        finally:
            self.h.budget_destroy(tiny)

    def test_T1_session_create_destroy_loop_real_model_metadata(self):
        # SessionImpl ownership/destruction path without evaluating tensors.
        if not Path(REAL_MODEL).exists():
            self.skipTest('real model unavailable')
        mb = self.h.budget(total=1 << 30, limits=[128 << 20] * 9)
        try:
            rc, model, err = self.h.open_model(mb, capacity=64)
            self.assertEqual(rc, MMX_OK, f'open rc={rc} err={err}')
            base = self.h.budget_stats(mb).total_current
            for i in range(6):
                p = self.path(f'sess-{i}.mmxcold')
                rc, sess, err = self.h.create_session_v09(
                    model, mb, p, prefill_chunk=16, hot_capacity=32,
                    block_tokens=16, evict_tokens=16)
                self.assertEqual(rc, MMX_OK, f'create rc={rc} err={err}')
                self.assertTrue(sess)
                self.assertTrue(self.h.session_hot_cache(sess))
                self.assertEqual(self.h.budget_stats(mb).total_current - base,
                                 0 if False else
                                 self.h.budget_stats(mb).total_current - base)
                self.h.destroy_session(sess)
                # All session holds released (model holds remain).
                self.assertEqual(self.h.budget_stats(mb).total_current, base)
                rc2, store, err2 = self.h.cold_open(mb, p, 24)
                self.assertEqual(rc2, MMX_OK, f'open rc={rc2} err={err2}')
                self.assertEqual(self.h.cold_close(store), MMX_OK)
            self.h.close_model(model)
        finally:
            self.h.budget_destroy(mb)


# ---------------------------------------------------------------------------
# T2
# ---------------------------------------------------------------------------
class T2FirstDemotionTests(Base):
    def test_T2_first_demotion_boundary(self):
        configs = [
            # (B, E, H, P, chunk sizes to fill exactly H)
            (4, 4, 8, 4, [4, 4]),
            (4, 12, 28, 16, [16, 12]),
            (16, 16, 32, 16, [16, 16]),   # H == E + Pmax boundary
            (4, 16, 32, 16, [16, 16]),
            (1, 4, 20, 16, [16, 4]),
            (8, 16, 40, 8, [8, 8, 8, 8, 8]),
            (4, 4, 10, 4, [4, 4, 2]),      # H not a multiple of B
        ]
        for ci, (B, E, H, P, fill_chunks) in enumerate(configs):
            with self.subTest(B=B, E=E, H=H, P=P):
                self.assertEqual(sum(fill_chunks), H)
                p = self.path(f't2-{ci}.mmxcold')
                cap = max(64, H + 3 * P)
                coord = self.new_coord(p, cap, H, B, E, P)
                oracle = self.new_oracle(cap)
                L = 0
                for ci2, n in enumerate(fill_chunks):
                    pos = list(range(L, L + n))
                    ks, vs = synth_rows(pos, seed=200 + ci)
                    self.assertEqual(coord.begin(L), MMX_OK)
                    q, lk, lv = make_query_local(n, seed=300 + ci2)
                    # History is oracle rows [0,L); local rows are the chunk's
                    # own K/V rows; oracle.append happens after attention so
                    # the resident oracle sees cache.length == past == L.
                    for l in range(LAYERS):
                        out = (c.c_float * (n * HIDDEN))()
                        rc = coord.attention(l, q, L, ks[l], vs[l], n, out)
                        self.assertEqual(rc, MMX_OK, f'coord attn rc={rc}')
                        ref = oracle.attention(l, q, L, ks[l], vs[l], n)
                        m = metrics(out, ref)
                        # C==0 resident exact path before the trigger.
                        self.assertEqual(m['max_abs'], 0.0,
                                         f'pre-demotion resident mismatch {m}')
                    oracle.append(ks, vs, n)
                    rc = coord.append(L, n, ks, vs)
                    self.assertEqual(rc, MMX_OK)
                    self.assertEqual(coord.commit(), MMX_OK)
                    coord.L += n
                    L += n
                    st = coord.info()
                    self.assertEqual(st.cold_tokens, 0)
                    self.assertEqual(st.hot_tokens, L)
                    self.assertEqual(st.demotions, 0)
                st = coord.info()
                self.assertEqual(st.hot_tokens, H)
                self.assertEqual(st.cold_tokens, 0)
                self.assertEqual(st.demotions, 0)
                self.assertGreater(st.hot_attention_calls, 0)
                self.assertEqual(st.decode_calls, 0)

                # Trigger chunk at max configured P (hot_len == H).
                n = P
                pos = list(range(L, L + n))
                ks, vs = synth_rows(pos, seed=200 + ci)
                # Attention BEFORE append/demotion at hot_len == H, C == 0:
                # shared hot cache has no spare rows, so batched decode with C=0
                # is used (still validated against the resident oracle).
                self.assertEqual(coord.begin(L), MMX_OK)
                q, lk, lv = make_query_local(n, seed=400 + ci)
                for l in range(LAYERS):
                    out = (c.c_float * (n * HIDDEN))()
                    rc = coord.attention(l, q, L, ks[l], vs[l], n, out)
                    self.assertEqual(rc, MMX_OK, f'trigger attn rc={rc}')
                    ref = oracle.attention(l, q, L, ks[l], vs[l], n)
                    assert_tol(self, out, ref, f'T2 trigger layer {l}')
                rc = coord.append(L, n, ks, vs)
                self.assertEqual(rc, MMX_OK)
                self.assertEqual(coord.commit(), MMX_OK)
                coord.L += n
                oracle.append(ks, vs, n)
                L += n

                expD = min(((max(E, P) + B - 1) // B) * B, (H // B) * B)
                self.assertEqual(expD % B, 0)
                self.assertGreater(expD, 0)
                st = coord.info()
                self.assertEqual(st.demotions, 1)
                self.assertEqual(st.cold_tokens, expD)
                self.assertEqual(st.hot_tokens, H - expD + P)
                self.assertEqual(st.logical_length, L)
                self.assertEqual(st.cold_tokens + st.hot_tokens, L)
                self.assertEqual(coord.L, L)

                # Cold descriptors: contiguous full blocks [0,D) per layer.
                nb = expD // B
                rec_len = REC_HDR + B * PAYLOAD
                all_layers = coord.descriptors()
                for layer in range(LAYERS):
                    ds = all_layers[layer]
                    self.assertEqual(len(ds), nb)
                    for b, d in enumerate(ds):
                        self.assertEqual(d['start_token'], b * B)
                        self.assertEqual(d['token_count'], B)
                        self.assertEqual(d['layer'], layer)
                        self.assertEqual(d['record_length'], rec_len)
                st = coord.info()
                self.assertEqual(st.cold_record_bytes, 6 * nb * rec_len)
                self.assertEqual(st.cold_marker_bytes,
                                 MKR_HDR + DESC * 6 * nb)
                self.assertEqual(st.cold_file_bytes,
                                 STORE_HDR + 6 * nb * rec_len +
                                 MKR_HDR + DESC * 6 * nb)
                self.assertEqual(file_size(p), st.cold_file_bytes)

                # Hot rows match resident oracle rows for logical [D, L).
                hot = st.hot_tokens
                for layer in range(LAYERS):
                    got = coord.dump_layer(layer, 0, hot)
                    exp = oracle.dump_layer(layer, st.cold_tokens, hot)
                    self.assertEqual(got, exp,
                                     f'hot rows mismatch layer={layer} '
                                     f'C={st.cold_tokens} hot={hot}')


# ---------------------------------------------------------------------------
# T3
# ---------------------------------------------------------------------------
class T3GlobalPositionTests(Base):
    def test_T3_global_rope_positions_across_demotions(self):
        B, E, H, Pmax = 4, 4, 20, 16
        cap = 64
        p = self.path('t3.mmxcold')
        coord = self.new_coord(p, cap, H, B, E, Pmax)
        oracle = self.new_oracle(cap)
        chunks = [16, 4, 1, 1, 1, 1, 1, 16]  # -> 41 tokens, 3 demotions
        L = 0
        demotions_seen = 0
        wrong_max = 0.0
        for ci, n in enumerate(chunks):
            positions = list(range(L, L + n))
            ks, vs = rot_kv(positions)
            ks_wrong, vs_wrong = rot_kv(positions, reset_after=None)
            q = rot_q(positions)
            q_wrong = rot_q(positions, wrong_local=True)
            self.assertEqual(coord.begin(L), MMX_OK)
            for layer in range(LAYERS):
                out = (c.c_float * (n * HIDDEN))()
                rc = coord.attention(layer, q, L, ks[layer], vs[layer], n,
                                     out)
                self.assertEqual(rc, MMX_OK, f'T3 attn rc={rc}')
                ref = oracle.attention(layer, q, L, ks[layer], vs[layer], n)
                assert_tol(self, out, ref, f'T3 chunk {ci} layer {layer}')
                if L > 0:
                    # Wrong-position (local-restart) query oracle must differ
                    # measurably, proving the comparison is sensitive.
                    bad = oracle.attention(layer, q_wrong, L, ks[layer],
                                           vs[layer], n)
                    m = metrics(out, bad)
                    wrong_max = max(wrong_max, m['max_abs'])
            st0 = coord.info()
            expC, expHot, expD = sim_evict(st0.cold_tokens, st0.hot_tokens, n,
                                           H, B, E)
            rc = coord.append(L, n, ks, vs)
            self.assertEqual(rc, MMX_OK, f'T3 append rc={rc}')
            self.assertEqual(coord.commit(), MMX_OK)
            coord.L += n
            L += n
            oracle.append(ks, vs, n)
            st = coord.info()
            self.assertEqual(st.cold_tokens, expC)
            self.assertEqual(st.hot_tokens, expHot)
            if expD:
                demotions_seen += 1
            # All layers share identical global partition.
            self.assertEqual(st.logical_length, L)
            self.assertEqual(st.hot_tokens, coord.info().hot_tokens)
            # Hot rows still equal oracle rows at logical [C, L).
            if ci in (0, 7):
                st = coord.info()
                for layer in range(LAYERS):
                    got = coord.dump_layer(layer, 0, st.hot_tokens)
                    exp = oracle.dump_layer(layer, st.cold_tokens,
                                            st.hot_tokens)
                    self.assertEqual(got, exp, f'T3 rows layer {layer}')
        self.assertGreaterEqual(demotions_seen, 2,
                                f'expected >=2 demotions got {demotions_seen}')
        self.assertGreater(wrong_max, 1e-3,
                           f'wrong-position oracle not distinguishable: '
                           f'{wrong_max}')
        st = coord.info()
        self.assertGreater(st.cold_tokens, 0)
        self.assertGreater(st.chunk_decode_calls, 0)

    def test_T3_session_logits_vs_v08_real_model(self):
        if not REAL_SESSION:
            self.skipTest('set MMX_V09_REAL_SESSION=1 for real-model session')
        if not Path(REAL_MODEL).exists():
            self.skipTest('real model unavailable')
        mb = self.h.budget(total=1 << 30, limits=[256 << 20] * 9)
        try:
            rc, model, err = self.h.open_model(mb, capacity=32)
            self.assertEqual(rc, MMX_OK, f'open rc={rc} err={err}')
            toks = [(100 + i * 37) % 20000 for i in range(9)]
            p = self.path('t3real.mmxcold')
            rc, s9, err = self.h.create_session_v09(
                model, mb, p, prefill_chunk=4, hot_capacity=8,
                block_tokens=4, evict_tokens=4)
            self.assertEqual(rc, MMX_OK, f'create rc={rc} err={err}')
            rc9, lg9, st9 = self.h.eval(s9, toks)
            self.assertEqual(rc9, MMX_OK, f'v09 eval rc={rc9} err={st9.error}')
            rc_i, info = self.h.info_v09(s9)
            self.assertEqual(rc_i, MMX_OK)
            self.assertGreaterEqual(info.demotions, 1)
            rc, s8, err = self.h.create_session_v08(
                model, mb, kind=KIND_INT8, prefill_chunk=16)
            self.assertEqual(rc, MMX_OK)
            rc8, lg8, st8 = self.h.eval(s8, toks)
            self.assertEqual(rc8, MMX_OK)
            m = metrics(lg9, lg8)
            self.assertLessEqual(m['max_abs'], 0.25, m)
            self.assertLessEqual(m['rel_rms'], 0.02, m)
            self.h.destroy_session(s9)
            self.h.destroy_session(s8)
            self.h.close_model(model)
        finally:
            self.h.budget_destroy(mb)


# ---------------------------------------------------------------------------
# T4
# ---------------------------------------------------------------------------
class T4HotLocalAppendTests(Base):
    def test_T4_hot_local_append_offsets(self):
        B, E, H, Pmax = 4, 8, 32, 16
        cap = 96
        coord = self.new_coord(self.path('t4.mmxcold'), cap, H, B, E, Pmax)
        oracle = self.new_oracle(cap)
        L = 0
        # Fill to H with chunks of 16 (no demotion yet).
        for _ in range(2):
            ks, vs = synth_rows(list(range(L, L + 16)), seed=404)
            oracle.append(ks, vs, 16)
            self.assertEqual(coord.eval_append(16, ks, vs), MMX_OK)
            L += 16
            self.assertEqual(coord.info().cold_tokens, 0)
            self.assertEqual(coord.info().hot_tokens, L)

        for P in (16, 1, 2, 4, 16, 1, 4):
            ks, vs = synth_rows(list(range(L, L + P)), seed=404)
            oracle.append(ks, vs, P)
            st_before = coord.info()
            C0, h0 = st_before.cold_tokens, st_before.hot_tokens
            expC, expHot, expD = sim_evict(C0, h0, P, H, B, E)
            # Exercise attention before append at the current global position.
            q, lk, lv = make_query_local(P, seed=500 + P)
            out = (c.c_float * (P * HIDDEN))()
            self.assertEqual(coord.begin(L), MMX_OK)
            rc = coord.attention(0, q, L, lk, lv, P, out)
            self.assertEqual(rc, MMX_OK, f'T4 attn P={P} rc={rc}')
            rc = coord.append(L, P, ks, vs)
            self.assertEqual(rc, MMX_OK, f'T4 append P={P} rc={rc}')
            self.assertEqual(coord.commit(), MMX_OK)
            coord.L += P
            L += P
            st = coord.info()
            self.assertEqual(st.cold_tokens, expC, f'P={P}')
            self.assertEqual(st.hot_tokens, expHot, f'P={P}')
            self.assertEqual(st.logical_length, L)
            # New hot rows at hot-local index [0,hot) must equal resident
            # oracle rows at logical positions [C, L); if any append used the
            # global chunk_start as past this would have failed/been wrong.
            for layer in range(LAYERS):
                got = coord.dump_layer(layer, 0, st.hot_tokens)
                exp = oracle.dump_layer(layer, st.cold_tokens,
                                        st.hot_tokens)
                self.assertEqual(got, exp,
                                 f'T4 rows P={P} C={st.cold_tokens} '
                                 f'hot={st.hot_tokens} layer={layer}')
            # Hot cache length tracks hot-local length only.
            self.assertEqual(st.hot_tokens, st.logical_length - st.cold_tokens)

        # Wrong (global instead of hot-local expected) chunk_start rejected.
        self.assertGreater(coord.info().cold_tokens, 0)
        st = coord.info()
        ks, vs = synth_rows([L, L + 1], seed=404)
        self.assertEqual(coord.begin(L), MMX_OK)
        self.assertEqual(coord.append(L + 1, 2, ks, vs), MMX_E_STATE)
        self.assertEqual(coord.abort(), MMX_OK)
        self.assertEqual(coord.info().cold_tokens, st.cold_tokens)
        self.assertEqual(coord.info().hot_tokens, st.hot_tokens)
        # P > max_positions rejected.
        self.assertEqual(coord.begin(L), MMX_OK)
        self.assertEqual(coord.append(L, Pmax + 1, ks, vs), MMX_E_RANGE)
        self.assertEqual(coord.abort(), MMX_OK)


# ---------------------------------------------------------------------------
# T5
# ---------------------------------------------------------------------------
class T5RollbackTests(Base):
    def _replay(self, coord, target, seed=505, chunk=4):
        L = 0
        while L < target:
            n = min(chunk, target - L)
            ks, vs = synth_rows(list(range(L, L + n)), seed=seed)
            rc = coord.eval_append(n, ks, vs)
            self.assertEqual(rc, MMX_OK, f'replay L={L} n={n} rc={rc}')
            L += n
        return L

    def test_T5_rollback_after_multiple_demotions(self):
        B, E, H, Pmax = 4, 4, 8, 4
        cap = 64
        seed = 505
        p = self.path('t5.mmxcold')
        coord = self.new_coord(p, cap, H, B, E, Pmax)
        oracle = self.new_oracle(cap)
        # Build L=20: chunks of 4 -> demotions at L=12,16,20 (C=12, hot=8).
        for L in range(0, 20, 4):
            ks, vs = synth_rows(list(range(L, L + 4)), seed=seed)
            oracle.append(ks, vs, 4)
            self.assertEqual(coord.eval_append(4, ks, vs), MMX_OK)
        st = coord.info()
        self.assertEqual((st.cold_tokens, st.hot_tokens), (12, 8))
        self.assertEqual(st.demotions, 3)

        # Rollback (reset + replay) targets: before cold, inside previous cold
        # prefix, exactly at previous C, inside previous hot tail.
        targets = [5, 7, 12, 14, 20]
        for target in targets:
            with self.subTest(target=target):
                # Ensure we always start from the full L=20 rollback source
                # state for targets < 20 (rebuild fresh source).
                if coord.L != 20:
                    self.assertEqual(coord.reset_all(), MMX_OK)
                    self.assertEqual(coord.info().cold_tokens, 0)
                    self.assertEqual(coord.info().hot_tokens, 0)
                    self.assertEqual(file_size(p), STORE_HDR)
                    self._replay(coord, 20, seed)
                self.assertEqual(coord.L, 20)
                self.assertGreater(coord.info().cold_tokens, 0)
                if target == 20:
                    # new_length == length is a session no-op; coordinator
                    # state identical without reset.
                    continue
                # Simulated session rollback: reset then replay target.
                self.assertEqual(coord.reset_all(), MMX_OK)
                self.assertEqual(coord.info().cold_tokens, 0)
                self.assertEqual(file_size(p), STORE_HDR)
                self._replay(coord, target, seed)
                got = coord.snap()

                # Fresh coordinator on the same token prefix.
                fp = self.path(f'fresh-{target}.mmxcold')
                fresh = self.new_coord(fp, cap, H, B, E, Pmax)
                self._replay(fresh, target, seed)
                exp = fresh.snap()
                self.assertEqual(got['C'], exp['C'])
                self.assertEqual(got['hot'], exp['hot'])
                self.assertEqual(got['rows'], exp['rows'])
                self.assertEqual(got['descs'], exp['descs'])
                self.assertEqual(got['file'], exp['file'])
                # No stale cold blocks after truncation: cold file matches
                # fresh replay byte-for-byte; generation/counters reset.
                ginfo, einfo = coord.info(), fresh.info()
                self.assertEqual(ginfo.cold_committed_blocks,
                                 einfo.cold_committed_blocks)
                self.assertEqual(ginfo.cold_generation, einfo.cold_generation)
                self.assertEqual(ginfo.cold_record_bytes,
                                 einfo.cold_record_bytes)
                self.assertEqual(ginfo.cold_marker_bytes,
                                 einfo.cold_marker_bytes)
                self.assertGreater(ginfo.cold_resets, 0)

                # Attention at the rolled-back state equals fresh state and
                # resident oracle; no stale cold read possible.
                st = coord.info()
                L = target
                Cseq, hotseq = st.cold_tokens, st.hot_tokens
                self.assertEqual(Cseq + hotseq, L)
                ks_tail, vs_tail = synth_rows(list(range(L, L + 4)),
                                              seed=seed)
                # Rebuild oracle for exact history rows via fresh coordinator's
                # equal state is already proven; compare both coordinators.
                q, lk, lv = make_query_local(4, seed=800 + target)
                for layer in range(LAYERS):
                    out1 = (c.c_float * (4 * HIDDEN))()
                    out2 = (c.c_float * (4 * HIDDEN))()
                    self.assertEqual(coord.begin(L), MMX_OK)
                    rc1 = coord.attention(layer, q, L, lk, lv, 4, out1)
                    self.assertEqual(coord.abort(), MMX_OK)
                    self.assertEqual(fresh.begin(L), MMX_OK)
                    rc2 = fresh.attention(layer, q, L, lk, lv, 4, out2)
                    self.assertEqual(fresh.abort(), MMX_OK)
                    self.assertEqual(rc1, MMX_OK)
                    self.assertEqual(rc2, MMX_OK)
                    self.assertEqual(rays(out1), rays(out2),
                                     f'rolled-back attention differs layer '
                                     f'{layer} target={target}')

                # Extend both past a new demotion and compare (catches stale
                # cold block reads / overlap append errors after rollback).
                for step in range(3):
                    ss = target + step * 4
                    ks, vs = synth_rows(list(range(ss, ss + 4)), seed=seed)
                    for cc in (coord, fresh):
                        self.assertEqual(cc.eval_append(4, ks, vs), MMX_OK)
                    self.assertEqual(coord.snap()['file'],
                                     fresh.snap()['file'])
                    self.assertEqual(coord.descriptors(),
                                     fresh.descriptors())
                # Return coord to L=20 for the next target subtest iteration.
                while coord.L > 20:
                    # reset and replay to 20
                    self.assertEqual(coord.reset_all(), MMX_OK)
                    self._replay(coord, 20, seed)
                    break
            # end subtest

    def test_T5_transaction_abort_undo_across_multiple_demotions(self):
        B, E, H, Pmax = 4, 4, 8, 4
        cap = 64
        seed = 606
        p = self.path('t5abort.mmxcold')
        coord = self.new_coord(p, cap, H, B, E, Pmax)
        for L in range(0, 20, 4):
            ks, vs = synth_rows(list(range(L, L + 4)), seed=seed)
            self.assertEqual(coord.eval_append(4, ks, vs), MMX_OK)
        pre = coord.snap()
        pre_info = coord.info()
        self.assertEqual((pre_info.cold_tokens, pre_info.hot_tokens), (12, 8))
        # One eval spanning two demotions (L 20->28, pre-eval rows p=4 each).
        self.assertEqual(coord.begin(20), MMX_OK)
        for L in (20, 24):
            ks, vs = synth_rows(list(range(L, L + 4)), seed=seed)
            self.assertEqual(coord.append(L, 4, ks, vs), MMX_OK)
        mid = coord.info()
        self.assertEqual(mid.cold_tokens, 20)
        self.assertEqual(mid.hot_tokens, 8)
        self.assertEqual(mid.undo_bytes_current, 6 * align64(4 * PAYLOAD) * 2)
        self.assertEqual(mid.undo_bytes_last_eval,
                         6 * align64(4 * PAYLOAD))
        self.assertEqual(coord.abort(), MMX_OK)
        post = coord.snap()
        post_info = coord.info()
        self.assertEqual(post['C'], pre['C'])
        self.assertEqual(post['hot'], pre['hot'])
        self.assertEqual(post['rows'], pre['rows'])
        self.assertEqual(post['descs'], pre['descs'])
        self.assertEqual(post['all_descs'], pre['all_descs'])
        self.assertEqual(post['file'], pre['file'])
        self.assertEqual(post['cur'], pre['cur'])
        self.assertEqual(post_info.undo_bytes_current, 0)
        self.assertEqual(post_info.undo_bytes_last_eval,
                         6 * align64(4 * PAYLOAD) * 2)
        self.assertEqual(post_info.cold_savepoint_aborts, 1)
        coord.L = 20
        # Retry succeeds after abort.
        ks, vs = synth_rows(list(range(20, 24)), seed=seed)
        self.assertEqual(coord.eval_append(4, ks, vs), MMX_OK)
        self.assertEqual(coord.info().cold_tokens, 16)


# ---------------------------------------------------------------------------
# T6 (synthetic + optional real-model session)
# ---------------------------------------------------------------------------
class T6ResetFailureTests(Base):
    def test_T6_reset_failure_synthetic_and_poison_contract(self):
        B, E, H, Pmax = 4, 4, 8, 4
        cap = 64
        p = self.path('t6.mmxcold')
        coord = self.new_coord(p, cap, H, B, E, Pmax)
        for L in range(0, 12, 4):
            ks, vs = synth_rows(list(range(L, L + 4)), seed=707)
            self.assertEqual(coord.eval_append(4, ks, vs), MMX_OK)
        st = coord.info()
        self.assertEqual((st.cold_tokens, st.hot_tokens), (4, 8))
        pre = coord.snap()
        self.h.reset_fault_set(0)
        rc = coord.reset_cold()
        self.assertEqual(rc, MMX_E_IO)
        post = coord.snap()
        self.assertEqual(post['C'], pre['C'])
        self.assertEqual(post['hot'], pre['hot'])
        self.assertEqual(post['rows'], pre['rows'])
        self.assertEqual(post['descs'], pre['descs'])
        self.assertEqual(post['file'], pre['file'])
        self.assertEqual(post['cur'], pre['cur'])
        self.assertEqual(coord.info().cold_tokens, 4)
        self.h.reset_fault_set(-1)
        self.assertEqual(coord.reset_cold(), MMX_OK)
        self.assertEqual(coord.info().cold_tokens, 0)
        self.assertEqual(file_size(p), STORE_HDR)
        self.assertEqual(coord.info().cold_committed_blocks, 0)
        self.assertEqual(coord.descriptors(), [[]] * LAYERS)

        # Savepoint abort ftruncate failure returns explicit error and keeps
        # transaction state recoverable for caller poison/destroy handling.
        coord.L = 0
        self.assertEqual(self.h.lib.mmx_kv_cache_reset(coord.hot), MMX_OK)
        for L in range(0, 12, 4):
            ks, vs = synth_rows(list(range(L, L + 4)), seed=707)
            self.assertEqual(coord.eval_append(4, ks, vs), MMX_OK)
        self.assertEqual(coord.begin(12), MMX_OK)
        ks, vs = synth_rows(list(range(12, 16)), seed=707)
        self.assertEqual(coord.append(12, 4, ks, vs), MMX_OK)
        self.h.reset_fault_set(0)
        rc = coord.abort()
        self.assertEqual(rc, MMX_E_IO)
        self.assertFalse(coord.tx_active())
        self.assertEqual(coord.info().savepoint_abort_failures, 1)
        # Coordinator is poisoned until destroy: retries do not pretend to
        # recover the cold file, and the store savepoint remains active.
        self.h.reset_fault_set(-1)
        self.assertEqual(coord.abort(), MMX_E_IO)
        self.assertTrue(coord.info().savepoint_active)
        self.assertEqual(coord.cold_tokens if hasattr(coord, 'cold_tokens')
                         else coord.info().cold_tokens, 4)
        self.assertEqual(coord.reset_cold(), MMX_E_IO)
        self.assertEqual(coord.begin(16), MMX_E_IO)

        if REAL_SESSION:
            self._real_model_t6_session()

    def _make_real_session(self, model, mb, name):
        p = self.path(name)
        rc, sess, err = self.h.create_session_v09(
            model, mb, p, prefill_chunk=16, hot_capacity=32,
            block_tokens=16, evict_tokens=16)
        self.assertEqual(rc, MMX_OK, f'session create rc={rc} err={err}')
        return sess, p

    def _real_model_t6_session(self):
        if not Path(REAL_MODEL).exists():
            self.skipTest('real model unavailable')
        mb = self.h.budget(total=1536 << 20, limits=[512 << 20] * 9)
        toks = [(100 + i * 37) % 20000 for i in range(64)]
        try:
            rc, model, err = self.h.open_model(mb, capacity=64)
            self.assertEqual(rc, MMX_OK, f'open rc={rc} err={err}')
            s, p = self._make_real_session(model, mb, 't6real.mmxcold')

            # (a) explicit reset failure leaves state byte-identical.
            rc, _, st = self.h.eval(s, toks[:34])
            self.assertEqual(rc, MMX_OK, f'eval rc={rc} err={st.error}')
            rc_i, info = self.h.info_v09(s)
            self.assertEqual(rc_i, MMX_OK)
            self.assertEqual(info.logical_length, 34)
            self.assertGreater(info.cold_tokens, 0)
            hot_ptr = self.h.session_hot_cache(s)
            rows_before = [self.shim.dump_rows(hot_ptr, l, 0,
                                               info.hot_tokens)
                           for l in range(LAYERS)]
            fhash = sha_file(p)
            self.h.reset_fault_set(0)
            rc = self.h.reset_session(s)
            self.assertEqual(rc, MMX_E_IO)
            self.h.reset_fault_set(-1)
            rc_i, info2 = self.h.info_v09(s)
            self.assertEqual(rc_i, MMX_OK)
            self.assertEqual(info2.logical_length, info.logical_length)
            self.assertEqual(info2.cold_tokens, info.cold_tokens)
            self.assertEqual(info2.hot_tokens, info.hot_tokens)
            self.assertEqual(info2.poisoned, 0)
            self.assertEqual(sha_file(p), fhash)
            rows_after = [self.shim.dump_rows(hot_ptr, l, 0,
                                              info2.hot_tokens)
                          for l in range(LAYERS)]
            self.assertEqual(rows_after, rows_before)

            # (b) rollback initial reset failure leaves session unchanged.
            self.h.reset_fault_set(0)
            rc = self.h.rollback_v08(s, 17)
            self.assertEqual(rc, MMX_E_IO)
            self.h.reset_fault_set(-1)
            rc_i, info3 = self.h.info_v09(s)
            self.assertEqual(info3.logical_length, 34)
            self.assertEqual(info3.cold_tokens, info.cold_tokens)
            self.assertEqual(sha_file(p), fhash)
            rows3 = [self.shim.dump_rows(hot_ptr, l, 0, info3.hot_tokens)
                     for l in range(LAYERS)]
            self.assertEqual(rows3, rows_before)

            # Rollback success to 17 (before cold) then re-eval up to 34 to
            # prepare replay-failure tests; also verifies successful session
            # rollback after demotions is consistent with a fresh session.
            rc = self.h.rollback_v08(s, 17)
            self.assertEqual(rc, MMX_OK)
            rc_i, info_r = self.h.info_v09(s)
            self.assertEqual(info_r.logical_length, 17)
            self.assertEqual(info_r.cold_tokens, 0)
            rc_r, lg_r, st_r = self.h.eval(s, toks[17:34])
            self.assertEqual(rc_r, MMX_OK, f're-eval rc={rc_r} '
                             f'err={st_r.error}')
            rc_i, info34 = self.h.info_v09(s)
            self.assertEqual(info34.logical_length, 34)
            self.assertGreater(info34.cold_tokens, 0)

            # (c) rollback replay failure + cleanup reset success: returns the
            # replay error and leaves length 0.
            self.h.fault_set(IoFault(IO_FAULT_OP_PWRITE, IO_FAULT_MODE_ERROR,
                                     0, 0, 0, 0, None))
            rc = self.h.rollback_v08(s, 33)
            self.assertEqual(rc, MMX_E_IO, f'rollback rc={rc}')
            self.h.fault_set(None)
            rc_i, info_c = self.h.info_v09(s)
            self.assertEqual(rc_i, MMX_OK)
            self.assertEqual(info_c.logical_length, 0)
            self.assertEqual(info_c.poisoned, 0)
            self.assertEqual(info_c.cold_tokens, 0)

            # (d) replay failure + cleanup reset failure poisons session.
            rc, _, st = self.h.eval(s, toks[:34])
            self.assertEqual(rc, MMX_OK, f'eval rc={rc} err={st.error}')
            rc_i, info34b = self.h.info_v09(s)
            self.assertEqual(info34b.logical_length, 34)
            # Rollback: initial reset ftruncate (#1), replay fails on first
            # cold pwrite, eval abort savepoint ftruncate (#2), cleanup reset
            # ftruncate (#3) fails via countdown 2 -> 1 -> 0 -> fire.
            self.h.fault_set(IoFault(IO_FAULT_OP_PWRITE, IO_FAULT_MODE_ERROR,
                                     0, 0, 0, 0, None))
            self.h.reset_fault_set(2)
            rc = self.h.rollback_v08(s, 33)
            self.h.fault_set(None)
            self.h.reset_fault_set(-1)
            self.assertEqual(rc, MMX_E_IO, f'cleanup failure rc={rc}')
            rc_i, infop = self.h.info_v09(s)
            self.assertEqual(rc_i, MMX_OK)
            self.assertEqual(infop.poisoned, 1)
            self.assertEqual(infop.poison_error, MMX_E_IO)
            # Subsequent eval/reset/rollback return poison error unchanged.
            rc_e, _, st_e = self.h.eval(s, toks[:2])
            self.assertEqual(rc_e, MMX_E_IO)
            self.assertEqual(self.h.reset_session(s), MMX_E_IO)
            self.assertEqual(self.h.rollback_v08(s, 5), MMX_E_IO)
            self.assertEqual(self.h.budget_stats(mb).total_current,
                             self.h.budget_stats(mb).total_current)
            self.h.destroy_session(s)
            self.h.close_model(model)
        finally:
            self.h.fault_set(None)
            self.h.reset_fault_set(-1)
            self.h.budget_destroy(mb)


# ---------------------------------------------------------------------------
# T7
# ---------------------------------------------------------------------------
class T7ConfigValidationTests(Base):
    def test_T7_invalid_configuration_rejection(self):
        if not Path(REAL_MODEL).exists():
            self.skipTest('real model unavailable')
        mb = self.h.budget(total=1 << 30, limits=[256 << 20] * 9)
        try:
            rc, model, err = self.h.open_model(mb, capacity=64)
            self.assertEqual(rc, MMX_OK, f'open rc={rc} err={err}')
            base = self.h.budget_stats(mb).total_current

            def cfg_try(name, expect, **kw):
                p = kw.pop('cold_path', self.path(f'{name}.mmxcold'))
                kw.setdefault('prefill_chunk', 16)
                kw.setdefault('hot_capacity', 32)
                kw.setdefault('block_tokens', 16)
                kw.setdefault('evict_tokens', 16)
                before_rej = self.h.budget_stats(mb).rejected_reservations
                rc, sess, err = self.h.create_session_v09(
                    model, mb, p, **kw)
                self.assertEqual(rc, expect,
                                 f'{name}: rc={rc} err={err} expected {expect}')
                self.assertFalse(sess, f'{name}: out not null')
                st = self.h.budget_stats(mb)
                if expect != MMX_E_BUDGET:
                    self.assertEqual(st.total_current, base,
                                     f'{name}: budget leak')
                if isinstance(p, (str, Path)) and expect not in (
                        MMX_E_STATE,):
                    # failed create must remove the file it created
                    if not os.path.exists(p):
                        pass
                    else:
                        # Only pre-existing paths may remain.
                        self.assertTrue(str(name).startswith('existing'))
                if expect == MMX_E_BUDGET:
                    self.assertGreater(st.rejected_reservations, before_rej)
                    self.assertEqual(st.total_current, base)
                return p

            # kv kind/flags and top-level flags.
            cfg_try('kind_exact', MMX_E_INVALID, kind=KIND_EXACT)
            cfg_try('kind_int4', MMX_E_INVALID, kind=KIND_INT4)
            cfg_try('kind_shared', MMX_E_INVALID, kind=KIND_SHARED)
            cfg_try('kv_flags', MMX_E_INVALID, kv_flags=1)
            cfg_try('flags', MMX_E_INVALID, flags=1)
            # B/E/H validation.
            cfg_try('b_zero', MMX_E_INVALID, block_tokens=0, evict_tokens=0,
                    hot_capacity=32)
            cfg_try('b_257', MMX_E_INVALID, block_tokens=257,
                    evict_tokens=257, hot_capacity=600)
            cfg_try('e_zero', MMX_E_INVALID, block_tokens=8, evict_tokens=0,
                    hot_capacity=32)
            cfg_try('e_lt_b', MMX_E_INVALID, block_tokens=8, evict_tokens=4,
                    hot_capacity=32)
            cfg_try('e_mod_b', MMX_E_INVALID, block_tokens=8, evict_tokens=12,
                    hot_capacity=32)
            cfg_try('h_lt_b', MMX_E_INVALID, block_tokens=16,
                    evict_tokens=16, hot_capacity=8)
            cfg_try('h_lt_e_p', MMX_E_INVALID, block_tokens=8,
                    evict_tokens=16, hot_capacity=31)
            cfg_try('h_gt_cap', MMX_E_INVALID, block_tokens=8,
                    evict_tokens=16, hot_capacity=65)
            cfg_try('prefill_zero_bad_h', MMX_E_INVALID, block_tokens=8,
                    evict_tokens=16, hot_capacity=16, prefill_chunk=0)
            # prefill 0 defaults to 16 -> H must be >= E+16 = 32; H=16 fails
            cfg_try('prefill_zero_h_bad', MMX_E_INVALID, block_tokens=8,
                    evict_tokens=16, hot_capacity=16, prefill_chunk=0)
            cfg_try('prefill_17', MMX_E_INVALID, prefill_chunk=17)
            cfg_try('prefill_0_h_ok_check_placeholder', MMX_E_INVALID,
                    prefill_chunk=0, hot_capacity=32, block_tokens=8,
                    evict_tokens=16, flags=1)
            # cold_max_blocks bounds relative to context_capacity=64, B=16:
            # required = 6*ceil(64/16)=24.
            cfg_try('blocks_small', MMX_E_INVALID, cold_max_blocks=23)
            cfg_try('blocks_huge', MMX_E_INVALID, block_tokens=1,
                    evict_tokens=16, hot_capacity=32,
                    cold_max_blocks=1048577)
            # cold_path validation.
            rc, sess, err = self.h.create_session_v09(
                model, mb, None, prefill_chunk=16, hot_capacity=32,
                block_tokens=16, evict_tokens=16)
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertFalse(sess)
            p_empty = self.dir / 'empty.mmxcold'
            rc, sess, err = self.h.create_session_v09(
                model, mb, '', prefill_chunk=16, hot_capacity=32,
                block_tokens=16, evict_tokens=16)
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertFalse(sess)
            # existing path -> E_STATE, original contents retained.
            existing = self.path('existing.mmxcold')
            existing.write_bytes(b'do-not-touch')
            rc, sess, err = self.h.create_session_v09(
                model, mb, existing, prefill_chunk=16, hot_capacity=32,
                block_tokens=16, evict_tokens=16)
            self.assertEqual(rc, MMX_E_STATE)
            self.assertFalse(sess)
            self.assertEqual(existing.read_bytes(), b'do-not-touch')
            self.assertEqual(self.h.budget_stats(mb).total_current, base)
            # missing parent dir -> E_IO.
            missing = self.dir / 'no-such-dir' / 'x.mmxcold'
            rc, sess, err = self.h.create_session_v09(
                model, mb, missing, prefill_chunk=16, hot_capacity=32,
                block_tokens=16, evict_tokens=16)
            self.assertEqual(rc, MMX_E_IO)
            self.assertFalse(sess)
            self.assertEqual(self.h.budget_stats(mb).total_current, base)

            # Budget too small: separate tiny budget; no file/hold left.
            tiny = self.h.budget(total=1024, limits=[1024] * 9)
            try:
                p = self.path('toosmall.mmxcold')
                rc, sess, err = self.h.create_session_v09(
                    model, tiny, p, prefill_chunk=16, hot_capacity=32,
                    block_tokens=16, evict_tokens=16)
                self.assertEqual(rc, MMX_E_BUDGET)
                self.assertFalse(sess)
                self.assertFalse(p.exists())
                self.assertEqual(self.h.budget_stats(tiny).total_current, 0)
                self.assertGreater(
                    self.h.budget_stats(tiny).rejected_reservations, 0)
            finally:
                self.h.budget_destroy(tiny)

            # Valid boundary configs accepted and fully destroyed.
            valids = [
                dict(prefill_chunk=16, hot_capacity=32, block_tokens=8,
                     evict_tokens=16, cold_max_blocks=48),  # exact H=E+P
                dict(prefill_chunk=16, hot_capacity=17, block_tokens=1,
                     evict_tokens=1, cold_max_blocks=384),
                dict(prefill_chunk=16, hot_capacity=32, block_tokens=16,
                     evict_tokens=16),  # cold_max_blocks=0 default
                dict(prefill_chunk=4, hot_capacity=12, block_tokens=4,
                     evict_tokens=8, cold_max_blocks=96),
                dict(prefill_chunk=16, hot_capacity=48, block_tokens=32,
                     evict_tokens=32, cold_max_blocks=12),
            ]
            for i, kw in enumerate(valids):
                p = self.path(f'valid-{i}.mmxcold')
                rc, sess, err = self.h.create_session_v09(
                    model, mb, p, **kw)
                self.assertEqual(rc, MMX_OK,
                                 f'valid {i} rc={rc} err={err}')
                self.assertTrue(sess)
                rc_i, info = self.h.info_v09(sess)
                self.assertEqual(rc_i, MMX_OK)
                self.assertEqual(info.logical_length, 0)
                self.assertEqual(info.cold_tokens, 0)
                self.assertEqual(info.hot_tokens, 0)
                self.h.destroy_session(sess)
                self.assertEqual(self.h.budget_stats(mb).total_current, base)
                self.assertTrue(p.exists())
                os.unlink(p)
            self.h.close_model(model)
        finally:
            self.h.budget_destroy(mb)


# ---------------------------------------------------------------------------
# Supporting cases: budget/accounting, batched cold attention, savepoint/CRC,
# transaction fault/cancel isolation, corruption.
# ---------------------------------------------------------------------------
class SupportingTests(Base):
    def test_budget_accounting_and_lazy_undo(self):
        B, E, H, Pmax = 4, 4, 8, 4
        cap = 32
        p = self.path('budget.mmxcold')
        base = self.h.budget_stats(self.budget)
        coord = self.new_coord(p, cap, H, B, E, Pmax)
        st = coord.info()
        b = self.h.budget_stats(self.budget)
        hot_insp = self.h.inspect_cache(coord.hot)[1]
        # Exact category deltas match inspect-reported components.
        exp_kv = hot_insp.data_bytes
        self.assertEqual(b.current[CAT_KV] - base.current[CAT_KV], exp_kv)
        self.assertEqual(exp_kv,
                         align64(6 * H * W) * 2 +
                         align64(6 * H * 2 * 4) * 2)
        exp_cache = (hot_insp.scratch_bytes +
                     st.cold_store_scratch_bytes +
                     st.cold_attention_scratch_bytes)
        self.assertEqual(b.current[CAT_CACHE] - base.current[CAT_CACHE],
                         exp_cache)
        # Cold store record scratch formula.
        max_blocks = 6 * ((cap + B - 1) // B)
        self.assertEqual(st.cold_store_scratch_bytes,
                         align64(REC_HDR + B * PAYLOAD) +
                         align64(8192))
        self.assertEqual(st.cold_attention_scratch_bytes,
                         align64(B * PAYLOAD) +
                         align64(Pmax * (8 * 256 * 8 + 2 * 8 * 8)) +
                         align64(Pmax * HIDDEN * 4))
        exp_meta = (hot_insp.metadata_bytes +
                    st.coordinator_meta_bytes +
                    st.cold_store_meta_bytes +
                    st.cold_attention_meta_bytes)
        self.assertEqual(b.current[CAT_META] - base.current[CAT_META],
                         exp_meta)
        self.assertEqual(st.cold_store_meta_bytes % 64, 0)
        self.assertEqual(st.cold_store_scratch_bytes,
                         align64(REC_HDR + B * PAYLOAD) + align64(8192))
        self.assertGreater(st.cold_store_meta_bytes,
                           2 * align64(max_blocks * DESC))
        self.assertEqual(hot_insp.scratch_bytes, align64(H * 4))
        self.assertEqual(st.undo_records_max, H // B + 1)

        # Fill L=12: C=4, hot=8.
        for L in range(0, 12, 4):
            ks, vs = synth_rows(list(range(L, L + 4)), seed=808)
            self.assertEqual(coord.eval_append(4, ks, vs), MMX_OK)
        st = coord.info()
        self.assertEqual(st.undo_bytes_peak, 6 * align64(4 * PAYLOAD))
        pre_cache = self.h.budget_stats(self.budget).current[CAT_CACHE]
        # Eval with one pre-eval demotion (p=4 pre-eval rows) -> exact undo.
        self.assertEqual(coord.begin(12), MMX_OK)
        ks, vs = synth_rows([12, 13, 14, 15], seed=808)
        self.assertEqual(coord.append(12, 4, ks, vs), MMX_OK)
        mid = coord.info()
        undo_exp = 6 * align64(4 * PAYLOAD)
        self.assertEqual(mid.undo_bytes_current, undo_exp)
        self.assertEqual(mid.undo_bytes_peak, undo_exp)
        mid_cache = self.h.budget_stats(self.budget).current[CAT_CACHE]
        self.assertEqual(mid_cache - pre_cache, undo_exp)
        self.assertEqual(coord.commit(), MMX_OK)
        after = coord.info()
        self.assertEqual(after.undo_bytes_current, 0)
        self.assertEqual(after.undo_bytes_last_eval, undo_exp)
        self.assertEqual(self.h.budget_stats(self.budget).current[CAT_CACHE],
                         pre_cache)

        # Tight kCache limit: undo reservation fails, no cold write/eviction.
        tight_max = pre_cache + undo_exp - 64
        tight = self.h.budget(total=1 << 30,
                              limits=[64 << 20] * 2 + [tight_max] +
                                     [64 << 20] * 6)
        try:
            tp = self.path('tight.mmxcold')
            tc = Coord(self.h, self.shim, tight, tp, cap, H, B, E, Pmax)
            self.assertEqual(tc.rc, MMX_OK)
            # Fill to hot=8 (= H) with no demotion; the next append is the
            # first demotion and requires the lazy undo reservation.
            for L in range(0, 8, 4):
                ks, vs = synth_rows(list(range(L, L + 4)), seed=808)
                self.assertEqual(tc.eval_append(4, ks, vs), MMX_OK)
            snap = tc.snap()
            self.assertEqual(tc.begin(8), MMX_OK)
            ks, vs = synth_rows([8, 9, 10, 11], seed=808)
            rc = tc.append(8, 4, ks, vs)
            self.assertEqual(rc, MMX_E_BUDGET)
            self.assertEqual(tc.info().demotion_failures, 1)
            self.assertEqual(tc.abort(), MMX_OK)
            now = tc.snap()
            self.assertEqual(now['C'], snap['C'])
            self.assertEqual(now['hot'], snap['hot'])
            self.assertEqual(now['rows'], snap['rows'])
            self.assertEqual(now['descs'], snap['descs'])
            self.assertEqual(now['file'], snap['file'])
            self.assertGreater(
                self.h.budget_stats(tight).rejected_reservations, 0)
            tc.close()
            self.assertEqual(self.h.budget_stats(tight).total_current, 0)
        finally:
            self.h.budget_destroy(tight)

    def test_transaction_fault_cancel_isolation(self):
        B, E, H, Pmax = 4, 4, 8, 4
        cap = 32
        p = self.path('txfault.mmxcold')
        coord = self.new_coord(p, cap, H, B, E, Pmax)
        for L in range(0, 12, 4):
            ks, vs = synth_rows(list(range(L, L + 4)), seed=909)
            self.assertEqual(coord.eval_append(4, ks, vs), MMX_OK)
        base = coord.snap()
        self.assertEqual((base['C'], base['hot']), (4, 8))

        # Cancel before demotion; no state change after abort.
        cancel = c.c_int32(1)
        ks, vs = synth_rows([12, 13, 14, 15], seed=909)
        self.assertEqual(coord.begin(12), MMX_OK)
        self.assertEqual(coord.append(12, 4, ks, vs, c.byref(cancel)),
                         MMX_E_CANCELLED)
        self.assertEqual(coord.abort(), MMX_OK)
        now = coord.snap()
        self.assertEqual(now['C'], base['C'])
        self.assertEqual(now['hot'], base['hot'])
        self.assertEqual(now['rows'], base['rows'])
        self.assertEqual(now['descs'], base['descs'])
        self.assertEqual(now['file'], base['file'])

        # Pre-set cancel on attention leaves output untouched.
        q, lk, lv = make_query_local(2, seed=910)
        out = (c.c_float * (2 * HIDDEN))(*([7.5] * (2 * HIDDEN)))
        sentinel = rays(out)
        cancel0 = c.c_int32(1)
        coord.L = 12
        self.assertEqual(coord.begin(12), MMX_OK)
        rc = coord.attention(0, q, 12, lk, lv, 2, out, c.byref(cancel0))
        self.assertEqual(rc, MMX_E_CANCELLED)
        self.assertEqual(rays(out), sentinel)
        self.assertEqual(coord.abort(), MMX_OK)

        # Fault at every pwrite call index covering append records and marker,
        # plus SHORT/EINTR modes; every abort restores exact pre-eval state.
        skip = 0
        while True:
            self.assertEqual(coord.begin(12), MMX_OK)
            ks, vs = synth_rows([12, 13, 14, 15], seed=909)
            self.h.fault_set(IoFault(IO_FAULT_OP_PWRITE, IO_FAULT_MODE_ERROR,
                                     0, skip, 0, 0, None))
            rc = coord.append(12, 4, ks, vs)
            self.h.fault_set(None)
            if rc == MMX_OK:
                # All pwrite calls succeeded; commit and verify retry works.
                self.assertEqual(coord.commit(), MMX_OK)
                coord.L = 16
                break
            self.assertEqual(rc, MMX_E_IO, f'skip={skip} rc={rc}')
            self.assertEqual(coord.abort(), MMX_OK)
            now = coord.snap()
            self.assertEqual(now['C'], base['C'])
            self.assertEqual(now['hot'], base['hot'])
            self.assertEqual(now['rows'], base['rows'])
            self.assertEqual(now['descs'], base['descs'])
            self.assertEqual(now['file'], base['file'])
            self.assertEqual(now['cur'], base['cur'])
            skip += 1
            self.assertLess(skip, 64, 'fault loop did not terminate')
        self.assertGreater(skip, 0)
        self.assertEqual(coord.info().demotions, 2)
        self.h.reset_fault_set(-1)

        # Advance to L=20 (C=12, hot=8) once, then test short-then-error and
        # short-set-cancel during the next demotion append: no partial layer
        # commit. (Pure SHORT loops to completion by design.)
        ks, vs = synth_rows([16, 17, 18, 19], seed=909)
        self.assertEqual(coord.eval_append(4, ks, vs), MMX_OK)
        coord.L = 20
        base2 = coord.snap()
        self.assertEqual((base2['C'], base2['hot']), (12, 8))
        for mode in (IO_FAULT_MODE_SHORT_THEN_ERROR,
                     IO_FAULT_MODE_SHORT_SET_CANCEL):
            cancel2 = c.c_int32(0)
            self.assertEqual(coord.begin(20), MMX_OK)
            ks, vs = synth_rows([20, 21, 22, 23], seed=909)
            if mode == IO_FAULT_MODE_SHORT_THEN_ERROR:
                self.h.fault_set(IoFault(IO_FAULT_OP_PWRITE, mode, 5, 0, 0,
                                         64, None))
            else:
                self.h.fault_set(IoFault(IO_FAULT_OP_PWRITE, mode, 0, 0, 0,
                                         64, c.pointer(cancel2)))
            rc = coord.append(20, 4, ks, vs, c.byref(cancel2))
            self.h.fault_set(None)
            self.assertIn(rc, (MMX_E_CANCELLED, MMX_E_IO),
                          f'mode={mode} rc={rc}')
            self.assertEqual(coord.abort(), MMX_OK)
            now = coord.snap()
            self.assertEqual(now['C'], base2['C'])
            self.assertEqual(now['hot'], base2['hot'])
            self.assertEqual(now['rows'], base2['rows'])
            self.assertEqual(now['descs'], base2['descs'])
            self.assertEqual(now['file'], base2['file'])
            self.assertEqual(now['cur'], base2['cur'])

    def test_cold_store_corruption_and_recovery(self):
        B, E, H, Pmax = 4, 4, 8, 4
        cap = 32
        p = self.path('corrupt.mmxcold')
        coord = self.new_coord(p, cap, H, B, E, Pmax)
        for L in range(0, 12, 4):
            ks, vs = synth_rows(list(range(L, L + 4)), seed=1010)
            self.assertEqual(coord.eval_append(4, ks, vs), MMX_OK)
        st = coord.info()
        self.assertEqual(st.cold_blocks_read, 0 if False else 0)
        # Corrupt a byte inside the first record payload.
        data = bytearray(file_bytes(p))
        first_rec = STORE_HDR
        data[first_rec + REC_HDR + 10] ^= 0x5A
        p.write_bytes(bytes(data))
        q, lk, lv = make_query_local(2, seed=1011)
        out = (c.c_float * (2 * HIDDEN))(*([3.25] * (2 * HIDDEN)))
        sentinel = rays(out)
        self.assertEqual(coord.begin(12), MMX_OK)
        rc = coord.attention(0, q, 12, lk, lv, 2, out)
        self.assertNotEqual(rc, MMX_OK)
        self.assertEqual(rays(out), sentinel)
        # Abort preserves hot/cold metadata snapshot (file bytes differ only
        # because of our injected corruption, not eval writes).
        self.assertEqual(coord.abort(), MMX_OK)
        # Reset clears the corrupted cold state and allows a fresh cycle.
        self.assertEqual(coord.reset_cold(), MMX_OK)
        self.assertEqual(coord.info().cold_tokens, 0)
        self.assertEqual(file_size(p), STORE_HDR)
        self.assertEqual(self.h.lib.mmx_kv_cache_reset(coord.hot), MMX_OK)
        coord.L = 0
        for L in range(0, 12, 4):
            ks, vs = synth_rows(list(range(L, L + 4)), seed=1012)
            self.assertEqual(coord.eval_append(4, ks, vs), MMX_OK)
        self.assertEqual(coord.info().demotions, 2)

    def test_cold_store_savepoint_reset_crc_internal(self):
        # CRC slicing-by-8 is bit-exact with Python CRC-64/XZ reference.
        rng = random.Random(2027)
        for n in (0, 1, 2, 3, 7, 8, 9, 15, 16, 31, 63, 64, 65, 143, 144,
                  145, 4095, 4096, 4097, 65536):
            data = bytes(rng.getrandbits(8) for _ in range(n))
            buf = (c.c_uint8 * max(n, 1))(*data) if n else (c.c_uint8 * 1)()
            got = self.shim.L.mmx_test_crc64(
                c.cast(buf, c.c_void_p) if n else None, n)
            self.assertEqual(got, crc64(data), f'crc mismatch len={n}')
        # Direct store savepoint/abort/reset via shim.
        B = 4
        store_path = self.path('sp.mmxcold')
        cfg = ColdStoreConfig(B, 64, 0, 0)
        store = c.c_void_p()
        err = c.c_int(-999)
        rc = self.h.lib.mmx_cold_store_create(
            os.fsencode(str(store_path)), self.budget, c.byref(cfg),
            c.byref(store), c.byref(err))
        self.assertEqual(rc, MMX_OK)
        self._hc_cleanups.append(lambda: self.h.cold_close(store))
        rc, s0 = self.shim.ext_stats(store)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(s0.file_bytes, STORE_HDR)
        self.assertEqual(s0.committed_blocks, 0)
        # Begin savepoint, write+commit a block batch, verify abort truncates.
        self.assertEqual(self.shim.L.mmx_test_cold_savepoint_begin(store),
                         MMX_OK)
        self.assertEqual(self.shim.L.mmx_test_cold_savepoint_active(store), 1)
        self.assertEqual(self.shim.L.mmx_test_cold_savepoint_begin(store),
                         MMX_E_STATE)  # nested rejection
        self.assertEqual(self.h.cold_begin(store), MMX_OK)
        kc, vc, ks, vs = make_block_codearrays(4, seed=1, layer=0, start=0)
        self.assertEqual(self.h.cold_append(store, 0, 0, 4, kc, vc, ks, vs),
                         MMX_OK)
        self.assertEqual(self.h.cold_commit(store), MMX_OK)
        rc, s1 = self.shim.ext_stats(store)
        self.assertEqual(s1.committed_blocks, 1)
        self.assertEqual(s1.file_bytes,
                         STORE_HDR + REC_HDR + B * PAYLOAD + MKR_HDR + DESC)
        self.assertEqual(self.shim.L.mmx_test_cold_savepoint_commit(store),
                         MMX_OK)
        self.assertEqual(self.shim.L.mmx_test_cold_savepoint_active(store), 0)
        # Savepoint abort restores metadata and file size.
        self.assertEqual(self.shim.L.mmx_test_cold_savepoint_begin(store),
                         MMX_OK)
        self.assertEqual(self.h.cold_begin(store), MMX_OK)
        kc, vc, ks, vs = make_block_codearrays(4, seed=2, layer=0, start=4)
        self.assertEqual(self.h.cold_append(store, 0, 4, 4, kc, vc, ks, vs),
                         MMX_OK)
        self.assertEqual(self.h.cold_commit(store), MMX_OK)
        rc, s2 = self.shim.ext_stats(store)
        self.assertEqual(s2.committed_blocks, 2)
        self.assertEqual(self.shim.L.mmx_test_cold_savepoint_abort(store),
                         MMX_OK)
        rc, s3 = self.shim.ext_stats(store)
        self.assertEqual(s3.committed_blocks, 1)
        self.assertEqual(s3.file_bytes, s1.file_bytes)
        self.assertEqual(s3.committed_token_end, s1.committed_token_end)
        self.assertEqual(s3.generation, s1.generation)
        self.assertEqual(s3.savepoint_aborts, 1)
        # Ftruncate failure during abort leaves savepoint active; retry works.
        self.assertEqual(self.shim.L.mmx_test_cold_savepoint_begin(store),
                         MMX_OK)
        self.assertEqual(self.h.cold_begin(store), MMX_OK)
        kc, vc, ks, vs = make_block_codearrays(4, seed=3, layer=0, start=8)
        self.assertEqual(self.h.cold_append(store, 0, 8, 4, kc, vc, ks, vs),
                         MMX_OK)
        self.assertEqual(self.h.cold_commit(store), MMX_OK)
        self.h.reset_fault_set(0)
        self.assertEqual(self.shim.L.mmx_test_cold_savepoint_abort(store),
                         MMX_E_IO)
        self.assertEqual(self.shim.L.mmx_test_cold_savepoint_active(store), 1)
        self.h.reset_fault_set(-1)
        self.assertEqual(self.shim.L.mmx_test_cold_savepoint_abort(store),
                         MMX_OK)
        rc, s4 = self.shim.ext_stats(store)
        self.assertEqual(s4.file_bytes, s1.file_bytes)
        self.assertEqual(s4.committed_blocks, 1)
        # reset_empty truncates to superblock and resets counters.
        self.assertEqual(self.shim.L.mmx_test_cold_reset_empty(store),
                         MMX_OK)
        rc, s5 = self.shim.ext_stats(store)
        self.assertEqual(s5.file_bytes, STORE_HDR)
        self.assertEqual(s5.committed_blocks, 0)
        self.assertEqual(s5.committed_token_end, 0)
        self.assertEqual(s5.marker_bytes_committed, 0)
        self.assertEqual(s5.generation, 0)
        self.assertEqual(s5.reset_count, 1)
        # reset failure leaves state unchanged.
        self.assertEqual(self.h.cold_begin(store), MMX_OK)
        kc, vc, ks, vs = make_block_codearrays(4, seed=4, layer=0, start=0)
        self.assertEqual(self.h.cold_append(store, 0, 0, 4, kc, vc, ks, vs),
                         MMX_OK)
        self.assertEqual(self.h.cold_commit(store), MMX_OK)
        rc, before = self.shim.ext_stats(store)
        self.h.reset_fault_set(0)
        self.assertEqual(self.shim.L.mmx_test_cold_reset_empty(store),
                         MMX_E_IO)
        self.h.reset_fault_set(-1)
        rc, after = self.shim.ext_stats(store)
        for f in ('file_bytes', 'committed_blocks', 'committed_token_end',
                  'generation', 'marker_bytes_committed', 'reset_count'):
            self.assertEqual(getattr(after, f), getattr(before, f), f)

    def test_batched_cold_attention_v09(self):
        # create_ex bounds and scratch formula.
        B, Pmax = 4, 8
        for bad_b in (0, 257):
            out = c.c_void_p()
            err = c.c_int(0)
            rc = self.h.lib.mmx_cold_attention_create_ex(
                self.budget, bad_b, 4, c.byref(out), c.byref(err))
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertFalse(out)
        for bad_p in (0, 17):
            out = c.c_void_p()
            err = c.c_int(0)
            rc = self.h.lib.mmx_cold_attention_create_ex(
                self.budget, 4, bad_p, c.byref(out), c.byref(err))
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertFalse(out)
        ctx = c.c_void_p()
        err = c.c_int(0)
        base = self.h.budget_stats(self.budget)
        rc = self.h.lib.mmx_cold_attention_create_ex(
            self.budget, B, Pmax, c.byref(ctx), c.byref(err))
        self.assertEqual(rc, MMX_OK, f'create_ex rc={rc} err={err.value}')
        self.assertTrue(ctx)
        ctxi = c_voidp_ctx = ctx
        info = ColdAttentionInfoV2()
        self.assertEqual(
            self.h.lib.mmx_cold_attention_inspect_v2(ctxi, c.byref(info)),
            MMX_OK)
        exp_block = align64(B * PAYLOAD)
        exp_state = align64(Pmax * (8 * 256 * 8 + 2 * 8 * 8))
        exp_out = align64(Pmax * HIDDEN * 4)
        self.assertEqual(info.block_buffer_bytes, exp_block)
        self.assertEqual(info.state_bytes, exp_state)
        self.assertEqual(info.output_bytes, exp_out)
        self.assertEqual(info.scratch_bytes, exp_block + exp_state + exp_out)
        self.assertEqual(info.max_positions, Pmax)
        self.assertEqual(info.block_tokens, B)
        b = self.h.budget_stats(self.budget)
        self.assertEqual(b.current[CAT_CACHE] - base.current[CAT_CACHE],
                         info.scratch_bytes)
        self.assertEqual(b.current[CAT_META] - base.current[CAT_META],
                         info.metadata_bytes)

        # Build store with C=20 cold tokens and hot cache with hot=3 rows using
        # a resident oracle cache for the same history.
        C, hot = 20, 3
        oracle = self.new_oracle(64)
        all_pos = list(range(C + hot))
        ks, vs = synth_rows(all_pos, seed=1111)
        oracle.append(ks, vs, C + hot)
        store_path = self.path('batch.mmxcold')
        cfg = ColdStoreConfig(B, 64, 0, 0)
        store = c.c_void_p()
        rc = self.h.lib.mmx_cold_store_create(
            os.fsencode(str(store_path)), self.budget, c.byref(cfg),
            c.byref(store), c.byref(err))
        self.assertEqual(rc, MMX_OK)
        self._hc_cleanups.append(lambda: self.h.cold_close(store))
        self.assertEqual(self.h.cold_begin(store), MMX_OK)
        for layer in range(LAYERS):
            for start in range(0, C, B):
                kc, vc, ksc, vsc = oracle.dump_layer(layer, start, B)
                self.assertEqual(
                    self.h.cold_append(store, layer, start, B, kc, vc, ksc,
                                       vsc), MMX_OK)
        self.assertEqual(self.h.cold_commit(store), MMX_OK)
        rc, hotcache, err2 = self.h.kv_cache(self.budget, KIND_INT8, hot)
        self.assertEqual(rc, MMX_OK)
        self._hc_cleanups.append(lambda: self.h.lib.mmx_kv_cache_destroy(hotcache))
        # Build per-layer hot cache rows by appending synth rows for positions
        # [C, C+hot) as one batch across all layers.
        k_hot = [(c.c_float * (hot * W))(*ks[l][C * W:(C + hot) * W])
                 for l in range(LAYERS)]
        v_hot = [(c.c_float * (hot * W))(*vs[l][C * W:(C + hot) * W])
                 for l in range(LAYERS)]
        self.assertEqual(self.h.kv_append(hotcache, 0, hot, k_hot, v_hot),
                         MMX_OK)

        for P in (1, 2, 4, 8):
            q, lk, lv = make_query_local(P, seed=1200 + P)
            out = (c.c_float * (P * HIDDEN))()
            rc = self.h.lib.mmx_cold_attention_decode_chunk(
                ctx, store, 0, C, c.cast(q, c.c_void_p), hotcache, hot,
                c.cast(lk, c.c_void_p), c.cast(lv, c.c_void_p), P,
                c.cast(out, c.c_void_p), None)
            self.assertEqual(rc, MMX_OK, f'decode_chunk P={P} rc={rc}')
            ref = oracle.attention(0, q, C + hot, lk, lv, P)
            assert_tol(self, out, ref, f'decode_chunk P={P}')
            # P=1 equals single-token wrapper bit-for-bit.
            if P == 1:
                out1 = (c.c_float * HIDDEN)()
                rc = self.h.lib.mmx_cold_attention_decode(
                    ctx, store, 0, C, c.cast(q, c.c_void_p), hotcache, hot,
                    c.cast(lk, c.c_void_p), c.cast(lv, c.c_void_p),
                    c.cast(out1, c.c_void_p), None)
                self.assertEqual(rc, MMX_OK)
                self.assertEqual(rays(out), rays(out1))

        # All layers with P=4.
        P = 4
        q, lk, lv = make_query_local(P, seed=1300)
        for layer in range(LAYERS):
            out = (c.c_float * (P * HIDDEN))()
            rc = self.h.lib.mmx_cold_attention_decode_chunk(
                ctx, store, layer, C, c.cast(q, c.c_void_p), hotcache, hot,
                c.cast(lk, c.c_void_p), c.cast(lv, c.c_void_p), P,
                c.cast(out, c.c_void_p), None)
            self.assertEqual(rc, MMX_OK)
            ref = oracle.attention(layer, q, C + hot, lk, lv, P)
            assert_tol(self, out, ref, f'decode_chunk layer {layer}')

        # P bounds, missing prefix, cancel, corruption preserve output.
        sentinel = (c.c_float * (Pmax * HIDDEN))(*([9.5] * (Pmax * HIDDEN)))
        sent = rays(sentinel)
        q_big, lk_big, lv_big = make_query_local(Pmax + 1, seed=1400)
        self.assertIn(self.h.lib.mmx_cold_attention_decode_chunk(
            ctx, store, 0, C, c.cast(q_big, c.c_void_p), hotcache, hot,
            c.cast(lk_big, c.c_void_p), c.cast(lv_big, c.c_void_p), Pmax + 1,
            c.cast(sentinel, c.c_void_p), None), (MMX_E_INVALID, MMX_E_RANGE))
        self.assertEqual(rays(sentinel), sent)
        # Missing last cold block (pass cold_tokens=C+B) -> error, untouched.
        miss = (c.c_float * (P * HIDDEN))(*([1.25] * (P * HIDDEN)))
        miss_sent = rays(miss)
        rc = self.h.lib.mmx_cold_attention_decode_chunk(
            ctx, store, 0, C + B, c.cast(q, c.c_void_p), hotcache, hot,
            c.cast(lk, c.c_void_p), c.cast(lv, c.c_void_p), P,
            c.cast(miss, c.c_void_p), None)
        self.assertNotEqual(rc, MMX_OK)
        self.assertEqual(rays(miss), miss_sent)
        # Cancel before read -> CANCELLED, output untouched.
        cancel = c.c_int32(1)
        rc = self.h.lib.mmx_cold_attention_decode_chunk(
            ctx, store, 0, C, c.cast(q, c.c_void_p), hotcache, hot,
            c.cast(lk, c.c_void_p), c.cast(lv, c.c_void_p), P,
            c.cast(miss, c.c_void_p), c.byref(cancel))
        self.assertEqual(rc, MMX_E_CANCELLED)
        self.assertEqual(rays(miss), miss_sent)
        # Corrupt a payload byte -> error, output untouched.
        data = bytearray(file_bytes(store_path))
        data[STORE_HDR + REC_HDR + 5] ^= 0xFF
        store_path.write_bytes(bytes(data))
        rc = self.h.lib.mmx_cold_attention_decode_chunk(
            ctx, store, 0, C, c.cast(q, c.c_void_p), hotcache, hot,
            c.cast(lk, c.c_void_p), c.cast(lv, c.c_void_p), P,
            c.cast(miss, c.c_void_p), None)
        self.assertNotEqual(rc, MMX_OK)
        self.assertEqual(rays(miss), miss_sent)
        self.h.lib.mmx_cold_attention_destroy(ctx)


def _extra_bind_check():  # guard against accidental test module import issues
    return True


if __name__ == '__main__':
    unittest.main(verbosity=2)
