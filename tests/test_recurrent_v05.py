#!/usr/bin/env python3
"""MicroMaxxer v0.5 Agent A tests: recurrent blocks 0/1/2 and 3-block chain.

Owned implementation is contrasted with the independent double-precision
test-only oracle. Real GGUF descriptors come from blk.<index> tensor names.
"""
import copy
import ctypes as c
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from mmx_gguf import GGUF  # noqa: E402
import recurrent_v05 as rv  # noqa: E402

LIB_PATH = sys.argv.pop(1) if len(sys.argv) > 1 else str(ROOT / 'build-v05/libmmx-tensor.so')
ORACLE_PATH = sys.argv.pop(1) if len(sys.argv) > 1 else str(ROOT / 'build-v05/libmmx-oracle-recurrent-v05.so')
REAL_MODEL = Path('/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf')

MMX_OK = 0
MMX_E_INVALID, MMX_E_RANGE, MMX_E_BUDGET, MMX_E_IO = -1, -2, -3, -4
MMX_E_CANCELLED = -6
SENTINEL = 12345.0


def assert_close(test, actual, expected, label, atol=3e-5, rtol=1e-3):
    import math
    test.assertEqual(len(actual), len(expected), label)
    ma = 0.0
    for i, (a, b) in enumerate(zip(actual, expected)):
        test.assertTrue(math.isfinite(a) and math.isfinite(b), f'{label}[{i}] non-finite')
        d = abs(a - b)
        thr = atol + rtol * abs(b)
        if d > thr:
            test.fail(f'{label}[{i}]: got={a!r} ref={b!r} abs={d:.3e} thr={thr:.3e}')


class RecurrentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = rv.RecurrentEngine(LIB_PATH, ORACLE_PATH)
        with GGUF(REAL_MODEL) as gguf:
            cls.descs = {i: rv.descs_for_block(gguf, i) for i in range(3)}
        # Shared deterministic inputs, non-zero states.
        rng = random.Random(505)
        cls.inputs = {P: [rng.uniform(-1.0, 1.0) for _ in range(P * rv.HIDDEN)]
                      for P in (1, 2, 4)}
        cls.conv0 = {i: [rng.uniform(-0.05, 0.05) for _ in range(rv.CONV_STATE_FLOATS)]
                     for i in range(3)}
        cls.rec0 = {i: [rng.uniform(-0.01, 0.01) for _ in range(rv.REC_STATE_FLOATS)]
                    for i in range(3)}
        cls._oracle_cache = {}

    def params(self, index, P, **kw):
        return rv.make_params(REAL_MODEL, self.descs[index], index, P, **kw)

    def oracle(self, index, P, x, conv_in=None, rec_in=None):
        op = rv.make_oracle_params(REAL_MODEL, self.descs[index], P)
        return self.engine.run_oracle(op, x, conv_in, rec_in)

    def check_against_oracle(self, index, P, conv_in, rec_in, trace=False):
        x = self.inputs[P]
        res = self.engine.run_block(self.params(index, P), x, conv_in, rec_in,
                                    trace=trace)
        ref = self.oracle(index, P, x, conv_in, rec_in)
        self.assertEqual(res['rc'], 0)
        self.assertEqual(ref['rc'], 0)
        assert_close(self, res['block_out'], ref['block_out'], f'blk{index} P={P} out')
        assert_close(self, res['conv_out'], ref['conv_out'], f'blk{index} P={P} conv')
        assert_close(self, res['rec_out'], ref['rec_out'], f'blk{index} P={P} rec')
        if trace:
            for name in rv.TRACE_FIELDS:
                assert_close(self, res['trace'][name], ref['trace'][name],
                             f'blk{index} P={P} {name}')
        return res, ref

    def test_blocks_0_1_2_standalone_vs_oracle(self):
        for index in range(3):
            for P in (1, 2, 4):
                with self.subTest(index=index, P=P):
                    self.check_against_oracle(index, P, self.conv0[index],
                                              self.rec0[index], trace=(P == 2))

    def test_zero_state_oracle_parity(self):
        for index in (0, 1, 2):
            with self.subTest(index=index):
                self.check_against_oracle(index, 1, None, None)

    def test_chain_matches_sequential_oracle(self):
        for P in (1, 2, 4):
            with self.subTest(P=P):
                x = self.inputs[P]
                params = [self.params(i, P) for i in range(3)]
                res = self.engine.run_chain(
                    params, x,
                    [self.conv0[i] for i in range(3)],
                    [self.rec0[i] for i in range(3)])
                self.assertEqual(res['rc'], 0)
                cur = x
                for i in range(3):
                    op = rv.make_oracle_params(REAL_MODEL, self.descs[i], P)
                    ref = self.engine.run_oracle(op, cur, self.conv0[i], self.rec0[i])
                    self.assertEqual(ref['rc'], 0)
                    assert_close(self, res['conv_out'][i], ref['conv_out'],
                                 f'chain P={P} blk{i} conv')
                    assert_close(self, res['rec_out'][i], ref['rec_out'],
                                 f'chain P={P} blk{i} rec')
                    cur = ref['block_out']
                assert_close(self, res['block_out'], cur, f'chain P={P} out')
                st = res['stats']
                self.assertEqual(st.error, 0)
                self.assertEqual(st.blocks_completed, 3)
                for i in range(3):
                    self.assertEqual(st.blocks[i].error, 0)

    def test_chain_equals_standalone_blocks(self):
        P = 2
        params = [self.params(i, P) for i in range(3)]
        chain = self.engine.run_chain(params, self.inputs[P],
                                      [self.conv0[i] for i in range(3)],
                                      [self.rec0[i] for i in range(3)])
        self.assertEqual(chain['rc'], 0)
        cur = self.inputs[P]
        for i in range(3):
            one = self.engine.run_block(params[i], cur, self.conv0[i], self.rec0[i])
            self.assertEqual(one['rc'], 0)
            assert_close(self, chain['conv_out'][i], one['conv_out'], f'equal conv {i}')
            assert_close(self, chain['rec_out'][i], one['rec_out'], f'equal rec {i}')
            cur = one['block_out']
        assert_close(self, chain['block_out'], cur, 'equal out')

    def test_legacy_api_rejects_nonzero_and_matches_block0(self):
        L = self.engine.lib
        L.mmx_qwen35_block_run.argtypes = [
            c.POINTER(rv.BlockParams), c.POINTER(rv.Inputs),
            c.POINTER(rv.Outputs), c.POINTER(rv.Trace),
            c.c_void_p, c.POINTER(rv.BlockStats)]
        L.mmx_qwen35_block_run.restype = c.c_int
        P = 1
        x = self.inputs[P]
        xb = (c.c_float * len(x))(*x)
        out = (c.c_float * (P * rv.HIDDEN))(*([SENTINEL] * (P * rv.HIDDEN)))
        convo = (c.c_float * rv.CONV_STATE_FLOATS)(*([SENTINEL] * rv.CONV_STATE_FLOATS))
        reco = (c.c_float * rv.REC_STATE_FLOATS)(*([SENTINEL] * rv.REC_STATE_FLOATS))
        inp = rv.Inputs(xb, None, None)
        outp = rv.Outputs(out, convo, reco)
        b = self.engine.budget()
        try:
            for index in (1, 2):
                p = self.params(index, P)
                st = rv.BlockStats()
                rc = L.mmx_qwen35_block_run(c.byref(p), c.byref(inp),
                                            c.byref(outp), None, b, c.byref(st))
                self.assertEqual(rc, MMX_E_INVALID)
                self.assertEqual(st.error, MMX_E_INVALID)
                self.assertEqual(list(out), [SENTINEL] * (P * rv.HIDDEN))
                self.assertEqual(list(convo), [SENTINEL] * rv.CONV_STATE_FLOATS)
                self.assertEqual(list(reco), [SENTINEL] * rv.REC_STATE_FLOATS)
            p0 = self.params(0, P)
            st = rv.BlockStats()
            rc = L.mmx_qwen35_block_run(c.byref(p0), c.byref(inp),
                                        c.byref(outp), None, b, c.byref(st))
            self.assertEqual(rc, 0)
            ref = self.engine.run_block(p0, x)
            assert_close(self, list(out), ref['block_out'], 'legacy block0 out')
            self.assertEqual(self.engine.budget_stats(b).total_current, 0)
        finally:
            L.mmx_budget_destroy(b)

    def test_chain_failure_is_transactional(self):
        P = 1
        x = self.inputs[P]
        with GGUF(REAL_MODEL) as gguf:
            bad_descs = {i: rv.descs_for_block(gguf, i) for i in range(3)}
        # Valid schema, unreadable payload offset in block 1 -> fails after block 0.
        bad_descs[1][0].file_offset = (1 << 40)
        params = [rv.make_params(REAL_MODEL, bad_descs[i], i, P) for i in range(3)]
        res = self.engine.run_chain(params, x)
        self.assertIn(res['rc'], (MMX_E_RANGE, MMX_E_IO))
        self.assertEqual(res['stats'].blocks_completed, 1)
        self.assertEqual(res['block_out'], [SENTINEL] * (P * rv.HIDDEN))
        for i in range(3):
            self.assertEqual(res['conv_out'][i], [SENTINEL] * rv.CONV_STATE_FLOATS)
            self.assertEqual(res['rec_out'][i], [SENTINEL] * rv.REC_STATE_FLOATS)

    def test_chain_cancel_and_budget_are_transactional(self):
        P = 1
        x = self.inputs[P]
        flag = c.c_int32(1)
        flag_ptr = c.pointer(flag)
        params = [self.params(i, P, cancel=flag_ptr) for i in range(3)]
        res = self.engine.run_chain(params, x)
        self.assertEqual(res['rc'], MMX_E_CANCELLED)
        self.assertEqual(res['stats'].blocks_completed, 0)
        self.assertEqual(res['block_out'], [SENTINEL] * (P * rv.HIDDEN))
        for i in range(3):
            self.assertEqual(res['conv_out'][i], [SENTINEL] * rv.CONV_STATE_FLOATS)
            self.assertEqual(res['rec_out'][i], [SENTINEL] * rv.REC_STATE_FLOATS)
        params = [self.params(i, P) for i in range(3)]
        tiny = self.engine.budget(total=1024, limits=[1024] * 9)
        try:
            res = self.engine.run_chain(params, x, budget=tiny)
            self.assertEqual(res['rc'], MMX_E_BUDGET)
            self.assertEqual(res['block_out'], [SENTINEL] * (P * rv.HIDDEN))
            self.assertEqual(self.engine.budget_stats(tiny).total_current, 0)
        finally:
            self.engine.lib.mmx_budget_destroy(tiny)

    def test_invalid_index_and_chain_validation(self):
        P = 1
        x = self.inputs[P]
        # Standalone API rejects block_index 3 and mismatched descriptor.
        for bad in (3, 4, 0xFFFFFFFF):
            p = self.params(0, P)
            p.block_index = bad
            res = self.engine.run_block(p, x)
            self.assertEqual(res['rc'], MMX_E_INVALID)
            self.assertEqual(res['block_out'], [SENTINEL] * (P * rv.HIDDEN))
        params = [self.params(i, P) for i in range(3)]
        params[1].block_index = 2
        res = self.engine.run_chain(params, x)
        self.assertEqual(res['rc'], MMX_E_INVALID)
        self.assertEqual(res['block_out'], [SENTINEL] * (P * rv.HIDDEN))


if __name__ == '__main__':
    unittest.main(verbosity=2)
