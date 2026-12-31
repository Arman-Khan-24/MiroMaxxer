#!/usr/bin/env python3
"""MicroMaxxer v0.6 Stage 2 tests: all 18 recurrent blocks (0,1,2 with Q4_1
ffn_down; 4..22 with Q4_0 ffn_down) vs the independent double-precision
oracle. Covers operator traces, state continuity, validation, scalar parity,
and transactional failure behavior."""
import ctypes as c
import os
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    CONV_STATE_FLOATS, HIDDEN, MMX_E_BUDGET, MMX_E_INVALID, MMX_E_IO,
    MMX_OK, REAL_MODEL, REC_STATE_FLOATS, RECURRENT_BLOCKS, SENTINEL,
    V06Harness, assert_close, assert_constant, parse_paths, random_f32,
    sentinel_f32,
)
import recurrent_v05 as rv  # noqa: E402

ATOL, RTOL = 3e-5, 1e-3
PATHS = parse_paths()


class RecurrentFullV06Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = V06Harness(*PATHS)
        cls.h.load_descs()
        rng = random.Random(606)
        cls.xs = {P: random_f32(rng, P * HIDDEN, -1.0, 1.0)
                  for P in (1, 2, 4)}
        cls.conv0 = random_f32(rng, CONV_STATE_FLOATS, -0.05, 0.05)
        cls.rec0 = random_f32(rng, REC_STATE_FLOATS, -0.01, 0.01)

    def check_block(self, block, P, conv_in, rec_in, trace=False):
        budget = self.h.budget()
        try:
            res = self.h.run_recurrent_layer(
                budget, block, P, self.xs[P], conv_in=conv_in, rec_in=rec_in,
                trace=trace)
            self.assertEqual(res['rc'], MMX_OK, res['stats'].error)
            self.assertEqual(res['stats'].error, 0)
            self.assertEqual(res['stats'].n_positions, P)
            self.assertEqual(res['stats'].workers, 1)
            ref = self.h.run_oracle_recurrent(block, P, self.xs[P],
                                              conv_in, rec_in, trace=trace)
            self.assertEqual(ref['rc'], 0)
            assert_close(self, res['block_out'], ref['block_out'],
                         f'blk{block} P={P} out', ATOL, RTOL)
            assert_close(self, res['conv_out'], ref['conv_out'],
                         f'blk{block} P={P} conv', ATOL, RTOL)
            assert_close(self, res['rec_out'], ref['rec_out'],
                         f'blk{block} P={P} rec', ATOL, RTOL)
            if trace:
                for name in rv.TRACE_FIELDS:
                    assert_close(self, res['trace'][name], ref['trace'][name],
                                 f'blk{block} P={P} {name}', ATOL, RTOL)
            st = res['stats']
            self.assertEqual(st.runtime_budget_rejected, 0)
            self.assertGreater(st.weight_bytes_read, 0)
            self.assertEqual(st.matvec_calls, 8)
            self.assertEqual(len(res['block_out']), P * HIDDEN)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
            return res
        finally:
            self.h.budget_destroy(budget)

    def test_all_18_recurrent_blocks_decode_vs_oracle(self):
        for block in RECURRENT_BLOCKS:
            with self.subTest(block=block):
                self.check_block(block, 1, self.conv0, self.rec0)

    def test_all_18_recurrent_blocks_prefill_vs_oracle(self):
        for block in RECURRENT_BLOCKS:
            with self.subTest(block=block):
                self.check_block(block, 2, self.conv0, self.rec0)

    def test_zero_state_and_q4_1_blocks_0_1_2_vs_oracle(self):
        for block in (0, 1, 2):
            with self.subTest(block=block, case='zero'):
                self.check_block(block, 1, None, None)
            with self.subTest(block=block, case='P4'):
                self.check_block(block, 4, self.conv0, self.rec0)

    def test_operator_trace_parity(self):
        for block in (0, 22):
            with self.subTest(block=block):
                self.check_block(block, 2, self.conv0, self.rec0, trace=True)

    def test_recurrent_state_continuity_exactly_once_update(self):
        for block in (0, 6):
            with self.subTest(block=block):
                budget = self.h.budget()
                try:
                    r2 = self.h.run_recurrent_layer(
                        budget, block, 2, self.xs[2],
                        conv_in=self.conv0, rec_in=self.rec0)
                    self.assertEqual(r2['rc'], 0)
                    first = self.h.run_recurrent_layer(
                        budget, block, 1, self.xs[2][:HIDDEN],
                        conv_in=self.conv0, rec_in=self.rec0)
                    self.assertEqual(first['rc'], 0)
                    second = self.h.run_recurrent_layer(
                        budget, block, 1, self.xs[2][HIDDEN:],
                        conv_in=first['conv_out'], rec_in=first['rec_out'])
                    self.assertEqual(second['rc'], 0)
                    assert_close(self, first['block_out'],
                                 r2['block_out'][:HIDDEN],
                                 f'blk{block} continuity out0', ATOL, RTOL)
                    assert_close(self, second['block_out'],
                                 r2['block_out'][HIDDEN:],
                                 f'blk{block} continuity out1', ATOL, RTOL)
                    assert_close(self, second['conv_out'], r2['conv_out'],
                                 f'blk{block} continuity conv', ATOL, RTOL)
                    assert_close(self, second['rec_out'], r2['rec_out'],
                                 f'blk{block} continuity rec', ATOL, RTOL)
                finally:
                    self.h.budget_destroy(budget)

    def test_validation_rejects_wrong_ffn_format_and_bad_params(self):
        budget = self.h.budget()
        try:
            # Block 4..22 require Q4_0 ffn_down; give block 0 that descriptor.
            wrong = self.h.rec_descs[4]
            params = rv.BlockParams(
                os.fsencode(str(REAL_MODEL)), wrong, 0, 1, 1 << 20, 2, 1,
                1e-6, None)
            P = 1
            x = self.xs[1]
            out = sentinel_f32(P * HIDDEN)
            conv = sentinel_f32(CONV_STATE_FLOATS)
            rec = sentinel_f32(REC_STATE_FLOATS)
            inp = rv.Inputs(c.cast(x, c.POINTER(c.c_float)), None, None)
            outp = rv.Outputs(out, conv, rec)
            st = rv.BlockStats()
            rc = self.h.lib.mmx_qwen35_recurrent_v06_run(
                c.byref(params), c.byref(inp), c.byref(outp), None,
                budget, c.byref(st))
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertEqual(st.error, MMX_E_INVALID)
            assert_constant(self, out, SENTINEL, 'bad ffn out')
            assert_constant(self, conv, SENTINEL, 'bad ffn conv')
            assert_constant(self, rec, SENTINEL, 'bad ffn rec')

            # Attention block index rejected on recurrent entry point.
            bad_idx = rv.BlockParams(
                os.fsencode(str(REAL_MODEL)), self.h.rec_descs[4], 3, 1,
                1 << 20, 2, 1, 1e-6, None)
            rc = self.h.lib.mmx_qwen35_recurrent_v06_run(
                c.byref(bad_idx), c.byref(inp), c.byref(outp), None,
                budget, c.byref(st))
            self.assertEqual(rc, MMX_E_INVALID)

            # n_positions bounds.
            for badP in (0, 17):
                p = rv.BlockParams(
                    os.fsencode(str(REAL_MODEL)), self.h.rec_descs[4], 4,
                    badP, 1 << 20, 2, 1, 1e-6, None)
                rc = self.h.lib.mmx_qwen35_recurrent_v06_run(
                    c.byref(p), c.byref(inp), c.byref(outp), None,
                    budget, c.byref(st))
                self.assertEqual(rc, MMX_E_INVALID)

            # Bad FFN tensor type on Q4_0 block: patch descriptor to Q4_1.
            bad4 = self.h.rec_descs[4]
            bad = (rv.TensorDesc * 14)(*list(bad4))
            bad[13].type = 3
            bad[13].bytes = 7 * 864 * 20 * 2
            p = rv.BlockParams(os.fsencode(str(REAL_MODEL)), bad, 4, 1,
                               1 << 20, 2, 1, 1e-6, None)
            rc = self.h.lib.mmx_qwen35_recurrent_v06_run(
                c.byref(p), c.byref(inp), c.byref(outp), None,
                budget, c.byref(st))
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)

    def test_forced_scalar_parity(self):
        budget = self.h.budget()
        try:
            block, P = 4, 1
            base = self.h.run_recurrent_layer(
                budget, block, P, self.xs[P], conv_in=self.conv0,
                rec_in=self.rec0)
            self.assertEqual(base['rc'], 0)
            prev = os.environ.get('MMX_FORCE_SCALAR')
            os.environ['MMX_FORCE_SCALAR'] = '1'
            try:
                scalar = self.h.run_recurrent_layer(
                    budget, block, P, self.xs[P], conv_in=self.conv0,
                    rec_in=self.rec0)
            finally:
                if prev is None:
                    os.environ.pop('MMX_FORCE_SCALAR', None)
                else:
                    os.environ['MMX_FORCE_SCALAR'] = prev
            self.assertEqual(scalar['rc'], 0)
            assert_close(self, scalar['block_out'], base['block_out'],
                         'forced scalar out', 1e-6, 1e-5)
            assert_close(self, scalar['conv_out'], base['conv_out'],
                         'forced scalar conv', 1e-6, 1e-5)
        finally:
            self.h.budget_destroy(budget)

    def test_failure_is_transactional_and_retry_matches(self):
        block, P = 5, 1
        budget = self.h.budget()
        try:
            self.h.lib.mmx_fault_reset()
            self.h.lib.mmx_fault_set_io(3, 1, 0)
            failed = self.h.run_recurrent_layer(
                budget, block, P, self.xs[P], conv_in=self.conv0,
                rec_in=self.rec0)
            self.h.lib.mmx_fault_reset()
            self.assertEqual(failed['rc'], MMX_E_IO)
            self.assertEqual(failed['stats'].error, MMX_E_IO)
            assert_constant(self, failed['block_out'], SENTINEL, 'failed out')
            assert_constant(self, failed['conv_out'], SENTINEL, 'failed conv')
            assert_constant(self, failed['rec_out'], SENTINEL, 'failed rec')
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)

            retry = self.h.run_recurrent_layer(
                budget, block, P, self.xs[P], conv_in=self.conv0,
                rec_in=self.rec0)
            self.assertEqual(retry['rc'], 0)
            ref = self.h.run_oracle_recurrent(block, P, self.xs[P],
                                              self.conv0, self.rec0)
            assert_close(self, retry['block_out'], ref['block_out'],
                         'retry out', ATOL, RTOL)
        finally:
            self.h.lib.mmx_fault_reset()
            self.h.budget_destroy(budget)

        tiny = self.h.budget(total=1024, limits=[128] * 9)
        try:
            rejected = self.h.run_recurrent_layer(
                tiny, block, P, self.xs[P], conv_in=self.conv0,
                rec_in=self.rec0)
            self.assertEqual(rejected['rc'], MMX_E_BUDGET)
            assert_constant(self, rejected['block_out'], SENTINEL,
                            'rejected out')
            self.assertEqual(self.h.budget_stats(tiny).total_current, 0)
            self.assertGreater(self.h.budget_stats(tiny).rejected_reservations, 0)
        finally:
            self.h.budget_destroy(tiny)


if __name__ == '__main__':
    unittest.main(verbosity=2)
