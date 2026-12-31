#!/usr/bin/env python3
"""MicroMaxxer v0.6 Stage 2 tests: all 6 full-attention blocks (3,7,11,15,19,23)
vs the independent double-precision oracle. Covers decode, causal multi-position
prefill, cached context with absolute RoPE positions, KV prefix immutability,
append-only alias vs distinct copy, trace parity, scalar parity, and
transactional failure/cancel behavior."""
import ctypes as c
import os
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    ATTENTION_BLOCKS, F32P, HIDDEN, KV_WIDTH, MMX_E_BUDGET, MMX_E_CANCELLED,
    MMX_E_INVALID, MMX_E_IO, MMX_OK, REAL_MODEL, SENTINEL, V06Harness,
    assert_close, assert_constant, parse_paths, random_f32,
)
import attention_v05 as av  # noqa: E402

ATOL, RTOL = 3e-5, 1e-3


PATHS = parse_paths()

class AttentionFullV06Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = V06Harness(*PATHS)
        cls.h.load_descs()
        rng = random.Random(706)
        cls.xs = {P: [rng.uniform(-1.0, 1.0) for _ in range(P * HIDDEN)]
                  for P in (1, 2, 4)}
        cls.kv_k = {b: random_f32(rng, 2 * KV_WIDTH, -0.5, 0.5)
                    for b in ATTENTION_BLOCKS}
        cls.kv_v = {b: random_f32(rng, 2 * KV_WIDTH, -0.5, 0.5)
                    for b in ATTENTION_BLOCKS}

    def check_block(self, block, P, past=0, k_in=None, v_in=None, trace=False):
        budget = self.h.budget()
        try:
            res = self.h.run_attention_layer(
                budget, block, P, self.xs[P], past=past, k_in=k_in, v_in=v_in,
                trace=trace)
            self.assertEqual(res['rc'], MMX_OK, res['stats'].error)
            self.assertEqual(res['stats'].error, 0)
            self.assertEqual(res['stats'].n_positions, P)
            self.assertEqual(res['length'], past + P)
            ref = self.h.run_oracle_attention(block, P, self.xs[P], past=past,
                                              k_in=k_in, v_in=v_in, trace=trace)
            self.assertEqual(ref['rc'], 0)
            assert_close(self, res['block_out'], ref['block_out'],
                         f'blk{block} P={P} past={past} out', ATOL, RTOL)
            assert_close(self, res['k_cache'], ref['k_cache'],
                         f'blk{block} P={P} past={past} k', ATOL, RTOL)
            assert_close(self, res['v_cache'], ref['v_cache'],
                         f'blk{block} P={P} past={past} v', ATOL, RTOL)
            if trace:
                for name in av.TRACE_FIELDS:
                    assert_close(self, res['trace'][name], ref['trace'][name],
                                 f'blk{block} P={P} past={past} {name}',
                                 ATOL, RTOL)
            self.assertEqual(res['stats'].matvec_calls, 7)
            self.assertGreater(res['stats'].weight_bytes_read, 0)
            self.assertEqual(res['stats'].runtime_budget_rejected, 0)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
            return res
        finally:
            self.h.budget_destroy(budget)

    def test_all_6_attention_blocks_decode_zero_prefix(self):
        for block in ATTENTION_BLOCKS:
            with self.subTest(block=block):
                self.check_block(block, 1)

    def test_all_6_attention_blocks_prefill_p2_p4(self):
        for block in ATTENTION_BLOCKS:
            for P in (2, 4):
                with self.subTest(block=block, P=P):
                    self.check_block(block, P)

    def test_cached_context_absolute_positions(self):
        for block in (3, 7, 23):
            for P in (1, 2, 4):
                with self.subTest(block=block, P=P):
                    self.check_block(block, P, past=2,
                                     k_in=self.kv_k[block],
                                     v_in=self.kv_v[block])

    def test_trace_parity(self):
        for block in (3, 23):
            with self.subTest(block=block):
                self.check_block(block, 2, past=2, k_in=self.kv_k[block],
                                 v_in=self.kv_v[block], trace=True)

    def test_kv_prefix_immutable_alias_append_only_and_tail_untouched(self):
        block = 3
        P, past, cap = 2, 2, 6
        budget = self.h.budget()
        try:
            res = self.h.run_attention_layer(
                budget, block, P, self.xs[P], past=past,
                k_in=self.kv_k[block], v_in=self.kv_v[block], cap=cap,
                alias=True)
            self.assertEqual(res['rc'], MMX_OK, res['stats'].error)
            prefix = past * KV_WIDTH
            tail = (past + P) * KV_WIDTH
            # Committed prefix is bit-identical to its input.
            self.assertEqual(res['k_full'][:prefix],
                             list(self.kv_k[block][:prefix]))
            self.assertEqual(res['v_full'][:prefix],
                             list(self.kv_v[block][:prefix]))
            # Appended rows match oracle.
            ref = self.h.run_oracle_attention(block, P, self.xs[P], past=past,
                                              k_in=self.kv_k[block],
                                              v_in=self.kv_v[block])
            assert_close(self, res['k_cache'][prefix:tail],
                         ref['k_cache'][prefix:tail], 'alias append k', ATOL, RTOL)
            assert_close(self, res['v_cache'][prefix:tail],
                         ref['v_cache'][prefix:tail], 'alias append v', ATOL, RTOL)
            # Tail beyond valid prefix is never written.
            self.assertEqual(res['k_full'][tail:], [SENTINEL] * (cap * KV_WIDTH - tail))
            self.assertEqual(res['v_full'][tail:], [SENTINEL] * (cap * KV_WIDTH - tail))
        finally:
            self.h.budget_destroy(budget)

    def test_distinct_output_copy_writes_full_valid_prefix(self):
        block = 7
        P, past, cap = 2, 2, 5
        budget = self.h.budget()
        try:
            res = self.h.run_attention_layer(
                budget, block, P, self.xs[P], past=past,
                k_in=self.kv_k[block], v_in=self.kv_v[block], cap=cap,
                alias=False)
            self.assertEqual(res['rc'], MMX_OK, res['stats'].error)
            ref = self.h.run_oracle_attention(block, P, self.xs[P], past=past,
                                              k_in=self.kv_k[block],
                                              v_in=self.kv_v[block])
            assert_close(self, res['k_cache'], ref['k_cache'],
                         'distinct full k', ATOL, RTOL)
            assert_close(self, res['v_cache'], ref['v_cache'],
                         'distinct full v', ATOL, RTOL)
            tail = (past + P) * KV_WIDTH
            self.assertEqual(res['k_full'][tail:], [SENTINEL] * (cap * KV_WIDTH - tail))
            self.assertEqual(res['v_full'][tail:], [SENTINEL] * (cap * KV_WIDTH - tail))
        finally:
            self.h.budget_destroy(budget)

    def test_validation_rejects_bad_params(self):
        budget = self.h.budget()
        try:
            # Non-attention block index on attention entry point.
            pbad = av.AttentionParams(
                os.fsencode(str(REAL_MODEL)), self.h.attn_descs[3], 4, 1,
                1 << 20, 2, 1, 1e-6, 1e7, 64, 4, 0, None)
            xbad = (c.c_float * HIDDEN)()
            kbad = (c.c_float * (4 * KV_WIDTH))()
            vbad = (c.c_float * (4 * KV_WIDTH))()
            obad = (c.c_float * HIDDEN)()
            lnbad = c.c_uint64(0)
            inp_bad = av.AttentionInputs(xbad, None, None)
            outp_bad = av.AttentionOutputs(obad, kbad, vbad, c.pointer(lnbad))
            st_bad = av.BlockStats()
            rc_bad = self.h.lib.mmx_qwen35_attention_v06_run(
                c.byref(pbad), c.byref(inp_bad), c.byref(outp_bad), None,
                budget, c.byref(st_bad))
            self.assertEqual(rc_bad, MMX_E_INVALID)
            assert_constant(self, obad, 0.0, 'bad attn out untouched')

            # P out of range.
            for badP in (0, 17):
                p = av.AttentionParams(
                    os.fsencode(str(REAL_MODEL)), self.h.attn_descs[3], 3,
                    badP, 1 << 20, 2, 1, 1e-6, 1e7, 64, 32, 0, None)
                xb = (c.c_float * max(1, badP * HIDDEN))()
                kb = (c.c_float * (32 * KV_WIDTH))()
                vb = (c.c_float * (32 * KV_WIDTH))()
                ob = (c.c_float * max(1, badP * HIDDEN))()
                ln = c.c_uint64(0)
                inp = av.AttentionInputs(xb, None, None)
                outp = av.AttentionOutputs(ob, kb, vb, c.pointer(ln))
                st = av.BlockStats()
                rc = self.h.lib.mmx_qwen35_attention_v06_run(
                    c.byref(p), c.byref(inp), c.byref(outp), None, budget,
                    c.byref(st))
                self.assertEqual(rc, MMX_E_INVALID)

            # past + P > capacity.
            p = av.AttentionParams(
                os.fsencode(str(REAL_MODEL)), self.h.attn_descs[3], 3, 4,
                1 << 20, 2, 1, 1e-6, 1e7, 64, 4, 2, None)
            xb = (c.c_float * (4 * HIDDEN))()
            kb = (c.c_float * (4 * KV_WIDTH))()
            vb = (c.c_float * (4 * KV_WIDTH))()
            ob = (c.c_float * (4 * HIDDEN))()
            ln = c.c_uint64(0)
            inp = av.AttentionInputs(xb, kb, vb)
            outp = av.AttentionOutputs(ob, kb, vb, c.pointer(ln))
            st = av.BlockStats()
            rc = self.h.lib.mmx_qwen35_attention_v06_run(
                c.byref(p), c.byref(inp), c.byref(outp), None, budget,
                c.byref(st))
            self.assertEqual(rc, MMX_E_INVALID)

            # Missing input prefix when past_length > 0.
            p = av.AttentionParams(
                os.fsencode(str(REAL_MODEL)), self.h.attn_descs[3], 3, 1,
                1 << 20, 2, 1, 1e-6, 1e7, 64, 4, 2, None)
            xb = (c.c_float * HIDDEN)()
            kb = (c.c_float * (4 * KV_WIDTH))()
            vb = (c.c_float * (4 * KV_WIDTH))()
            ob = (c.c_float * HIDDEN)()
            inp = av.AttentionInputs(xb, None, None)
            outp = av.AttentionOutputs(ob, kb, vb, c.pointer(ln))
            rc = self.h.lib.mmx_qwen35_attention_v06_run(
                c.byref(p), c.byref(inp), c.byref(outp), None, budget,
                c.byref(st))
            self.assertEqual(rc, MMX_E_INVALID)

            # Wrong rope dimensions constant.
            p = av.AttentionParams(
                os.fsencode(str(REAL_MODEL)), self.h.attn_descs[3], 3, 1,
                1 << 20, 2, 1, 1e-6, 1e7, 32, 4, 0, None)
            p.cache_capacity, p.past_length = 4, 0
            xb = (c.c_float * HIDDEN)()
            ob = (c.c_float * HIDDEN)()
            inp = av.AttentionInputs(xb, None, None)
            outp = av.AttentionOutputs(ob, kb, vb, c.pointer(ln))
            rc = self.h.lib.mmx_qwen35_attention_v06_run(
                c.byref(p), c.byref(inp), c.byref(outp), None, budget,
                c.byref(st))
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)

    def test_forced_scalar_parity(self):
        budget = self.h.budget()
        try:
            block, P, past = 11, 2, 2
            base = self.h.run_attention_layer(
                budget, block, P, self.xs[P], past=past,
                k_in=self.kv_k[block], v_in=self.kv_v[block])
            self.assertEqual(base['rc'], 0)
            prev = os.environ.get('MMX_FORCE_SCALAR')
            os.environ['MMX_FORCE_SCALAR'] = '1'
            try:
                scalar = self.h.run_attention_layer(
                    budget, block, P, self.xs[P], past=past,
                    k_in=self.kv_k[block], v_in=self.kv_v[block])
            finally:
                if prev is None:
                    os.environ.pop('MMX_FORCE_SCALAR', None)
                else:
                    os.environ['MMX_FORCE_SCALAR'] = prev
            self.assertEqual(scalar['rc'], 0)
            assert_close(self, scalar['block_out'], base['block_out'],
                         'scalar attn out', 1e-6, 1e-5)
            assert_close(self, scalar['k_cache'], base['k_cache'],
                         'scalar attn k', 1e-6, 1e-5)
        finally:
            self.h.budget_destroy(budget)

    def test_cancel_and_failure_leave_outputs_untouched(self):
        block, P, past, cap = 19, 2, 2, 4
        budget = self.h.budget()
        try:
            # Pre-cancelled call.
            cancel = c.c_int32(1)
            self.h.lib.mmx_qwen35_attention_v06_run.restype = c.c_int
            params = av.AttentionParams(
                os.fsencode(str(REAL_MODEL)), self.h.attn_descs[block], block,
                P, 1 << 20, 2, 1, 1e-6, 1e7, 64, cap, past,
                c.cast(c.pointer(cancel), c.POINTER(c.c_int32)))
            xb = (c.c_float * (P * HIDDEN))(*self.xs[P])
            kin = (c.c_float * (past * KV_WIDTH))(*self.kv_k[block])
            vin = (c.c_float * (past * KV_WIDTH))(*self.kv_v[block])
            kout = (c.c_float * (cap * KV_WIDTH))(
                *([SENTINEL] * (cap * KV_WIDTH)))
            vout = (c.c_float * (cap * KV_WIDTH))(
                *([SENTINEL] * (cap * KV_WIDTH)))
            ob = (c.c_float * (P * HIDDEN))(*([SENTINEL] * (P * HIDDEN)))
            ln = c.c_uint64(0xDEADBEEF)
            inp = av.AttentionInputs(xb, kin, vin)
            outp = av.AttentionOutputs(ob, kout, vout, c.pointer(ln))
            st = av.BlockStats()
            rc = self.h.lib.mmx_qwen35_attention_v06_run(
                c.byref(params), c.byref(inp), c.byref(outp), None, budget,
                c.byref(st))
            self.assertEqual(rc, MMX_E_CANCELLED)
            assert_constant(self, ob, SENTINEL, 'cancel attn out')
            assert_constant(self, kout, SENTINEL, 'cancel attn k')
            assert_constant(self, vout, SENTINEL, 'cancel attn v')
            self.assertEqual(ln.value, 0xDEADBEEF)
            cancel.value = 0

            # Injected IO failure mid-run.
            self.h.lib.mmx_fault_reset()
            self.h.lib.mmx_fault_set_io(3, 1, 0)
            p2 = av.AttentionParams(
                os.fsencode(str(REAL_MODEL)), self.h.attn_descs[block], block,
                P, 1 << 20, 2, 1, 1e-6, 1e7, 64, cap, past, None)
            rc = self.h.lib.mmx_qwen35_attention_v06_run(
                c.byref(p2), c.byref(inp), c.byref(outp), None, budget,
                c.byref(st))
            self.h.lib.mmx_fault_reset()
            self.assertEqual(rc, MMX_E_IO)
            assert_constant(self, ob, SENTINEL, 'cancel attn out')
            assert_constant(self, kout, SENTINEL, 'cancel attn k')
            self.assertEqual(ln.value, 0xDEADBEEF)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)

            # Retry matches clean oracle.
            rc = self.h.lib.mmx_qwen35_attention_v06_run(
                c.byref(p2), c.byref(inp), c.byref(outp), None, budget,
                c.byref(st))
            self.assertEqual(rc, MMX_OK)
            ref = self.h.run_oracle_attention(block, P, self.xs[P], past=past,
                                              k_in=self.kv_k[block],
                                              v_in=self.kv_v[block])
            assert_close(self, list(ob), ref['block_out'], 'retry attn out',
                         ATOL, RTOL)
        finally:
            self.h.lib.mmx_fault_reset()
            self.h.budget_destroy(budget)

        tiny = self.h.budget(total=1024, limits=[128] * 9)
        try:
            rej = self.h.run_attention_layer(
                tiny, block, P, self.xs[P], past=past,
                k_in=self.kv_k[block], v_in=self.kv_v[block])
            self.assertEqual(rej['rc'], MMX_E_BUDGET)
            assert_constant(self, rej['block_out'], SENTINEL, 'rej attn out')
            self.assertEqual(self.h.budget_stats(tiny).total_current, 0)
            self.assertGreater(self.h.budget_stats(tiny).rejected_reservations, 0)
        finally:
            self.h.budget_destroy(tiny)


if __name__ == '__main__':
    unittest.main(verbosity=2)
