#!/usr/bin/env python3
"""MicroMaxxer v0.5 Agent B tests: fixed Qwen3.5 2B block 3 + KV cache.

Every intermediate, cache prefix and final output is contrasted with the
independent double-precision test-only oracle. Tensor descriptors are read by
name from blk.3.* in the local read-only model.
"""
import ctypes as c
import math
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from mmx_gguf import GGUF  # noqa: E402
import attention_v05 as av  # noqa: E402

LIB_PATH = sys.argv.pop(1) if len(sys.argv) > 1 else str(ROOT / 'build-v05/libmmx-tensor.so')
ORACLE_PATH = sys.argv.pop(1) if len(sys.argv) > 1 else str(ROOT / 'build-v05/libmmx-oracle-attention-v05.so')
REAL_MODEL = Path('/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf')

MMX_OK = 0
MMX_E_INVALID, MMX_E_RANGE, MMX_E_BUDGET, MMX_E_IO = -1, -2, -3, -4
MMX_E_EOF, MMX_E_CANCELLED, MMX_E_UNSUPPORTED, MMX_E_SHORT = -5, -6, -9, -10
SENTINEL = 12345.0
BAD_LENGTH = 0xDEADBEEF
ATOL, RTOL = 3e-5, 1e-3


def raw_floats(seq):
    return bytes((c.c_float * len(seq))(*seq))


def assert_close(test, actual, expected, label, atol=ATOL, rtol=RTOL):
    test.assertEqual(len(actual), len(expected), label)
    worst = 0.0
    for i, (a, b) in enumerate(zip(actual, expected)):
        if math.isnan(a) or math.isnan(b):
            test.fail(f'{label}[{i}] NaN got={a!r} ref={b!r}')
        if math.isinf(a) or math.isinf(b):
            test.assertEqual(a, b, f'{label}[{i}] inf mismatch got={a!r} ref={b!r}')
            continue
        d = abs(a - b)
        worst = max(worst, d)
        thr = atol + rtol * abs(b)
        if d > thr:
            test.fail(f'{label}[{i}]: got={a!r} ref={b!r} abs={d:.3e} thr={thr:.3e}')
    return worst


class AttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = av.AttentionEngine(LIB_PATH, ORACLE_PATH)
        with GGUF(REAL_MODEL) as gguf:
            cls.descs = av.descs_for_block3(gguf)
        rng = random.Random(905)
        cls.xs = {P: [rng.uniform(-1.0, 1.0) for _ in range(P * av.H)]
                  for P in (1, 2, 3, 4)}
        cls.ks = {past: [rng.uniform(-1.0, 1.0) for _ in range(past * av.KV)]
                  for past in (0, 1, 2)}
        cls.vs = {past: [rng.uniform(-1.0, 1.0) for _ in range(past * av.KV)]
                  for past in (0, 1, 2)}

    def params(self, P, past, cap=None, **kw):
        return av.make_params(REAL_MODEL, self.descs, P, past,
                              cache_capacity=cap, **kw)

    def test_positions_and_past_vs_oracle_all_trace(self):
        worst = 0.0
        for P, past in ((1, 0), (2, 0), (4, 0), (1, 1), (2, 1), (2, 2)):
            with self.subTest(P=P, past=past):
                p = self.params(P, past)
                k_in = self.ks[past] if past else None
                v_in = self.vs[past] if past else None
                res = self.engine.run(p, self.xs[P], k_in, v_in, trace=True)
                ref = self.engine.run_oracle(p, self.xs[P], k_in, v_in)
                self.assertEqual(res['rc'], 0)
                self.assertEqual(ref['rc'], 0)
                self.assertEqual(res['length'], past + P)
                N = past + P
                for name in av.TRACE_FIELDS:
                    worst = max(worst, assert_close(
                        self, res['trace'][name], ref['trace'][name],
                        f'P={P} past={past} {name}'))
                assert_close(self, res['k_cache'][:N * av.KV],
                             ref['k_cache'], f'P={P} past={past} K')
                assert_close(self, res['v_cache'][:N * av.KV],
                             ref['v_cache'], f'P={P} past={past} V')
                st = res['stats']
                self.assertEqual(st.error, 0)
                self.assertEqual(st.n_positions, P)
                self.assertEqual(st.matvec_calls, 7)
                self.assertEqual(st.caller_owned_input_bytes, P * av.H * 4)
                self.assertEqual(st.caller_owned_output_bytes, P * av.H * 4)
                self.assertEqual(st.caller_owned_initial_state_bytes, past * av.KV * 8)
                self.assertEqual(st.caller_owned_final_state_bytes,
                                 p.cache_capacity * av.KV * 8 + 8)
                self.assertEqual(st.runtime_owned_state_bytes, N * av.KV * 8)
                self.assertGreater(st.runtime_owned_activation_bytes, 0)
                self.assertGreater(st.runtime_total_peak_bytes,
                                   st.runtime_owned_activation_bytes +
                                   st.runtime_owned_state_bytes)
                self.assertEqual(st.runtime_budget_rejected, 0)
        print(f'  oracle comparison: max_abs={worst:.3e}', flush=True)

    def test_multiposition_sequential_cache_equals_full_run(self):
        # Step 1 computes position 0, step 2 appends positions 1..2 from cache.
        cap = 3
        p1 = self.params(1, 0, cap=cap)
        r1 = self.engine.run(p1, self.xs[1][:av.H])
        self.assertEqual(r1['rc'], 0)
        self.assertEqual(r1['length'], 1)
        p2 = self.params(2, 1, cap=cap)
        r2 = self.engine.run(p2, self.xs[2], r1['k_cache'][:av.KV],
                             r1['v_cache'][:av.KV], trace=True)
        self.assertEqual(r2['rc'], 0)
        self.assertEqual(r2['length'], 3)
        # Independent full 3-position oracle with past=0.
        pf = self.params(3, 0, cap=cap)
        xfull = self.xs[1] + self.xs[2]
        ref = self.engine.run_oracle(pf, xfull)
        self.assertEqual(ref['rc'], 0)
        assert_close(self, r2['k_cache'], ref['k_cache'], 'sequential K cache')
        assert_close(self, r2['v_cache'], ref['v_cache'], 'sequential V cache')
        for name in ('q_gate', 'q', 'gate', 'k', 'v', 'q_norm', 'k_norm',
                     'q_rope', 'k_rope', 'scores', 'probabilities',
                     'attn_context', 'gate_sigmoid', 'attn_gated', 'attn_out',
                     'residual1', 'post_norm', 'ffn_gate', 'ffn_up', 'ffn_act',
                     'ffn_down', 'block_out'):
            width = 8 * 3 if name in ('scores', 'probabilities') else av.TRACE_WIDTH[name]
            # ref layout is [3, width]; r2 layout is [2, width] for positions 1,2.
            want = ref['trace'][name][width:]
            assert_close(self, r2['trace'][name], want, f'sequential {name}')
        assert_close(self, r2['block_out'], ref['trace']['block_out'][av.H:],
                     'sequential block_out')
        # Second step must be reproducible from identical cache inputs.
        r2b = self.engine.run(p2, self.xs[2], r1['k_cache'][:av.KV],
                              r1['v_cache'][:av.KV])
        self.assertEqual(raw_floats(r2['block_out']), raw_floats(r2b['block_out']))
        self.assertEqual(raw_floats(r2['k_cache']), raw_floats(r2b['k_cache']))

    def test_cache_capacity_tail_untouched(self):
        P, past, cap = 2, 1, 5
        p = self.params(P, past, cap=cap)
        res = self.engine.run(p, self.xs[P], self.ks[past], self.vs[past])
        self.assertEqual(res['rc'], 0)
        self.assertEqual(res['length'], 3)
        tail = [SENTINEL] * ((cap - 3) * av.KV)
        self.assertEqual(res['k_cache'][3 * av.KV:], tail)
        self.assertEqual(res['v_cache'][3 * av.KV:], tail)

    def test_inplace_cache_and_all_alias(self):
        P, past, cap = 1, 1, 2
        p = self.params(P, past, cap=cap)
        ref = self.engine.run_oracle(p, self.xs[P], self.ks[past], self.vs[past])
        res = self.engine.run(p, self.xs[P], self.ks[past], self.vs[past],
                              alias='all', trace=True)
        self.assertEqual(res['rc'], 0)
        assert_close(self, res['block_out'], ref['trace']['block_out'],
                     'alias all block_out')
        assert_close(self, res['k_cache'], ref['k_cache'], 'alias inplace K')
        assert_close(self, res['v_cache'], ref['v_cache'], 'alias inplace V')
        # trace.block_out may alias out.block_out (header contract).
        p2 = self.params(P, past, cap=cap)
        res2 = self.engine.run(p2, self.xs[P], self.ks[past], self.vs[past])
        self.assertEqual(res2['rc'], 0)
        self.assertEqual(raw_floats(res2['block_out']), raw_floats(res['block_out']))

    def test_trace_block_out_may_alias_output(self):
        P, past = 2, 0
        p = self.params(P, past)
        # Regular run with trace to obtain expected; then run with trace.block_out
        # pointing at out.block_out through a direct ctypes call.
        base = self.engine.run(p, self.xs[P], trace=True)
        self.assertEqual(base['rc'], 0)
        L = self.engine.lib
        xb = (c.c_float * (P * av.H))(*self.xs[P])
        outb = (c.c_float * (P * av.H))()
        kout = (c.c_float * (av.KV * P))()
        vout = (c.c_float * (av.KV * P))()
        length = c.c_uint64(0)
        tr = av.AttentionTrace()
        tr.block_out = c.cast(outb, c.POINTER(c.c_float))
        inp = av.AttentionInputs(xb, None, None)
        outp = av.AttentionOutputs(outb, kout, vout, c.pointer(length))
        b = self.engine.budget()
        st = av.BlockStats()
        try:
            rc = L.mmx_qwen35_attention_run(
                c.byref(p), c.byref(inp), c.byref(outp), c.byref(tr), b, c.byref(st))
        finally:
            L.mmx_budget_destroy(b)
        self.assertEqual(rc, 0)
        assert_close(self, list(outb), base['block_out'], 'trace alias block_out')

    def test_rejections_leave_outputs_untouched(self):
        P, past = 1, 1
        cases = []
        p = self.params(P, past, block_index=4)
        cases.append((p, MMX_E_INVALID))
        p = self.params(P, past, block_index=0)
        cases.append((p, MMX_E_INVALID))
        p = self.params(P, past, cap=1)
        cases.append((p, MMX_E_INVALID))
        p = self.params(P, past, rope_dimensions=128)
        cases.append((p, MMX_E_INVALID))
        p = self.params(P, past, rms_eps=1e-5)
        cases.append((p, MMX_E_INVALID))
        p = self.params(P, past, rope_freq_base=1e6)
        cases.append((p, MMX_E_INVALID))
        p = av.make_params(REAL_MODEL, self.descs, 0, past)
        cases.append((p, MMX_E_INVALID))
        p = self.params(P, past)
        p.tensors[1].ne0 = 1024
        cases.append((p, MMX_E_INVALID))
        p = self.params(P, past)
        p.tensors[1].type = 3
        cases.append((p, MMX_E_INVALID))
        p = self.params(P, past)
        p.tensors[1].type = 7
        cases.append((p, MMX_E_UNSUPPORTED))
        for bad, code in cases:
            n = bad.n_positions
            res = self.engine.run(bad, self.xs[P][:n * av.H],
                                  self.ks[past] if bad.past_length else None,
                                  self.vs[past] if bad.past_length else None)
            self.assertEqual(res['rc'], code)
            self.assertEqual(res['length'], BAD_LENGTH)
            self.assertEqual(res['block_out'], [SENTINEL] * (n * av.H))
            self.assertEqual(res['k_cache'], [SENTINEL] * (bad.cache_capacity * av.KV))
            self.assertEqual(res['v_cache'], [SENTINEL] * (bad.cache_capacity * av.KV))
        # Output overlap (k_cache == v_cache) rejected before writes.
        p = self.params(P, past)
        L = self.engine.lib
        xb = (c.c_float * (P * av.H))(*self.xs[P])
        outb = (c.c_float * (P * av.H))(*([SENTINEL] * (P * av.H)))
        kout = (c.c_float * (p.cache_capacity * av.KV))(*([SENTINEL] * (p.cache_capacity * av.KV)))
        length = c.c_uint64(BAD_LENGTH)
        kb = (c.c_float * av.KV)(*self.ks[past])
        vb = (c.c_float * av.KV)(*self.vs[past])
        inp = av.AttentionInputs(xb, c.cast(kb, c.POINTER(c.c_float)),
                                 c.cast(vb, c.POINTER(c.c_float)))
        outp = av.AttentionOutputs(outb, kout, kout, c.pointer(length))
        b = self.engine.budget()
        st = av.BlockStats()
        try:
            rc = L.mmx_qwen35_attention_run(c.byref(p), c.byref(inp), c.byref(outp),
                                            None, b, c.byref(st))
        finally:
            L.mmx_budget_destroy(b)
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertEqual(list(outb), [SENTINEL] * (P * av.H))
        self.assertEqual(list(kout), [SENTINEL] * (p.cache_capacity * av.KV))
        self.assertEqual(length.value, BAD_LENGTH)

    def test_cancel_io_and_budget_are_transactional(self):
        P, past = 2, 1
        flag = c.c_int32(1)
        flag_ptr = c.pointer(flag)
        p = self.params(P, past, cancel=flag_ptr)
        res = self.engine.run(p, self.xs[P], self.ks[past], self.vs[past], trace=True)
        self.assertEqual(res['rc'], MMX_E_CANCELLED)
        self.assertEqual(res['length'], BAD_LENGTH)
        self.assertEqual(res['block_out'], [SENTINEL] * (P * av.H))
        self.assertEqual(res['k_cache'], [SENTINEL] * (p.cache_capacity * av.KV))
        self.assertEqual(res['trace']['q_gate'],
                         [SENTINEL] * (P * 4096))
        # IO fault during the first projection.
        p = self.params(P, past)
        L = self.engine.lib
        L.mmx_fault_reset.argtypes = []
        L.mmx_fault_set_io.argtypes = [c.c_int, c.c_int, c.c_int]
        L.mmx_fault_set_io(3, 1, 0)
        try:
            res = self.engine.run(p, self.xs[P], self.ks[past], self.vs[past], trace=True)
        finally:
            L.mmx_fault_reset()
        self.assertIn(res['rc'], (MMX_E_IO, MMX_E_EOF, MMX_E_SHORT))
        self.assertEqual(res['length'], BAD_LENGTH)
        self.assertEqual(res['block_out'], [SENTINEL] * (P * av.H))
        self.assertEqual(res['k_cache'], [SENTINEL] * (p.cache_capacity * av.KV))
        self.assertEqual(res['trace']['ffn_down'], [SENTINEL] * (P * av.H))
        # Tiny budget fails cleanly with no leaked reservations.
        tiny = self.engine.budget(total=8192, limits=[8192] * 9)
        try:
            res = self.engine.run(p, self.xs[P], self.ks[past], self.vs[past],
                                  budget=tiny)
            self.assertEqual(res['rc'], MMX_E_BUDGET)
            self.assertEqual(res['length'], BAD_LENGTH)
            self.assertEqual(res['block_out'], [SENTINEL] * (P * av.H))
            self.assertEqual(self.engine.budget_stats(tiny).total_current, 0)
        finally:
            L.mmx_budget_destroy(tiny)

    def test_determinism_and_stats_trace_accounting(self):
        P, past = 2, 1
        p = self.params(P, past)
        a = self.engine.run(p, self.xs[P], self.ks[past], self.vs[past], trace=True)
        b = self.engine.run(p, self.xs[P], self.ks[past], self.vs[past], trace=True)
        self.assertEqual(a['rc'], 0)
        self.assertEqual(raw_floats(a['block_out']), raw_floats(b['block_out']))
        self.assertEqual(raw_floats(a['k_cache']), raw_floats(b['k_cache']))
        for name in av.TRACE_FIELDS:
            self.assertEqual(raw_floats(a['trace'][name]), raw_floats(b['trace'][name]), name)
        st = a['stats']
        expect_trace = 0
        N = P + past
        for name in av.TRACE_FIELDS:
            width = 8 * N if name in ('scores', 'probabilities') else av.TRACE_WIDTH[name]
            expect_trace += P * width * 4
        self.assertEqual(st.caller_owned_trace_bytes, expect_trace)
        self.assertEqual(sum(st.phase_ns) > 0, True)
        self.assertGreater(st.io_ns, 0)
        self.assertGreater(st.weight_bytes_read, 0)
        self.assertEqual(st.rows_processed, P * (4096 + 512 + 512 + 2048 + 2 * 6144 + 2048))


if __name__ == '__main__':
    unittest.main(verbosity=2)
