#!/usr/bin/env python3
"""MicroMaxxer v0.5 integrated pipeline tests: blocks 0 -> 1 -> 2 -> 3.

Compares the transactional pipeline against sequential independent oracles
(blocks 0/1/2 recurrent double oracle, block 3 attention double oracle) and
against the same-owned component APIs. Tensor descriptors come from GGUF names.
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
import recurrent_v05 as rv  # noqa: E402
import attention_v05 as av  # noqa: E402

LIB_PATH = sys.argv.pop(1) if len(sys.argv) > 1 else str(ROOT / 'build-v05/libmmx-tensor.so')
REC_ORACLE_PATH = sys.argv.pop(1) if len(sys.argv) > 1 else str(ROOT / 'build-v05/libmmx-oracle-recurrent-v05.so')
ATTN_ORACLE_PATH = sys.argv.pop(1) if len(sys.argv) > 1 else str(ROOT / 'build-v05/libmmx-oracle-attention-v05.so')
REAL_MODEL = Path('/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf')

MMX_OK = 0
MMX_E_INVALID, MMX_E_RANGE, MMX_E_BUDGET, MMX_E_IO = -1, -2, -3, -4
MMX_E_CANCELLED, MMX_E_UNSUPPORTED = -6, -9
SENTINEL = 12345.0
ATOL, RTOL = 3e-5, 1e-3
STATE_FLOATS = rv.CONV_STATE_FLOATS + rv.REC_STATE_FLOATS


class PipelineParams(c.Structure):
    _fields_ = [('blocks', rv.BlockParams * 3), ('attention', av.AttentionParams)]


class PipelineInputs(c.Structure):
    _fields_ = [
        ('x', c.POINTER(c.c_float)),
        ('conv_state_init', c.POINTER(c.c_float) * 3),
        ('rec_state_init', c.POINTER(c.c_float) * 3),
        ('k_cache', c.POINTER(c.c_float)),
        ('v_cache', c.POINTER(c.c_float)),
    ]


class PipelineOutputs(c.Structure):
    _fields_ = [
        ('block_out', c.POINTER(c.c_float)),
        ('conv_state_out', c.POINTER(c.c_float) * 3),
        ('rec_state_out', c.POINTER(c.c_float) * 3),
        ('k_cache', c.POINTER(c.c_float)),
        ('v_cache', c.POINTER(c.c_float)),
        ('length_out', c.POINTER(c.c_uint64)),
    ]


class PipelineStats(c.Structure):
    _fields_ = [
        ('chain', rv.ChainStats), ('block3', av.BlockStats),
        ('wall_ns', c.c_uint64),
        ('runtime_owned_staged_hidden_bytes', c.c_uint64),
        ('runtime_owned_staged_state_bytes', c.c_uint64),
        ('runtime_owned_staged_kv_bytes', c.c_uint64),
        ('runtime_total_peak_bytes', c.c_uint64),
        ('runtime_budget_rejected', c.c_uint64),
        ('caller_owned_input_bytes', c.c_uint64),
        ('caller_owned_output_bytes', c.c_uint64),
        ('caller_owned_initial_state_bytes', c.c_uint64),
        ('caller_owned_final_state_bytes', c.c_uint64),
        ('blocks_completed', c.c_uint32), ('error', c.c_int32),
    ]


def raw_floats(seq):
    return bytes((c.c_float * len(seq))(*seq))


def assert_close(test, actual, expected, label, atol=ATOL, rtol=RTOL):
    test.assertEqual(len(actual), len(expected), label)
    for i, (a, b) in enumerate(zip(actual, expected)):
        test.assertFalse(math.isnan(a) or math.isnan(b),
                         f'{label}[{i}] NaN got={a!r} ref={b!r}')
        if math.isinf(a) or math.isinf(b):
            test.assertEqual(a, b, f'{label}[{i}] inf mismatch')
            continue
        d = abs(a - b)
        thr = atol + rtol * abs(b)
        if d > thr:
            test.fail(f'{label}[{i}]: got={a!r} ref={b!r} abs={d:.3e} thr={thr:.3e}')


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rec = rv.RecurrentEngine(LIB_PATH, REC_ORACLE_PATH)
        cls.att = av.AttentionEngine(LIB_PATH, ATTN_ORACLE_PATH)
        cls.lib = cls.rec.lib
        cls.lib.mmx_pipeline_v05_run.argtypes = [
            c.POINTER(PipelineParams), c.POINTER(PipelineInputs),
            c.POINTER(PipelineOutputs), c.c_void_p, c.POINTER(PipelineStats)]
        cls.lib.mmx_pipeline_v05_run.restype = c.c_int
        with GGUF(REAL_MODEL) as gguf:
            cls.rec_descs = {i: rv.descs_for_block(gguf, i) for i in range(3)}
            cls.att_descs = av.descs_for_block3(gguf)
        rng = random.Random(1505)
        cls.xs = {P: [rng.uniform(-1.0, 1.0) for _ in range(P * rv.HIDDEN)]
                  for P in (1, 2, 4)}
        cls.conv0 = {i: [rng.uniform(-0.05, 0.05) for _ in range(rv.CONV_STATE_FLOATS)]
                     for i in range(3)}
        cls.rec0 = {i: [rng.uniform(-0.01, 0.01) for _ in range(rv.REC_STATE_FLOATS)]
                    for i in range(3)}
        cls.past = 1
        cls.kcache = [rng.uniform(-1.0, 1.0) for _ in range(cls.past * av.KV)]
        cls.vcache = [rng.uniform(-1.0, 1.0) for _ in range(cls.past * av.KV)]

    def make_params(self, P, past=None, cap=None, **kw):
        past = self.past if past is None else past
        if cap is None:
            cap = past + P
        blocks = [rv.make_params(REAL_MODEL, self.rec_descs[i], i, P) for i in range(3)]
        att = av.make_params(REAL_MODEL, self.att_descs, P, past,
                             cache_capacity=cap, **kw)
        pp = PipelineParams()
        for i in range(3):
            pp.blocks[i] = blocks[i]
        pp.attention = att
        return pp

    def run_pipeline(self, pp, x, conv_in=None, rec_in=None,
                     k_in=None, v_in=None, budget=None, alias=False,
                     sentinel=SENTINEL, raw_out_buffers=False):
        P = pp.blocks[0].n_positions
        past = pp.attention.past_length
        cap = pp.attention.cache_capacity
        ci = conv_in if conv_in is not None else [None] * 3
        ri = rec_in if rec_in is not None else [None] * 3

        xb = (c.c_float * (P * av.H))(*x)
        conv_in_bufs = []
        rec_in_bufs = []
        inp = PipelineInputs()
        inp.x = c.cast(xb, c.POINTER(c.c_float))
        for i in range(3):
            if ci[i] is not None:
                b = (c.c_float * rv.CONV_STATE_FLOATS)(*ci[i])
                conv_in_bufs.append(b)
                inp.conv_state_init[i] = c.cast(b, c.POINTER(c.c_float))
            if ri[i] is not None:
                b = (c.c_float * rv.REC_STATE_FLOATS)(*ri[i])
                rec_in_bufs.append(b)
                inp.rec_state_init[i] = c.cast(b, c.POINTER(c.c_float))
        if alias:
            kb = (c.c_float * (cap * av.KV))()
            vb = (c.c_float * (cap * av.KV))()
            if k_in is not None:
                for j, value in enumerate(k_in[:past * av.KV]):
                    kb[j] = value
            if v_in is not None:
                for j, value in enumerate(v_in[:past * av.KV]):
                    vb[j] = value
        else:
            kb = (c.c_float * max(1, past * av.KV))(*k_in) if k_in is not None else None
            vb = (c.c_float * max(1, past * av.KV))(*v_in) if v_in is not None else None
        inp.k_cache = c.cast(kb, c.POINTER(c.c_float)) if kb is not None else None
        inp.v_cache = c.cast(vb, c.POINTER(c.c_float)) if vb is not None else None

        out = PipelineOutputs()
        if alias:
            outb = xb
            out.block_out = c.cast(outb, c.POINTER(c.c_float))
        else:
            outb = (c.c_float * (P * av.H))(*([sentinel] * (P * av.H)))
            out.block_out = c.cast(outb, c.POINTER(c.c_float))
        out_conv, out_rec = [], []
        for i in range(3):
            if alias and conv_in_bufs and i < len(conv_in_bufs) and ci[i] is not None:
                cb = conv_in_bufs[i]
            else:
                cb = (c.c_float * rv.CONV_STATE_FLOATS)(*([sentinel] * rv.CONV_STATE_FLOATS))
            if alias and rec_in_bufs and i < len(rec_in_bufs) and ri[i] is not None:
                rb = rec_in_bufs[i]
            else:
                rb = (c.c_float * rv.REC_STATE_FLOATS)(*([sentinel] * rv.REC_STATE_FLOATS))
            out_conv.append(cb)
            out_rec.append(rb)
            out.conv_state_out[i] = c.cast(cb, c.POINTER(c.c_float))
            out.rec_state_out[i] = c.cast(rb, c.POINTER(c.c_float))
        if alias and kb is not None:
            okb, ovb = kb, vb
        else:
            okb = (c.c_float * (cap * av.KV))(*([sentinel] * (cap * av.KV)))
            ovb = (c.c_float * (cap * av.KV))(*([sentinel] * (cap * av.KV)))
        out.k_cache = c.cast(okb, c.POINTER(c.c_float))
        out.v_cache = c.cast(ovb, c.POINTER(c.c_float))
        length = c.c_uint64(0xDEADBEEF)
        out.length_out = c.pointer(length)
        b = budget or self.rec.budget()
        own = budget is None
        st = PipelineStats()
        try:
            rc = self.lib.mmx_pipeline_v05_run(
                c.byref(pp), c.byref(inp), c.byref(out), b, c.byref(st))
        finally:
            if own:
                self.lib.mmx_budget_destroy(b)
        return dict(
            rc=rc, length=length.value, block_out=list(outb),
            conv_out=[list(v) for v in out_conv],
            rec_out=[list(v) for v in out_rec],
            k_cache=list(okb), v_cache=list(ovb), stats=st,
            xb=list(xb) if alias else None,
            conv_in=list(conv_in_bufs[0]) if alias and conv_in_bufs else None)

    def sequential_oracle(self, P, x, conv_in, rec_in, past, k_in, v_in):
        cur = list(x)
        convs, recs = [], []
        for i in range(3):
            op = rv.make_oracle_params(REAL_MODEL, self.rec_descs[i], P)
            ref = self.rec.run_oracle(op, cur, conv_in[i], rec_in[i])
            self.assertEqual(ref['rc'], 0)
            convs.append(ref['conv_out'])
            recs.append(ref['rec_out'])
            cur = ref['block_out']
        ap = av.make_params(REAL_MODEL, self.att_descs, P, past,
                            cache_capacity=past + P)
        aref = self.att.run_oracle(ap, cur, k_in[:past * av.KV] if past else None,
                                   v_in[:past * av.KV] if past else None)
        self.assertEqual(aref['rc'], 0)
        return cur, aref['block_out'], convs, recs, aref['k_cache'], aref['v_cache']

    def test_end_to_end_vs_independent_oracles(self):
        for P in (1, 2, 4):
            with self.subTest(P=P):
                pp = self.make_params(P)
                x = self.xs[P]
                res = self.run_pipeline(pp, x, self.conv0, self.rec0,
                                        self.kcache, self.vcache)
                self.assertEqual(res['rc'], 0)
                self.assertEqual(res['length'], self.past + P)
                _, want_out, cconv, crec, wk, wv = self.sequential_oracle(
                    P, x, self.conv0, self.rec0, self.past, self.kcache, self.vcache)
                assert_close(self, res['block_out'], want_out, f'P={P} block_out')
                assert_close(self, res['k_cache'], wk, f'P={P} K cache')
                assert_close(self, res['v_cache'], wv, f'P={P} V cache')
                for i in range(3):
                    assert_close(self, res['conv_out'][i], cconv[i], f'P={P} conv {i}')
                    assert_close(self, res['rec_out'][i], crec[i], f'P={P} rec {i}')
                st = res['stats']
                self.assertEqual(st.error, 0)
                self.assertEqual(st.blocks_completed, 4)
                self.assertEqual(st.chain.error, 0)
                self.assertEqual(st.chain.blocks_completed, 3)
                self.assertEqual(st.block3.error, 0)
                self.assertEqual(st.runtime_owned_staged_hidden_bytes, P * av.H * 4)
                self.assertEqual(st.runtime_owned_staged_state_bytes, 3 * STATE_FLOATS * 4)
                self.assertEqual(st.runtime_owned_staged_kv_bytes, 2 * (self.past + P) * av.KV * 4)
                self.assertEqual(st.caller_owned_input_bytes, P * av.H * 4)
                self.assertEqual(st.caller_owned_output_bytes, P * av.H * 4)
                self.assertEqual(st.caller_owned_initial_state_bytes,
                                 3 * STATE_FLOATS * 4 + self.past * av.KV * 8)
                self.assertEqual(st.caller_owned_final_state_bytes,
                                 3 * STATE_FLOATS * 4 +
                                 (self.past + P) * av.KV * 8 + 8)
                self.assertEqual(st.runtime_budget_rejected, 0)
                self.assertGreater(st.runtime_total_peak_bytes, 0)

    def test_pipeline_equals_sequential_owned_components(self):
        P = 2
        pp = self.make_params(P)
        res = self.run_pipeline(pp, self.xs[P], self.conv0, self.rec0,
                                self.kcache, self.vcache)
        self.assertEqual(res['rc'], 0)
        cur = self.xs[P]
        convs, recs = [], []
        for i in range(3):
            r = self.rec.run_block(pp.blocks[i], cur, self.conv0[i], self.rec0[i])
            self.assertEqual(r['rc'], 0)
            convs.append(r['conv_out'])
            recs.append(r['rec_out'])
            cur = r['block_out']
        a = self.att.run(pp.attention, cur, self.kcache, self.vcache)
        self.assertEqual(a['rc'], 0)
        self.assertEqual(raw_floats(res['block_out']), raw_floats(a['block_out']))
        self.assertEqual(raw_floats(res['k_cache']), raw_floats(a['k_cache']))
        for i in range(3):
            assert_close(self, res['conv_out'][i], convs[i], f'owned conv {i}')
            assert_close(self, res['rec_out'][i], recs[i], f'owned rec {i}')

    def test_outputs_may_alias_inputs_in_place(self):
        P = 1
        pp = self.make_params(P, past=1, cap=2)
        x = self.xs[P]
        ref = self.run_pipeline(pp, x, self.conv0, self.rec0,
                                self.kcache, self.vcache)
        self.assertEqual(ref['rc'], 0)
        aliased = self.run_pipeline(pp, x, self.conv0, self.rec0,
                                    self.kcache, self.vcache, alias=True)
        self.assertEqual(aliased['rc'], 0)
        # block_out aliases x; final conv0/rec0 alias their initial buffers;
        # K/V caches were updated in place from the one-token prefix.
        self.assertEqual(raw_floats(aliased['xb']), raw_floats(ref['block_out']))
        assert_close(self, aliased['conv_out'][0], ref['conv_out'][0], 'alias conv0')
        assert_close(self, aliased['rec_out'][0], ref['rec_out'][0], 'alias rec0')
        self.assertEqual(raw_floats(aliased['k_cache']), raw_floats(ref['k_cache']))
        self.assertEqual(raw_floats(aliased['v_cache']), raw_floats(ref['v_cache']))
        for i in (1, 2):
            assert_close(self, aliased['conv_out'][i], ref['conv_out'][i], f'alias conv{i}')
            assert_close(self, aliased['rec_out'][i], ref['rec_out'][i], f'alias rec{i}')

    def test_transactional_failures_and_validation(self):
        P = 1
        pp = self.make_params(P)
        sentinel_out = [SENTINEL] * (P * av.H)
        cap = pp.attention.cache_capacity
        sentinel_kv = [SENTINEL] * (cap * av.KV)
        # Invalid attention index fails before any work.
        bad = self.make_params(P)
        bad.attention.block_index = 4
        res = self.run_pipeline(bad, self.xs[P], self.conv0, self.rec0,
                                self.kcache, self.vcache)
        self.assertEqual(res['rc'], MMX_E_INVALID)
        self.assertEqual(res['stats'].blocks_completed, 0)
        self.assertEqual(res['block_out'], sentinel_out)
        self.assertEqual(res['k_cache'], sentinel_kv)
        # Invalid recurrent index in block 1.
        bad = self.make_params(P)
        bad.blocks[1].block_index = 2
        res = self.run_pipeline(bad, self.xs[P], self.conv0, self.rec0,
                                self.kcache, self.vcache)
        self.assertEqual(res['rc'], MMX_E_INVALID)
        self.assertEqual(res['block_out'], sentinel_out)
        # IO fault in block 3 leaves every pipeline output untouched.
        b = self.rec.budget()
        try:
            self.lib.mmx_fault_reset.argtypes = []
            self.lib.mmx_fault_set_io.argtypes = [c.c_int, c.c_int, c.c_int]
            self.lib.mmx_fault_reset()
            # Fail one thread start in block 3? Simpler: cancel flag set
            # mid-pipeline cannot be timed here; use attention cache capacity
            # mismatch after chain (state transaction) via corrupt tensor
            # descriptor that passes validation but fails reading.
            bad = self.make_params(P)
            bad.attention.tensors[1].file_offset = 1 << 40
            res = self.run_pipeline(bad, self.xs[P], self.conv0, self.rec0,
                                    self.kcache, self.vcache, budget=b)
            self.assertIn(res['rc'], (MMX_E_RANGE, MMX_E_IO))
            self.assertEqual(res['stats'].blocks_completed, 3)
            self.assertEqual(res['stats'].chain.blocks_completed, 3)
            self.assertEqual(res['block_out'], sentinel_out)
            self.assertEqual(res['k_cache'], sentinel_kv)
            self.assertEqual(res['v_cache'], sentinel_kv)
            for i in range(3):
                self.assertEqual(res['conv_out'][i], [SENTINEL] * rv.CONV_STATE_FLOATS)
                self.assertEqual(res['rec_out'][i], [SENTINEL] * rv.REC_STATE_FLOATS)
            # Cancel flag polled before work.
            flag = c.c_int32(1)
            ptr = c.pointer(flag)
            bad = self.make_params(P)
            bad.blocks[2].cancel_flag = ptr
            res = self.run_pipeline(bad, self.xs[P], self.conv0, self.rec0,
                                    self.kcache, self.vcache)
            self.assertEqual(res['rc'], MMX_E_CANCELLED)
            self.assertEqual(res['block_out'], sentinel_out)
            self.assertEqual(res['stats'].chain.blocks_completed, 0)
            # Tiny budget: no leaked reservations, untouched outputs.
            tiny = self.rec.budget(total=2048, limits=[2048] * 9)
            try:
                ok = self.make_params(P)
                res = self.run_pipeline(ok, self.xs[P], self.conv0, self.rec0,
                                        self.kcache, self.vcache, budget=tiny)
                self.assertEqual(res['rc'], MMX_E_BUDGET)
                self.assertEqual(res['block_out'], sentinel_out)
                self.assertEqual(res['k_cache'], sentinel_kv)
                self.assertEqual(self.rec.budget_stats(tiny).total_current, 0)
            finally:
                self.lib.mmx_budget_destroy(tiny)
            # Overlapping output buffers rejected.
            ok = self.make_params(P)
            xb = (c.c_float * (P * av.H))(*self.xs[P])
            outb = (c.c_float * (P * av.H))(*([SENTINEL] * (P * av.H)))
            shared = (c.c_float * rv.CONV_STATE_FLOATS)(*([SENTINEL] * rv.CONV_STATE_FLOATS))
            recs = [(c.c_float * rv.REC_STATE_FLOATS)(*([SENTINEL] * rv.REC_STATE_FLOATS))
                    for _ in range(3)]
            kb = (c.c_float * av.KV)(*self.kcache)
            vb = (c.c_float * av.KV)(*self.vcache)
            okb = (c.c_float * (cap * av.KV))(*([SENTINEL] * (cap * av.KV)))
            ovb = (c.c_float * (cap * av.KV))(*([SENTINEL] * (cap * av.KV)))
            length = c.c_uint64(0xDEADBEEF)
            inp = PipelineInputs(c.cast(xb, c.POINTER(c.c_float)),
                                 (c.POINTER(c.c_float) * 3)(),
                                 (c.POINTER(c.c_float) * 3)(),
                                 c.cast(kb, c.POINTER(c.c_float)),
                                 c.cast(vb, c.POINTER(c.c_float)))
            out = PipelineOutputs()
            out.block_out = c.cast(outb, c.POINTER(c.c_float))
            out.conv_state_out[0] = c.cast(shared, c.POINTER(c.c_float))
            out.conv_state_out[1] = c.cast(shared, c.POINTER(c.c_float))
            for i in range(3):
                out.rec_state_out[i] = c.cast(recs[i], c.POINTER(c.c_float))
            out.conv_state_out[2] = c.cast(shared, c.POINTER(c.c_float))
            out.k_cache = c.cast(okb, c.POINTER(c.c_float))
            out.v_cache = c.cast(ovb, c.POINTER(c.c_float))
            out.length_out = c.pointer(length)
            st = PipelineStats()
            rc = self.lib.mmx_pipeline_v05_run(c.byref(ok), c.byref(inp),
                                               c.byref(out), b, c.byref(st))
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertEqual(list(outb), [SENTINEL] * (P * av.H))
            self.assertEqual(list(shared), [SENTINEL] * rv.CONV_STATE_FLOATS)
            self.assertEqual(length.value, 0xDEADBEEF)
        finally:
            self.lib.mmx_fault_reset()
            self.lib.mmx_budget_destroy(b)


if __name__ == '__main__':
    unittest.main(verbosity=2)
