#!/usr/bin/env python3
"""MicroMaxxer v0.7 sampler + generation tests.

Fast synthetic sampler tests (greedy, temperature, top-k, top-p, repetition
penalty, finite-logit check, seed determinism, budget accounting), generator
validation/lifecycle, mock-tokenizer callback test, and real-model native
greedy generation with the actual GGUF tokenizer (the fixed prompt's golden
continuation " Paris." was captured from the production runtime and is also
cross-checked against the workspace-eval argmax).
"""
import ctypes as c
import math
import os
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    BudgetCfgV04, EvalStats, F32P, MMX_E_BUDGET, MMX_E_INVALID, MMX_E_RANGE,
    MMX_E_STATE, MMX_E_UNSUPPORTED, MMX_OK, REAL_MODEL, VOCAB, V06Harness,
    parse_paths,
)

PARSE_SPECIAL = 1
STOP_NONE, STOP_EOS, STOP_ID, STOP_MAX, STOP_CTX, STOP_CANCEL = range(6)
CAT_META, CAT_KERNEL = 3, 4

ENC_CB = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p, c.c_size_t,
                     c.POINTER(c.c_int32), c.c_size_t, c.POINTER(c.c_size_t),
                     c.c_uint32)
DEC_CB = c.CFUNCTYPE(c.c_int, c.c_void_p, c.POINTER(c.c_int32), c.c_size_t,
                     c.c_void_p, c.c_size_t, c.POINTER(c.c_size_t), c.c_uint32)
TOK_CB = c.CFUNCTYPE(None, c.c_void_p, c.c_int32, c.c_uint64)


class Callbacks(c.Structure):
    _fields_ = [('ctx', c.c_void_p), ('encode', ENC_CB), ('decode', DEC_CB),
                ('eos_id', c.c_int32), ('vocab_size', c.c_uint32)]


class SamplerParams(c.Structure):
    _fields_ = [('temperature', c.c_float), ('top_k', c.c_uint32),
                ('top_p', c.c_float), ('repetition_penalty', c.c_float)]


class GenerateParams(c.Structure):
    _fields_ = [
        ('prompt', c.c_char_p), ('prompt_len', c.c_size_t),
        ('prompt_ids', c.POINTER(c.c_int32)), ('prompt_id_count', c.c_size_t),
        ('max_new_tokens', c.c_uint32), ('stop_id', c.c_int32),
        ('sampling', SamplerParams), ('seed', c.c_uint64),
        ('cancel_flag', c.POINTER(c.c_int32)),
        ('out_tokens', c.POINTER(c.c_int32)), ('out_token_cap', c.c_size_t),
        ('out_text', c.c_void_p), ('out_text_cap', c.c_size_t),
        ('out_text_len', c.POINTER(c.c_size_t)),
        ('on_token', TOK_CB), ('on_token_ctx', c.c_void_p),
        ('flags', c.c_uint32),
    ]


class GenStats(c.Structure):
    _fields_ = [
        ('prompt_tokens', c.c_uint64), ('generated_tokens', c.c_uint64),
        ('stop_reason', c.c_int32), ('error', c.c_int32),
    ] + [(n, c.c_uint64) for n in (
        'total_ns', 'encode_ns', 'prefill_ns', 'generation_ns',
        'sampling_ns', 'eval_ns', 'decode_ns', 'weights_bytes_read',
        'tokens_evaluated', 'context_length_after')]


PATHS = parse_paths()
PROMPT = b'The capital of France is'
PROMPT_IDS = [760, 6511, 314, 9338, 369]  # independent ref tokenizer
GOLDEN_TOKENS = [11751, 13]               # " Paris", "."
GOLDEN_TEXT = b' Paris.'


class GeneratorV07Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = V06Harness(*PATHS)
        L = cls.h.lib
        L.mmx_tokenizer_v07_create.argtypes = [
            c.c_char_p, c.c_void_p, c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
        L.mmx_tokenizer_v07_create.restype = c.c_int
        L.mmx_tokenizer_v07_destroy.argtypes = [c.c_void_p]
        L.mmx_tokenizer_v07_destroy.restype = None
        L.mmx_tokenizer_v07_fill_callbacks.argtypes = [
            c.c_void_p, c.POINTER(Callbacks)]
        L.mmx_tokenizer_v07_fill_callbacks.restype = None
        L.mmx_tokenizer_v07_encode.argtypes = [
            c.c_void_p, c.c_char_p, c.c_size_t, c.POINTER(c.c_int32),
            c.c_size_t, c.POINTER(c.c_size_t), c.c_uint32]
        L.mmx_tokenizer_v07_encode.restype = c.c_int
        L.mmx_tokenizer_v07_decode.argtypes = [
            c.c_void_p, c.POINTER(c.c_int32), c.c_size_t, c.c_void_p,
            c.c_size_t, c.POINTER(c.c_size_t), c.c_uint32]
        L.mmx_tokenizer_v07_decode.restype = c.c_int

        L.mmx_eval_v07_workspace_create.argtypes = [
            c.c_void_p, c.c_void_p, c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
        L.mmx_eval_v07_workspace_create.restype = c.c_int
        L.mmx_eval_v07_workspace_destroy.argtypes = [c.c_void_p]
        L.mmx_eval_v07_workspace_destroy.restype = None
        L.mmx_session_v07_eval.argtypes = [
            c.c_void_p, c.c_void_p, c.POINTER(c.c_int32), c.c_size_t,
            F32P, c.c_size_t, c.POINTER(c.POINTER(c.c_float)),
            c.POINTER(EvalStats)]
        L.mmx_session_v07_eval.restype = c.c_int
        L.mmx_session_v07_context_info.argtypes = [
            c.c_void_p, c.POINTER(c.c_uint64), c.POINTER(c.c_uint64),
            c.POINTER(c.c_uint32)]
        L.mmx_session_v07_context_info.restype = c.c_int

        L.mmx_sampler_v07_default_params.argtypes = [c.POINTER(SamplerParams)]
        L.mmx_sampler_v07_create.argtypes = [
            c.c_void_p, c.c_uint32, c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
        L.mmx_sampler_v07_create.restype = c.c_int
        L.mmx_sampler_v07_destroy.argtypes = [c.c_void_p]
        L.mmx_sampler_v07_destroy.restype = None
        L.mmx_sampler_v07_seed.argtypes = [c.c_void_p, c.c_uint64]
        L.mmx_sampler_v07_seed.restype = c.c_int
        L.mmx_sampler_v07_sample.argtypes = [
            c.c_void_p, c.POINTER(SamplerParams), F32P,
            c.POINTER(c.c_int32), c.c_size_t, c.POINTER(c.c_int32)]
        L.mmx_sampler_v07_sample.restype = c.c_int

        L.mmx_generate_v07_create.argtypes = [
            c.c_void_p, c.c_void_p, c.POINTER(Callbacks),
            c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
        L.mmx_generate_v07_create.restype = c.c_int
        L.mmx_generate_v07_destroy.argtypes = [c.c_void_p]
        L.mmx_generate_v07_destroy.restype = None
        L.mmx_generate_v07_generate.argtypes = [
            c.c_void_p, c.POINTER(GenerateParams), c.POINTER(GenStats)]
        L.mmx_generate_v07_generate.restype = c.c_int

    # ---- helpers ------------------------------------------------------
    def budget(self, total=160 << 20):
        limits = [64 << 20, 8 << 20, 8 << 20, 32 << 20, 16 << 20, 16 << 20,
                  64 << 20, 16 << 20, 32 << 20]
        return self.h.budget(total=total, limits=limits)

    def open_session(self, budget, capacity=8, chunk=16, cancel=None):
        rc, model, err = self.h.open_model(budget, capacity=capacity)
        self.assertEqual(rc, MMX_OK, f'model open err={err}')
        rc, sess, err = self.h.create_session(model, budget,
                                              prefill_chunk=chunk,
                                              cancel=cancel)
        self.assertEqual(rc, MMX_OK, f'session create err={err}')
        return model, sess

    def make_native_tokenizer(self, budget):
        tok = c.c_void_p()
        err = c.c_int(-999)
        rc = self.h.lib.mmx_tokenizer_v07_create(
            os.fsencode(str(REAL_MODEL)), budget, c.byref(tok), c.byref(err))
        self.assertEqual(rc, MMX_OK, f'tokenizer create err={err.value}')
        cb = Callbacks()
        self.h.lib.mmx_tokenizer_v07_fill_callbacks(tok, c.byref(cb))
        return tok, cb

    def default_params(self):
        p = GenerateParams()
        p.max_new_tokens = 1
        p.stop_id = -1
        self.h.lib.mmx_sampler_v07_default_params(c.byref(p.sampling))
        p.on_token = TOK_CB()
        return p

    def run_generate(self, gen, params, gen_obj=None):
        st = GenStats()
        rc = self.h.lib.mmx_generate_v07_generate(gen, c.byref(params),
                                                  c.byref(st))
        return rc, st

    # ---- synthetic sampler -------------------------------------------
    def test_sampler_synthetic_modes_and_budget(self):
        L = self.h.lib
        limits = [1 << 20] * 9
        cfg = BudgetCfgV04(1 << 20, (c.c_uint64 * 9)(*limits))
        sb = L.mmx_budget_v04_create(c.byref(cfg))
        self.assertTrue(sb)
        try:
            sampler = c.c_void_p()
            err = c.c_int()
            rc = L.mmx_sampler_v07_create(sb, 8, c.byref(sampler), c.byref(err))
            self.assertEqual((rc, err.value), (MMX_OK, MMX_OK))
            st = self.h.budget_stats(sb)
            self.assertEqual(st.current[CAT_KERNEL], 8 * 16)
            self.assertEqual(st.total_peak, 8 * 16)

            def sample(logits, params=None, history=None, seed=0):
                arr = (c.c_float * len(logits))(*logits)
                p = params if params is not None else SamplerParams(0.0, 0, 1.0, 1.0)
                if history is not None:
                    harr = (c.c_int32 * len(history))(*history)
                    hp = harr
                else:
                    harr = None
                    hp = None
                out = c.c_int32(-1)
                L.mmx_sampler_v07_seed(sampler, seed)
                rc = L.mmx_sampler_v07_sample(
                    sampler, c.byref(p), c.cast(arr, F32P), hp,
                    0 if history is None else len(history), c.byref(out))
                return rc, out.value

            # Greedy + tie break to lowest ID.
            self.assertEqual(sample([1.0, 3.0, 3.0, 2.0, -5, 0, 0, 0]),
                             (MMX_OK, 1))
            self.assertEqual(sample([-9.0, -2.0, -2.0, -3, -4, -5, -6, -7]),
                             (MMX_OK, 1))
            # top_k = 1 always selects the maximum.
            for seed in range(8):
                p = SamplerParams(1.0, 1, 1.0, 1.0)
                self.assertEqual(sample([0.1, 0.2, 0.9, 0.3, 0, 0, 0, 0],
                                        p, seed=seed), (MMX_OK, 2))
            # top_p narrow nucleus: p0=0.731 > 0.6 so token 0 must win.
            logits = [2.0, 1.0, -100.0, -100.0, -100.0, -100.0, -100.0, -100.0]
            for seed in range(8):
                p = SamplerParams(1.0, 0, 0.6, 1.0)
                self.assertEqual(sample(logits, p, seed=seed), (MMX_OK, 0))
            # top_p = 0.95 allows token 1 sometimes over many seeds.
            seen = set()
            for seed in range(64):
                p = SamplerParams(1.0, 0, 0.95, 1.0)
                rc, tok = sample([2.0, 1.0, -100.0, -100, -100, -100, -100, -100],
                                 p, seed=seed)
                self.assertEqual(rc, MMX_OK)
                seen.add(tok)
            self.assertTrue(seen.issubset({0, 1}))
            self.assertIn(0, seen)
            # Temperature determinism for a fixed seed and variation across IDs.
            p = SamplerParams(1.7, 0, 1.0, 1.0)
            lg = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4]
            seq_a = [sample(lg, p, seed=123)[1] for _ in range(32)]
            seq_b = [sample(lg, p, seed=123)[1] for _ in range(32)]
            self.assertEqual(seq_a, seq_b)
            seq_c = [sample(lg, p, seed=124)[1] for _ in range(32)]
            self.assertNotEqual(seq_a, seq_c)
            # Repetition penalty applied once per distinct history token:
            # token 0 logit 2.0 / 2 = 1.0 < token 1 logit 1.8.
            p = SamplerParams(0.0, 0, 1.0, 2.0)
            self.assertEqual(sample([2.0, 1.8, 0, 0, 0, 0, 0, 0], p,
                                    history=[0, 0, 0]), (MMX_OK, 1))
            self.assertEqual(sample([2.0, 1.8, 0, 0, 0, 0, 0, 0], p),
                             (MMX_OK, 0))
            # Negative logit penalty multiplies (more negative).
            p = SamplerParams(0.0, 0, 1.0, 2.0)
            self.assertEqual(sample([0.5, 0.4, -1.0, 0, 0, 0, 0, 0], p,
                                    history=[2]), (MMX_OK, 0))
            # Invalid params / history / non-finite logits.
            for bad in [SamplerParams(float('nan'), 0, 1.0, 1.0),
                        SamplerParams(-1.0, 0, 1.0, 1.0),
                        SamplerParams(1.0, 0, 1.5, 1.0),
                        SamplerParams(1.0, 0, -0.1, 1.0),
                        SamplerParams(1.0, 0, 1.0, 0.0),
                        SamplerParams(1.0, 0, 1.0, float('inf'))]:
                rc, _ = sample([0.0] * 8, bad)
                self.assertEqual(rc, MMX_E_INVALID)
            self.assertEqual(sample([float('nan')] + [0.0] * 7), (MMX_E_STATE, -1))
            self.assertEqual(sample([float('inf')] + [0.0] * 7), (MMX_E_STATE, -1))
            rc, _ = sample([0.0] * 8, history=[8])
            self.assertEqual(rc, MMX_E_RANGE)
            rc, _ = sample([0.0] * 8, history=[-1])
            self.assertEqual(rc, MMX_E_RANGE)

            L.mmx_sampler_v07_destroy(sampler)
            self.assertEqual(self.h.budget_stats(sb).total_current, 0)
            # Validation for create.
            for vocab in (0, 2000001):
                rc = L.mmx_sampler_v07_create(sb, vocab, c.byref(sampler),
                                              c.byref(err))
                self.assertEqual(rc, MMX_E_INVALID)
            self.assertEqual(L.mmx_sampler_v07_create(None, 8, c.byref(sampler),
                                                      c.byref(err)),
                             MMX_E_INVALID)
            # tiny budget rejection releases.
            cb2 = BudgetCfgV04(8, (c.c_uint64 * 9)(*([8] * 9)))
            tiny = L.mmx_budget_v04_create(c.byref(cb2))
            try:
                rc = L.mmx_sampler_v07_create(tiny, 8, c.byref(sampler),
                                              c.byref(err))
                self.assertEqual(rc, MMX_E_BUDGET)
                self.assertEqual(self.h.budget_stats(tiny).total_current, 0)
            finally:
                L.mmx_budget_destroy(tiny)
            # defaults helper
            sp = SamplerParams(9, 9, 9, 9)
            L.mmx_sampler_v07_default_params(c.byref(sp))
            self.assertEqual((sp.temperature, sp.top_k, sp.top_p,
                              sp.repetition_penalty), (0.0, 0, 1.0, 1.0))
        finally:
            L.mmx_budget_destroy(sb)

    # ---- validation / lifecycle --------------------------------------
    def test_generator_validation_and_lifecycle(self):
        L = self.h.lib
        budget = self.budget()
        try:
            tok, cb = self.make_native_tokenizer(budget)
            model, sess = self.open_session(budget, capacity=8)
            gen = c.c_void_p()
            err = c.c_int()
            rc = L.mmx_generate_v07_create(sess, budget, c.byref(cb),
                                           c.byref(gen), c.byref(err))
            self.assertEqual((rc, err.value), (MMX_OK, MMX_OK))
            self.assertTrue(gen.value)
            # Budget holds: workspace shadow/hidden/logits + sampler arrays.
            st = self.h.budget_stats(budget)
            self.assertEqual(st.current[CAT_KERNEL], VOCAB * 16)
            # Invalid create arguments.
            bad = Callbacks()
            bad.encode = cb.encode
            bad.decode = cb.decode
            bad.eos_id = 0
            bad.vocab_size = VOCAB - 1
            g2 = c.c_void_p()
            self.assertEqual(L.mmx_generate_v07_create(
                sess, budget, c.byref(bad), c.byref(g2), c.byref(err)),
                MMX_E_INVALID)
            self.assertFalse(g2.value)
            self.assertEqual(L.mmx_generate_v07_create(
                None, budget, c.byref(cb), c.byref(g2), c.byref(err)),
                MMX_E_INVALID)
            self.assertEqual(L.mmx_generate_v07_create(
                sess, budget, None, c.byref(g2), c.byref(err)),
                MMX_E_INVALID)
            bad2 = Callbacks()
            bad2.encode = cb.encode
            bad2.decode = cb.decode
            bad2.eos_id = -2
            bad2.vocab_size = VOCAB
            self.assertEqual(L.mmx_generate_v07_create(
                sess, budget, c.byref(bad2), c.byref(g2), c.byref(err)),
                MMX_E_INVALID)

            # Invalid generate params leave the session untouched.
            out = (c.c_int32 * 8)()
            out2 = (c.c_int32 * 8)()
            txt = (c.c_char * 256)()
            tlen = c.c_size_t(777)
            base = self.default_params()
            base.prompt = PROMPT
            base.prompt_len = len(PROMPT)
            base.out_tokens = c.cast(out, c.POINTER(c.c_int32))
            base.out_token_cap = 8
            base.out_text = c.cast(txt, c.c_void_p)
            base.out_text_cap = 256
            base.out_text_len = c.pointer(tlen)
            cases = []
            p = GenerateParams.from_buffer_copy(base)
            p.max_new_tokens = 0
            cases.append((p, MMX_E_INVALID))
            p = GenerateParams.from_buffer_copy(base)
            p.out_token_cap = 0
            cases.append((p, MMX_E_INVALID))
            p = GenerateParams.from_buffer_copy(base)
            p.out_text_len = None
            cases.append((p, MMX_E_INVALID))
            p = GenerateParams.from_buffer_copy(base)
            p.flags = 1
            cases.append((p, MMX_E_INVALID))
            p = GenerateParams.from_buffer_copy(base)
            p.stop_id = VOCAB
            cases.append((p, MMX_E_INVALID))
            p = GenerateParams.from_buffer_copy(base)
            p.prompt_len = 0
            cases.append((p, MMX_E_INVALID))
            # Prompt longer than context (without running any eval).
            p = GenerateParams.from_buffer_copy(base)
            long_ids = (c.c_int32 * 9)(*([1] * 9))
            p.prompt = None
            p.prompt_ids = long_ids
            p.prompt_id_count = 9
            cases.append((p, MMX_E_RANGE))
            p = GenerateParams.from_buffer_copy(base)
            bad_ids = (c.c_int32 * 2)(1, VOCAB)
            p.prompt = None
            p.prompt_ids = bad_ids
            p.prompt_id_count = 2
            cases.append((p, MMX_E_RANGE))
            for p, want in cases:
                st_g = GenStats()
                rc = L.mmx_generate_v07_generate(gen, c.byref(p),
                                                 c.byref(st_g))
                self.assertEqual(rc, want)
                self.assertEqual(st_g.error, want)
                self.assertEqual(st_g.stop_reason, STOP_NONE)
                self.assertEqual(st_g.generated_tokens, 0)
                len_now = c.c_uint64()
                cap_now = c.c_uint64()
                chunk_now = c.c_uint32()
                self.assertEqual(L.mmx_session_v07_context_info(
                    sess, c.byref(len_now), c.byref(cap_now),
                    c.byref(chunk_now)), MMX_OK)
                self.assertEqual(len_now.value, 0)
                self.assertEqual(cap_now.value, 8)
                self.assertEqual(chunk_now.value, 16)
            # Pre-cancelled generation: resets, returns CANCELLED, no model work.
            flag = c.c_int32(1)
            p = GenerateParams.from_buffer_copy(base)
            p.cancel_flag = c.pointer(flag)
            p.max_new_tokens = 2
            st_g = GenStats()
            rc = L.mmx_generate_v07_generate(gen, c.byref(p), c.byref(st_g))
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(st_g.stop_reason, STOP_CANCEL)
            self.assertEqual(st_g.generated_tokens, 0)
            self.assertEqual(st_g.context_length_after, 0)
            self.assertEqual(st_g.weights_bytes_read, 0)
            # Null calls.
            self.assertEqual(L.mmx_generate_v07_generate(None, c.byref(p), None),
                             MMX_E_INVALID)
            self.assertEqual(L.mmx_generate_v07_generate(gen, None, None),
                             MMX_E_INVALID)
            self.assertIsNone(L.mmx_generate_v07_destroy(None))

            L.mmx_generate_v07_destroy(gen)
            self.assertEqual(self.h.budget_stats(budget).current[CAT_KERNEL], 0)
            self.h.destroy_session(sess)
            self.h.close_model(model)
            L.mmx_tokenizer_v07_destroy(tok)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)

    # ---- heavy real-model tests --------------------------------------
    def test_workspace_parity_and_native_greedy_generation(self):
        L = self.h.lib
        budget = self.budget()
        try:
            tok, cb = self.make_native_tokenizer(budget)
            model, sess = self.open_session(budget, capacity=8)
            ws = c.c_void_p()
            err = c.c_int()
            rc = L.mmx_eval_v07_workspace_create(sess, budget, c.byref(ws),
                                                 c.byref(err))
            self.assertEqual(rc, MMX_OK, f'ws create err={err.value}')
            ids = (c.c_int32 * len(PROMPT_IDS))(*PROMPT_IDS)
            st = EvalStats()
            view = c.POINTER(c.c_float)()
            rc = L.mmx_session_v07_eval(sess, ws, ids, len(PROMPT_IDS), None,
                                        0, c.byref(view), c.byref(st))
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(st.tokens_evaluated, len(PROMPT_IDS))
            self.assertEqual(st.context_length_after, len(PROMPT_IDS))
            self.assertTrue(bool(view))
            logits_v07 = list(view[0:VOCAB])
            argmax = max(range(VOCAB), key=lambda i: logits_v07[i])
            self.assertEqual(argmax, GOLDEN_TOKENS[0])

            L.mmx_eval_v07_workspace_destroy(ws)
            self.h.destroy_session(sess)
            self.h.close_model(model)

            # v0.6 legacy eval on a fresh session: bit-tight parity.
            rc2, model2, err2 = self.h.open_model(budget, capacity=8)
            self.assertEqual(rc2, MMX_OK)
            rc2, sess2, err2 = self.h.create_session(model2, budget)
            self.assertEqual(rc2, MMX_OK)
            out2 = (c.c_float * VOCAB)()
            rc2, logits_v06, st2 = self.h.eval(sess2, PROMPT_IDS, with_logits=True)
            self.assertEqual(rc2, MMX_OK)
            logits_v06 = list(logits_v06)
            worst = max(abs(a - b) for a, b in zip(logits_v07, logits_v06))
            self.assertLessEqual(worst, 1e-5)
            self.assertEqual(max(range(VOCAB),
                                 key=lambda i: logits_v06[i]), GOLDEN_TOKENS[0])
            self.h.destroy_session(sess2)
            self.h.close_model(model2)

            # Fresh session + generator for the actual native generation.
            model, sess = self.open_session(budget, capacity=8)
            gen = c.c_void_p()
            rc = L.mmx_generate_v07_create(sess, budget, c.byref(cb),
                                           c.byref(gen), c.byref(err))
            self.assertEqual(rc, MMX_OK)
            out = (c.c_int32 * 8)()
            txt = (c.c_char * 256)()
            tlen = c.c_size_t()
            p = self.default_params()
            p.prompt = PROMPT
            p.prompt_len = len(PROMPT)
            p.max_new_tokens = 2
            p.seed = 42
            p.out_tokens = c.cast(out, c.POINTER(c.c_int32))
            p.out_token_cap = 8
            p.out_text = c.cast(txt, c.c_void_p)
            p.out_text_cap = 256
            p.out_text_len = c.pointer(tlen)
            st_g = GenStats()
            t0 = time.time()
            rc = L.mmx_generate_v07_generate(gen, c.byref(p), c.byref(st_g))
            dt = time.time() - t0
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(st_g.error, MMX_OK)
            self.assertEqual(st_g.stop_reason, STOP_MAX)
            self.assertEqual(st_g.prompt_tokens, len(PROMPT_IDS))
            self.assertEqual(st_g.generated_tokens, 2)
            self.assertEqual(list(out[:2]), GOLDEN_TOKENS)
            got_text = txt.raw[:tlen.value]
            self.assertEqual(got_text, GOLDEN_TEXT)
            got_text.decode('utf-8')
            self.assertEqual(st_g.context_length_after, 7)
            self.assertEqual(st_g.tokens_evaluated, 7)
            self.assertGreater(st_g.prefill_ns, 0)
            self.assertGreater(st_g.eval_ns, 0)
            self.assertGreater(st_g.generation_ns, 0)
            self.assertGreater(st_g.total_ns, st_g.prefill_ns)
            self.assertGreater(st_g.weights_bytes_read, 0)
            self.assertGreater(dt, 0)

            # Reset + CANCELLED via callback: second call reuses session/gen.
            flag = c.c_int32(0)
            seen = []

            def on_tok(ctx, token, idx):
                seen.append((token, idx))
                flag.value = 1

            tok_cb = TOK_CB(on_tok)
            p2 = GenerateParams.from_buffer_copy(p)
            p2.cancel_flag = c.pointer(flag)
            p2.max_new_tokens = 4
            p2.seed = 7
            p2.on_token = tok_cb
            out2 = (c.c_int32 * 8)()
            p2.out_tokens = c.cast(out2, c.POINTER(c.c_int32))
            st2 = GenStats()
            rc = L.mmx_generate_v07_generate(gen, c.byref(p2), c.byref(st2))
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(st2.stop_reason, STOP_CANCEL)
            self.assertEqual(st2.generated_tokens, 1)
            self.assertEqual(seen, [(GOLDEN_TOKENS[0], 0)])
            self.assertEqual(list(out2[:1]), [GOLDEN_TOKENS[0]])
            self.assertEqual(st2.context_length_after, len(PROMPT_IDS) + 1)
            self.assertEqual(st2.error, MMX_OK)

            L.mmx_generate_v07_destroy(gen)
            self.h.destroy_session(sess)
            self.h.close_model(model)
            L.mmx_tokenizer_v07_destroy(tok)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)

    def test_eos_stop_id_and_context_full(self):
        L = self.h.lib
        budget = self.budget()
        try:
            tok, cb = self.make_native_tokenizer(budget)
            out = (c.c_int32 * 8)()
            txt = (c.c_char * 64)()
            tlen = c.c_size_t()
            base = self.default_params()
            base.prompt = PROMPT
            base.prompt_len = len(PROMPT)
            base.max_new_tokens = 2
            base.out_tokens = c.cast(out, c.POINTER(c.c_int32))
            base.out_token_cap = 8
            base.out_text = c.cast(txt, c.c_void_p)
            base.out_text_cap = 64
            base.out_text_len = c.pointer(tlen)

            def open_gen(capacity, callbacks):
                rc, model, merr = self.h.open_model(budget, capacity=capacity)
                self.assertEqual(rc, MMX_OK, merr)
                rc, sess, serr = self.h.create_session(model, budget)
                self.assertEqual(rc, MMX_OK, serr)
                g = c.c_void_p()
                err = c.c_int()
                rc = L.mmx_generate_v07_create(sess, budget,
                                               c.byref(callbacks),
                                               c.byref(g), c.byref(err))
                self.assertEqual(rc, MMX_OK, err.value)
                return model, sess, g

            # EOS: callbacks EOS id == greedy first token -> prefill only.
            cb_eos = Callbacks.from_buffer_copy(cb)
            cb_eos.eos_id = GOLDEN_TOKENS[0]
            model, sess, g = open_gen(8, cb_eos)
            st = GenStats()
            rc = L.mmx_generate_v07_generate(g, c.byref(base), c.byref(st))
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(st.stop_reason, STOP_EOS)
            self.assertEqual(st.generated_tokens, 0)
            self.assertEqual(st.context_length_after, len(PROMPT_IDS))
            self.assertEqual(st.tokens_evaluated, len(PROMPT_IDS))
            self.assertEqual(tlen.value, 0)
            L.mmx_generate_v07_destroy(g)
            self.h.destroy_session(sess)
            self.h.close_model(model)

            # STOP_ID: stop_id == greedy first token.
            p = GenerateParams.from_buffer_copy(base)
            p.stop_id = GOLDEN_TOKENS[0]
            model, sess, g = open_gen(8, cb)
            st = GenStats()
            rc = L.mmx_generate_v07_generate(g, c.byref(p), c.byref(st))
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(st.stop_reason, STOP_ID)
            self.assertEqual(st.generated_tokens, 0)
            self.assertEqual(st.context_length_after, len(PROMPT_IDS))
            L.mmx_generate_v07_destroy(g)
            self.h.destroy_session(sess)
            self.h.close_model(model)

            # CONTEXT_FULL: prompt exactly fills capacity 5.
            p = GenerateParams.from_buffer_copy(base)
            p.max_new_tokens = 1
            model, sess, g = open_gen(5, cb)
            st = GenStats()
            rc = L.mmx_generate_v07_generate(g, c.byref(p), c.byref(st))
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(st.stop_reason, STOP_CTX)
            self.assertEqual(st.generated_tokens, 0)
            self.assertEqual(st.context_length_after, 5)
            # Prompt over capacity rejected before reset/eval.
            over = (c.c_int32 * 6)(*([1] * 6))
            p_over = GenerateParams.from_buffer_copy(p)
            p_over.prompt = None
            p_over.prompt_ids = over
            p_over.prompt_id_count = 6
            st_over = GenStats()
            rc = L.mmx_generate_v07_generate(g, c.byref(p_over),
                                             c.byref(st_over))
            self.assertEqual(rc, MMX_E_RANGE)
            self.assertEqual(st_over.stop_reason, STOP_NONE)
            self.assertEqual(st_over.generated_tokens, 0)
            L.mmx_generate_v07_destroy(g)
            self.h.destroy_session(sess)
            self.h.close_model(model)

            # Context full after one committed token: capacity 6, prompt 5.
            p = GenerateParams.from_buffer_copy(base)
            p.max_new_tokens = 3
            model, sess, g = open_gen(6, cb)
            st = GenStats()
            rc = L.mmx_generate_v07_generate(g, c.byref(p), c.byref(st))
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(st.stop_reason, STOP_CTX)
            self.assertEqual(st.generated_tokens, 1)
            self.assertEqual(list(out[:1]), [GOLDEN_TOKENS[0]])
            self.assertEqual(st.context_length_after, 6)
            L.mmx_generate_v07_destroy(g)
            self.h.destroy_session(sess)
            self.h.close_model(model)

            L.mmx_tokenizer_v07_destroy(tok)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)

    def test_mock_tokenizer_callback_interface(self):
        L = self.h.lib
        budget = self.budget()
        try:
            model, sess = self.open_session(budget, capacity=8)
            calls = {'encode': 0, 'decode': 0, 'pieces': []}
            mock_ids = [760, 6511, 314, 9338, 369]

            def enc(ctx, text, ln, ids, cap, n_out, flags):
                calls['encode'] += 1
                self.assertEqual(flags, PARSE_SPECIAL)
                src = c.string_at(text, ln) if ln else b''
                self.assertEqual(src, PROMPT)
                if cap < len(mock_ids):
                    n_out[0] = len(mock_ids)
                    return MMX_E_RANGE
                for i, v in enumerate(mock_ids):
                    ids[i] = v
                n_out[0] = len(mock_ids)
                return MMX_OK

            def dec(ctx, ids, n, out, cap, n_out, flags):
                calls['decode'] += 1
                self.assertEqual(flags, 0)
                got = [ids[i] for i in range(n)]
                calls['pieces'] = got
                data = ('<m:' + ','.join(str(x) for x in got) + '>').encode()
                if cap < len(data):
                    n_out[0] = len(data)
                    return MMX_E_RANGE
                if data:
                    c.memmove(out, data, len(data))
                n_out[0] = len(data)
                return MMX_OK

            enc_cb = ENC_CB(enc)
            dec_cb = DEC_CB(dec)
            cb = Callbacks()
            cb.ctx = None
            cb.encode = enc_cb
            cb.decode = dec_cb
            cb.eos_id = -1
            cb.vocab_size = VOCAB
            gen = c.c_void_p()
            err = c.c_int()
            rc = L.mmx_generate_v07_create(sess, budget, c.byref(cb),
                                           c.byref(gen), c.byref(err))
            self.assertEqual(rc, MMX_OK, f'mock gen create err={err.value}')
            out = (c.c_int32 * 4)()
            txt = (c.c_char * 128)()
            tlen = c.c_size_t()
            p = self.default_params()
            p.prompt = PROMPT
            p.prompt_len = len(PROMPT)
            p.max_new_tokens = 1
            p.out_tokens = c.cast(out, c.POINTER(c.c_int32))
            p.out_token_cap = 4
            p.out_text = c.cast(txt, c.c_void_p)
            p.out_text_cap = 128
            p.out_text_len = c.pointer(tlen)
            st = GenStats()
            rc = L.mmx_generate_v07_generate(gen, c.byref(p), c.byref(st))
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(st.stop_reason, STOP_MAX)
            self.assertEqual(st.generated_tokens, 1)
            self.assertGreaterEqual(calls['encode'], 2)  # query + actual
            self.assertEqual(calls['decode'], 2)         # query + actual
            self.assertEqual(calls['pieces'], [GOLDEN_TOKENS[0]])
            self.assertEqual(list(out[:1]), [GOLDEN_TOKENS[0]])
            self.assertEqual(txt.raw[:tlen.value],
                             b'<m:' + str(GOLDEN_TOKENS[0]).encode() + b'>')
            L.mmx_generate_v07_destroy(gen)
            self.h.destroy_session(sess)
            self.h.close_model(model)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)


if __name__ == '__main__':
    unittest.main(verbosity=2)
