#!/usr/bin/env python3
"""MicroMaxxer v0.8 real-model session tests: exact backend equals v0.7
reference, INT8/INT4 logits and greedy tokens vs exact, transactional cancel /
rollback / reset / multi-turn, per-backend memory accounting vs budget.

Runs the real 2B model; intended for scripts/v06-safe-run.sh with
MMX_TEST_MEMORY_MAX=1280M (Stage 0.2 full-residency operating point)."""
import ctypes as c
import json
import math
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    EvalStats, F32P, KV_BYTES_PER_TOKEN, MMX_E_CANCELLED, MMX_E_INVALID,
    MMX_E_RANGE, MMX_OK, SENTINEL, VOCAB,
)
from v08_common import (  # noqa: E402
    KIND_EXACT, KIND_INT4, KIND_INT8, KIND_SHARED, V08Harness, parse_v08_paths,
)

# Existing v0.7 thresholds stay untouched and are reused for the v0.8 EXACT
# backend (it executes the same block math through the cache abstraction).
PATH_ATOL = 1.0e-4
PATH_RTOL = 1.0e-4
LOGIT_ATOL = 1.0e-2
LOGIT_RTOL = 5.0e-3

# Declared v0.8 compressed tolerances (measured values written to
# /tmp/opencode/v08_session_metrics.json when MMX_V08_METRICS is set).
INT8_LOGIT_MAX_ABS = 0.25
INT8_LOGIT_REL_RMS = 0.02
INT4_LOGIT_MAX_ABS = 0.75
INT4_LOGIT_REL_RMS = 0.08
PROMPT = [760, 6511, 314, 9338, 369]
NEXT_TOKENS = [11751, 13]
CAT_KV = 7
CAT_META = 3
CAT_CACHE = 2


def max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def rel_rms(a, b):
    num = sum((x - y) ** 2 for x, y in zip(a, b))
    den = sum(y * y for y in b)
    return math.sqrt(num / max(den, 1e-30))


def argmax(x):
    return max(range(len(x)), key=lambda i: x[i])


def eval_session(h, sess, tokens, with_logits=True, logits_cap=VOCAB,
                 sentinel=False):
    n = len(tokens)
    tarr = (c.c_int32 * n)(*tokens)
    if with_logits:
        logits = (c.c_float * logits_cap)(
            *([SENTINEL] * logits_cap if sentinel else [0.0] * logits_cap))
        ptr = c.cast(logits, F32P)
        cap = logits_cap
    else:
        logits = None
        ptr = None
        cap = 0
    st = EvalStats()
    rc = h.lib.mmx_session_v06_eval(sess, tarr, n, ptr, cap, c.byref(st))
    return rc, logits, st


PATHS = parse_v08_paths()


class SessionV08Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = PATHS
        cls.h = V08Harness(*cls.paths)
        cls.h.load_descs()
        cls.metrics = {}

    def _open(self, budget, capacity=64):
        rc, model, err = self.h.open_model(budget, capacity=capacity)
        self.assertEqual(rc, MMX_OK, f'open model err={err}')
        return model

    def _session(self, model, budget, kind=KIND_EXACT, **kw):
        rc, sess, err = self.h.create_session_v08(model, budget, kind=kind,
                                                  **kw)
        self.assertEqual(rc, MMX_OK, f'v08 create kind={kind} err={err}')
        return sess

    def tearDown(self):
        if getattr(self, 'metrics', None) and os.environ.get('MMX_V08_METRICS'):
            Path(os.environ['MMX_V08_METRICS']).write_text(
                json.dumps(self.metrics, indent=2))

    def test_exact_matches_v06_reference_and_memory_accounting(self):
        budget = self.h.budget(total=1 << 30, limits=[
            64 << 20, 8 << 20, 16 << 20, 8 << 20, 64 << 20, 64 << 20,
            64 << 20, 64 << 20, 64 << 20])
        try:
            model = self._open(budget, capacity=32)
            base = self.h.budget_stats(budget)
            base_total = base.total_current
            rc, s06, err = self.h.create_session(model, budget, prefill_chunk=16)
            self.assertEqual(rc, MMX_OK)
            kv_with_legacy = self.h.budget_stats(budget).current[CAT_KV]
            s08 = self._session(model, budget, kind=KIND_EXACT, prefill_chunk=16,
                                codec_path=None)
            rc6, l6, st6 = eval_session(self.h, s06, PROMPT)
            self.assertEqual(rc6, MMX_OK, f'v06 eval err={st6.error}')
            rc8, l8, st8 = eval_session(self.h, s08, PROMPT)
            self.assertEqual(rc8, MMX_OK, f'v08 exact eval err={st8.error}')
            self.assertEqual(st8.context_length_after, 5)
            d = max_abs(list(l8), list(l6))
            r = rel_rms(list(l8), list(l6))
            self.assertLessEqual(d, LOGIT_ATOL + LOGIT_RTOL * max(abs(x) for x in l6),
                                 f'v08 exact vs v06 max_abs={d} rel={r}')
            self.assertEqual(argmax(l8), argmax(l6))
            rc, ins = self.h.inspect_v08(s08)
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(ins.length, 5)
            self.assertEqual(ins.capacity, 32)
            self.assertEqual(ins.bytes_per_token, KV_BYTES_PER_TOKEN)
            bs = self.h.budget_stats(budget)
            # v0.8 exact data is charged on top of the legacy v0.6 session's KV.
            self.assertEqual(bs.current[CAT_KV], kv_with_legacy + ins.data_bytes)
            self.assertGreaterEqual(bs.current[CAT_META], ins.metadata_bytes)
            self.metrics['exact_vs_v06'] = dict(max_abs=d, rel_rms=r,
                                                bpt=ins.bytes_per_token)
            self.h.destroy_session(s06)
            self.h.destroy_session(s08)
            self.assertEqual(self.h.budget_stats(budget).total_current,
                             base_total)
            self.h.close_model(model)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)

    def test_quantized_backends_logits_greedy_and_transactions(self):
        budget = self.h.budget(total=1 << 30, limits=[
            64 << 20, 8 << 20, 16 << 20, 8 << 20, 64 << 20, 64 << 20,
            64 << 20, 64 << 20, 64 << 20])
        try:
            model = self._open(budget, capacity=32)
            base_total = self.h.budget_stats(budget).total_current
            exact = self._session(model, budget, kind=KIND_EXACT)
            rc, lex, st = eval_session(self.h, exact, PROMPT)
            self.assertEqual(rc, MMX_OK, f'exact err={st.error}')
            next_ex = argmax(lex)
            self.assertEqual(next_ex, NEXT_TOKENS[0],
                             f'exact greedy {next_ex} != golden {NEXT_TOKENS[0]}')
            # Feed one token so the next step attends over the cache history
            # (prefill-only evaluation attends only exact local rows and cannot
            # exercise compressed history).
            rc, lex2, st = eval_session(self.h, exact, NEXT_TOKENS[:1])
            self.assertEqual(rc, MMX_OK, f'exact cont err={st.error}')
            self.assertEqual(argmax(lex2), NEXT_TOKENS[1],
                             'exact continuation greedy mismatch')
            results = {}
            for kind, name, mabs_lim, rel_lim in (
                    (KIND_INT8, 'int8', INT8_LOGIT_MAX_ABS, INT8_LOGIT_REL_RMS),
                    (KIND_INT4, 'int4', INT4_LOGIT_MAX_ABS, INT4_LOGIT_REL_RMS)):
                sess = self._session(model, budget, kind=kind)
                rc, lg, st = eval_session(self.h, sess, PROMPT)
                self.assertEqual(rc, MMX_OK, f'{name} err={st.error}')
                prefill_d = max_abs(list(lg), list(lex))
                prefill_r = rel_rms(list(lg), list(lex))
                self.assertEqual(argmax(lg), next_ex,
                                 f'{name} greedy {argmax(lg)} != exact {next_ex}')
                # Cached-history step: quantized prompt rows + exact local row.
                rc, lg2, st = eval_session(self.h, sess, NEXT_TOKENS[:1])
                self.assertEqual(rc, MMX_OK, f'{name} cont err={st.error}')
                d = max_abs(list(lg2), list(lex2))
                r = rel_rms(list(lg2), list(lex2))
                self.assertEqual(argmax(lg2), NEXT_TOKENS[1],
                                 f'{name} cont greedy {argmax(lg2)} != '
                                 f'{NEXT_TOKENS[1]}')
                rc, ins = self.h.inspect_v08(sess)
                self.assertEqual(rc, MMX_OK)
                self.assertEqual(ins.length, 6)
                self.assertLessEqual(d, mabs_lim,
                                     f'{name} cont logit max abs {d}')
                self.assertLessEqual(r, rel_lim,
                                     f'{name} cont logit rel rms {r}')
                results[name] = dict(
                    max_abs=d, rel_rms=r,
                    prefill_max_abs=prefill_d, prefill_rel_rms=prefill_r,
                    bytes_per_token=ins.bytes_per_token,
                    data_bytes=ins.data_bytes,
                    metadata_bytes=ins.metadata_bytes,
                    scratch_bytes=ins.scratch_bytes,
                    attention_ns=ins.attention_ns,
                    quantize_ns=ins.quantize_ns)
                self.h.destroy_session(sess)
            self.metrics['quantized_vs_exact'] = results

            # INT8 transactional cancel/rollback/repeat/multi-turn/reset flow.
            cancel = c.c_int32(0)
            s = self._session(model, budget, kind=KIND_INT8,
                              cancel=c.byref(cancel), prefill_chunk=16)
            rc, _, st = eval_session(self.h, s, PROMPT[:2], with_logits=False)
            self.assertEqual(rc, MMX_OK, f'prefix err={st.error}')
            rc, l5a, st = eval_session(self.h, s, PROMPT[2:])
            self.assertEqual(rc, MMX_OK, f'logits4 err={st.error}')
            self.assertEqual(st.context_length_after, 5)
            # cancel before any state mutation
            cancel.value = 1
            rc, lc, stc = eval_session(self.h, s, NEXT_TOKENS[:1],
                                       sentinel=True)
            self.assertEqual(rc, MMX_E_CANCELLED)
            self.assertEqual(stc.error, MMX_E_CANCELLED)
            self.assertEqual(stc.context_length_after, 5)
            for i in range(VOCAB):
                self.assertEqual(lc[i], SENTINEL)
            rc, ins = self.h.inspect_v08(s)
            self.assertEqual(ins.length, 5)
            cancel.value = 0
            # rollback to 2, replay 2 tokens: logits must match pre-rollback
            self.assertEqual(self.h.rollback_v08(s, 2), MMX_OK)
            self.assertEqual(self.h.inspect_v08(s)[1].length, 2)
            rc, l5b, st = eval_session(self.h, s, PROMPT[2:])
            self.assertEqual(rc, MMX_OK, f'replay err={st.error}')
            self.assertLessEqual(max_abs(list(l5b), list(l5a)),
                                 LOGIT_ATOL + LOGIT_RTOL * max(abs(x) for x in l5a),
                                 'int8 rollback replay changed logits')
            # multi-turn continuation then rollback out of range rejected
            rc, l5, st = eval_session(self.h, s, NEXT_TOKENS[:1])
            self.assertEqual(rc, MMX_OK, f'continuation err={st.error}')
            self.assertEqual(st.context_length_after, 6)
            # Feeding the first generated token (" Paris") yields "." as the
            # next greedy token, matching the v0.7 golden sequence.
            self.assertEqual(argmax(l5), NEXT_TOKENS[1])
            self.assertEqual(self.h.rollback_v08(s, 7), MMX_E_RANGE)
            self.assertEqual(self.h.inspect_v08(s)[1].length, 6)
            # reset restores empty context and deterministic prefix logits
            self.assertEqual(self.h.reset_session(s), MMX_OK)
            rc, ins = self.h.inspect_v08(s)
            self.assertEqual(ins.length, 0)
            rc, l5c, st = eval_session(self.h, s, PROMPT)
            self.assertEqual(rc, MMX_OK, f'post-reset err={st.error}')
            self.assertLessEqual(max_abs(list(l5c), list(l5a)),
                                 LOGIT_ATOL + LOGIT_RTOL * max(abs(x) for x in l5a),
                                 'reset+replay changed int8 logits')
            self.h.destroy_session(s)
            self.h.destroy_session(exact)
            self.assertEqual(self.h.budget_stats(budget).total_current,
                             base_total)
            self.h.close_model(model)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)

    def test_v08_config_validation(self):
        budget = self.h.budget(total=1 << 30)
        try:
            model = self._open(budget, capacity=16)
            base = self.h.budget_stats(budget).total_current
            for kw in (dict(prefill_chunk=17), dict(kind=99),
                       dict(kind=KIND_INT4, int4_group=7),
                       dict(kind=KIND_SHARED, codec_path=None)):
                rc, s, err = self.h.create_session_v08(model, budget, **kw)
                self.assertNotEqual(rc, MMX_OK, kw)
                self.assertFalse(s.value)
                self.assertEqual(self.h.budget_stats(budget).total_current,
                                 base)
            self.assertEqual(self.h.lib.mmx_session_v08_create(
                None, budget, None, None, None), MMX_E_INVALID)
            self.assertEqual(self.h.lib.mmx_session_v08_inspect(None, None),
                             MMX_E_INVALID)
            self.assertEqual(self.h.lib.mmx_session_v08_rollback(None, 0),
                             MMX_E_INVALID)
            self.h.close_model(model)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)


if __name__ == '__main__':
    unittest.main(verbosity=2)
