#!/usr/bin/env python3
"""MicroMaxxer v0.8 shared cross-layer codec end-to-end (real model):
capture post-RoPE K/V from the frozen 2B model, train the native C++ int4
codec on CPU, open a SHARED session, compare logits/greedy against EXACT,
exercise coded-history attention, rollback and budget cleanup.
Intended for scripts/v06-safe-run.sh with MMX_TEST_MEMORY_MAX=1280M."""
import ctypes as c
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    EvalStats, F32P, MMX_E_INVALID, MMX_OK, VOCAB,
)
from v08_common import (  # noqa: E402
    KIND_EXACT, KIND_SHARED, V08Harness, parse_v08_paths,
)

PROMPT = [760, 6511, 314, 9338, 369]
NEXT = [11751]  # " Paris"
_CONT = [11751, 13, 198, 760, 6511, 314, 9338, 369, 11751]
# Cover the prompt and its continuation so the tiny CPU feasibility
# codec sees the real model's K/V distribution at these positions.
TRAIN_TOKENS = (PROMPT + NEXT + _CONT[1:]) * 2
SHARED_LOGIT_REL_RMS = 0.35
SHARED_LOGIT_MAX_ABS = 6.0


def eval_sess(h, sess, tokens, with_logits=True):
    n = len(tokens)
    tarr = (c.c_int32 * n)(*tokens)
    if with_logits:
        logits = (c.c_float * VOCAB)()
        ptr = c.cast(logits, F32P)
        cap = VOCAB
    else:
        logits, ptr, cap = None, None, 0
    st = EvalStats()
    rc = h.lib.mmx_session_v06_eval(sess, tarr, n, ptr, cap, c.byref(st))
    return rc, logits, st


def argmax(x):
    return max(range(len(x)), key=lambda i: x[i])


def rel_rms(a, b):
    num = sum((x - y) ** 2 for x, y in zip(a, b))
    den = sum(y * y for y in b)
    return math.sqrt(num / max(den, 1e-30))


def max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


PATHS = parse_v08_paths()


class SharedCodecV08Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = PATHS
        cls.h = V08Harness(*cls.paths)
        cls.h.load_descs()

    def test_capture_train_shared_session(self):
        h = self.h
        budget = h.budget(total=1 << 30, limits=[
            64 << 20, 8 << 20, 16 << 20, 8 << 20, 64 << 20, 64 << 20,
            64 << 20, 64 << 20, 64 << 20])
        metrics = {}
        try:
            rc, model, err = h.open_model(budget, capacity=32)
            self.assertEqual(rc, MMX_OK, f'open err={err}')
            base_total = h.budget_stats(budget).total_current
            # Capture post-RoPE K/V for all 6 attention layers.
            rc, k, v, st = h.capture_kv(model, budget, TRAIN_TOKENS)
            self.assertEqual(rc, MMX_OK, f'capture err={st.error}')
            self.assertEqual(st.tokens_evaluated, len(TRAIN_TOKENS))
            self.assertTrue(all(math.isfinite(x) for x in k))
            self.assertTrue(all(math.isfinite(x) for x in v))
            self.assertEqual(h.budget_stats(budget).total_current, base_total)
            metrics['capture_tokens'] = len(TRAIN_TOKENS)

            with tempfile.TemporaryDirectory() as td:
                # 1. train codec on captured real K/V (model weights frozen)
                cpath = Path(td) / 'real_codec.bin'
                rc, cst = h.train_codec(k, v, len(TRAIN_TOKENS), 64, 16, 2, 7,
                                        cpath)
                self.assertEqual(rc, MMX_OK, f'codec train rc={rc}')
                self.assertEqual(cst.status, MMX_OK)
                self.assertTrue(cst.codec_bytes > 0)
                self.assertTrue(math.isfinite(cst.relative_error))
                self.assertLessEqual(cst.relative_error,
                                     cst.baseline_error + 1e-6)
                metrics['codec'] = dict(
                    m_vars=cst.m_vars, levels=cst.levels,
                    codec_bytes=cst.codec_bytes,
                    relative_error=cst.relative_error,
                    baseline_error=cst.baseline_error)
                self.assertTrue(cpath.exists())

                # 2. exact vs shared sessions on the same real model
                rc, sex, err = h.create_session_v08(
                    model, budget, kind=KIND_EXACT, prefill_chunk=16)
                self.assertEqual(rc, MMX_OK)
                rc, ssh, err = h.create_session_v08(
                    model, budget, kind=KIND_SHARED, prefill_chunk=16,
                    recent_window=2, sinks=1, codec_path=str(cpath))
                self.assertEqual(rc, MMX_OK, f'shared create err={err}')
                rc, l_ex, st = eval_sess(h, sex, PROMPT)
                self.assertEqual(rc, MMX_OK, f'exact err={st.error}')
                rc2, l_sh, st2 = eval_sess(h, ssh, PROMPT)
                self.assertEqual(rc2, MMX_OK, f'shared err={st2.error}')
                # The 5-token prompt is prefilled in one chunk, so its queries
                # attend the local exact chunk rows (past=0): exact path only.
                d_warm = max_abs(list(l_sh), list(l_ex))
                self.assertLessEqual(d_warm, 5e-3,
                                     f'shared exact-window logits drift {d_warm}')
                self.assertEqual(argmax(l_sh), argmax(l_ex))

                # Next token at position 5: history has sinks=token 0,
                # window=2 (tokens 3,4), and coded tokens 1,2.
                rc, l_ex1, st = eval_sess(h, sex, NEXT)
                self.assertEqual(rc, MMX_OK, f'exact next err={st.error}')
                rc, l_sh1, st = eval_sess(h, ssh, NEXT)
                self.assertEqual(rc, MMX_OK, f'shared next err={st.error}')
                self.assertEqual(st.context_length_after, 6)
                r = rel_rms(list(l_sh1), list(l_ex1))
                d = max_abs(list(l_sh1), list(l_ex1))
                metrics['shared_logits'] = dict(rel_rms=r, max_abs=d,
                                                exact_greedy=argmax(l_ex1),
                                                shared_greedy=argmax(l_sh1))
                self.assertTrue(all(math.isfinite(x) for x in l_sh1))
                self.assertLessEqual(r, SHARED_LOGIT_REL_RMS)
                self.assertLessEqual(d, SHARED_LOGIT_MAX_ABS)
                self.assertEqual(argmax(l_sh1), argmax(l_ex1),
                                 'shared coded attention changed greedy token')

                rc, ins = h.inspect_v08(ssh)
                self.assertEqual(rc, MMX_OK)
                self.assertEqual(ins.length, 6)
                self.assertEqual(ins.codec_bytes, cst.codec_bytes)
                self.assertGreater(ins.query_count, 0)
                metrics['shared_cache'] = dict(
                    bytes_per_token=ins.bytes_per_token,
                    data_bytes=ins.data_bytes,
                    metadata_bytes=ins.metadata_bytes,
                    scratch_bytes=ins.scratch_bytes,
                    codec_bytes=ins.codec_bytes,
                    quantize_ns=ins.quantize_ns,
                    attention_ns=ins.attention_ns)

                # 3. shared rollback replays prefix into a clean shared state
                self.assertEqual(h.rollback_v08(ssh, 3), MMX_OK)
                self.assertEqual(h.inspect_v08(ssh)[1].length, 3)
                self.assertEqual(h.rollback_v08(ssh, 99), -2)  # MMX_E_RANGE
                self.assertEqual(h.reset_session(ssh), MMX_OK)
                self.assertEqual(h.inspect_v08(ssh)[1].length, 0)

                h.destroy_session(ssh)
                h.destroy_session(sex)
                self.assertEqual(h.budget_stats(budget).total_current,
                                 base_total)
                h.close_model(model)
                self.assertEqual(h.budget_stats(budget).total_current, 0)
            if os.environ.get('MMX_V08_METRICS'):
                Path(os.environ['MMX_V08_METRICS']).write_text(
                    json.dumps(metrics, indent=2))
        finally:
            h.budget_destroy(budget)


if __name__ == '__main__':
    unittest.main(verbosity=2)
