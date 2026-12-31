#!/usr/bin/env python3
"""MicroMaxxer v0.6 Stage 2 session tests: lifecycle/budget holds, validation,
transactional failure/cancel rollback, reset, prefill/decode chunk equivalence,
logits_out=NULL path, chunked >16 within capacity, and full-model logits vs
the independent double-precision oracle path with declared tolerances."""
import ctypes as c
import math
import os
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    ATTN_TENSOR_NAMES, EvalStats, F32P, HIDDEN, KV_BYTES_PER_TOKEN, ProfileV06,
    LOGITS_BYTES, MMX_E_BUDGET, MMX_E_CANCELLED, MMX_E_INVALID, MMX_E_IO,
    MMX_E_RANGE, MMX_OK, REAL_MODEL, REC_STATE_BYTES_TOTAL, SENTINEL,
    VOCAB, V06Harness, assert_close, parse_paths,
)

# Declared full-model tolerances for logits against the independent
# double-precision oracle (all 24 layers, final norm, tied Q6_K head).
LOGIT_ATOL = 1.0e-2
LOGIT_RTOL = 5.0e-3
# Prefill-vs-sequential production paths should agree much more tightly.
PATH_ATOL = 1.0e-4
PATH_RTOL = 1.0e-4

CAT_META = 3
CAT_REC_STATE = 6
CAT_KV = 7


PATHS = parse_paths()

class SessionV06Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = V06Harness(*PATHS)
        cls.h.load_descs()

    # ---- helpers ------------------------------------------------------
    def _open(self, budget, capacity=32):
        rc, model, err = self.h.open_model(budget, capacity=capacity)
        self.assertEqual(rc, MMX_OK, f'model open err={err}')
        return model

    def _session(self, model, budget, chunk=16, cancel=None, flags=0):
        rc, sess, err = self.h.create_session(
            model, budget, prefill_chunk=chunk, cancel=cancel, flags=flags)
        self.assertEqual(rc, MMX_OK, f'session create err={err}')
        return sess

    def _eval_sentinel(self, sess, tokens, capacity=VOCAB, with_logits=True):
        n = len(tokens)
        tarr = (c.c_int32 * max(n, 1))(*tokens)
        if with_logits:
            logits = (c.c_float * capacity)(*([SENTINEL] * capacity))
            ptr = c.cast(logits, F32P)
            cap = capacity
        else:
            logits = None
            ptr = None
            cap = 0
        st = EvalStats()
        rc = self.h.lib.mmx_session_v06_eval(sess, tarr, n, ptr, cap,
                                             c.byref(st))
        return rc, logits, st

    # ---- lifecycle, config, budget holds ------------------------------
    def test_session_lifecycle_config_and_budget_holds(self):
        budget = self.h.budget()
        try:
            model = self._open(budget, capacity=32)
            sess = self._session(model, budget, chunk=0)
            st = self.h.budget_stats(budget)
            meta_bytes = 4096 + len(os.fsencode(REAL_MODEL)) + 1
            self.assertEqual(st.current[CAT_REC_STATE], REC_STATE_BYTES_TOTAL)
            self.assertEqual(st.current[CAT_KV], 32 * KV_BYTES_PER_TOKEN)
            self.assertEqual(st.current[CAT_META], 65536 + meta_bytes)
            self.assertEqual(
                st.total_current,
                65536 + REC_STATE_BYTES_TOTAL + 32 * KV_BYTES_PER_TOKEN + meta_bytes)

            self.assertEqual(self.h.reset_session(sess), MMX_OK)
            self.h.destroy_session(sess)
            self.assertEqual(self.h.budget_stats(budget).total_current, 65536)
            self.h.close_model(model)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)

            # Config validation (no compute).
            model = self._open(budget, capacity=32)
            for label, kw, want in [
                ('flags', dict(flags=1), MMX_E_INVALID),
                ('chunk17', dict(prefill_chunk=17), MMX_E_INVALID),
            ]:
                with self.subTest(case=label):
                    rc, s, err = self.h.create_session(model, budget, **kw)
                    self.assertEqual(rc, want)
                    self.assertEqual(err, want)
                    self.assertFalse(s.value)
            self.assertEqual(
                self.h.lib.mmx_session_v06_create(None, budget, None, None, None),
                MMX_E_INVALID)
            self.assertEqual(self.h.lib.mmx_session_v06_reset(None), MMX_E_INVALID)
            self.assertEqual(
                self.h.lib.mmx_session_v06_destroy(None), None)
            self.assertEqual(self.h.budget_stats(budget).total_current, 65536)
            self.h.close_model(model)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)

    def test_session_create_budget_rejection_releases_holds(self):
        budget = self.h.budget()
        try:
            model = self._open(budget, capacity=32)
            tiny = self.h.budget(total=1 << 20, limits=[1 << 20] * 9)
            try:
                rc, sess, err = self.h.create_session(model, tiny)
                self.assertEqual(rc, MMX_E_BUDGET)
                self.assertEqual(err, MMX_E_BUDGET)
                self.assertFalse(sess.value)
                self.assertEqual(self.h.budget_stats(tiny).total_current, 0)
                self.assertGreater(
                    self.h.budget_stats(tiny).rejected_reservations, 0)
            finally:
                self.h.budget_destroy(tiny)
            self.h.close_model(model)
        finally:
            self.h.budget_destroy(budget)

    # ---- cheap validation failures ------------------------------------
    def test_eval_invalid_arguments_rejected_without_mutation(self):
        budget = self.h.budget()
        try:
            model = self._open(budget, capacity=8)
            sess = self._session(model, budget)
            # Null token_ids / zero count.
            st = EvalStats()
            rc = self.h.lib.mmx_session_v06_eval(sess, None, 0, None, 0,
                                                 c.byref(st))
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertEqual(st.error, MMX_E_INVALID)
            self.assertEqual(st.context_length_after, 0)
            rc, logits, st = self._eval_sentinel(sess, [], capacity=16)
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertEqual(st.context_length_after, 0)
            # Insufficient logits capacity.
            rc, logits, st = self._eval_sentinel(sess, [1], capacity=16)
            self.assertEqual(rc, MMX_E_RANGE)
            self.assertEqual(st.error, MMX_E_RANGE)
            self.assertEqual(list(logits), [SENTINEL] * 16)
            # Invalid token ids (negative, >= vocab).
            for tok in (-1, VOCAB, 0x7FFFFFFF):
                with self.subTest(tok=tok):
                    rc, logits, st = self._eval_sentinel(sess, [tok])
                    self.assertEqual(rc, MMX_E_RANGE)
                    self.assertEqual(st.error, MMX_E_RANGE)
                    self.assertEqual(st.tokens_evaluated, 0)
                    self.assertEqual(st.context_length_after, 0)
                    self.assertEqual(logits[0], SENTINEL)
            # Capacity overflow: capacity 8, request 9 tokens.
            rc, logits, st = self._eval_sentinel(sess, [1] * 9)
            self.assertEqual(rc, MMX_E_RANGE)
            self.assertEqual(st.tokens_evaluated, 0)
            self.assertEqual(st.context_length_after, 0)
            self.assertEqual(logits[0], SENTINEL)
            # Pre-cancelled session call.
            flag = c.c_int32(1)
            c_sess = self._session(model, budget, cancel=c.pointer(flag))
            rc, logits, st = self._eval_sentinel(c_sess, [9707])
            self.assertEqual(rc, MMX_E_CANCELLED)
            self.assertEqual(st.tokens_evaluated, 0)
            self.assertEqual(st.context_length_after, 0)
            self.assertEqual(logits[0], SENTINEL)
            flag.value = 0
            self.h.destroy_session(c_sess)
            self.assertEqual(self.h.budget_stats(budget).total_current,
                             65536 + REC_STATE_BYTES_TOTAL +
                             8 * KV_BYTES_PER_TOKEN + 4096 +
                             len(os.fsencode(REAL_MODEL)) + 1)
            self.h.destroy_session(sess)
            self.h.close_model(model)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)

    def test_eval_budget_rejection_transactional(self):
        # Budget with enough for model/session holds but not the eval shadow
        # recurrent-state category hold.
        limits = [4 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20, 1 << 20,
                  24 << 20, 4 << 20, 4 << 20]
        total = sum(limits)
        budget = self.h.budget(total=total, limits=limits)
        try:
            model = self._open(budget, capacity=4)
            sess = self._session(model, budget)
            rc, logits, st = self._eval_sentinel(sess, [9707])
            self.assertEqual(rc, MMX_E_BUDGET)
            self.assertEqual(st.error, MMX_E_BUDGET)
            self.assertEqual(st.tokens_evaluated, 0)
            self.assertEqual(st.context_length_after, 0)
            self.assertEqual(logits[0], SENTINEL)
            self.assertGreater(st.budget_rejected, 0)
            after = self.h.budget_stats(budget)
            self.assertEqual(after.current[CAT_REC_STATE], REC_STATE_BYTES_TOTAL)
            self.h.destroy_session(sess)
            self.h.close_model(model)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)

    # ---- transactional failure/cancel + oracle full model -------------
    def test_failure_cancel_rollback_oracle_logits_and_reset(self):
        budget = self.h.budget()
        try:
            model = self._open(budget, capacity=4)
            sess = self._session(model, budget)

            # Injected IO failure on the very first read: fast rollback.
            self.h.lib.mmx_fault_reset()
            self.h.lib.mmx_fault_set_io(3, 1, 0)
            rc, logits, st = self._eval_sentinel(sess, [9707])
            self.h.lib.mmx_fault_reset()
            self.assertEqual(rc, MMX_E_IO)
            self.assertEqual(st.error, MMX_E_IO)
            self.assertEqual(st.tokens_evaluated, 0)
            self.assertEqual(st.context_length_after, 0)
            self.assertEqual(list(logits), [SENTINEL] * VOCAB)
            holds = (65536 + REC_STATE_BYTES_TOTAL + 4 * KV_BYTES_PER_TOKEN +
                     4096 + len(os.fsencode(REAL_MODEL)) + 1)
            self.assertEqual(self.h.budget_stats(budget).total_current, holds)

            # Mid-eval cancel from a helper thread; state/logits untouched.
            cancel = c.c_int32(0)
            csess = self._session(model, budget, cancel=c.pointer(cancel))

            def _set_cancel():
                time.sleep(0.15)
                cancel.value = 1

            th = threading.Thread(target=_set_cancel)
            th.start()
            rc, logits, st = self._eval_sentinel(csess, [9707])
            th.join()
            cancel.value = 0
            if rc == MMX_E_CANCELLED:
                self.assertEqual(st.tokens_evaluated, 0)
                self.assertEqual(st.context_length_after, 0)
                self.assertEqual(list(logits), [SENTINEL] * VOCAB)
            else:
                # If the call completed before the flag was seen, reset and
                # re-run the cancel check deterministically with delay.
                self.assertEqual(rc, MMX_OK)
                self.assertEqual(self.h.reset_session(csess), MMX_OK)
                self.h.lib.mmx_fault_reset()
                self.h.lib.mmx_fault_set_io(5, -1, 800)
                # Fault mode 5 delays IO with cancel polling; set cancel via
                # a thread after 0.1s.
                cancel.value = 0
                th = threading.Thread(target=_set_cancel)
                th.start()
                rc, logits, st = self._eval_sentinel(csess, [9707])
                th.join()
                self.h.lib.mmx_fault_reset()
                cancel.value = 0
                self.assertEqual(rc, MMX_E_CANCELLED)
                self.assertEqual(st.context_length_after, 0)
                self.assertEqual(list(logits), [SENTINEL] * VOCAB)
            self.h.destroy_session(csess)
            self.assertEqual(self.h.budget_stats(budget).current[CAT_REC_STATE],
                             REC_STATE_BYTES_TOTAL)
            self.assertEqual(self.h.budget_stats(budget).total_current, holds)

            # Retry on the original session equals the independent full-model
            # oracle path for the same token.
            rc, logits, st = self._eval_sentinel(sess, [9707])
            self.assertEqual(rc, MMX_OK, f'eval err={st.error}')
            self.assertEqual(st.tokens_evaluated, 1)
            self.assertEqual(st.prefill_chunks, 1)
            self.assertEqual(st.context_length_after, 1)
            self.assertEqual(st.tokenizer_ns, 0)
            self.assertGreater(st.wall_ns, 0)
            self.assertGreater(st.weights_bytes_read, 0)
            self.assertGreater(st.budget_peak_bytes, 0)
            head_bytes = self.h.token_embd['bytes']
            embed_row_bytes = self.h.token_embd['bytes'] // self.h.token_embd['rows']
            # Tied head re-reads the token_embd storage bytes; the embedding
            # reads one row and the norm is read once (already in storage).
            expected_bytes = 1193884928 + embed_row_bytes
            self.assertEqual(st.weights_bytes_read, expected_bytes)
            got = list(logits)
            ref = self.h.oracle_full_logits([9707])
            worst = assert_close(self, got, ref, 'full-model logits',
                                 LOGIT_ATOL, LOGIT_RTOL)
            print(f'WORST_FULL_MODEL_LOGIT_ABS_DIFF={worst:.6e}', flush=True)
            self.assertLess(worst, LOGIT_ATOL + LOGIT_RTOL * 20.0)
            self.assertTrue(all(math.isfinite(v) for v in got))

            # Context overflow after one token leaves state/length/logits.
            rc, logits2, st2 = self._eval_sentinel(sess, [1, 2, 3, 4])
            self.assertEqual(rc, MMX_E_RANGE)
            self.assertEqual(st2.context_length_after, 1)
            self.assertEqual(list(logits2), [SENTINEL] * VOCAB)

            # Reset returns to zero state: same token yields identical logits
            # to a fresh session (compared with prior result).
            self.assertEqual(self.h.reset_session(sess), MMX_OK)
            rc, logits3, st3 = self._eval_sentinel(sess, [9707])
            self.assertEqual(rc, MMX_OK, f'post-reset err={st3.error}')
            self.assertEqual(st3.context_length_after, 1)
            assert_close(self, list(logits3), got, 'reset logits',
                         PATH_ATOL, PATH_RTOL)

            self.h.destroy_session(sess)
            self.h.close_model(model)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.lib.mmx_fault_reset()
            self.h.budget_destroy(budget)

    # ---- prefill / chunk equivalence & logits_out NULL ----------------
    def test_prefill_decode_equivalence_and_null_logits_path(self):
        budget = self.h.budget()
        try:
            model = self._open(budget, capacity=16)
            toks = [9707, 11, 22559, 13]
            # Session A: 4-token prefill in one call, with logits.
            sa = self._session(model, budget, chunk=16)
            rc, la, sta = self._eval_sentinel(sa, toks)
            self.assertEqual(rc, MMX_OK, f'session A err={sta.error}')
            self.assertEqual(sta.tokens_evaluated, 4)
            self.assertEqual(sta.prefill_chunks, 1)
            self.assertEqual(sta.context_length_after, 4)

            # Session B: 2-token prefill without logits, then 2-token decode
            # with logits (chunk equivalence 4 == 2+2, NULL path).
            sb = self._session(model, budget, chunk=16)
            rc, _, stb1 = self._eval_sentinel(sb, toks[:2], with_logits=False)
            self.assertEqual(rc, MMX_OK, f'session B1 err={stb1.error}')
            self.assertEqual(stb1.tokens_evaluated, 2)
            self.assertEqual(stb1.context_length_after, 2)
            rc, lb, stb2 = self._eval_sentinel(sb, toks[2:])
            self.assertEqual(rc, MMX_OK, f'session B2 err={stb2.error}')
            self.assertEqual(stb2.tokens_evaluated, 2)
            self.assertEqual(stb2.context_length_after, 4)
            # B1 skipped the LM head: 2 embedding rows, no head/norm bytes.
            embed_row = self.h.token_embd['bytes'] // self.h.token_embd['rows']
            self.assertEqual(
                stb1.weights_bytes_read,
                1193884928 - self.h.token_embd['bytes'] -
                self.h.output_norm['bytes'] + 2 * embed_row)
            # B2 includes the tied head for the final position.
            self.assertEqual(
                stb2.weights_bytes_read,
                1193884928 + 2 * embed_row)

            assert_close(self, list(lb), list(la),
                         'prefill 4 vs 2+2 logits', PATH_ATOL, PATH_RTOL)

            # 1-token decode continuation from both sessions matches.
            rc, la1, sta1 = self._eval_sentinel(sa, [9707])
            rc2, lb1, stb1b = self._eval_sentinel(sb, [9707])
            self.assertEqual(rc, MMX_OK, sta1.error)
            self.assertEqual(rc2, MMX_OK, stb1b.error)
            self.assertEqual(sta1.context_length_after, 5)
            self.assertEqual(stb1b.context_length_after, 5)
            assert_close(self, list(lb1), list(la1),
                         '1-token decode continuation', PATH_ATOL, PATH_RTOL)

            self.h.destroy_session(sa)
            self.h.destroy_session(sb)
            self.h.close_model(model)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)

    def test_workload_16_and_chunked_gt16_within_capacity(self):
        budget = self.h.budget()
        try:
            model = self._open(budget, capacity=32)
            toks16 = [(9707 + 31 * i) % VOCAB for i in range(16)]
            extra = [22559, 13]
            toks18 = toks16 + extra

            # Session C: 16-token prefill (no logits) + 2-token decode.
            sc = self._session(model, budget, chunk=16)
            rc, _, stc1 = self._eval_sentinel(sc, toks16, with_logits=False)
            self.assertEqual(rc, MMX_OK, f'16-token prefill err={stc1.error}')
            self.assertEqual(stc1.tokens_evaluated, 16)
            self.assertEqual(stc1.prefill_chunks, 1)
            self.assertEqual(stc1.context_length_after, 16)
            rc, lc, stc2 = self._eval_sentinel(sc, extra)
            self.assertEqual(rc, MMX_OK, f'2-token decode err={stc2.error}')
            self.assertEqual(stc2.tokens_evaluated, 2)
            self.assertEqual(stc2.prefill_chunks, 1)
            self.assertEqual(stc2.context_length_after, 18)

            # Session D: 18 tokens chunked at 4 => 5 chunks (4*4 + 2).
            sd = self._session(model, budget, chunk=4)
            rc, ld, std = self._eval_sentinel(sd, toks18)
            self.assertEqual(rc, MMX_OK, f'chunked 18 err={std.error}')
            self.assertEqual(std.tokens_evaluated, 18)
            self.assertEqual(std.prefill_chunks, 5)
            self.assertEqual(std.context_length_after, 18)

            assert_close(self, list(ld), list(lc),
                         'chunked 18 vs 16+2 logits', 5e-4, 5e-4)
            # Capacity overflow (32) rejected before mutation.
            rc, _, sto = self._eval_sentinel(sd, [1] * 15)
            self.assertEqual(rc, MMX_E_RANGE)
            self.assertEqual(sto.context_length_after, 18)

            self.h.destroy_session(sc)
            self.h.destroy_session(sd)
            self.h.close_model(model)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)


if __name__ == '__main__':
    unittest.main(verbosity=2)
