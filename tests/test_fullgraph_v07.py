#!/usr/bin/env python3
"""MicroMaxxer v0.7 Task 1 — full-graph numerical verification.

Verifies all 248,320 logits of the native 24-block forward engine against the
independent double-precision oracle path for 1/2/4/8/16 tokens, persistent
continuation, chunked vs sequential prefill, reset/retry, transactional
failure/cancellation rollback at different streaming stages, and AVX2 vs
forced-scalar execution. Writes results/v07-task1-verification.json.
"""
import array
import ctypes as c
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    ATTENTION_BLOCKS, BLOCK_COUNT, CONV_STATE_FLOATS, EvalStats, F32P,
    HIDDEN, KV_BYTES_PER_TOKEN, KV_WIDTH, MMX_E_CANCELLED, MMX_E_EOF,
    MMX_E_IO, MMX_OK, REAL_MODEL, REC_STATE_BYTES_TOTAL, REC_STATE_FLOATS,
    RECURRENT_BLOCKS, SENTINEL, SessionConfig, VOCAB, V06Harness, parse_paths,
)
import recurrent_v05 as rv  # noqa: E402
import attention_v05 as av  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

PATHS = parse_paths()

TOKENS16 = [9707, 11, 22559, 13, 760, 6511, 314, 9338,
            369, 11, 1814, 0, 198, 9419, 11, 1814]
PREFIX_LENGTHS = (1, 2, 4, 8, 16)

# Tolerances preserved from v0.6; never weakened.
LOGIT_ATOL = 1.0e-2
LOGIT_RTOL = 5.0e-3
PATH_ATOL = 1.0e-4
PATH_RTOL = 1.0e-4
CHUNK_ATOL = 5.0e-4
CHUNK_RTOL = 5.0e-4
PARITY_ATOL = 1.0e-6
PARITY_RTOL = 1.0e-5

CAT_REC_STATE = 6
CAT_KV = 7

REPORT = {
    'schema': 'micromaxxer-v07-task1-verification-v1',
    'tolerances': {
        'oracle_logits': {'atol': LOGIT_ATOL, 'rtol': LOGIT_RTOL},
        'path_equivalence': {'atol': PATH_ATOL, 'rtol': PATH_RTOL},
        'chunked_vs_sequential': {'atol': CHUNK_ATOL, 'rtol': CHUNK_RTOL},
        'scalar_parity': {'atol': PARITY_ATOL, 'rtol': PARITY_RTOL},
        'rel_error_denominator': 'max(|ref|, 1e-6); also reports rel for |ref|>=0.01',
    },
    'tests': {},
}

failures = []


def compare_logits(test, got, ref, label, atol, rtol):
    """Per-element check over all hidden-size logits. Returns error summary."""
    if len(got) != len(ref):
        test.fail(f'{label}: length mismatch got={len(got)} ref={len(ref)}')
    max_abs = 0.0
    max_rel = 0.0
    max_rel_meaningful = 0.0
    worst_idx = -1
    worst_got = 0.0
    worst_ref = 0.0
    failed = None
    for i in range(len(ref)):
        a = float(got[i])
        b = float(ref[i])
        if not math.isfinite(a):
            test.fail(f'{label}[{i}]: non-finite value {a!r}')
        if not math.isfinite(b):
            test.fail(f'{label}[{i}]: non-finite reference {b!r}')
        d = abs(a - b)
        rel = d / max(abs(b), 1.0e-6)
        if d > max_abs:
            max_abs = d
            worst_idx = i
            worst_got = a
            worst_ref = b
        if rel > max_rel:
            max_rel = rel
        if abs(b) >= 0.01 and rel > max_rel_meaningful:
            max_rel_meaningful = rel
        if failed is None and d > atol + rtol * abs(b):
            failed = (i, a, b, d, atol + rtol * abs(b))
    if failed is not None:
        i, a, b, d, thr = failed
        test.fail(f'{label}[{i}]: got={a!r} ref={b!r} abs={d:.3e} thr={thr:.3e}')
    return {
        'label': label,
        'count': len(ref),
        'atol': atol,
        'rtol': rtol,
        'max_abs': max_abs,
        'max_rel': max_rel,
        'max_rel_abs_ref_ge_0p01': max_rel_meaningful,
        'worst_index': worst_idx,
        'worst_got': worst_got,
        'worst_ref': worst_ref,
        'worst_abs': abs(worst_got - worst_ref),
    }


def max_abs_diff(a, b):
    worst = 0.0
    idx = -1
    for i in range(len(a)):
        d = abs(float(a[i]) - float(b[i]))
        if d > worst:
            worst = d
            idx = i
    return worst, idx


def oracle_stream(h, token_ids):
    """Independent incremental oracle: persists 18 recurrent states and 6 KV
    caches across all positions and snapshots all 248,320 logits at each one."""
    h.load_descs()
    path_b = os.fsencode(str(REAL_MODEL))
    rec_params = {b: rv.OracleParams(path_b, h.rec_descs[b], 1, 1e-6)
                  for b in RECURRENT_BLOCKS}
    rec_state = {
        b: ((c.c_float * CONV_STATE_FLOATS)(),
            (c.c_float * REC_STATE_FLOATS)())
        for b in RECURRENT_BLOCKS
    }
    kv_state = {b: (None, None) for b in ATTENTION_BLOCKS}
    checkpoints = {}
    cur = None
    prefix_out_ns = []
    for pos, token_id in enumerate(token_ids):
        t0 = time.perf_counter()
        erc, hidden = h.oracle_embed_row(token_id)
        assert erc == 0, (pos, 'embed', erc)
        cur = (c.c_float * HIDDEN)(*hidden)
        for b in range(BLOCK_COUNT):
            out = (c.c_float * HIDDEN)()
            if b in RECURRENT_BLOCKS:
                conv, rec = rec_state[b]
                nconv = (c.c_float * CONV_STATE_FLOATS)()
                nrec = (c.c_float * REC_STATE_FLOATS)()
                io = rv.OracleIo()
                io.x = cur
                io.conv_in = conv
                io.rec_in = rec
                io.conv_out_state = nconv
                io.rec_out_state = nrec
                io.block_out = out
                rc = h.oracle_rec.oracle_qwen35_recurrent(
                    c.byref(rec_params[b]), c.byref(io))
                assert rc == 0, (pos, 'recurrent', b, rc)
                rec_state[b] = (nconv, nrec)
            else:
                kprev, vprev = kv_state[b]
                nlen = pos + 1
                nk = (c.c_float * (nlen * KV_WIDTH))()
                nv = (c.c_float * (nlen * KV_WIDTH))()
                p = av.OracleParams(path_b, h.attn_descs[b], 1, pos, 1e-6)
                io = av.OracleIo()
                io.x = cur
                io.k_cache_in = kprev
                io.v_cache_in = vprev
                io.k_cache_out = nk
                io.v_cache_out = nv
                io.block_out = out
                rc = h.oracle_attn.oracle_qwen35_attention(
                    c.byref(p), c.byref(io))
                assert rc == 0, (pos, 'attention', b, rc)
                kv_state[b] = (nk, nv)
            cur = out
        rc, normed = h.oracle_final_norm(cur)
        assert rc == 0, (pos, 'final_norm', rc)
        rc, logits = h.oracle_lm_head(normed)
        assert rc == 0, (pos, 'lm_head', rc)
        arr = array.array('f')
        arr.frombytes(bytes(logits))
        assert len(arr) == VOCAB
        assert all(math.isfinite(v) for v in arr)
        checkpoints[pos + 1] = arr
        prefix_out_ns.append(round((time.perf_counter() - t0) * 1e3, 3))

    n = len(token_ids)
    kv_info = {}
    for b in ATTENTION_BLOCKS:
        k, v = kv_state[b]
        assert len(k) == n * KV_WIDTH and len(v) == n * KV_WIDTH
        kv_info[str(b)] = {
            'rows': n,
            'width': KV_WIDTH,
            'k_floats': len(k),
            'v_floats': len(v),
            'k_finite': all(math.isfinite(x) for x in k),
            'v_finite': all(math.isfinite(x) for x in v),
        }
    rec_info = {}
    for b in RECURRENT_BLOCKS:
        conv, rec = rec_state[b]
        rec_info[str(b)] = {
            'conv_floats': len(conv),
            'rec_floats': len(rec),
            'conv_finite': all(math.isfinite(x) for x in conv),
            'rec_finite': all(math.isfinite(x) for x in rec),
        }
    return checkpoints, kv_info, rec_info, prefix_out_ns


class FullGraphV07Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = V06Harness(*PATHS)
        cls.h.load_descs()
        fn = cls.h.lib.mmx_session_v07_context_info
        fn.argtypes = [c.c_void_p, c.POINTER(c.c_uint64),
                       c.POINTER(c.c_uint64), c.POINTER(c.c_uint32)]
        fn.restype = c.c_int
        REPORT['config'] = {
            'model_path': str(REAL_MODEL),
            'model_file_bytes': REAL_MODEL.stat().st_size,
            'model_read_only': True,
            'token_sequence': TOKENS16,
            'prefix_lengths': list(PREFIX_LENGTHS),
            'vocab': VOCAB,
            'hidden': HIDDEN,
            'blocks': BLOCK_COUNT,
            'recurrent_blocks': len(RECURRENT_BLOCKS),
            'attention_blocks': len(ATTENTION_BLOCKS),
            'capacity': 16,
            'workers': 2,
            'buffers': 2,
            'prefill_chunk': 16,
            'host': {
                'platform': platform.platform(),
                'machine': platform.machine(),
                'processor': platform.processor(),
                'cpu_count': os.cpu_count(),
            },
            'build': 'build-v06 Release (-O3)',
            'python': sys.version.split()[0],
        }
        try:
            head = subprocess.run(['git', 'rev-parse', 'HEAD'],
                                  cwd=ROOT, capture_output=True, text=True,
                                  timeout=5).stdout.strip()
            dirty = bool(subprocess.run(['git', 'status', '--porcelain'],
                                        cwd=ROOT, capture_output=True,
                                        text=True, timeout=5).stdout.strip())
            REPORT['config']['git_head'] = head
            REPORT['config']['git_dirty'] = dirty
        except Exception:
            pass
        t0 = time.perf_counter()
        cls.checkpoints, cls.kv_info, cls.rec_info, cls.prefix_ns = \
            oracle_stream(cls.h, TOKENS16)
        cls.oracle_seconds = time.perf_counter() - t0
        REPORT['oracle'] = {
            'seconds': round(cls.oracle_seconds, 3),
            'checkpoint_lengths': sorted(cls.checkpoints),
            'logits_per_checkpoint': VOCAB,
            'per_position_oracle_ms': cls.prefix_ns,
            'attention_kv_caches': cls.kv_info,
            'recurrent_state_count': len(cls.rec_info),
            'recurrent_states': cls.rec_info,
            'all_oracle_logits_finite': True,
        }

    def _budget(self):
        limits = [64 << 20, 8 << 20, 8 << 20, 32 << 20, 16 << 20, 16 << 20,
                  64 << 20, 16 << 20, 32 << 20]
        return self.h.budget(total=192 << 20, limits=limits)

    def _open(self, budget, capacity=16, chunk=16):
        rc, model, err = self.h.open_model(budget, capacity=capacity)
        self.assertEqual(rc, MMX_OK, f'model open err={err}')
        rc, sess, err = self.h.create_session(model, budget,
                                              prefill_chunk=chunk)
        self.assertEqual(rc, MMX_OK, f'session create err={err}')
        return model, sess

    def _eval(self, sess, tokens, logits=True):
        n = len(tokens)
        tarr = (c.c_int32 * n)(*tokens)
        if logits:
            out = (c.c_float * VOCAB)()
            rc = self.h.lib.mmx_session_v06_eval(
                sess, tarr, n, c.cast(out, F32P), VOCAB, c.byref(EvalStats()))
            return rc, out
        st = EvalStats()
        rc = self.h.lib.mmx_session_v06_eval(sess, tarr, n, None, 0,
                                             c.byref(st))
        return rc, st

    def _eval_stats(self, sess, tokens, logits_arr=None, with_logits=True):
        n = len(tokens)
        tarr = (c.c_int32 * n)(*tokens)
        st = EvalStats()
        if with_logits:
            out = logits_arr if logits_arr is not None else (c.c_float * VOCAB)()
            rc = self.h.lib.mmx_session_v06_eval(
                sess, tarr, n, c.cast(out, F32P), VOCAB, c.byref(st))
            return rc, out, st
        rc = self.h.lib.mmx_session_v06_eval(sess, tarr, n, None, 0,
                                             c.byref(st))
        return rc, None, st

    def _assert_sentinel(self, arr, label):
        for i in range(VOCAB):
            if arr[i] != SENTINEL:
                self.fail(f'{label}: logits[{i}] = {arr[i]!r}, expected sentinel')

    def _context_info(self, sess):
        length = c.c_uint64()
        capacity = c.c_uint64()
        chunk = c.c_uint32()
        rc = self.h.lib.mmx_session_v07_context_info(
            sess, c.byref(length), c.byref(capacity), c.byref(chunk))
        self.assertEqual(rc, MMX_OK)
        return length.value, capacity.value, chunk.value

    # ------------------------------------------------------------------
    def test_01_prefix_lengths_1_2_4_8_16_vs_oracle(self):
        """All 248,320 logits for fresh 1/2/4/8/16-token prefills."""
        budget = self._budget()
        entries = {}
        try:
            for L in PREFIX_LENGTHS:
                with self.subTest(length=L):
                    model, sess = self._open(budget, capacity=16)
                    try:
                        before = self.h.budget_stats(budget)
                        self.assertEqual(before.current[CAT_REC_STATE],
                                         REC_STATE_BYTES_TOTAL)
                        self.assertEqual(before.current[CAT_KV],
                                         16 * KV_BYTES_PER_TOKEN)
                        t0 = time.perf_counter()
                        rc, out, st = self._eval_stats(sess, TOKENS16[:L])
                        wall = time.perf_counter() - t0
                        self.assertEqual(rc, MMX_OK, f'L={L} err={st.error}')
                        self.assertEqual(st.tokens_evaluated, L)
                        self.assertEqual(st.prefill_chunks, 1)
                        self.assertEqual(st.context_length_after, L)
                        self.assertGreater(st.weights_bytes_read, 0)
                        self.assertEqual(
                            st.weights_bytes_read,
                            1193884928 + L * (self.h.token_embd['bytes'] //
                                              self.h.token_embd['rows']))
                        res = compare_logits(self, out, self.checkpoints[L],
                                             f'{L}-token logits', LOGIT_ATOL,
                                             LOGIT_RTOL)
                        res['wall_s'] = round(wall, 3)
                        res['weights_bytes_read'] = st.weights_bytes_read
                        res['budget_peak_bytes'] = st.budget_peak_bytes
                        res['tokens_evaluated'] = st.tokens_evaluated
                        res['prefill_chunks'] = st.prefill_chunks
                        entries[str(L)] = res
                    finally:
                        self.h.destroy_session(sess)
                        self.h.close_model(model)
                    self.assertEqual(
                        self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)
        REPORT['tests']['prefix_lengths_vs_oracle'] = entries
        print('PREFIX_LENGTHS_DONE', json.dumps(
            {k: (round(v['max_abs'], 9), v['worst_index'])
             for k, v in entries.items()}), flush=True)

    def test_02_persistent_continuation_vs_oracle(self):
        """One session continues 1+1+2+4+8 tokens to 16; checks every prefix."""
        budget = self._budget()
        model, sess = self._open(budget, capacity=16)
        entries = {}
        try:
            steps = [(1, 1), (2, 1), (3, 2), (4, 4), (5, 8)]
            pos = 0
            for step, count in steps:
                target = pos + count
                toks = TOKENS16[pos:target]
                t0 = time.perf_counter()
                rc, out, st = self._eval_stats(sess, toks)
                wall = time.perf_counter() - t0
                self.assertEqual(rc, MMX_OK, f'step {step} err={st.error}')
                self.assertEqual(st.tokens_evaluated, count)
                self.assertEqual(st.prefill_chunks, 1)
                self.assertEqual(st.context_length_after, target)
                res = compare_logits(self, out, self.checkpoints[target],
                                     f'continuation prefix {target}',
                                     LOGIT_ATOL, LOGIT_RTOL)
                res['chunk_tokens'] = count
                res['wall_s'] = round(wall, 3)
                res['weights_bytes_read'] = st.weights_bytes_read
                entries[str(target)] = res
                pos = target
            self.assertEqual(pos, 16)

            # Fresh 1-token eval against oracle (used as the continuity anchor).
            model2, sess2 = self._open(budget, capacity=16)
            rc, out_fresh1, stf = self._eval_stats(sess2, TOKENS16[:1])
            self.assertEqual(rc, MMX_OK)
            res_fresh = compare_logits(self, out_fresh1, self.checkpoints[1],
                                       'fresh 1-token', LOGIT_ATOL, LOGIT_RTOL)
            self.h.destroy_session(sess2)
            self.h.close_model(model2)
            entries['fresh_1_token'] = res_fresh
        finally:
            self.h.destroy_session(sess)
            self.h.close_model(model)
            self.h.budget_destroy(budget)

        # Determinism check across identical fresh sessions (same token).
        budget = self._budget()
        try:
            m1, s1 = self._open(budget, capacity=16)
            rc, out_a, _ = self._eval_stats(s1, TOKENS16[:2])
            self.assertEqual(rc, MMX_OK)
            self.h.destroy_session(s1)
            self.h.close_model(m1)
            m2, s2 = self._open(budget, capacity=16)
            rc, out_b, _ = self._eval_stats(s2, TOKENS16[:2])
            self.assertEqual(rc, MMX_OK)
            diff, idx = max_abs_diff(out_a, out_b)
            self.assertLessEqual(diff, 1.0e-6,
                                 f'determinism diff={diff:.3e} at {idx}')
            REPORT['determinism'] = {
                'identical_fresh_session_max_abs_diff': diff,
                'index': idx,
                'tokens': TOKENS16[:2],
                'budget_clean': True,
            }
            self.h.destroy_session(s2)
            self.h.close_model(m2)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)
        REPORT['tests']['persistent_continuation'] = entries
        print('PERSISTENT_DONE', json.dumps(
            {k: round(v['max_abs'], 9) for k, v in entries.items()
             if isinstance(v, dict)}), flush=True)

    def test_03_chunked_vs_sequential(self):
        """16 tokens with prefill_chunk=16 vs 8 vs 4 (chunk boundaries)."""
        budget = self._budget()
        results = {}
        arrays = {}
        try:
            for chunk in (16, 8, 4):
                model, s = self._open(budget, capacity=16, chunk=chunk)
                try:
                    t0 = time.perf_counter()
                    rc, out, st = self._eval_stats(s, TOKENS16)
                    wall = time.perf_counter() - t0
                    self.assertEqual(rc, MMX_OK, f'chunk={chunk} rc={st.error}')
                    self.assertEqual(st.tokens_evaluated, 16)
                    self.assertEqual(st.context_length_after, 16)
                    expected_chunks = (16 + chunk - 1) // chunk
                    self.assertEqual(st.prefill_chunks, expected_chunks)
                    results[str(chunk)] = {
                        'wall_s': round(wall, 3),
                        'prefill_chunks': st.prefill_chunks,
                        'weights_bytes_read': st.weights_bytes_read,
                        'budget_peak_bytes': st.budget_peak_bytes,
                    }
                    arrays[chunk] = out
                finally:
                    self.h.destroy_session(s)
                    self.h.close_model(model)
                self.assertEqual(self.h.budget_stats(budget).total_current, 0)
            seq = arrays[16]
            for chunk in (8, 4):
                res = compare_logits(self, arrays[chunk], seq,
                                     f'chunk={chunk} vs sequential',
                                     CHUNK_ATOL, CHUNK_RTOL)
                results[str(chunk)].update(res)
                res_o = compare_logits(self, arrays[chunk],
                                       self.checkpoints[16],
                                       f'chunk={chunk} vs oracle',
                                       LOGIT_ATOL, LOGIT_RTOL)
                results[str(chunk)]['vs_oracle'] = res_o
            res = compare_logits(self, seq, self.checkpoints[16],
                                 'sequential 16 vs oracle', LOGIT_ATOL,
                                 LOGIT_RTOL)
            results['16']['vs_oracle'] = res
            results['16'].update({k: v for k, v in res.items()
                                  if k not in ('wall_s',)})
            REPORT['tests']['chunked_vs_sequential'] = results
            print('CHUNKED_DONE', json.dumps(
                {k: round(v['max_abs'], 9) for k, v in results.items()
                 if isinstance(v, dict)}), flush=True)
        finally:
            self.h.budget_destroy(budget)

    def test_04_reset_failure_cancel_rollback(self):
        """Fault/cancel at multiple streaming stages preserve state; retry and
        reset match oracle/earlier results."""
        budget = self._budget()
        cancel = c.c_int32(0)
        rc0, model, merr = self.h.open_model(budget, capacity=8)
        self.assertEqual(rc0, MMX_OK, merr)
        rc0, sess, serr = self.h.create_session(model, budget,
                                                prefill_chunk=16,
                                                cancel=c.pointer(cancel))
        self.assertEqual(rc0, MMX_OK, serr)
        events = {}
        sentinel = (c.c_float * VOCAB)(*([SENTINEL] * VOCAB))
        try:
            self.h.lib.mmx_fault_reset()
            rc, out2, st2 = self._eval_stats(sess, TOKENS16[:2])
            self.assertEqual(rc, MMX_OK)
            res2 = compare_logits(self, out2, self.checkpoints[2],
                                  'rollback base 2 tokens', LOGIT_ATOL,
                                  LOGIT_RTOL)
            base2 = array.array('f')
            base2.frombytes(bytes(out2))
            self.assertEqual(self._context_info(sess), (2, 8, 16))
            events['base_2'] = res2

            def check_rollback(label, rc, out, st, want_rc, length_before):
                self.assertEqual(rc, want_rc, f'{label}: rc={rc}')
                self.assertEqual(st.error, want_rc, f'{label}: st.error')
                self._assert_sentinel(out, label)
                self.assertEqual(st.tokens_evaluated, 0)
                self.assertEqual(st.context_length_after, length_before)
                self.assertEqual(self._context_info(sess)[0], length_before)
                bs = self.h.budget_stats(budget)
                return {
                    'rc': rc,
                    'context_length_after': st.context_length_after,
                    'tokens_evaluated': st.tokens_evaluated,
                    'logits_untouched': True,
                    'budget_current': bs.total_current,
                }

            # Failure stage 1: very first weight read (EIO).
            before = self.h.budget_stats(budget).total_current
            self.h.lib.mmx_fault_reset()
            self.h.lib.mmx_fault_set_io(3, 1, 0)
            t0 = time.perf_counter()
            rc, out, st = self._eval_stats(sess, [TOKENS16[2]], sentinel)
            ev = check_rollback('fault_first_read', rc, out, st, MMX_E_IO, 2)
            ev.update({'mode': 3, 'count': 1, 'stage': 'first weight read',
                       'wall_s': round(time.perf_counter() - t0, 4),
                       'budget_before': before,
                       'budget_after': self.h.budget_stats(budget).total_current})
            events['fault_first_read'] = ev

            # Failure stage 2: after many tile reads, mid-graph.
            self.h.lib.mmx_fault_reset()
            self.h.lib.mmx_fault_set_io(3, 200, 0)
            t0 = time.perf_counter()
            rc, out, st = self._eval_stats(sess, [TOKENS16[2]], sentinel)
            ev = check_rollback('fault_mid_graph', rc, out, st, MMX_E_IO, 2)
            ev.update({'mode': 3, 'count': 200, 'stage': 'mid-graph tile read',
                       'wall_s': round(time.perf_counter() - t0, 4)})
            events['fault_mid_graph'] = ev

            # Failure stage 3: near the end of the graph (tied head / late blocks).
            self.h.lib.mmx_fault_reset()
            self.h.lib.mmx_fault_set_io(3, 1000, 0)
            t0 = time.perf_counter()
            rc, out, st = self._eval_stats(sess, [TOKENS16[2]], sentinel)
            ev = check_rollback('fault_late_graph', rc, out, st, MMX_E_IO, 2)
            ev.update({'mode': 3, 'count': 1000,
                       'stage': 'late-graph (head/last blocks) tile read',
                       'wall_s': round(time.perf_counter() - t0, 4)})
            events['fault_late_graph'] = ev

            # Failure stage: truncated read (EOF) at the first read.
            self.h.lib.mmx_fault_reset()
            self.h.lib.mmx_fault_set_io(4, 1, 0)
            rc, out, st = self._eval_stats(sess, [TOKENS16[2]], sentinel)
            ev = check_rollback('fault_eof', rc, out, st, MMX_E_EOF, 2)
            ev.update({'mode': 4, 'count': 1, 'stage': 'first read (EOF)'})
            events['fault_eof'] = ev
            self.h.lib.mmx_fault_reset()

            # Retry after all failures succeeds and continues from intact state.
            rc, out3, st3 = self._eval_stats(sess, [TOKENS16[2]])
            self.assertEqual(rc, MMX_OK, f'retry3 err={st3.error}')
            self.assertEqual(self._context_info(sess)[0], 3)
            res3 = compare_logits(self, out3, self.checkpoints[3],
                                  'retry after faults (prefix 3)', LOGIT_ATOL,
                                  LOGIT_RTOL)
            events['retry_after_faults_3'] = res3

            # Cancellation: pre-cancelled call returns without touching state.
            cancel.value = 1
            rc, out, st = self._eval_stats(sess, [TOKENS16[3]], sentinel)
            ev = check_rollback('cancel_pre', rc, out, st, MMX_E_CANCELLED, 3)
            ev['stage'] = 'pre-cancelled before eval'
            events['cancel_pre'] = ev
            cancel.value = 0

            # Mid-eval cancellation from a helper thread.
            def set_cancel():
                time.sleep(0.1)
                cancel.value = 1

            th = threading.Thread(target=set_cancel)
            t0 = time.perf_counter()
            th.start()
            rc, out, st = self._eval_stats(sess, [TOKENS16[3]], sentinel)
            th.join()
            cancel.value = 0
            ev = check_rollback('cancel_mid', rc, out, st, MMX_E_CANCELLED, 3)
            ev.update({'stage': 'mid-eval (thread after 0.1 s)',
                       'wall_s': round(time.perf_counter() - t0, 4)})
            events['cancel_mid'] = ev

            # Retry after cancellation succeeds with intact prefix state.
            rc, out4, st4 = self._eval_stats(sess, [TOKENS16[3]])
            self.assertEqual(rc, MMX_OK, f'retry4 err={st4.error}')
            self.assertEqual(self._context_info(sess)[0], 4)
            res4 = compare_logits(self, out4, self.checkpoints[4],
                                  'retry after cancel (prefix 4)', LOGIT_ATOL,
                                  LOGIT_RTOL)
            events['retry_after_cancel_4'] = res4

            # Reset returns to zero length and reproduces earlier prefix-2 logits.
            rc = self.h.reset_session(sess)
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(self._context_info(sess)[0], 0)
            rc, out2b, st2b = self._eval_stats(sess, TOKENS16[:2])
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(st2b.context_length_after, 2)
            self.assertEqual(st2b.tokens_evaluated, 2)
            res2b = compare_logits(self, out2b, self.checkpoints[2],
                                   'post-reset prefix 2 vs oracle',
                                   LOGIT_ATOL, LOGIT_RTOL)
            diff, idx = max_abs_diff(out2b, base2)
            self.assertLessEqual(diff, PATH_ATOL + PATH_RTOL * 20.0,
                                 f'reset determinism diff={diff:.3e} at {idx}')
            events['reset_prefix_2'] = {
                'oracle': res2b,
                'vs_initial_prefix_2_max_abs': diff,
                'vs_initial_prefix_2_index': idx,
                'context_length_after_reset': 0,
            }
            self.assertEqual(self._context_info(sess), (2, 8, 16))
        finally:
            self.h.lib.mmx_fault_reset()
            self.h.destroy_session(sess)
            self.h.close_model(model)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
            self.h.budget_destroy(budget)
        REPORT['tests']['reset_failure_cancel_rollback'] = events
        print('ROLLBACK_DONE', json.dumps(
            {k: v.get('max_abs', v.get('oracle', {}).get('max_abs',
              v.get('vs_initial_prefix_2_max_abs')))
             for k, v in events.items() if isinstance(v, dict)}), flush=True)

    def test_05_forced_scalar_vs_avx2_and_oracle(self):
        """AVX2 and MMX_FORCE_SCALAR=1 full-graph logits vs oracle."""
        L = self.h.lib
        budget = self._budget()
        prev = os.environ.get('MMX_FORCE_SCALAR')
        # Bind and query the runtime dispatch flags.
        for name in ('mmx_kernel_avx2_available_v05',
                     'mmx_kernel_avx2_selected_v05'):
            fn = getattr(L, name)
            fn.argtypes = []
            fn.restype = c.c_int
        os.environ.pop('MMX_FORCE_SCALAR', None)
        avx_kernel_sel = L.mmx_kernel_avx2_selected_v05()
        avx_q6k_sel = L.mmx_q6k_avx2_selected()
        avx_q6k_avail = L.mmx_q6k_avx2_available()
        os.environ['MMX_FORCE_SCALAR'] = '1'
        scalar_kernel_sel = L.mmx_kernel_avx2_selected_v05()
        scalar_q6k_sel = L.mmx_q6k_avx2_selected()
        os.environ.pop('MMX_FORCE_SCALAR', None)
        res = {
            'avx2_kernel_available': int(L.mmx_kernel_avx2_available_v05()),
            'avx2_kernel_selected_default': int(avx_kernel_sel),
            'avx2_q6k_available': int(avx_q6k_avail),
            'avx2_q6k_selected_default': int(avx_q6k_sel),
            'scalar_kernel_selected': int(scalar_kernel_sel),
            'scalar_q6k_selected': int(scalar_q6k_sel),
        }
        self.assertEqual(avx_kernel_sel, 1, 'AVX2 kernel not available')
        self.assertEqual(avx_q6k_sel, 1, 'AVX2 Q6_K not available')
        self.assertEqual(scalar_kernel_sel, 0, 'MMX_FORCE_SCALAR ignored')
        self.assertEqual(scalar_q6k_sel, 0, 'MMX_FORCE_SCALAR ignored (Q6K)')
        try:
            # AVX2 reference on 2-token prefix.
            model, sess = self._open(budget, capacity=16)
            t0 = time.perf_counter()
            rc, out_avx, st = self._eval_stats(sess, TOKENS16[:2])
            self.assertEqual(rc, MMX_OK, st.error)
            res['avx2'] = compare_logits(self, out_avx, self.checkpoints[2],
                                         'AVX2 2-token', LOGIT_ATOL,
                                         LOGIT_RTOL)
            res['avx2']['wall_s'] = round(time.perf_counter() - t0, 3)
            self.h.destroy_session(sess)
            self.h.close_model(model)

            # Forced scalar on the same 2-token prefix.
            os.environ['MMX_FORCE_SCALAR'] = '1'
            model, sess = self._open(budget, capacity=16)
            t0 = time.perf_counter()
            rc, out_sc, st = self._eval_stats(sess, TOKENS16[:2])
            self.assertEqual(rc, MMX_OK, st.error)
            res['forced_scalar'] = compare_logits(
                self, out_sc, self.checkpoints[2], 'forced scalar 2-token',
                LOGIT_ATOL, LOGIT_RTOL)
            res['forced_scalar']['wall_s'] = round(
                time.perf_counter() - t0, 3)
            # Scalar vs AVX2 production parity.
            res['scalar_vs_avx2'] = compare_logits(
                self, out_sc, out_avx, 'forced scalar vs AVX2',
                PARITY_ATOL, PARITY_RTOL)
            self.h.destroy_session(sess)
            self.h.close_model(model)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            if prev is None:
                os.environ.pop('MMX_FORCE_SCALAR', None)
            else:
                os.environ['MMX_FORCE_SCALAR'] = prev
            self.h.budget_destroy(budget)
        REPORT['tests']['forced_scalar_vs_avx2'] = res
        print('SCALAR_DONE', json.dumps({
            'scalar_vs_oracle_max_abs': res['forced_scalar']['max_abs'],
            'scalar_vs_avx2_max_abs': res['scalar_vs_avx2']['max_abs'],
            'avx2_vs_oracle_max_abs': res['avx2']['max_abs'],
        }), flush=True)


def tearDownModule():
    # Summarize pass/fail from unittest's result? Write always after tests.
    out_path = Path(os.environ.get(
        'MMX_V07_TASK1_JSON', ROOT / 'results' /
        'v07-task1-verification.json'))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    REPORT['written_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    with open(out_path, 'w') as f:
        json.dump(REPORT, f, indent=2, sort_keys=True)
        f.write('\n')
    print(f'WROTE_REPORT={out_path}', flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
