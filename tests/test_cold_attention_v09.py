#!/usr/bin/env python3
"""MicroMaxxer v0.9 Stage 2B1 streaming cold-block INT8 attention tests.

Covers committed-descriptor enumeration, exact cold-prefix coverage, one
query token decode over cold blocks + resident hot INT8 tail + local row,
comparison against the resident v0.8 INT8 oracle with identical source
codes/scales, online-softmax block/tail combination, block sizes, partial
blocks, boundary cases, faults/corruption/cancellation safety, bounded
scratch/budget accounting and scalar/AVX2 agreement."""
import ctypes as c
import math
import os
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v09_common import (  # noqa: E402
    CRC_INIT, ColdStoreHarness, Int8Dump, IO_FAULT_MODE_EINTR,
    IO_FAULT_MODE_ERROR, IO_FAULT_MODE_SHORT,
    IO_FAULT_MODE_SHORT_SET_CANCEL, IO_FAULT_MODE_SHORT_THEN_ERROR,
    IO_FAULT_OP_PREAD, MMX_E_BUDGET, MMX_E_CANCELLED, MMX_E_INVALID,
    MMX_E_IO, MMX_E_RANGE, MMX_E_STATE, MMX_OK,
    STORE_CODES_BYTES_PER_TOKEN, STORE_LAYERS,
    STORE_PAYLOAD_BYTES_PER_TOKEN, STORE_RECORD_HEADER_BYTES, STORE_WIDTH,
    crc64_final, crc64_update, ctypes_bytes, make_block_codearrays, put_u32,
    put_u64,
)

DEFAULT_LIB = ROOT / 'build-v06' / 'libmmx-tensor.so'
DEFAULT_DUMP = ROOT / 'build-v06' / 'libmmx-int8-dump-v09.so'
LIB_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LIB
DUMP_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_DUMP
if len(sys.argv) > 1:
    del sys.argv[1:3]

KW = STORE_WIDTH
KD = 256
QH = 8
HIDDEN = 2048
MASK32 = 0xFFFFFFFF

# Declared tolerances against the resident v0.8 INT8 oracle (identical codes,
# scales and local row; double online-softmax accumulation vs float history
# accumulation + normalized float probabilities). Stage 2A v0.8 test baseline
# for exact/INT8 attention drift is 2e-4 absolute; cold attention is far
# tighter because only the softmax bookkeeping order changes.
TOL_MAX_ABS = 1.5e-5
TOL_RMS = 3.0e-6
TOL_COSINE = 0.9999999


def align64(x):
    return (x + 63) & ~63


def expected_context_scratch(block_tokens):
    block = align64(block_tokens * 1040)
    state = align64(QH * KD * 8 + 2 * QH * 8)
    out = align64(HIDDEN * 4)
    return block, state, out, block + state + out


def metrics(a, b):
    la = list(a)
    lb = list(b)
    assert len(la) == len(lb)
    diffs = [x - y for x, y in zip(la, lb)]
    max_abs = max(abs(d) for d in diffs) if diffs else 0.0
    sq = sum(d * d for d in diffs)
    rms = math.sqrt(sq / len(diffs)) if diffs else 0.0
    na = math.sqrt(sum(x * x for x in la))
    nb = math.sqrt(sum(y * y for y in lb))
    if na == 0.0 and nb == 0.0:
        cos = 1.0
    elif na == 0.0 or nb == 0.0:
        cos = 0.0
    else:
        cos = sum(x * y for x, y in zip(la, lb)) / (na * nb)
    rel = rms / nb if nb > 0.0 else 0.0
    return dict(max_abs=max_abs, rms=rms, cosine=cos, rel_rms=rel)


class Fixture:
    pass


class ColdAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = ColdStoreHarness(LIB_PATH)
        cls.dump = Int8Dump(DUMP_PATH)

    def setUp(self):
        self.td = tempfile.TemporaryDirectory(prefix='mmx-coldattn-')
        self.dir = Path(self.td.name)
        self.budget = self.h.budget()
        self._closers = []
        self._path_counter = 0

    def tearDown(self):
        self.h.fault_set(None)
        for fn in reversed(self._closers):
            try:
                fn()
            except Exception:
                pass
        self._closers = []
        try:
            st = self.h.stats(self.budget)
            self.assertEqual(st.total_current, 0,
                             f'budget leak {st.total_current}')
        finally:
            self.h.L.mmx_budget_destroy(self.budget)
            self.td.cleanup()

    # -- resource helpers ------------------------------------------------
    def _track(self, fn):
        self._closers.append(fn)

    def _new_store(self, block_tokens, max_blocks, name=None):
        self._path_counter += 1
        path = self.dir / (name or f'cold-{self._path_counter}.mmxcold')
        rc, store, err = self.h.create(self.budget, path,
                                       block_tokens=block_tokens,
                                       max_blocks=max_blocks)
        self.assertEqual(rc, MMX_OK, f'store create rc={rc} err={err}')
        self._track(lambda: self.h.close(store))
        return store, path

    def _new_context(self, block_tokens, budget=None):
        rc, ctx, err = self.h.cold_attention_create(
            budget if budget is not None else self.budget, block_tokens)
        self.assertEqual(rc, MMX_OK, f'ctx create rc={rc} err={err}')
        self._track(lambda: self.h.cold_attention_destroy(ctx))
        return ctx

    def _new_int8_cache(self, capacity):
        rc, cache, err = self.h.kv_create_int8(self.budget, capacity)
        self.assertEqual(rc, MMX_OK, f'kv create rc={rc} err={err}')
        self._track(lambda: self.h.kv_destroy(cache))
        return cache

    def _commit_cold_blocks(self, store, oracle_cache, layers, cold_tokens,
                            block_tokens):
        self.assertEqual(self.h.begin(store), MMX_OK)
        for layer in layers:
            start = 0
            while start < cold_tokens:
                count = min(block_tokens, cold_tokens - start)
                drc, kc, vc, ks, vs = self.dump.dump(
                    oracle_cache, layer, start, count)
                self.assertEqual(drc, 0)
                rc = self.h.append(store, layer, start, count, kc, vc, ks, vs)
                self.assertEqual(rc, MMX_OK,
                                 f'append layer={layer} start={start} rc={rc}')
                start += count
        self.assertEqual(self.h.commit(store), MMX_OK)

    def _make_fixture(self, layer=0, cold_tokens=32, hot_tokens=16,
                      block_tokens=16, seed=1000, all_layers=False,
                      commit_layers=None, store=None, make_context=True,
                      oracle_append=True, q_std=0.5, k_std=1.0, v_std=1.0):
        rng = random.Random(seed)
        n_hist = cold_tokens + hot_tokens
        total = n_hist + 1
        k_layers = [[0.0] * (total * KW) for _ in range(STORE_LAYERS)]
        v_layers = [[0.0] * (total * KW) for _ in range(STORE_LAYERS)]
        target_layers = range(STORE_LAYERS) if all_layers else [layer]
        for l in target_layers:
            k_layers[l] = [rng.gauss(0.0, k_std) for _ in range(total * KW)]
            v_layers[l] = [rng.gauss(0.0, v_std) for _ in range(total * KW)]
        q_rope = [rng.gauss(0.0, q_std) for _ in range(HIDDEN)]

        # Resident v0.8 INT8 oracle over the full history [0, n_hist).
        oracle = self._new_int8_cache(max(n_hist + 1, 1))
        if n_hist > 0 and oracle_append:
            rc = self.h.kv_append(
                oracle, 0,
                [k_layers[l][:n_hist * KW] for l in range(STORE_LAYERS)],
                [v_layers[l][:n_hist * KW] for l in range(STORE_LAYERS)])
            self.assertEqual(rc, MMX_OK)

        hot_cache = None
        if hot_tokens > 0:
            hot_cache = self._new_int8_cache(hot_tokens + 1)
            rc = self.h.kv_append(
                hot_cache, 0,
                [k_layers[l][cold_tokens * KW:n_hist * KW]
                 for l in range(STORE_LAYERS)],
                [v_layers[l][cold_tokens * KW:n_hist * KW]
                 for l in range(STORE_LAYERS)])
            self.assertEqual(rc, MMX_OK)

        if store is None and cold_tokens > 0:
            layers_to_commit = (list(commit_layers)
                                if commit_layers is not None
                                else list(target_layers))
            n_blocks_per_layer = (cold_tokens + block_tokens - 1) // block_tokens
            store, store_path = self._new_store(
                block_tokens,
                max(4, len(layers_to_commit) * n_blocks_per_layer + 4))
            self._commit_cold_blocks(store, oracle, layers_to_commit,
                                     cold_tokens, block_tokens)
        else:
            store_path = None

        ctx = None
        if make_context:
            ctx = self._new_context(block_tokens)

        fx = Fixture()
        fx.layer = layer
        fx.cold_tokens = cold_tokens
        fx.hot_tokens = hot_tokens
        fx.block_tokens = block_tokens
        fx.n_hist = n_hist
        fx.k_layers = k_layers
        fx.v_layers = v_layers
        fx.q_rope = q_rope
        fx.oracle = oracle
        fx.hot_cache = hot_cache
        fx.store = store
        fx.store_path = store_path
        fx.ctx = ctx
        fx.local_k = k_layers[layer][n_hist * KW:(n_hist + 1) * KW]
        fx.local_v = v_layers[layer][n_hist * KW:(n_hist + 1) * KW]
        rc, ref = self.h.kv_attention(
            oracle, layer, q_rope, n_hist, fx.local_k, fx.local_v)
        self.assertEqual(rc, MMX_OK, f'oracle attention rc={rc}')
        fx.ref = list(ref)
        return fx

    def _decode(self, fx, layer=None, store=None, out=None, cancel=None,
                ctx=None, hot_tokens=None):
        layer = fx.layer if layer is None else layer
        return self.h.cold_attention_decode(
            ctx if ctx is not None else fx.ctx,
            store if store is not None else fx.store,
            layer, fx.cold_tokens, fx.q_rope,
            fx.hot_cache, fx.hot_tokens if hot_tokens is None else hot_tokens,
            fx.local_k, fx.local_v, out=out, cancel=cancel)

    def assert_close(self, out, ref, label, max_abs=TOL_MAX_ABS,
                     rms=TOL_RMS, cosine=TOL_COSINE):
        m = metrics(out, ref)
        self.assertLessEqual(
            m['max_abs'], max_abs,
            f'{label}: max_abs={m["max_abs"]:.3e} > {max_abs:.3e}')
        self.assertLessEqual(
            m['rms'], rms,
            f'{label}: rms={m["rms"]:.3e} > {rms:.3e}')
        self.assertGreaterEqual(
            m['cosine'], cosine,
            f'{label}: cosine={m["cosine"]:.9f} < {cosine:.9f}')
        return m

    # ------------------------------------------------------------------
    def test_enumeration_sorted_filters_pending_capacity_cancel(self):
        h = self.h
        store, _ = self._new_store(16, 64)
        info0 = h.inspect(store)
        self.assertEqual(info0.committed_blocks, 0)
        self.assertEqual(h.count_blocks(store, MASK32), (MMX_OK, 0))
        self.assertEqual(h.enumerate_blocks(store, MASK32), (MMX_OK, 0, []))

        blocks = [
            (0, 16, 16, make_block_codearrays(16, 1, 0, 16)),
            (1, 0, 16, make_block_codearrays(16, 2, 1, 0)),
            (0, 0, 16, make_block_codearrays(16, 3, 0, 0)),
            (0, 32, 8, make_block_codearrays(8, 4, 0, 32)),
        ]
        self.assertEqual(h.begin(store), MMX_OK)
        for layer, start, count, b in blocks:
            self.assertEqual(h.append(store, layer, start, count, *b), MMX_OK)
        # Pending blocks are invisible to count/enumerate.
        self.assertEqual(h.count_blocks(store, MASK32), (MMX_OK, 0))
        self.assertEqual(h.count_blocks(store, 0), (MMX_OK, 0))
        self.assertEqual(h.enumerate_blocks(store, MASK32), (MMX_OK, 0, []))
        self.assertEqual(h.commit(store), MMX_OK)
        mid = h.inspect(store)
        self.assertEqual(mid.committed_blocks, 4)
        self.assertEqual((mid.bytes_read, mid.read_calls), (0, 0))

        rc, c0 = h.count_blocks(store, 0)
        self.assertEqual((rc, c0), (MMX_OK, 3))
        self.assertEqual(h.count_blocks(store, 1), (MMX_OK, 1))
        self.assertEqual(h.count_blocks(store, 2), (MMX_OK, 0))
        self.assertEqual(h.count_blocks(store, MASK32), (MMX_OK, 4))

        # Sorted by (layer, start_token): record ids reflect append order.
        rc, n, descs = h.enumerate_blocks(store, 0)
        self.assertEqual((rc, n), (MMX_OK, 3))
        self.assertEqual([d['start_token'] for d in descs], [0, 16, 32])
        self.assertEqual([d['token_count'] for d in descs], [16, 16, 8])
        self.assertEqual([d['layer'] for d in descs], [0, 0, 0])
        self.assertEqual([d['record_id'] for d in descs], [3, 1, 4])
        for d in descs:
            self.assertGreaterEqual(d['record_offset'], 4096)
            self.assertGreater(d['record_length'], STORE_RECORD_HEADER_BYTES)
            self.assertNotEqual(d['checksum'], 0)

        rc, n, alld = h.enumerate_blocks(store, MASK32)
        self.assertEqual((rc, n), (MMX_OK, 4))
        self.assertEqual([(d['layer'], d['start_token']) for d in alld],
                         [(0, 0), (0, 16), (0, 32), (1, 0)])
        self.assertEqual([d['record_id'] for d in alld], [3, 1, 4, 2])

        # Count-only query and capacity shortfall semantics.
        rc, n, _ = h.enumerate_blocks(store, 0, out_null=True)
        self.assertEqual((rc, n), (MMX_OK, 3))
        rc, n, _ = h.enumerate_blocks(store, 0, capacity=2)
        self.assertEqual((rc, n), (MMX_E_RANGE, 3))

        # Invalid arguments.
        self.assertEqual(h.count_blocks(store, 6)[0], MMX_E_INVALID)
        self.assertEqual(h.enumerate_blocks(store, 6)[0], MMX_E_INVALID)
        self.assertEqual(h.count_blocks(None, 0)[0], MMX_E_INVALID)

        # Cancellation.
        cancel = c.c_int32(1)
        self.assertEqual(
            h.enumerate_blocks(store, 0, cancel=cancel)[0], MMX_E_CANCELLED)
        self.assertEqual(
            h.enumerate_blocks(store, MASK32, out_null=True,
                               cancel=cancel)[0], MMX_E_CANCELLED)
        cancel.value = 0
        rc, n, _ = h.enumerate_blocks(store, 0, cancel=cancel)
        self.assertEqual((rc, n), (MMX_OK, 3))

        # Enumeration is metadata-only: no payload read/bytes counters.
        after = h.inspect(store)
        self.assertEqual((after.bytes_read, after.read_calls),
                         (mid.bytes_read, mid.read_calls))

        # New pending block excluded until commit, then included in sort order.
        self.assertEqual(h.begin(store), MMX_OK)
        self.assertEqual(
            h.append(store, 0, 48, 16, *make_block_codearrays(16, 5, 0, 48)),
            MMX_OK)
        self.assertEqual(h.count_blocks(store, 0), (MMX_OK, 3))
        self.assertEqual(h.commit(store), MMX_OK)
        rc, n, descs = h.enumerate_blocks(store, 0)
        self.assertEqual((rc, n), (MMX_OK, 4))
        self.assertEqual([d['start_token'] for d in descs], [0, 16, 32, 48])

    # ------------------------------------------------------------------
    def test_cold_attention_matches_oracle_varied_configs(self):
        configs = [
            dict(block_tokens=16, cold=48, hot=16, layer=0, seed=101),
            dict(block_tokens=16, cold=40, hot=8, layer=4, seed=102),
            dict(block_tokens=32, cold=64, hot=32, layer=2, seed=103),
            dict(block_tokens=64, cold=128, hot=0, layer=5, seed=104),
            dict(block_tokens=128, cold=130, hot=2, layer=3, seed=105),
            dict(block_tokens=16, cold=16, hot=1, layer=1, seed=106),
            dict(block_tokens=16, cold=0, hot=20, layer=0, seed=107),
            dict(block_tokens=32, cold=0, hot=0, layer=2, seed=108),
        ]
        for cfg in configs:
            with self.subTest(**cfg):
                bt = cfg['block_tokens']
                cold, hot = cfg['cold'], cfg['hot']
                fx = self._make_fixture(
                    layer=cfg['layer'], cold_tokens=cold, hot_tokens=hot,
                    block_tokens=bt, seed=cfg['seed'])
                hot_before = None
                if fx.hot_cache is not None:
                    drc, kc0, vc0, ks0, vs0 = self.dump.dump(
                        fx.hot_cache, fx.layer, 0, cfg['hot'])
                    self.assertEqual(drc, 0)
                    hot_before = (ctypes_bytes(kc0), ctypes_bytes(vc0),
                                  ctypes_bytes(ks0), ctypes_bytes(vs0))
                before = self.h.stats(self.budget)
                rc, out = self._decode(fx)
                self.assertEqual(rc, MMX_OK)
                self.assert_close(out, fx.ref, f'cfg {cfg}')
                after = self.h.stats(self.budget)
                self.assertEqual(before.total_current, after.total_current)
                if hot_before is not None:
                    drc, kc1, vc1, ks1, vs1 = self.dump.dump(
                        fx.hot_cache, fx.layer, 0, cfg['hot'])
                    self.assertEqual(drc, 0)
                    self.assertEqual(
                        hot_before,
                        (ctypes_bytes(kc1), ctypes_bytes(vc1),
                         ctypes_bytes(ks1), ctypes_bytes(vs1)),
                        f'hot cache mutated for {cfg}')

                info = self.h.cold_attention_inspect(fx.ctx)
                expected_blocks = ((cold + bt - 1) // bt) if cold > 0 else 0
                self.assertEqual(info.block_tokens, bt)
                self.assertEqual(info.blocks_read, expected_blocks)
                self.assertEqual(info.block_read_calls, expected_blocks)
                self.assertEqual(info.cold_tokens_processed, cold)
                self.assertEqual(info.hot_tokens_processed, hot)
                self.assertEqual(info.last_blocks, expected_blocks)
                self.assertEqual(info.last_cold_tokens, cold)
                self.assertEqual(info.last_hot_tokens, hot)
                self.assertEqual(info.decode_calls, 1)
                if cold > 0:
                    expected_bytes = sum(
                        STORE_RECORD_HEADER_BYTES +
                        min(bt, cold - s) * STORE_PAYLOAD_BYTES_PER_TOKEN
                        for s in range(0, cold, bt))
                    self.assertEqual(info.bytes_read, expected_bytes)
                    self.assertGreater(info.checksum_ns, 0)
                    self.assertGreater(info.store_io_ns, 0)
                    self.assertGreater(info.read_io_ns, 0)
                else:
                    self.assertEqual(info.bytes_read, 0)

                blk, state, o, total = expected_context_scratch(bt)
                self.assertEqual(info.block_buffer_bytes, blk)
                self.assertEqual(info.state_bytes, state)
                self.assertEqual(info.output_bytes, o)
                self.assertEqual(info.scratch_bytes, total)

                # Repeated decode is bitwise deterministic.
                rc2, out2 = self._decode(fx)
                self.assertEqual(rc2, MMX_OK)
                self.assertEqual(ctypes_bytes(out), ctypes_bytes(out2))

                # Store metadata and hot cache contents are not mutated.
                if fx.store is not None:
                    si = self.h.inspect(fx.store)
                    self.assertEqual(si.committed_blocks, expected_blocks)
                    self.assertEqual(si.generation, 1)
                if fx.hot_cache is not None:
                    ki = self.h.kv_inspect(fx.hot_cache)
                    self.assertEqual(ki.length, hot)
                    self.assertEqual(ki.append_count, 1)
                    self.assertEqual(ki.attention_ns, 0)
                    self.assertEqual(ki.query_count, 0)

    # ------------------------------------------------------------------
    def test_all_layers_and_query_heads(self):
        layer_count = STORE_LAYERS
        cold, hot, bt = 32, 16, 16
        # Build one fixture with data for all layers; single-layer oracle
        # reference is computed per layer below.
        fx = self._make_fixture(
            layer=0, cold_tokens=cold, hot_tokens=hot, block_tokens=bt,
            seed=200, all_layers=True)
        infos = []
        for layer in range(layer_count):
            local_k = fx.k_layers[layer][fx.n_hist * KW:(fx.n_hist + 1) * KW]
            local_v = fx.v_layers[layer][fx.n_hist * KW:(fx.n_hist + 1) * KW]
            rc_ref, ref = self.h.kv_attention(
                fx.oracle, layer, fx.q_rope, fx.n_hist, local_k, local_v)
            self.assertEqual(rc_ref, MMX_OK)
            rc, out = self.h.cold_attention_decode(
                fx.ctx, fx.store, layer, cold, fx.q_rope, fx.hot_cache, hot,
                local_k, local_v)
            self.assertEqual(rc, MMX_OK)
            m = self.assert_close(out, ref, f'layer {layer}')
            # Every query head maps into one of the two KV heads; check each
            # 256-float head slice independently to catch GQA mapping errors.
            for h in range(QH):
                s = h * KD
                head_m = metrics(list(out)[s:s + KD], list(ref)[s:s + KD])
                self.assertLessEqual(head_m['max_abs'], TOL_MAX_ABS,
                                     f'layer {layer} head {h}')
                self.assertLessEqual(head_m['rms'], TOL_RMS,
                                     f'layer {layer} head {h}')
            self.assertGreater(max(abs(x) for x in out), 1e-4)
            infos.append(m)
        # All layers should be within declared tolerance.
        self.assertTrue(all(i['max_abs'] <= TOL_MAX_ABS for i in infos))

    # ------------------------------------------------------------------
    def test_local_only_and_minimal_history(self):
        h = self.h
        rng = random.Random(300)
        q = [rng.gauss(0.0, 0.5) for _ in range(HIDDEN)]
        lk = [rng.gauss(0.0, 1.0) for _ in range(KW)]
        lv = [rng.gauss(0.0, 1.0) for _ in range(KW)]
        ctx = self._new_context(16)
        sentinel = (c.c_float * HIDDEN)(*([3.25] * HIDDEN))
        rc, out = h.cold_attention_decode(
            ctx, None, 3, 0, q, None, 0, lk, lv, out=sentinel)
        self.assertEqual(rc, MMX_OK)
        # Only the local row is in history: each query head copies its KV
        # head's local_v row exactly.
        for hh in range(QH):
            kh = hh // 4
            for d in range(KD):
                self.assertAlmostEqual(
                    out[hh * KD + d], lv[kh * KD + d], delta=1e-6)
        info = h.cold_attention_inspect(ctx)
        self.assertEqual((info.blocks_read, info.cold_tokens_processed,
                          info.hot_tokens_processed), (0, 0, 0))
        self.assertGreater(info.attention_ns, 0)

        # Empty history (length 0) resident INT8 cache + local row matches
        # the v0.8 oracle for the same INT8 cache.
        cache = self._new_int8_cache(4)
        rc, ref = h.kv_attention(cache, 2, q, 0, lk, lv)
        self.assertEqual(rc, MMX_OK)
        rc, out = h.cold_attention_decode(
            ctx, None, 2, 0, q, cache, 0, lk, lv)
        self.assertEqual(rc, MMX_OK)
        self.assert_close(out, ref, 'empty hot cache length 0')

        # Empty store is ignored when cold_tokens == 0.
        store, _ = self._new_store(16, 8)
        rc, out2 = h.cold_attention_decode(
            ctx, store, 2, 0, q, cache, 0, lk, lv)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(ctypes_bytes(out2), ctypes_bytes(out))

    # ------------------------------------------------------------------
    def test_adversarial_score_magnitudes_stable(self):
        # Large query/key/value magnitudes: softmax must stay stable across
        # block boundaries and match the v0.8 oracle's float/double path.
        fx = self._make_fixture(
            layer=1, cold_tokens=64, hot_tokens=32, block_tokens=16,
            seed=350, q_std=25.0, k_std=2.0, v_std=3.0)
        rc, out = self._decode(fx)
        self.assertEqual(rc, MMX_OK)
        self.assertTrue(all(math.isfinite(x) for x in out))
        m = self.assert_close(out, fx.ref, 'adversarial magnitudes')
        self.assertGreater(m['max_abs'], 0.0)
        # Tied/equal-score regime: replicate identical value rows so small
        # probability differences cannot hide in value cancellation, and
        # check both paths agree tightly.
        fx2 = self._make_fixture(
            layer=0, cold_tokens=80, hot_tokens=16, block_tokens=32,
            seed=351, q_std=0.01, k_std=0.01, v_std=0.0)
        rc, out2 = self._decode(fx2)
        self.assertEqual(rc, MMX_OK)
        self.assert_close(out2, fx2.ref, 'near-equal scores')
        self.assertLess(max(abs(x) for x in out2), 1e-6)

    # ------------------------------------------------------------------
    def test_missing_overlapping_and_straddling_prefix_rejected(self):
        h = self.h
        rng = random.Random(400)
        store, _ = self._new_store(16, 64)
        # Layer 0: blocks [0,16) and [32,48) -> gap [16,32).
        # Layer 1: block [0,16) only.
        blocks = [
            (0, 0, 16, make_block_codearrays(16, 10, 0, 0)),
            (0, 32, 16, make_block_codearrays(16, 11, 0, 32)),
            (1, 0, 16, make_block_codearrays(16, 12, 1, 0)),
        ]
        self.assertEqual(h.begin(store), MMX_OK)
        for layer, start, count, b in blocks:
            self.assertEqual(h.append(store, layer, start, count, *b), MMX_OK)
        self.assertEqual(h.commit(store), MMX_OK)

        # Overlapping append is rejected while a transaction is active.
        self.assertEqual(h.begin(store), MMX_OK)
        self.assertEqual(
            h.append(store, 0, 8, 16, *make_block_codearrays(16, 13, 0, 8)),
            MMX_E_STATE)
        self.assertEqual(h.rollback(store), MMX_OK)
        self.assertEqual(h.count_blocks(store, 0), (MMX_OK, 2))

        ctx = self._new_context(16)
        q = [rng.gauss(0.0, 0.5) for _ in range(HIDDEN)]
        lk = [rng.gauss(0.0, 1.0) for _ in range(KW)]
        lv = [rng.gauss(0.0, 1.0) for _ in range(KW)]
        sentinel = [7.5] * HIDDEN
        out = (c.c_float * HIDDEN)(*sentinel)

        before = h.inspect(store)
        cases = [
            # gap covering [16,32)
            (store, 0, 32, MMX_E_RANGE),
            # missing range past committed coverage
            (store, 1, 32, MMX_E_RANGE),
            (store, 0, 64, MMX_E_RANGE),
            # prefix cuts block 0 at token 8
            (store, 0, 8, MMX_E_RANGE),
            (store, 1, 4, MMX_E_RANGE),
            # layer with no committed blocks
            (store, 2, 16, MMX_E_RANGE),
            # cold tokens without store
            (None, 0, 16, MMX_E_INVALID),
        ]
        for st, layer, cold, expected in cases:
            with self.subTest(layer=layer, cold=cold, expected=expected):
                rc, _ = h.cold_attention_decode(
                    ctx, st, layer, cold, q, None, 0, lk, lv, out=out)
                self.assertEqual(rc, expected)
                self.assertEqual(list(out), sentinel)
        info = h.cold_attention_inspect(ctx)
        self.assertEqual(info.blocks_read, 0)
        self.assertEqual(info.bytes_read, 0)
        after = h.inspect(store)
        self.assertEqual((after.committed_blocks, after.bytes_read),
                         (before.committed_blocks, before.bytes_read))

        # Prefix [0,16) is exactly covered even though disjoint later block
        # [32,48) of the same layer exists and is not part of the prefix.
        # Construct local query; compare to oracle? Simpler verify OK and
        # single block read; data arbitrary but valid encoded.
        rc, _ = h.cold_attention_decode(
            ctx, store, 0, 16, q, None, 0, lk, lv, out=out)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(h.cold_attention_inspect(ctx).last_blocks, 1)
        self.assertNotEqual(list(out), sentinel)

    # ------------------------------------------------------------------
    def test_block_size_mismatch_and_hot_cache_validation(self):
        h = self.h
        fx = self._make_fixture(layer=0, cold_tokens=16, hot_tokens=4,
                                block_tokens=16, seed=500)
        out = (c.c_float * HIDDEN)(*([1.25] * HIDDEN))
        sentinel = list(out)

        # Context created with different block size than the store.
        ctx32 = self._new_context(32)
        rc, _ = h.cold_attention_decode(
            ctx32, fx.store, 0, 16, fx.q_rope, fx.hot_cache, 4,
            fx.local_k, fx.local_v, out=out)
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertEqual(list(out), sentinel)

        # Invalid layer.
        rc, _ = h.cold_attention_decode(
            fx.ctx, fx.store, 6, 16, fx.q_rope, fx.hot_cache, 4,
            fx.local_k, fx.local_v, out=out)
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertEqual(list(out), sentinel)

        # Missing hot cache when hot_tokens > 0.
        rc, _ = h.cold_attention_decode(
            fx.ctx, fx.store, 0, 16, fx.q_rope, None, 4,
            fx.local_k, fx.local_v, out=out)
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertEqual(list(out), sentinel)

        # hot_kv length must equal hot_tokens exactly.
        for asked in (0, 3, 5):
            rc, _ = h.cold_attention_decode(
                fx.ctx, fx.store, 0, 16, fx.q_rope, fx.hot_cache, asked,
                fx.local_k, fx.local_v, out=out)
            self.assertEqual(rc, MMX_E_RANGE, f'hot_tokens={asked}')
            self.assertEqual(list(out), sentinel)

        # Non-INT8 hot cache rejected.
        cfg_kind = 0  # EXACT
        from v09_common import KVConfig
        exact = c.c_void_p()
        err = c.c_int(-999)
        cfg = KVConfig(kind=cfg_kind, flags=0, int4_group=0, reserved=0,
                       recent_window=0, sinks=0, codec_path=None)
        rc = h.L.mmx_kv_cache_create(
            self.budget, c.byref(cfg), 8, c.byref(exact), c.byref(err))
        self.assertEqual(rc, MMX_OK)
        self._track(lambda: h.kv_destroy(exact))
        rc, _ = h.cold_attention_decode(
            fx.ctx, fx.store, 0, 16, fx.q_rope, exact, 0,
            fx.local_k, fx.local_v, out=out)
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertEqual(list(out), sentinel)

        # Null required pointers rejected without touching output.
        null = c.c_void_p(0)
        rc = h.L.mmx_cold_attention_decode(
            null, fx.store, 0, 16, c.cast((c.c_float * HIDDEN)(*fx.q_rope),
                                          c.c_void_p),
            fx.hot_cache, 4, c.cast((c.c_float * KW)(*fx.local_k),
                                    c.c_void_p),
            c.cast((c.c_float * KW)(*fx.local_v), c.c_void_p),
            c.cast(out, c.c_void_p), None)
        self.assertEqual(rc, MMX_E_INVALID)

    # ------------------------------------------------------------------
    def test_io_faults_corruption_and_recovery_preserve_output(self):
        h = self.h
        fx = self._make_fixture(layer=0, cold_tokens=32, hot_tokens=8,
                                block_tokens=16, seed=600)
        rc, good = self._decode(fx)
        self.assertEqual(rc, MMX_OK)
        self.assert_close(good, fx.ref, 'baseline')
        good_bytes = ctypes_bytes(good)
        out = (c.c_float * HIDDEN)(*([9.5] * HIDDEN))
        sentinel = list(out)
        budget_before = h.stats(self.budget)
        store_before = h.inspect(fx.store)
        hot_before = h.kv_inspect(fx.hot_cache)

        # Short reads and EINTR are retried transparently; output identical.
        for mode, kw in (
            (IO_FAULT_MODE_SHORT, dict(short_bytes=257, repeat=0)),
            (IO_FAULT_MODE_EINTR, dict(repeat=3)),
        ):
            self.assertEqual(
                h.fault_set(IO_FAULT_OP_PREAD, mode, **kw), MMX_OK)
            rc, o = self._decode(fx, out=out)
            h.fault_set(None)
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(ctypes_bytes(o), good_bytes)

        # Read error before any block: error returned, output untouched.
        out[:] = (c.c_float * HIDDEN)(*sentinel)
        for mode, extra in (
            (IO_FAULT_MODE_ERROR, dict(err_no=5, repeat=0)),
            (IO_FAULT_MODE_SHORT_THEN_ERROR,
             dict(err_no=5, repeat=0, short_bytes=64)),
        ):
            self.assertEqual(
                h.fault_set(IO_FAULT_OP_PREAD, mode, **extra), MMX_OK)
            rc, o = self._decode(fx, out=out)
            h.fault_set(None)
            self.assertEqual(rc, MMX_E_IO)
            self.assertEqual(list(o), sentinel)
            self.assertEqual(h.stats(self.budget).total_current,
                             budget_before.total_current)
            # Store and hot cache remain usable and correct.
            rc, o2 = self._decode(fx)
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(ctypes_bytes(o2), good_bytes)

        # Error after first block: partial progress must not expose output.
        out[:] = (c.c_float * HIDDEN)(*sentinel)
        self.assertEqual(
            h.fault_set(IO_FAULT_OP_PREAD, IO_FAULT_MODE_ERROR, err_no=5,
                        skip=1, repeat=1), MMX_OK)
        rc, o = self._decode(fx, out=out)
        h.fault_set(None)
        self.assertEqual(rc, MMX_E_IO)
        self.assertEqual(list(o), sentinel)
        rc, o = self._decode(fx)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(ctypes_bytes(o), good_bytes)

        after = h.inspect(fx.store)
        self.assertEqual(after.committed_blocks, store_before.committed_blocks)
        self.assertEqual(after.generation, store_before.generation)
        self.assertEqual(after.file_bytes, store_before.file_bytes)
        self.assertEqual(after.committed_token_end,
                         store_before.committed_token_end)
        hot_after = h.kv_inspect(fx.hot_cache)
        self.assertEqual(hot_after.length, hot_before.length)
        self.assertEqual(hot_after.data_bytes, hot_before.data_bytes)
        self.assertEqual(hot_after.append_count, hot_before.append_count)

        # Corrupt record payload on disk: read_block CRC fails, output intact.
        path2 = self.dir / 'corrupt.mmxcold'
        fx2 = self._make_fixture(layer=0, cold_tokens=32, hot_tokens=0,
                                 block_tokens=16, seed=601)
        store2, path2 = self._new_store(16, 16, name='corrupt.mmxcold')
        # Reuse oracle's quantized blocks for a fresh store at path2.
        self._commit_cold_blocks(store2, fx2.oracle, [0], 32, 16)
        descs = h.enumerate_blocks(store2, 0)[2]
        # Corrupt a payload byte of the first committed record on disk.
        off = descs[0]['record_offset'] + STORE_RECORD_HEADER_BYTES + 17
        with open(path2, 'r+b') as f:
            f.seek(off)
            b = f.read(1)
            f.seek(off)
            f.write(bytes([b[0] ^ 0x5A]))
        ctx2 = self._new_context(16)
        out2 = (c.c_float * HIDDEN)(*sentinel)
        rc, o2 = h.cold_attention_decode(
            ctx2, store2, 0, 32, fx2.q_rope, None, 0,
            fx2.local_k, fx2.local_v, out=out2)
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertEqual(list(o2), sentinel)
        # Bounds/geometry and descriptors of the store untouched.
        info2 = h.inspect(store2)
        self.assertEqual(info2.committed_blocks, 2)
        self.assertEqual(info2.generation, 1)

    # ------------------------------------------------------------------
    def test_malformed_descriptors_open_rejection_and_attention_gap(self):
        """Store open rejects overlapping/inconsistent committed descriptors
        (with valid recomputed marker CRC); attention rejects metadata whose
        committed blocks leave a gap or stop before cold_tokens."""
        h = self.h
        store, path = self._new_store(16, 32, name='valid-meta.mmxcold')
        self.assertEqual(h.begin(store), MMX_OK)
        for layer, start, count, seed in ((0, 0, 16, 1), (0, 16, 16, 2)):
            b = make_block_codearrays(count, seed, layer, start)
            self.assertEqual(h.append(store, layer, start, count, *b), MMX_OK)
        self.assertEqual(h.commit(store), MMX_OK)
        rc, n, descs = h.enumerate_blocks(store, 0)
        self.assertEqual((rc, n), (MMX_OK, 2))
        data = bytearray(path.read_bytes())
        fbytes = h.inspect(store).file_bytes
        self.assertEqual(fbytes, len(data))
        marker_off = len(data) - (64 + n * 64)

        def rewrite(new_descs, marker_count=None, committed_end=32):
            d = bytearray(data)
            mh = bytearray(d[marker_off:marker_off + 64])
            cnt = len(new_descs) if marker_count is None else marker_count
            put_u64(mh, 16, 1)
            put_u64(mh, 24, committed_end)
            put_u32(mh, 32, cnt)
            put_u32(mh, 36, 64)
            put_u64(mh, 40, cnt * 64)
            put_u64(mh, 48, 0)
            put_u64(mh, 56, 0)
            db = bytearray()
            for x in new_descs:
                b = bytearray(64)
                put_u64(b, 0, x['record_offset'])
                put_u64(b, 8, x['record_length'])
                put_u64(b, 16, x['record_id'])
                put_u64(b, 24, x['token_count'] * STORE_PAYLOAD_BYTES_PER_TOKEN)
                put_u64(b, 32, x['checksum'])
                put_u64(b, 40, x['start_token'])
                put_u32(b, 48, x['token_count'])
                put_u32(b, 52, x['layer'])
                put_u64(b, 56, 0)
                db += b
            # Keep fixed file layout: header + declared descriptors only.
            csum = crc64_final(crc64_update(
                crc64_update(CRC_INIT, bytes(mh)), bytes(db)))
            put_u64(mh, 56, csum)
            out = bytes(d[:marker_off]) + bytes(mh) + bytes(db)
            return out

        # Overlap: second block moved to start 8 (overlaps [0,16)).
        ov = [dict(x) for x in descs]
        ov[1]['start_token'] = 8
        # Inconsistent geometry: token_count shortened while record bytes stay.
        bad_geom = [dict(x) for x in descs]
        bad_geom[1]['token_count'] = 8
        # Out-of-range layer.
        bad_layer = [dict(x) for x in descs]
        bad_layer[1]['layer'] = 6
        # Duplicate record id / non-monotonic ids.
        bad_ids = [dict(x) for x in descs]
        bad_ids[1]['record_id'] = bad_ids[0]['record_id']
        cases = [
            ('overlap', rewrite(ov), 2, 32, MMX_E_INVALID),
            ('bad_geom', rewrite(bad_geom), 2, 32, MMX_E_INVALID),
            ('bad_layer', rewrite(bad_layer), 2, 32, MMX_E_INVALID),
            ('bad_ids', rewrite(bad_ids), 2, 32, MMX_E_INVALID),
        ]
        for name, buf, _, _, want in cases:
            p = self.dir / f'{name}.mmxcold'
            p.write_bytes(buf)
            rc, s, _ = h.open(self.budget, p, max_blocks=32)
            self.assertEqual(rc, want, f'{name} open rc={rc}')
            self.assertFalse(s.value)

        # Missing descriptor: store only block [0,16) and declare committed
        # end 16. Open succeeds (consistent smaller store), attention rejects
        # a request for 32 cold tokens with MMX_E_RANGE, and [0,16) works.
        p = self.dir / 'missing.mmxcold'
        p.write_bytes(rewrite([dict(descs[0])], committed_end=16))
        rc, short_store, _ = h.open(self.budget, p, max_blocks=32)
        self.assertEqual(rc, MMX_OK)
        self._track(lambda: h.close(short_store))
        rc, n, short_descs = h.enumerate_blocks(short_store, 0)
        self.assertEqual((rc, n), (MMX_OK, 1))
        self.assertEqual(short_descs[0]['start_token'], 0)
        ctx = self._new_context(16)
        rng = random.Random(450)
        q = [rng.gauss(0.0, 0.5) for _ in range(HIDDEN)]
        lk = [rng.gauss(0.0, 1.0) for _ in range(KW)]
        lv = [rng.gauss(0.0, 1.0) for _ in range(KW)]
        sentinel = [4.5] * HIDDEN
        out = (c.c_float * HIDDEN)(*sentinel)
        rc, _ = h.cold_attention_decode(
            ctx, short_store, 0, 32, q, None, 0, lk, lv, out=out)
        self.assertEqual(rc, MMX_E_RANGE)
        self.assertEqual(list(out), sentinel)
        rc, _ = h.cold_attention_decode(
            ctx, short_store, 0, 16, q, None, 0, lk, lv, out=out)
        self.assertEqual(rc, MMX_OK)
        self.assertNotEqual(list(out), sentinel)

    # ------------------------------------------------------------------
    def test_cancellation_before_and_during_reads(self):
        h = self.h
        fx = self._make_fixture(layer=0, cold_tokens=32, hot_tokens=8,
                                block_tokens=16, seed=700)
        rc, good = self._decode(fx)
        self.assertEqual(rc, MMX_OK)
        good_bytes = ctypes_bytes(good)
        sentinel = [5.25] * HIDDEN
        out = (c.c_float * HIDDEN)(*sentinel)

        # Pre-set cancel: no read, no output.
        before = h.inspect(fx.store)
        info_before = h.cold_attention_inspect(fx.ctx)
        cancel = c.c_int32(1)
        rc, o = self._decode(fx, out=out, cancel=cancel)
        self.assertEqual(rc, MMX_E_CANCELLED)
        self.assertEqual(list(o), sentinel)
        after = h.inspect(fx.store)
        self.assertEqual((after.bytes_read, after.read_calls),
                         (before.bytes_read, before.read_calls))
        info = h.cold_attention_inspect(fx.ctx)
        self.assertEqual(info.blocks_read, info_before.blocks_read)

        # Cancel during the first cold read (fault sets flag mid-pread).
        cancel.value = 0
        self.assertEqual(
            h.fault_set(IO_FAULT_OP_PREAD, IO_FAULT_MODE_SHORT_SET_CANCEL,
                        skip=0, repeat=1, short_bytes=64,
                        cancel_flag=cancel), MMX_OK)
        rc, o = self._decode(fx, out=out, cancel=cancel)
        h.fault_set(None)
        self.assertEqual(rc, MMX_E_CANCELLED)
        self.assertEqual(list(o), sentinel)
        self.assertEqual(h.cold_attention_inspect(fx.ctx).blocks_read,
                         info_before.blocks_read)
        self.assertEqual(h.cold_attention_inspect(fx.ctx).last_blocks, 0)
        cancel.value = 0
        rc, o = self._decode(fx)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(ctypes_bytes(o), good_bytes)

        # Cancel during second block after first block was processed.
        cancel.value = 0
        out[:] = (c.c_float * HIDDEN)(*sentinel)
        self.assertEqual(
            h.fault_set(IO_FAULT_OP_PREAD, IO_FAULT_MODE_SHORT_SET_CANCEL,
                        skip=1, repeat=1, short_bytes=64,
                        cancel_flag=cancel), MMX_OK)
        rc, o = self._decode(fx, out=out, cancel=cancel)
        h.fault_set(None)
        self.assertEqual(rc, MMX_E_CANCELLED)
        self.assertEqual(list(o), sentinel)
        self.assertEqual(h.cold_attention_inspect(fx.ctx).last_blocks, 1)
        cancel.value = 0
        rc, o = self._decode(fx)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(ctypes_bytes(o), good_bytes)

        # Pre-set cancel in hot-only path.
        cancel.value = 1
        fx_hot = self._make_fixture(layer=0, cold_tokens=0, hot_tokens=8,
                                    block_tokens=16, seed=701)
        rc, o = self._decode(fx_hot, out=out, cancel=cancel)
        self.assertEqual(rc, MMX_E_CANCELLED)
        self.assertEqual(list(o), sentinel)
        cancel.value = 0
        rc, o = self._decode(fx_hot)
        self.assertEqual(rc, MMX_OK)
        self.assert_close(o, fx_hot.ref, 'hot-only after cancel')

    # ------------------------------------------------------------------
    def test_block_tokens_bounds_and_budget_accounting(self):
        h = self.h
        for bt, cold, hot in ((1, 2, 1), (256, 3, 2)):
            with self.subTest(bt=bt, cold=cold, hot=hot):
                fx = self._make_fixture(
                    layer=0, cold_tokens=cold, hot_tokens=hot,
                    block_tokens=bt, seed=800 + bt)
                info = h.cold_attention_inspect(fx.ctx)
                blk, state, o, total = expected_context_scratch(bt)
                self.assertEqual(info.block_tokens, bt)
                self.assertEqual(info.block_buffer_bytes, blk)
                self.assertEqual(info.state_bytes, state)
                self.assertEqual(info.output_bytes, o)
                self.assertEqual(info.scratch_bytes, total)
                rc, out = self._decode(fx)
                self.assertEqual(rc, MMX_OK)
                self.assert_close(out, fx.ref, f'bt={bt}')
                self.assertEqual(h.cold_attention_inspect(fx.ctx).scratch_bytes,
                                 total)

        # Budget category accounting: scratch under kCache (2), metadata
        # under kSchedulerMetadata (3); destroy restores exact state.
        limits = [(128 << 20)] * 9
        b = h.budget(total=512 << 20, limits=limits)
        self._track(lambda: h.L.mmx_budget_destroy(b))
        base = h.stats(b)
        rc, ctx, _ = h.cold_attention_create(b, 64)
        self.assertEqual(rc, MMX_OK)
        st = h.cold_attention_inspect(ctx)
        mid = h.stats(b)
        self.assertEqual(mid.current[2] - base.current[2], st.scratch_bytes)
        self.assertEqual(mid.current[3] - base.current[3], st.metadata_bytes)
        self.assertEqual(mid.total_current, st.scratch_bytes +
                         st.metadata_bytes)
        h.cold_attention_destroy(ctx)
        end = h.stats(b)
        self.assertEqual(end.total_current, 0)

        # Invalid create arguments do not leak budget.
        for bt_bad in (0, 257, 100000):
            rc, ctx_bad, err = h.cold_attention_create(b, bt_bad)
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertFalse(ctx_bad.value)
            self.assertEqual(h.stats(b).total_current, 0)

        # Per-category budget failure is reported cleanly with no leak.
        for cat in (2, 3):
            lim = [128 << 20] * 9
            lim[cat] = 16
            b2 = h.budget(total=512 << 20, limits=lim)
            try:
                rc, ctx_bad, err = h.cold_attention_create(b2, 64)
                self.assertEqual(rc, MMX_E_BUDGET, f'cat={cat}')
                self.assertFalse(ctx_bad.value)
                self.assertEqual(h.stats(b2).total_current, 0)
                self.assertGreaterEqual(h.stats(b2).rejected_reservations, 1)
            finally:
                h.L.mmx_budget_destroy(b2)

    # ------------------------------------------------------------------
    def test_scalar_and_avx2_agreement(self):
        fx = self._make_fixture(layer=2, cold_tokens=40, hot_tokens=12,
                                block_tokens=16, seed=900)
        rc, out_def = self._decode(fx)
        self.assertEqual(rc, MMX_OK)
        self.assert_close(out_def, fx.ref, 'default dispatch')
        old = os.environ.get('MMX_FORCE_SCALAR')
        try:
            os.environ['MMX_FORCE_SCALAR'] = '1'
            rc, out_scalar = self._decode(fx)
            self.assertEqual(rc, MMX_OK)
            self.assert_close(out_scalar, fx.ref, 'forced scalar')
        finally:
            if old is None:
                os.environ.pop('MMX_FORCE_SCALAR', None)
            else:
                os.environ['MMX_FORCE_SCALAR'] = old
        m = metrics(out_scalar, out_def)
        self.assertLessEqual(m['max_abs'], 1e-5,
                             f'scalar/avx2 max_abs={m["max_abs"]:.3e}')


if __name__ == '__main__':
    unittest.main(verbosity=2)
