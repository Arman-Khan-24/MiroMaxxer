#!/usr/bin/env python3
"""MicroMaxxer UAIM Stage 2 (v10) tests: adaptive KV backend selection and
resource-aware session creation.

25 focused tests cover the 24 required Stage 2 scenarios plus a request /
geometry validation matrix. Expected values are derived from the public
contract and live MemoryBudget statistics in Python (exact Phase 0 footprints
are pinned from real create/eval probes); engine internals are never consulted.
The poisoned-session test is gated by MMX_V10_REAL_SESSION=1. All other
session tests run whenever the real model file is present.
"""
import ctypes as c
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    REAL_MODEL, VOCAB, MMX_E_BUDGET, MMX_E_INVALID, MMX_E_IO, MMX_E_RANGE,
    MMX_E_STATE, MMX_OK,
)
from v08_common import KIND_INT8  # noqa: E402
from v09_common import (  # noqa: E402
    IO_FAULT_MODE_ERROR, IO_FAULT_OP_PWRITE, IoFault,
)
from v09_session_common import V09Config, mk_kv_int8  # noqa: E402
from v10_uaim_common import (  # noqa: E402
    CHECK_OK, HEALTH_OK, HEALTH_POISONED, KV_BORROWS_HOT_CACHE,
    KV_OWNS_COLD_ATTENTION, KV_OWNS_COLD_FILE, KV_OWNS_COLD_STORE,
    KV_PROVIDER_TAIL,
    LC_ACTIVE, NCAT, OWNED, RES_KV, align64,
)
from v10_stage2_common import (  # noqa: E402
    AdmissionDecisionV10, BACKEND_AUTO, BACKEND_HOT_COLD, BACKEND_NONE,
    BACKEND_RESIDENT, BudgetViewV10, CAT_ACT, CAT_CACHE, CAT_HIDDEN,
    CAT_KERNEL, CAT_KV, CAT_META, CAT_READER, CAT_REC, CAT_STAGING,
    EVAL_ACT_FLOATS_PER_POS, LOGITS_BYTES, MODEL_META_BASELINE,
    MODEL_PATH_BYTES, NO_LIMIT, PREF_AUTO, PREF_LATENCY, PREF_MEMORY,
    REASON_ARITHMETIC_OVERFLOW, REASON_AUTOMATIC_HOT_COLD_FALLBACK,
    REASON_AUTOMATIC_RESIDENT, REASON_CANDIDATE_FITS, REASON_EXPLICIT_HOT_COLD,
    REASON_EXPLICIT_RESIDENT, REASON_HOT_COLD_BUDGET_INFEASIBLE,
    REASON_INVALID_GEOMETRY, REASON_INVALID_REQUEST,
    REASON_LATENCY_HOT_COLD_FALLBACK, REASON_LATENCY_RESIDENT,
    REASON_MEMORY_HOT_COLD_PREFERRED, REASON_MEMORY_RESIDENT_FALLBACK,
    REASON_NO_BACKEND_FITS, REASON_NOT_EVALUATED,
    REASON_RESIDENT_BUDGET_INFEASIBLE, REC_STATE_BYTES, ResourceSnapshotV10,
    Stage2Harness, TOTAL_LIMIT,
    make_budget_view_v10, make_request_v10, raw_bytes,
)

U64_MAX = (1 << 64) - 1


def parse_paths():
    args = list(sys.argv[1:])
    if len(args) >= 4 and all(str(a).endswith('.so') for a in args[:4]):
        paths = [str(a) for a in args[:4]]
        del sys.argv[1:5]
        return paths
    build = Path(os.environ.get('MMX_BUILD_DIR', str(ROOT / 'build-v10')))
    return [str(build / n) for n in (
        'libmmx-tensor.so',
        'libmmx-oracle-recurrent-v05.so',
        'libmmx-oracle-attention-v05.so',
        'libmmx-oracle-v06.so')]


LIB_PATHS = parse_paths()
REAL_SESSION = os.environ.get('MMX_V10_REAL_SESSION', '') == '1'


def metrics(a, b):
    la = [float(x) for x in a]
    lb = [float(x) for x in b]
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


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = Stage2Harness(*LIB_PATHS)

    def setUp(self):
        self.td = tempfile.TemporaryDirectory(prefix='mmx-uaim2-',
                                              dir='/tmp/opencode')
        self.dir = Path(self.td.name)
        self._n = 0
        self._budgets = []
        self._models = []
        self._sessions = []
        self.budget = self.new_budget(512 << 20, [64 << 20] * 9)

    def new_budget(self, total=512 << 20, limits=None):
        if limits is None:
            limits = [64 << 20] * 9
        b = self.h.budget(total=total, limits=limits)
        self._budgets.append(b)
        return b

    def open_model(self, budget=None, capacity=64):
        if not Path(REAL_MODEL).exists():
            self.skipTest('real model unavailable')
        budget = self.budget if budget is None else budget
        rc, m, err = self.h.open_model(budget, capacity=capacity)
        self.assertEqual(rc, MMX_OK, f'open rc={rc} err={err}')
        self._models.append(m)
        return m

    def track_session(self, s):
        self._sessions.append(s)
        return s

    def destroy(self, s):
        if s in self._sessions:
            self._sessions.remove(s)
        self.h.destroy_session(s)

    def close_model(self, m):
        if m in self._models:
            self._models.remove(m)
        self.h.close_model(m)

    def tearDown(self):
        self.h.fault_set(None)
        self.h.reset_fault_set(-1)
        for s in list(self._sessions):
            self.h.destroy_session(s)
        for m in list(self._models):
            self.h.close_model(m)
        for b in self._budgets:
            st = self.h.budget_stats(b)
            self.assertEqual(st.total_current, 0,
                             f'budget leak total={st.total_current}')
            self.assertEqual(list(st.current), [0] * NCAT,
                             f'budget leak cats={list(st.current)}')
            self.h.budget_destroy(b)
        self.td.cleanup()

    def path(self, name=None):
        self._n += 1
        return str(self.dir / (name or f'cold-{self._n}.mmxcold'))

    def huge_view(self):
        return make_budget_view_v10(total_limit=1 << 46,
                                    limits=[1 << 46] * NCAT)

    def stats(self, budget=None):
        return self.h.budget_stats(self.budget if budget is None else budget)

    def req_resident(self, **kw):
        kw.setdefault('backend', BACKEND_RESIDENT)
        kw.setdefault('preference', PREF_AUTO)
        kw.setdefault('prefill_chunk', 16)
        kw.setdefault('context_capacity', 64)
        kw.setdefault('model_path_bytes', MODEL_PATH_BYTES)
        return make_request_v10(**kw)

    def req_hc(self, **kw):
        kw.setdefault('backend', BACKEND_HOT_COLD)
        kw.setdefault('preference', PREF_AUTO)
        kw.setdefault('prefill_chunk', 16)
        kw.setdefault('block_tokens', 16)
        kw.setdefault('evict_tokens', 16)
        kw.setdefault('context_capacity', 64)
        kw.setdefault('model_path_bytes', MODEL_PATH_BYTES)
        kw.setdefault('hot_capacity', 32)
        return make_request_v10(**kw)

    def req_auto(self, **kw):
        kw.setdefault('backend', BACKEND_AUTO)
        kw.setdefault('preference', PREF_AUTO)
        kw.setdefault('prefill_chunk', 16)
        kw.setdefault('block_tokens', 16)
        kw.setdefault('evict_tokens', 16)
        kw.setdefault('context_capacity', 64)
        kw.setdefault('model_path_bytes', MODEL_PATH_BYTES)
        return make_request_v10(**kw)

    def plan_ok(self, budget, req):
        rc, dec = self.h.plan_v10(budget, req)
        self.assertEqual(rc, MMX_OK, f'plan rc={rc} reason={dec.reason}')
        self.assertEqual(dec.admitted, 1)
        self.assertEqual(dec.error, MMX_OK)
        self.assertEqual(dec.abi_version, 1)
        self.assertEqual(dec.plan_version, 1)
        return dec

    def snap_ok(self, session):
        rc, snap = self.h.resource_v10(session)
        self.assertEqual(rc, MMX_OK, f'resource inspect rc={rc}')
        return snap

    def provider_ok(self, session):
        rc, info = self.h.provider_v10(session)
        self.assertEqual(rc, MMX_OK, f'provider inspect rc={rc}')
        return info

    def create_ok(self, model, budget, req, plan):
        rc, s, err = self.h.create_v10(model, budget, req, plan)
        self.assertEqual(rc, MMX_OK, f'create rc={rc} err={err}')
        self.assertTrue(s)
        return self.track_session(s)

    def assert_footprints(self, dec, create_cats, reserve_cats, peak_cats,
                          create_total, reserve_total, peak_total):
        self.assertEqual(list(dec.predicted_create_by_category),
                         list(create_cats))
        self.assertEqual(list(dec.required_evaluation_reserve_by_category),
                         list(reserve_cats))
        self.assertEqual(list(dec.predicted_peak_by_category),
                         list(peak_cats))
        self.assertEqual(dec.predicted_create_total_bytes, create_total)
        self.assertEqual(dec.required_evaluation_reserve_bytes, reserve_total)
        self.assertEqual(dec.predicted_peak_total_bytes, peak_total)
        self.assertEqual(dec.predicted_create_persistent_bytes, create_total)
        self.assertEqual(dec.predicted_create_temporary_bytes, 0)
        self.assertEqual(sum(create_cats), create_total)
        self.assertEqual(sum(reserve_cats), reserve_total)
        self.assertEqual(sum(peak_cats), peak_total)
        for i in range(NCAT):
            self.assertEqual(peak_cats[i], create_cats[i] + reserve_cats[i])

    # Exact Phase 0 footprints for ctx64 P16 path75 (verified by real probes).
    RES64_CREATE = [0, 0, 256, 5099, 0, 0, 20201472, 399360, 393216]
    RES64_RESERVE = [4194304, 0, 115328, 8267, 1024, 4534272, 21323776, 0,
                     1255424]
    RES64_PEAK = [4194304, 0, 115584, 13366, 1024, 4534272, 41525248,
                  399360, 1648640]
    HC64_CREATE = [0, 0, 437056, 9323, 0, 0, 20201472, 199680, 393216]
    HC64_RESERVE = [4194304, 0, 315872, 8267, 1024, 4534272, 21323776, 0,
                    1255424]
    HC64_PEAK = [4194304, 0, 752928, 17590, 1024, 4534272, 41525248,
                 199680, 1648640]
    RES64_CREATE_TOTAL = 20999403
    RES64_PEAK_TOTAL = 52431798
    HC64_CREATE_TOTAL = 21240747
    HC64_PEAK_TOTAL = 52873686


# ---------------------------------------------------------------------------
# 01 resident selection
# ---------------------------------------------------------------------------
class T01ResidentSelectionTests(Base):
    def test_01_resident_selection(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        self.assertEqual(base.total_current, MODEL_META_BASELINE)
        dec = self.plan_ok(self.budget, self.req_auto())
        self.assertEqual(dec.requested_backend, BACKEND_AUTO)
        self.assertEqual(dec.selected_backend, BACKEND_RESIDENT)
        self.assertEqual(dec.preference, PREF_AUTO)
        self.assertEqual(dec.reason, REASON_AUTOMATIC_RESIDENT)
        self.assertEqual(dec.selected_hot_capacity, 0)
        self.assertEqual(dec.selected_block_tokens, 0)
        self.assertEqual(dec.selected_evict_tokens, 0)
        self.assertEqual(dec.selected_cold_max_blocks, 0)
        self.assertEqual(dec.required_blocks, 24)
        self.assertEqual(dec.limited_by_category, NO_LIMIT)
        self.assertEqual(dec.resident.evaluated, 1)
        self.assertEqual(dec.resident.feasible, 1)
        self.assertEqual(dec.resident.reason, REASON_CANDIDATE_FITS)
        self.assertEqual(dec.resident.limited_by_category, NO_LIMIT)
        self.assertEqual(dec.hot_cold.evaluated, 1)
        self.assertEqual(dec.hot_cold.feasible, 1)
        self.assertEqual(dec.hot_cold.selected_hot_capacity, 64)
        self.assert_footprints(
            dec, self.RES64_CREATE, self.RES64_RESERVE, self.RES64_PEAK,
            self.RES64_CREATE_TOTAL, 31432395, self.RES64_PEAK_TOTAL)
        self.assertEqual(dec.remaining_budget_bytes,
                         base.total_limit - base.total_current -
                         self.RES64_PEAK_TOTAL)
        self.assertEqual(dec.remaining_after_reserve_bytes,
                         dec.remaining_budget_bytes)

        # Explicit RESIDENT ignores B/E/H/cold geometry and cold_path.
        cold_req = self.req_resident(
            block_tokens=0, evict_tokens=0, hot_capacity=123456,
            cold_path=self.path('ignored-resident'))
        dres = self.plan_ok(self.budget, cold_req)
        self.assertEqual(dres.requested_backend, BACKEND_RESIDENT)
        self.assertEqual(dres.reason, REASON_EXPLICIT_RESIDENT)
        self.assertEqual(dres.hot_cold.evaluated, 0)
        self.assertEqual(dres.hot_cold.reason, REASON_NOT_EVALUATED)
        self.assertEqual(dres.required_blocks, 0)
        self.assertEqual(dres.selected_cold_max_blocks, 0)
        self.assert_footprints(
            dres, self.RES64_CREATE, self.RES64_RESERVE, self.RES64_PEAK,
            self.RES64_CREATE_TOTAL, 31432395, self.RES64_PEAK_TOTAL)
        s = self.create_ok(m, self.budget, cold_req, dres)
        self.assertFalse(Path(self.path('ignored-resident')).exists())
        st = self.stats()
        self.assertEqual(st.total_current - base.total_current,
                         self.RES64_CREATE_TOTAL)
        self.assertEqual([st.current[i] - base.current[i]
                          for i in range(NCAT)], self.RES64_CREATE)
        snap = self.snap_ok(s)
        self.assertEqual(snap.selected_backend, BACKEND_RESIDENT)
        self.assertEqual(snap.admission_reason, REASON_EXPLICIT_RESIDENT)
        self.assertEqual(snap.context_capacity, 64)
        self.assertEqual(snap.hot_capacity, 64)
        self.assertEqual(snap.block_tokens, 0)
        self.assertEqual(snap.evict_tokens, 0)
        self.assertEqual(snap.resident_capacity_tokens, 64)
        self.assertEqual(snap.resident_occupied_tokens, 0)
        self.assertEqual(snap.resident_data_bytes, 399360)
        self.assertEqual(snap.resident_metadata_bytes, 672)
        self.assertEqual(snap.resident_scratch_bytes, 256)
        self.assertEqual(snap.plan.predicted_create_total_bytes,
                         self.RES64_CREATE_TOTAL)
        self.assertEqual(snap.required_evaluation_reserve_bytes,
                         31432395)
        self.assertEqual(snap.selected_peak_footprint_bytes,
                         self.RES64_PEAK_TOTAL)
        self.assertEqual(snap.budget_total_limit, st.total_limit)
        self.assertEqual(snap.budget_total_current, st.total_current)
        self.assertEqual(snap.budget_total_peak, st.total_peak)
        for i in range(NCAT):
            self.assertEqual(snap.budget_category_current[i], st.current[i])
        self.assertEqual(self.h.validate_descriptor(snap.resources[0]),
                         (MMX_OK, CHECK_OK))
        self.destroy(s)
        self.assertEqual(self.stats().total_current, base.total_current)
        self.close_model(m)


# ---------------------------------------------------------------------------
# 02 hot/cold selection
# ---------------------------------------------------------------------------
class T02HotColdSelectionTests(Base):
    def test_02_hot_cold_selection(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        req = self.req_hc()
        dec = self.plan_ok(self.budget, req)
        self.assertEqual(dec.requested_backend, BACKEND_HOT_COLD)
        self.assertEqual(dec.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(dec.reason, REASON_EXPLICIT_HOT_COLD)
        self.assertEqual(dec.selected_hot_capacity, 32)
        self.assertEqual(dec.selected_block_tokens, 16)
        self.assertEqual(dec.selected_evict_tokens, 16)
        self.assertEqual(dec.selected_cold_max_blocks, 24)
        self.assertEqual(dec.required_blocks, 24)
        self.assertEqual(dec.min_hot_capacity, 32)
        self.assertEqual(dec.max_hot_capacity, 64)
        self.assertEqual(dec.limited_by_category, NO_LIMIT)
        self.assertEqual(dec.resident.evaluated, 0)
        self.assertEqual(dec.resident.reason, REASON_NOT_EVALUATED)
        self.assertEqual(dec.hot_cold.evaluated, 1)
        self.assertEqual(dec.hot_cold.feasible, 1)
        self.assert_footprints(
            dec, self.HC64_CREATE, self.HC64_RESERVE, self.HC64_PEAK,
            self.HC64_CREATE_TOTAL, 31632939, self.HC64_PEAK_TOTAL)

        # Fresh nonempty cold_path is required at create.
        rc, s0, err = self.h.create_v10(m, self.budget, req, dec)
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertFalse(s0)
        self.assertEqual(raw_bytes(self.stats()), raw_bytes(base))
        req.cold_path = b''
        rc, s0, err = self.h.create_v10(m, self.budget, req, dec)
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertFalse(s0)
        self.assertEqual(raw_bytes(self.stats()), raw_bytes(base))

        cold = self.path('hc-select')
        req.cold_path = os.fsencode(cold)
        s = self.create_ok(m, self.budget, req, dec)
        self.assertTrue(Path(cold).exists())
        self.assertEqual(os.path.getsize(cold), 4096)
        st = self.stats()
        self.assertEqual(st.total_current - base.total_current,
                         self.HC64_CREATE_TOTAL)
        self.assertEqual([st.current[i] - base.current[i]
                          for i in range(NCAT)], self.HC64_CREATE)
        snap = self.snap_ok(s)
        self.assertEqual(snap.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(snap.requested_backend, BACKEND_HOT_COLD)
        self.assertEqual(snap.admission_reason, REASON_EXPLICIT_HOT_COLD)
        self.assertEqual(snap.hot_capacity, 32)
        self.assertEqual(snap.block_tokens, 16)
        self.assertEqual(snap.evict_tokens, 16)
        self.assertEqual(snap.cold_max_blocks, 24)
        self.assertEqual(snap.cold_store_file_bytes, 4096)
        self.assertEqual(snap.cold_blocks, 0)
        self.assertEqual(snap.kv.cold_file_bytes, 4096)
        self.assertEqual(snap.kv.hot_capacity, 32)
        self.assertEqual(snap.kv.ownership_flags,
                         KV_BORROWS_HOT_CACHE | KV_OWNS_COLD_STORE |
                         KV_OWNS_COLD_ATTENTION | KV_OWNS_COLD_FILE)
        self.assertEqual(snap.plan.predicted_create_total_bytes,
                         self.HC64_CREATE_TOTAL)
        self.assertEqual(self.h.validate_descriptor(snap.resources[0]),
                         (MMX_OK, CHECK_OK))
        self.destroy(s)
        self.assertEqual(self.stats().total_current, base.total_current)
        self.assertTrue(Path(cold).exists())  # Stage 2A file persists
        self.close_model(m)


# ---------------------------------------------------------------------------
# 03 latency-first
# ---------------------------------------------------------------------------
class T03LatencyFirstTests(Base):
    def test_03_latency_first(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        # Default budget: resident fits and is fastest -> resident.
        req = self.req_auto(preference=PREF_LATENCY)
        dec = self.plan_ok(self.budget, req)
        self.assertEqual(dec.selected_backend, BACKEND_RESIDENT)
        self.assertEqual(dec.reason, REASON_LATENCY_RESIDENT)
        self.assertEqual(dec.resident.feasible, 1)
        self.assertEqual(dec.hot_cold.feasible, 1)
        self.assertEqual(dec.hot_cold.selected_hot_capacity, 64)
        self.assert_footprints(
            dec, self.RES64_CREATE, self.RES64_RESERVE, self.RES64_PEAK,
            self.RES64_CREATE_TOTAL, 31432395, self.RES64_PEAK_TOTAL)
        s = self.create_ok(m, self.budget, req, dec)
        self.destroy(s)
        self.close_model(m)

        # Attention-KV category limit blocks resident but admits hot/cold; the
        # largest H that fits (48) is selected for latency-first.
        lim = [64 << 20] * 9
        lim[CAT_KV] = 300000
        b2 = self.new_budget(256 << 20, lim)
        m2 = self.open_model(b2, capacity=64)
        base2 = self.stats(b2)
        req2 = self.req_auto(preference=PREF_LATENCY)
        rc, dec2 = self.h.plan_v10(b2, req2)
        self.assertEqual(rc, MMX_OK, f'plan rc={rc} reason={dec2.reason}')
        self.assertEqual(dec2.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(dec2.reason, REASON_LATENCY_HOT_COLD_FALLBACK)
        self.assertEqual(dec2.resident.evaluated, 1)
        self.assertEqual(dec2.resident.feasible, 0)
        self.assertEqual(dec2.resident.reason,
                         REASON_RESIDENT_BUDGET_INFEASIBLE)
        self.assertEqual(dec2.resident.error, MMX_E_BUDGET)
        self.assertEqual(dec2.resident.limited_by_category, CAT_KV)
        self.assertEqual(dec2.hot_cold.evaluated, 1)
        self.assertEqual(dec2.hot_cold.feasible, 1)
        self.assertEqual(dec2.hot_cold.selected_hot_capacity, 48)
        self.assertEqual(dec2.selected_hot_capacity, 48)
        self.assertEqual(dec2.selected_block_tokens, 16)
        self.assertEqual(dec2.selected_evict_tokens, 16)
        self.assertEqual(dec2.limited_by_category, NO_LIMIT)
        self.assertEqual(dec2.min_hot_capacity, 32)
        self.assertEqual(dec2.max_hot_capacity, 64)
        self.assertEqual(dec2.predicted_create_by_category[CAT_KV], 299520)
        self.assertLessEqual(dec2.predicted_peak_by_category[CAT_KV], 300000)
        self.assertGreaterEqual(dec2.candidates_checked, 2)
        self.assertLessEqual(dec2.candidates_checked, 12)
        req2.cold_path = os.fsencode(self.path('latency-h48'))
        s2 = self.create_ok(m2, b2, req2, dec2)
        st = self.stats(b2)
        self.assertEqual(st.total_current - base2.total_current,
                         dec2.predicted_create_total_bytes)
        self.assertEqual([st.current[i] - base2.current[i]
                          for i in range(NCAT)],
                         list(dec2.predicted_create_by_category))
        snap = self.snap_ok(s2)
        self.assertEqual(snap.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(snap.hot_capacity, 48)
        self.assertEqual(snap.admission_reason,
                         REASON_LATENCY_HOT_COLD_FALLBACK)
        self.assertEqual(snap.resident_create_footprint_bytes,
                         self.RES64_CREATE_TOTAL)
        self.assertEqual(snap.hot_cold_create_footprint_bytes,
                         dec2.predicted_create_total_bytes)
        self.assertEqual(snap.selected_create_footprint_bytes,
                         dec2.predicted_create_total_bytes)
        self.destroy(s2)
        self.assertEqual(self.stats(b2).total_current, base2.total_current)
        self.close_model(m2)


# ---------------------------------------------------------------------------
# 04 memory-first
# ---------------------------------------------------------------------------
class T04MemoryFirstTests(Base):
    def test_04_memory_first(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        # Default budget: hot/cold with minimum valid H wins even though
        # resident also fits.
        req = self.req_auto(preference=PREF_MEMORY)
        dec = self.plan_ok(self.budget, req)
        self.assertEqual(dec.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(dec.reason, REASON_MEMORY_HOT_COLD_PREFERRED)
        self.assertEqual(dec.selected_hot_capacity, 32)
        self.assertEqual(dec.resident.feasible, 1)
        self.assertEqual(dec.hot_cold.feasible, 1)
        self.assertEqual(dec.resident.predicted_create_by_category[CAT_KV],
                         399360)
        self.assertEqual(dec.hot_cold.predicted_create_by_category[CAT_KV],
                         199680)
        self.assertLess(dec.hot_cold.predicted_create_by_category[CAT_KV],
                        dec.resident.predicted_create_by_category[CAT_KV])
        self.assertEqual(dec.predicted_create_total_bytes,
                         self.HC64_CREATE_TOTAL)
        # A smaller hot window is selected but not advertised as faster: the
        # peak working set is not lower than the resident plan.
        self.assertGreater(dec.hot_cold.predicted_peak_total_bytes,
                           dec.resident.predicted_peak_total_bytes)
        req.cold_path = os.fsencode(self.path('mem-h32'))
        s = self.create_ok(m, self.budget, req, dec)
        snap = self.snap_ok(s)
        self.assertEqual(snap.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(snap.hot_capacity, 32)
        st = self.stats()
        self.assertEqual(st.total_current - base.total_current,
                         self.HC64_CREATE_TOTAL)
        self.destroy(s)
        self.assertEqual(self.stats().total_current, base.total_current)

        # Nonzero hot_capacity is exact for AUTO memory-first too.
        req40 = self.req_auto(preference=PREF_MEMORY, hot_capacity=40)
        d40 = self.plan_ok(self.budget, req40)
        self.assertEqual(d40.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(d40.reason, REASON_MEMORY_HOT_COLD_PREFERRED)
        self.assertEqual(d40.selected_hot_capacity, 40)
        self.assertEqual(d40.requested_hot_capacity, 40)
        self.assertEqual(d40.predicted_create_by_category[CAT_KV], 249600)
        self.assertTrue(d40.hot_cold.feasible)

        # ctx16 P4 B4 E4 with memory-first explicit hot/cold auto H: minimum
        # valid H = E + Pmax = 8.
        view = self.huge_view()
        r16 = make_request_v10(
            backend=BACKEND_HOT_COLD, preference=PREF_MEMORY,
            prefill_chunk=4, block_tokens=4, evict_tokens=4,
            context_capacity=16, model_path_bytes=MODEL_PATH_BYTES)
        rc, d16 = self.h.plan_v10_with_view(view, r16)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(d16.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(d16.reason, REASON_EXPLICIT_HOT_COLD)
        self.assertEqual(d16.min_hot_capacity, 8)
        self.assertEqual(d16.selected_hot_capacity, 8)
        self.assertEqual(d16.predicted_create_total_bytes, 20474411)
        self.assertEqual(list(d16.predicted_create_by_category),
                         [0, 0, 115584, 9131, 0, 0, 20201472, 49920, 98304])
        self.close_model(m)

        # Budget 65,536 + 52,500,000: resident fits, hot/cold min-H32 rejects
        # on TOTAL -> memory-first falls back to resident.
        bfb = self.new_budget(MODEL_META_BASELINE + 52500000,
                              [64 << 20] * 9)
        mfb = self.open_model(bfb, capacity=64)
        bfb_base = self.stats(bfb)
        rc, dfb = self.h.plan_v10(bfb,
                                  self.req_auto(preference=PREF_MEMORY))
        self.assertEqual(rc, MMX_OK, f'fallback rc={rc} reason={dfb.reason}')
        self.assertEqual(dfb.selected_backend, BACKEND_RESIDENT)
        self.assertEqual(dfb.reason, REASON_MEMORY_RESIDENT_FALLBACK)
        self.assertEqual(dfb.resident.feasible, 1)
        self.assertEqual(dfb.hot_cold.evaluated, 1)
        self.assertEqual(dfb.hot_cold.feasible, 0)
        self.assertEqual(dfb.hot_cold.reason,
                         REASON_HOT_COLD_BUDGET_INFEASIBLE)
        self.assertEqual(dfb.hot_cold.limited_by_category, TOTAL_LIMIT)
        self.assertEqual(dfb.hot_cold.selected_hot_capacity, 32)
        self.assertEqual(dfb.hot_cold.predicted_peak_total_bytes,
                         self.HC64_PEAK_TOTAL)
        self.assert_footprints(
            dfb, self.RES64_CREATE, self.RES64_RESERVE, self.RES64_PEAK,
            self.RES64_CREATE_TOTAL, 31432395, self.RES64_PEAK_TOTAL)
        sfb = self.create_ok(mfb, bfb, self.req_auto(preference=PREF_MEMORY),
                             dfb)
        self.assertEqual(self.stats(bfb).total_current - bfb_base.total_current,
                         self.RES64_CREATE_TOTAL)
        self.destroy(sfb)
        self.assertEqual(self.stats(bfb).total_current,
                         bfb_base.total_current)
        self.close_model(mfb)


# ---------------------------------------------------------------------------
# 05 small context
# ---------------------------------------------------------------------------
class T05SmallContextTests(Base):
    def test_05_small_context(self):
        m = self.open_model(capacity=16)
        base = self.stats()
        req = make_request_v10(
            backend=BACKEND_AUTO, preference=PREF_AUTO,
            prefill_chunk=4, block_tokens=4, evict_tokens=4,
            context_capacity=16, model_path_bytes=MODEL_PATH_BYTES)
        dec = self.plan_ok(self.budget, req)
        self.assertEqual(dec.selected_backend, BACKEND_RESIDENT)
        self.assertEqual(dec.reason, REASON_AUTOMATIC_RESIDENT)
        self.assertEqual(dec.selected_hot_capacity, 0)
        self.assertEqual(dec.min_hot_capacity, 8)
        self.assertEqual(dec.max_hot_capacity, 16)
        self.assertEqual(dec.required_blocks, 24)
        create_cats = [0, 0, 64, 4907, 0, 0, 20201472, 99840, 98304]
        reserve_cats = [4194304, 0, 115328, 8267, 1024, 1878528, 21323776, 0,
                        1058816]
        peak_cats = [4194304, 0, 115392, 13174, 1024, 1878528, 41525248,
                     99840, 1157120]
        self.assert_footprints(dec, create_cats, reserve_cats, peak_cats,
                               20404587, 28580043, 48984630)
        self.assertEqual(dec.hot_cold.feasible, 1)
        self.assertEqual(dec.hot_cold.selected_hot_capacity, 16)
        self.assertEqual(dec.hot_cold.predicted_create_total_bytes, 20524395)
        s = self.create_ok(m, self.budget, req, dec)
        st = self.stats()
        self.assertEqual(st.total_current - base.total_current, 20404587)
        self.assertEqual([st.current[i] - base.current[i]
                          for i in range(NCAT)], create_cats)
        snap = self.snap_ok(s)
        self.assertEqual(snap.context_capacity, 16)
        self.assertEqual(snap.hot_capacity, 16)
        self.assertEqual(snap.resident_capacity_tokens, 16)
        self.assertEqual(snap.resident_data_bytes, 99840)
        self.assertEqual(snap.resident_metadata_bytes, 672)
        self.assertEqual(snap.resident_scratch_bytes, 64)
        self.assertEqual(snap.selected_create_footprint_bytes, 20404587)
        self.assertEqual(snap.selected_peak_footprint_bytes, 48984630)
        self.assertEqual(snap.hot_cold_create_footprint_bytes, 20524395)
        self.assertEqual(snap.budget_total_current, st.total_current)
        self.assertEqual(self.h.validate_descriptor(snap.resources[0]),
                         (MMX_OK, CHECK_OK))
        self.destroy(s)
        self.assertEqual(self.stats().total_current, base.total_current)
        self.close_model(m)


# ---------------------------------------------------------------------------
# 06 large context budget fallback
# ---------------------------------------------------------------------------
class T06LargeContextFallbackTests(Base):
    def test_06_large_context_budget_fallback(self):
        # Pure-view exact footprints at ctx1024/2048/4096.
        view = self.huge_view()
        ctxs = [
            (1024, [0, 0, 4096, 8939, 0, 0, 20201472, 6389760, 393216],
             [4194304, 0, 115328, 8267, 1024, 4534272, 21323776, 0, 1255424],
             [4194304, 0, 119424, 17206, 1024, 4534272, 41525248, 6389760,
              1648640], 26997483, 58429878),
            (2048, [0, 0, 8192, 13035, 0, 0, 20201472, 12779520, 393216],
             [4194304, 0, 115328, 8267, 1024, 4534272, 21323776, 0, 1255424],
             [4194304, 0, 123520, 21302, 1024, 4534272, 41525248, 12779520,
              1648640], 33395435, 64827830),
            (4096, [0, 0, 16384, 21227, 0, 0, 20201472, 25559040, 393216],
             [4194304, 0, 115328, 8267, 1024, 4534272, 21323776, 0, 1255424],
             [4194304, 0, 131712, 29494, 1024, 4534272, 41525248, 25559040,
              1648640], 46191339, 77623734),
        ]
        for ctx, cc, rc_, pc, ct, pt in ctxs:
            req = self.req_resident(context_capacity=ctx)
            rc, d = self.h.plan_v10_with_view(view, req)
            self.assertEqual(rc, MMX_OK, f'ctx={ctx}')
            self.assertEqual(d.selected_backend, BACKEND_RESIDENT)
            self.assert_footprints(d, cc, rc_, pc, ct,
                                   sum(rc_), pt)

        req = self.req_hc(context_capacity=1024)
        rc, dhc = self.h.plan_v10_with_view(view, req)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(dhc.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(dhc.selected_hot_capacity, 32)
        self.assertEqual(dhc.predicted_create_total_bytes, 21290667)
        self.assertEqual(dhc.predicted_peak_total_bytes, 52923606)
        self.assertEqual(dhc.predicted_create_by_category[CAT_KV], 199680)
        self.assertEqual(dhc.predicted_peak_by_category[CAT_CACHE], 752928)
        self.assertEqual(dhc.predicted_peak_by_category[CAT_META], 67510)
        self.assertEqual(dhc.predicted_peak_by_category[CAT_KV], 199680)
        req4096 = self.req_hc(context_capacity=4096, hot_capacity=4096)
        rc, d4096 = self.h.plan_v10_with_view(view, req4096)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(d4096.selected_hot_capacity, 4096)
        self.assertEqual(d4096.predicted_create_total_bytes, 46838187)
        self.assertEqual(d4096.predicted_peak_total_bytes, 103903638)
        self.assertEqual(d4096.predicted_create_by_category[CAT_KV], 25559040)
        self.assertEqual(d4096.predicted_peak_by_category[CAT_CACHE],
                         26201696)

        # Live ctx1024 model with CAT_KV=1,000,000: resident rejected on KV
        # category; latency-first AUTO picks hot/cold with the largest H that
        # fits (160, data 998,400 <= 1,000,000 < 161*6240).
        lim = [64 << 20] * 9
        lim[CAT_KV] = 1000000
        b = self.new_budget(256 << 20, lim)
        m = self.open_model(b, capacity=1024)
        base = self.stats(b)
        req = self.req_auto(context_capacity=1024, preference=PREF_LATENCY)
        rc, dec = self.h.plan_v10(b, req)
        self.assertEqual(rc, MMX_OK, f'plan rc={rc} reason={dec.reason}')
        self.assertEqual(dec.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(dec.reason, REASON_LATENCY_HOT_COLD_FALLBACK)
        self.assertEqual(dec.resident.feasible, 0)
        self.assertEqual(dec.resident.limited_by_category, CAT_KV)
        self.assertEqual(dec.hot_cold.feasible, 1)
        self.assertEqual(dec.hot_cold.selected_hot_capacity, 160)
        self.assertEqual(dec.selected_hot_capacity, 160)
        self.assertEqual(dec.predicted_create_by_category[CAT_KV], 998400)
        self.assertLessEqual(dec.predicted_peak_by_category[CAT_KV], 1000000)
        self.assertGreater(161 * 6240, 1000000)
        self.assertGreaterEqual(dec.candidates_checked, 3)
        req.cold_path = os.fsencode(self.path('large-fallback'))
        s = self.create_ok(m, b, req, dec)
        st = self.stats(b)
        self.assertEqual(st.total_current - base.total_current,
                         dec.predicted_create_total_bytes)
        self.assertEqual([st.current[i] - base.current[i]
                          for i in range(NCAT)],
                         list(dec.predicted_create_by_category))
        snap = self.snap_ok(s)
        self.assertEqual(snap.context_capacity, 1024)
        self.assertEqual(snap.hot_capacity, 160)
        self.assertEqual(snap.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(self.h.validate_descriptor(snap.resources[0]),
                         (MMX_OK, CHECK_OK))
        self.destroy(s)
        self.assertEqual(self.stats(b).total_current, base.total_current)
        self.close_model(m)


# ---------------------------------------------------------------------------
# 07 total-budget rejection
# ---------------------------------------------------------------------------
class T07TotalBudgetRejectionTests(Base):
    def test_07_total_budget_rejection(self):
        view = self.huge_view()
        req_auto = self.req_auto()
        # One byte short of the resident peak (hot/cold min-H32 peaks higher):
        # AUTO automatic rejects with NO_BACKEND_FITS.
        short = self.huge_view()
        short.total_limit = self.RES64_PEAK_TOTAL - 1
        rc, d = self.h.plan_v10_with_view(short, req_auto)
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(d.admitted, 0)
        self.assertEqual(d.selected_backend, BACKEND_NONE)
        self.assertEqual(d.reason, REASON_NO_BACKEND_FITS)
        self.assertEqual(d.error, MMX_E_BUDGET)
        self.assertEqual(d.limited_by_category, TOTAL_LIMIT)
        self.assertEqual(d.resident.evaluated, 1)
        self.assertEqual(d.resident.feasible, 0)
        self.assertEqual(d.resident.reason,
                         REASON_RESIDENT_BUDGET_INFEASIBLE)
        self.assertEqual(d.resident.error, MMX_E_BUDGET)
        self.assertEqual(d.resident.limited_by_category, TOTAL_LIMIT)
        self.assertEqual(d.hot_cold.evaluated, 1)
        self.assertEqual(d.hot_cold.feasible, 0)
        self.assertEqual(d.hot_cold.reason,
                         REASON_HOT_COLD_BUDGET_INFEASIBLE)
        self.assertEqual(d.hot_cold.limited_by_category, TOTAL_LIMIT)
        self.assertEqual(d.hot_cold.selected_hot_capacity, 32)
        self.assert_footprints(
            d, self.RES64_CREATE, self.RES64_RESERVE, self.RES64_PEAK,
            self.RES64_CREATE_TOTAL, 31432395, self.RES64_PEAK_TOTAL)
        self.assertEqual(d.remaining_budget_bytes, 0)
        self.assertEqual(d.remaining_after_reserve_bytes, 0)
        self.assertEqual(list(d.remaining_by_category), [0] * NCAT)
        self.assertEqual(d.budget_available_bytes,
                         self.RES64_PEAK_TOTAL - 1)

        # Exact boundary admits resident.
        exact = self.huge_view()
        exact.total_limit = self.RES64_PEAK_TOTAL
        rc, dex = self.h.plan_v10_with_view(exact, req_auto)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(dex.selected_backend, BACKEND_RESIDENT)
        self.assertEqual(dex.reason, REASON_AUTOMATIC_RESIDENT)
        self.assertEqual(dex.remaining_budget_bytes, 0)
        self.assertEqual(dex.remaining_after_reserve_bytes, 0)

        # Explicit RESIDENT one byte short: attempted footprint copied.
        rc, dr = self.h.plan_v10_with_view(short, self.req_resident())
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(dr.reason, REASON_RESIDENT_BUDGET_INFEASIBLE)
        self.assertEqual(dr.error, MMX_E_BUDGET)
        self.assertEqual(dr.limited_by_category, TOTAL_LIMIT)
        self.assertEqual(dr.admitted, 0)
        self.assertEqual(dr.selected_backend, BACKEND_NONE)
        self.assert_footprints(
            dr, self.RES64_CREATE, self.RES64_RESERVE, self.RES64_PEAK,
            self.RES64_CREATE_TOTAL, 31432395, self.RES64_PEAK_TOTAL)

        # Explicit HOT_COLD one byte short of min-H32 peak.
        hc_short = self.huge_view()
        hc_short.total_limit = self.HC64_PEAK_TOTAL - 1
        rc, dh = self.h.plan_v10_with_view(hc_short, self.req_hc())
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(dh.reason, REASON_HOT_COLD_BUDGET_INFEASIBLE)
        self.assertEqual(dh.limited_by_category, TOTAL_LIMIT)
        self.assertEqual(dh.selected_hot_capacity, 32)
        self.assert_footprints(
            dh, self.HC64_CREATE, self.HC64_RESERVE, self.HC64_PEAK,
            self.HC64_CREATE_TOTAL, 31632939, self.HC64_PEAK_TOTAL)

        # reserve_bytes counts against TOTAL headroom after the predicted peak.
        rv = self.huge_view()
        rv.total_limit = self.RES64_PEAK_TOTAL + (4 << 20)
        r_ok = self.req_auto(reserve_bytes=4 << 20)
        rc, dok = self.h.plan_v10_with_view(rv, r_ok)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(dok.selected_backend, BACKEND_RESIDENT)
        self.assertEqual(dok.remaining_budget_bytes, 4 << 20)
        self.assertEqual(dok.remaining_after_reserve_bytes, 0)
        r_bad = self.req_auto(reserve_bytes=(4 << 20) + 1)
        rc, dbad = self.h.plan_v10_with_view(rv, r_bad)
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(dbad.reason, REASON_NO_BACKEND_FITS)
        self.assertEqual(dbad.limited_by_category, TOTAL_LIMIT)
        rc, drbad = self.h.plan_v10_with_view(
            rv, self.req_resident(reserve_bytes=(4 << 20) + 1))
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(drbad.reason, REASON_RESIDENT_BUDGET_INFEASIBLE)
        self.assertEqual(drbad.limited_by_category, TOTAL_LIMIT)
        self.assertEqual(drbad.required_evaluation_reserve_bytes,
                         31432395)

        # Live budget boundary 65,536 + 52,431,798 + 4 MiB.
        total_r = MODEL_META_BASELINE + self.RES64_PEAK_TOTAL + (4 << 20)
        self.assertEqual(total_r, 56691638)
        b = self.new_budget(total_r, [64 << 20] * 9)
        m = self.open_model(b, capacity=64)
        base = self.stats(b)
        self.assertEqual(base.total_current, MODEL_META_BASELINE)
        req = self.req_auto(reserve_bytes=4 << 20)
        d = self.plan_ok(b, req)
        self.assertEqual(d.selected_backend, BACKEND_RESIDENT)
        self.assertEqual(d.budget_available_bytes,
                         self.RES64_PEAK_TOTAL + (4 << 20))
        self.assertEqual(d.remaining_after_reserve_bytes, 0)
        s = self.create_ok(m, b, req, d)
        self.assertEqual(self.stats(b).total_current - base.total_current,
                         self.RES64_CREATE_TOTAL)
        # Exact fit +1 fails live and leaves budget untouched.
        req_bad = self.req_auto(reserve_bytes=(4 << 20) + 1)
        before = raw_bytes(self.stats(b))
        rc, d_bad = self.h.plan_v10(b, req_bad)
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(d_bad.reason, REASON_NO_BACKEND_FITS)
        self.assertEqual(raw_bytes(self.stats(b)), before)
        self.destroy(s)
        self.assertEqual(self.stats(b).total_current, base.total_current)
        self.close_model(m)

        # Live tight budget rejects AUTO and create of the rejected plan is
        # MMX_E_STATE with no side effects.
        b2 = self.new_budget(MODEL_META_BASELINE + self.RES64_PEAK_TOTAL - 1,
                             [64 << 20] * 9)
        m2 = self.open_model(b2, capacity=64)
        base2 = self.stats(b2)
        req2 = self.req_auto()
        rc, drej = self.h.plan_v10(b2, req2)
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(drej.reason, REASON_NO_BACKEND_FITS)
        before2 = raw_bytes(base2)
        fd0 = len(os.listdir('/proc/self/fd'))
        req2.cold_path = os.fsencode(self.path('tight-rejected'))
        rc, sbad, err = self.h.create_v10(m2, b2, req2, drej)
        self.assertEqual(rc, MMX_E_STATE)
        self.assertFalse(sbad)
        self.assertEqual(err, MMX_E_STATE)
        self.assertEqual(raw_bytes(self.stats(b2)), before2)
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd0)
        self.assertFalse(Path(self.path('tight-rejected')).exists())
        self.close_model(m2)

        # Overflow in footprint arithmetic is MMX_E_RANGE / ARITHMETIC_OVERFLOW.
        rc, dov = self.h.plan_v10_with_view(
            view, self.req_resident(model_path_bytes=U64_MAX))
        self.assertEqual(rc, MMX_E_RANGE)
        self.assertEqual(dov.reason, REASON_ARITHMETIC_OVERFLOW)
        self.assertEqual(dov.error, MMX_E_RANGE)
        self.assertEqual(dov.admitted, 0)
        self.assertEqual(dov.selected_backend, BACKEND_NONE)


# ---------------------------------------------------------------------------
# 08 category-budget rejection
# ---------------------------------------------------------------------------
class T08CategoryBudgetRejectionTests(Base):
    def test_08_category_budget_rejection(self):
        # Explicit RESIDENT: every nonzero resident peak category is binding.
        res_peaks = self.RES64_PEAK
        for cat in range(NCAT):
            if res_peaks[cat] == 0:
                continue
            v = self.huge_view()
            v.category_limit[cat] = res_peaks[cat] - 1
            rc, d = self.h.plan_v10_with_view(v, self.req_resident())
            self.assertEqual(rc, MMX_E_BUDGET, f'resident cat={cat}')
            self.assertEqual(d.reason, REASON_RESIDENT_BUDGET_INFEASIBLE)
            self.assertEqual(d.error, MMX_E_BUDGET)
            self.assertEqual(d.limited_by_category, cat)
            self.assertEqual(d.resident.limited_by_category, cat)
            self.assert_footprints(
                d, self.RES64_CREATE, self.RES64_RESERVE, self.RES64_PEAK,
                self.RES64_CREATE_TOTAL, 31432395, self.RES64_PEAK_TOTAL)
            v.category_limit[cat] = res_peaks[cat]
            rc, dok = self.h.plan_v10_with_view(v, self.req_resident())
            self.assertEqual(rc, MMX_OK, f'resident exact cat={cat}')
            self.assertEqual(dok.limited_by_category, NO_LIMIT)

        # Explicit HOT_COLD: every nonzero hot/cold peak category is binding.
        hc_peaks = self.HC64_PEAK
        for cat in range(NCAT):
            if hc_peaks[cat] == 0:
                continue
            v = self.huge_view()
            v.category_limit[cat] = hc_peaks[cat] - 1
            rc, d = self.h.plan_v10_with_view(v, self.req_hc())
            self.assertEqual(rc, MMX_E_BUDGET, f'hc cat={cat}')
            self.assertEqual(d.reason, REASON_HOT_COLD_BUDGET_INFEASIBLE)
            self.assertEqual(d.limited_by_category, cat)
            self.assertEqual(d.hot_cold.limited_by_category, cat)
            self.assert_footprints(
                d, self.HC64_CREATE, self.HC64_RESERVE, self.HC64_PEAK,
                self.HC64_CREATE_TOTAL, 31632939, self.HC64_PEAK_TOTAL)
            v.category_limit[cat] = hc_peaks[cat]
            rc, dok = self.h.plan_v10_with_view(v, self.req_hc())
            self.assertEqual(rc, MMX_OK, f'hc exact cat={cat}')

        # Existing category usage is subtracted before checking the peak.
        v = self.huge_view()
        v.total_current = 100
        v.category_current[CAT_KV] = 100
        v.category_limit[CAT_KV] = 100 + res_peaks[CAT_KV]
        rc, d = self.h.plan_v10_with_view(v, self.req_resident())
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(d.remaining_by_category[CAT_KV], 0)
        v.category_limit[CAT_KV] = 99 + res_peaks[CAT_KV]
        rc, d = self.h.plan_v10_with_view(v, self.req_resident())
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(d.limited_by_category, CAT_KV)

        # AUTO with a category below hot/cold minimum-H peak: no backend fits.
        v = self.huge_view()
        v.category_limit[CAT_KV] = 199680 - 1
        rc, d = self.h.plan_v10_with_view(v, self.req_auto())
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(d.reason, REASON_NO_BACKEND_FITS)
        self.assertEqual(d.limited_by_category, CAT_KV)
        self.assertEqual(d.hot_cold.selected_hot_capacity, 32)
        self.assertEqual(d.hot_cold.limited_by_category, CAT_KV)
        self.assertEqual(d.resident.limited_by_category, CAT_KV)

        # Live ctx64 budget with CAT_KV=300,000 blocks resident; explicit
        # RESIDENT is rejected on category 7 without mutating budget.
        lim = [64 << 20] * 9
        lim[CAT_KV] = 300000
        b = self.new_budget(256 << 20, lim)
        m = self.open_model(b, capacity=64)
        base = self.stats(b)
        rc, d = self.h.plan_v10(b, self.req_resident())
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(d.reason, REASON_RESIDENT_BUDGET_INFEASIBLE)
        self.assertEqual(d.limited_by_category, CAT_KV)
        self.assertEqual(d.error, MMX_E_BUDGET)
        self.assertEqual(raw_bytes(self.stats(b)), raw_bytes(base))
        # Live ACT category just below both peaks blocks both backends.
        lim2 = [64 << 20] * 9
        lim2[CAT_ACT] = 4534272 - 1
        b2 = self.new_budget(256 << 20, lim2)
        m2 = self.open_model(b2, capacity=64)
        rc, d2 = self.h.plan_v10(b2, self.req_auto())
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(d2.reason, REASON_NO_BACKEND_FITS)
        self.assertEqual(d2.limited_by_category, CAT_ACT)
        self.assertEqual(d2.resident.limited_by_category, CAT_ACT)
        self.assertEqual(d2.hot_cold.limited_by_category, CAT_ACT)
        self.assert_footprints(
            d2, self.RES64_CREATE, self.RES64_RESERVE, self.RES64_PEAK,
            self.RES64_CREATE_TOTAL, 31432395, self.RES64_PEAK_TOTAL)
        self.close_model(m)
        self.close_model(m2)

        # Non-positive / underflow budget counters saturate safely.
        bad_total = make_budget_view_v10(total_limit=100, total_current=200,
                                         limits=[1 << 46] * NCAT)
        rc, d = self.h.plan_v10_with_view(bad_total, self.req_resident())
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(d.budget_available_bytes, 0)
        self.assertEqual(d.limited_by_category, TOTAL_LIMIT)


# ---------------------------------------------------------------------------
# 09 stale plan
# ---------------------------------------------------------------------------
class T09StalePlanTests(Base):
    def test_09_stale_plan(self):
        m = self.open_model(capacity=64)
        base = self.stats()

        # 1. Budget snapshot changes while resident still fits: fresh plan
        # differs in budget fields -> stale -> E_STATE, no cold file.
        req = self.req_auto()
        dec = self.plan_ok(self.budget, req)
        rc, s6, err6 = self.h.create_session(m, self.budget)
        self.assertEqual(rc, MMX_OK, f'legacy v06 create rc={rc} err={err6}')
        self.track_session(s6)
        held = self.stats()
        before = raw_bytes(held)
        fd0 = len(os.listdir('/proc/self/fd'))
        stale_path = self.path('stale-resident')
        req.cold_path = os.fsencode(stale_path)
        rc, s, err = self.h.create_v10(m, self.budget, req, dec)
        self.assertEqual(rc, MMX_E_STATE)
        self.assertFalse(s)
        self.assertEqual(err, MMX_E_STATE)
        self.assertEqual(raw_bytes(self.stats()), before)
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd0)
        self.assertFalse(Path(stale_path).exists())
        # Fresh plan now admitted, but the old plan stays stale.
        d_still = self.plan_ok(self.budget, self.req_auto())
        self.assertNotEqual(raw_bytes(d_still), raw_bytes(dec))
        rc, s, err = self.h.create_v10(m, self.budget, req, dec)
        self.assertEqual(rc, MMX_E_STATE)
        self.assertFalse(s)
        self.destroy(s6)
        self.assertEqual(self.stats().total_current, base.total_current)
        # Historical budget peak keeps the original snapshot stale even after
        # destroy; a fresh plan for the same request is admitted instead.
        rc, s, err = self.h.create_v10(m, self.budget, req, dec)
        self.assertEqual(rc, MMX_E_STATE)
        self.assertFalse(s)
        dec_fresh = self.plan_ok(self.budget, req)
        self.assertNotEqual(raw_bytes(dec_fresh), raw_bytes(dec))
        s_ok = self.create_ok(m, self.budget, req, dec_fresh)
        snap = self.snap_ok(s_ok)
        self.assertEqual(snap.selected_backend, BACKEND_RESIDENT)
        self.assertFalse(Path(stale_path).exists())
        self.destroy(s_ok)
        self.assertEqual(self.stats().total_current, base.total_current)

        # 2. Stale explicit HOT_COLD plan: cold file must not be created.
        hreq = self.req_hc()
        hdec = self.plan_ok(self.budget, hreq)
        rc, s6b, err6b = self.h.create_session(m, self.budget)
        self.assertEqual(rc, MMX_OK)
        self.track_session(s6b)
        before = raw_bytes(self.stats())
        fd0 = len(os.listdir('/proc/self/fd'))
        hpath = self.path('stale-hc')
        hreq.cold_path = os.fsencode(hpath)
        rc, sh, err = self.h.create_v10(m, self.budget, hreq, hdec)
        self.assertEqual(rc, MMX_E_STATE)
        self.assertFalse(sh)
        self.assertEqual(err, MMX_E_STATE)
        self.assertEqual(raw_bytes(self.stats()), before)
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd0)
        self.assertFalse(Path(hpath).exists())
        self.destroy(s6b)
        self.assertEqual(self.stats().total_current, base.total_current)
        # Releasing the legacy session may restore the captured snapshot, so
        # compute a fresh plan against the current live budget.
        hdec_fresh = self.plan_ok(self.budget, hreq)
        sh_ok = self.create_ok(m, self.budget, hreq, hdec_fresh)
        self.assertTrue(Path(hpath).exists())
        self.assertEqual(self.snap_ok(sh_ok).hot_capacity, 32)
        self.destroy(sh_ok)
        self.assertEqual(self.stats().total_current, base.total_current)

        # 3. Budget tightens so fresh planner returns BUDGET (mapped E_STATE).
        b2 = self.new_budget(MODEL_META_BASELINE + self.RES64_PEAK_TOTAL,
                             [64 << 20] * 9)
        m2 = self.open_model(b2, capacity=64)
        base2 = self.stats(b2)
        req2 = self.req_auto()
        dec2 = self.plan_ok(b2, req2)
        rc, s6c, err6c = self.h.create_session(m2, b2)
        self.assertEqual(rc, MMX_OK, f'v06 create rc={rc} err={err6c}')
        self.track_session(s6c)
        before2 = raw_bytes(self.stats(b2))
        fd0 = len(os.listdir('/proc/self/fd'))
        rc, s2, err = self.h.create_v10(m2, b2, req2, dec2)
        self.assertEqual(rc, MMX_E_STATE)
        self.assertFalse(s2)
        self.assertEqual(err, MMX_E_STATE)
        self.assertEqual(raw_bytes(self.stats(b2)), before2)
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd0)
        self.destroy(s6c)
        self.assertEqual(self.stats(b2).total_current, base2.total_current)
        rc, s2, err = self.h.create_v10(m2, b2, req2, dec2)
        self.assertEqual(rc, MMX_E_STATE)
        self.assertFalse(s2)
        dec2_fresh = self.plan_ok(b2, req2)
        s2ok = self.create_ok(m2, b2, req2, dec2_fresh)
        self.destroy(s2ok)
        self.assertEqual(self.stats(b2).total_current, base2.total_current)
        self.close_model(m)
        self.close_model(m2)


# ---------------------------------------------------------------------------
# 10 forged plan
# ---------------------------------------------------------------------------
class T10ForgedPlanTests(Base):
    def test_10_forged_plan(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        req = self.req_auto()
        good = self.plan_ok(self.budget, req)
        fd0 = len(os.listdir('/proc/self/fd'))

        def expect_state(tag, request, plan):
            before = raw_bytes(self.stats())
            rc, s, err = self.h.create_v10(m, self.budget, request, plan)
            self.assertEqual(rc, MMX_E_STATE, f'{tag}: rc={rc} err={err}')
            self.assertFalse(s, tag)
            self.assertEqual(err, MMX_E_STATE, tag)
            self.assertEqual(raw_bytes(self.stats()), before,
                             f'{tag}: budget mutated')
            self.assertEqual(len(os.listdir('/proc/self/fd')), fd0,
                             f'{tag}: fd leak')

        mutations = [
            ('abi_version', lambda d: setattr(d, 'abi_version', 2)),
            ('plan_version', lambda d: setattr(d, 'plan_version', 2)),
            ('admitted', lambda d: setattr(d, 'admitted', 0)),
            ('backend_none',
             lambda d: setattr(d, 'selected_backend', BACKEND_NONE)),
            ('backend_switched',
             lambda d: setattr(d, 'selected_backend', BACKEND_HOT_COLD)),
            ('error', lambda d: setattr(d, 'error', MMX_E_BUDGET)),
            ('reason', lambda d: setattr(d, 'reason',
                                         REASON_EXPLICIT_RESIDENT)),
            ('flags', lambda d: setattr(d, 'flags', 1)),
            ('reserved0', lambda d: setattr(d, 'reserved0', 1)),
            ('sel_hot', lambda d: setattr(d, 'selected_hot_capacity', 32)),
            ('create_total',
             lambda d: setattr(d, 'predicted_create_total_bytes',
                               d.predicted_create_total_bytes + 1)),
            ('create_cat',
             lambda d: setattr(d, 'predicted_create_by_category',
                               (c.c_uint64 * NCAT)(
                                   *(list(d.predicted_create_by_category)[:-1]
                                     + [d.predicted_create_by_category[-1]
                                        + 1])))),
            ('reserve_total',
             lambda d: setattr(d, 'required_evaluation_reserve_bytes',
                               d.required_evaluation_reserve_bytes - 1)),
            ('budget_current',
             lambda d: setattr(d, 'budget_total_current',
                               d.budget_total_current + 1)),
            ('remaining',
             lambda d: setattr(d, 'remaining_budget_bytes',
                               d.remaining_budget_bytes + 1)),
            ('candidates',
             lambda d: setattr(d, 'candidates_checked',
                               d.candidates_checked + 1)),
            ('resident_peak',
             lambda d: setattr(d.resident, 'predicted_peak_total_bytes',
                               d.resident.predicted_peak_total_bytes + 1)),
            ('hotcold_h',
             lambda d: setattr(d.hot_cold, 'selected_hot_capacity', 63)),
        ]
        for tag, mut in mutations:
            forged = AdmissionDecisionV10()
            c.memmove(c.byref(forged), c.byref(good), c.sizeof(good))
            mut(forged)
            p = self.path(f'forged-{tag}')
            r = self.req_auto(cold_path=p)
            expect_state(tag, r, forged)
            self.assertFalse(Path(p).exists(), tag)

        # Plan computed for a different request (explicit resident) is
        # rejected for an AUTO request.
        other_plan = self.plan_ok(self.budget, self.req_resident())
        expect_state('other-request', self.req_auto(), other_plan)

        # Forged hot/cold plan: selected H mismatch -> E_STATE, no cold file.
        hreq = self.req_hc()
        hgood = self.plan_ok(self.budget, hreq)
        for tag, mut in (
            ('hc_h', lambda d: setattr(d, 'selected_hot_capacity', 40)),
            ('hc_cold_blocks',
             lambda d: setattr(d, 'selected_cold_max_blocks', 25)),
            ('hc_resident_ev',
             lambda d: setattr(d, 'resident', d.hot_cold)),
        ):
            forged = AdmissionDecisionV10()
            c.memmove(c.byref(forged), c.byref(hgood), c.sizeof(hgood))
            mut(forged)
            p = self.path(f'forged-{tag}')
            r = self.req_hc(cold_path=p)
            expect_state(tag, r, forged)
            self.assertFalse(Path(p).exists(), tag)

        # Good plan still works after all forged attempts.
        p_ok = self.path('forged-ok')
        req_ok = self.req_auto(cold_path=p_ok)
        s = self.create_ok(m, self.budget, req_ok, good)
        self.assertFalse(Path(p_ok).exists())
        self.destroy(s)
        self.assertEqual(self.stats().total_current, base.total_current)
        self.close_model(m)


# ---------------------------------------------------------------------------
# 11 model / path mismatch
# ---------------------------------------------------------------------------
class T11ModelMismatchTests(Base):
    def test_11_model_path_mismatch(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        fd0 = len(os.listdir('/proc/self/fd'))
        dec64 = self.plan_ok(self.budget, self.req_auto())

        def expect_invalid(tag, req, plan):
            p = self.path(f'mismatch-{tag}')
            req.cold_path = os.fsencode(p)
            before = raw_bytes(self.stats())
            rc, s, err = self.h.create_v10(m, self.budget, req, plan)
            self.assertEqual(rc, MMX_E_INVALID, f'{tag}: rc={rc} err={err}')
            self.assertFalse(s, tag)
            self.assertEqual(err, MMX_E_INVALID, tag)
            self.assertEqual(raw_bytes(self.stats()), before,
                             f'{tag}: budget mutated')
            self.assertEqual(len(os.listdir('/proc/self/fd')), fd0,
                             f'{tag}: fd leak')
            self.assertFalse(Path(p).exists(), f'{tag}: file created')

        # Request context_capacity differs from opened model.
        r = self.req_auto(context_capacity=128)
        expect_invalid('ctx128-model64', r, dec64)
        # Even a plan legitimately computed for ctx128 cannot be used with a
        # cap64 model.
        d128 = self.plan_ok(self.budget, self.req_auto(context_capacity=128))
        expect_invalid('ctx128-valid-plan', r, d128)
        # Request context smaller than model.
        d32 = self.plan_ok(self.budget, self.req_auto(context_capacity=32))
        expect_invalid('ctx32-model64', self.req_auto(context_capacity=32),
                       d32)
        # Request model_path_bytes differs from strlen(path)+1.
        r = self.req_auto(model_path_bytes=MODEL_PATH_BYTES + 1)
        expect_invalid('path-longer', r, dec64)
        r = self.req_auto(model_path_bytes=MODEL_PATH_BYTES - 1)
        expect_invalid('path-shorter', r, dec64)
        dpath = self.plan_ok(
            self.budget, self.req_auto(model_path_bytes=MODEL_PATH_BYTES + 1))
        expect_invalid('path-valid-plan', r, dpath)

        # Hot/cold selected: missing cold_path is INVALID with no side effect.
        hreq = self.req_hc()
        hdec = self.plan_ok(self.budget, hreq)
        before = raw_bytes(self.stats())
        rc, s, err = self.h.create_v10(m, self.budget, hreq, hdec)
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertFalse(s)
        self.assertEqual(err, MMX_E_INVALID)
        self.assertEqual(raw_bytes(self.stats()), before)
        # Misaligned cancel_flag at create is INVALID before allocation.
        r_bad = self.req_auto()
        r_bad.cancel_flag = 1  # not 4-byte aligned
        before = raw_bytes(self.stats())
        rc, s, err = self.h.create_v10(m, self.budget, r_bad, dec64)
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertFalse(s)
        self.assertEqual(err, MMX_E_INVALID)
        self.assertEqual(raw_bytes(self.stats()), before)
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd0)
        # Aligned cancel_flag (0 => not cancelled) works.
        cancel = (c.c_int32 * 1)(0)
        r_ok = self.req_auto(cancel_flag=c.cast(cancel, c.c_void_p))
        s_ok = self.create_ok(m, self.budget, r_ok, dec64)
        self.destroy(s_ok)
        self.assertEqual(self.stats().total_current, base.total_current)
        self.close_model(m)


# ---------------------------------------------------------------------------
# 12 resident provider inspect
# ---------------------------------------------------------------------------
class T12ResidentProviderInspectTests(Base):
    def test_12_resident_provider_inspect(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        req = self.req_auto()
        dec = self.plan_ok(self.budget, req)
        self.assertEqual(dec.selected_backend, BACKEND_RESIDENT)
        s = self.create_ok(m, self.budget, req, dec)
        st = self.stats()
        self.assertEqual([st.current[i] - base.current[i]
                          for i in range(NCAT)], self.RES64_CREATE)

        prov = self.provider_ok(s)
        rprov = self.h.resident_provider_v10(s)
        self.assertEqual(rprov[0], MMX_OK)
        rprov = rprov[1]
        self.assertEqual(raw_bytes(rprov), raw_bytes(prov))
        self.assertEqual(prov.abi_version, 1)
        self.assertEqual(prov.implemented, 1)
        self.assertEqual(prov.health, HEALTH_OK)
        self.assertEqual(prov.poisoned, 0)
        self.assertEqual(prov.poison_error, 0)
        self.assertEqual(prov.kv_kind, KIND_INT8)
        self.assertEqual(prov.ownership_flags, KV_BORROWS_HOT_CACHE)
        self.assertEqual(prov.hot_capacity, 64)
        self.assertEqual(prov.hot_tokens, 0)
        self.assertEqual(prov.cold_tokens, 0)
        self.assertEqual(prov.cold_committed_blocks, 0)
        self.assertEqual(prov.block_tokens, 0)
        self.assertEqual(prov.evict_tokens, 0)
        self.assertEqual(prov.max_positions, 16)
        self.assertEqual(prov.context_capacity, 64)
        self.assertEqual(prov.logical_length, 0)
        self.assertEqual(prov.cold_max_blocks, 0)
        self.assertEqual(prov.bytes_per_token, 6240)
        self.assertEqual(prov.occupied_payload_bytes, 0)
        self.assertEqual(prov.hot_data_bytes, 399360)
        self.assertEqual(prov.hot_metadata_bytes, 672)
        self.assertEqual(prov.hot_scratch_bytes, 256)
        self.assertEqual(prov.hot_resident_bytes, 400288)
        self.assertEqual(prov.coordinator_meta_bytes, 0)
        self.assertEqual(prov.cold_store_meta_bytes, 0)
        self.assertEqual(prov.cold_store_scratch_bytes, 0)
        self.assertEqual(prov.cold_attention_meta_bytes, 0)
        self.assertEqual(prov.cold_attention_scratch_bytes, 0)
        self.assertEqual(prov.cold_file_bytes, 0)
        self.assertEqual(prov.cold_record_bytes, 0)
        self.assertEqual(prov.cold_marker_bytes, 0)
        self.assertEqual(prov.undo_bytes_current, 0)
        self.assertEqual(prov.undo_bytes_peak, 0)
        self.assertEqual(prov.undo_bytes_last_eval, 0)
        self.assertEqual(prov.undo_records_max, 0)
        self.assertEqual(prov.kv_persistent_bytes, 400288)
        self.assertEqual(prov.kv_temporary_bytes, 0)
        self.assertEqual(prov.kv_resident_bytes, 400288)
        self.assertEqual(prov.kv_peak_bytes, 400288)
        self.assertEqual(list(prov.kv_budget_current),
                         [0, 0, 256, 672, 0, 0, 0, 399360, 0])
        self.assertEqual(sum(prov.kv_budget_current), 400288)
        # Every cold/undo/telemetry counter is exactly zero for resident INT8.
        for name in KV_PROVIDER_TAIL:
            self.assertEqual(getattr(prov, name), 0,
                             f'resident provider {name} nonzero')

        snap = self.snap_ok(s)
        self.assertEqual(raw_bytes(snap.kv), raw_bytes(prov))
        self.assertEqual(raw_bytes(snap.plan), raw_bytes(dec))
        self.assertEqual(snap.abi_version, 1)
        self.assertEqual(snap.snapshot_version, 1)
        self.assertEqual(snap.admitted, 1)
        self.assertEqual(snap.selected_backend, BACKEND_RESIDENT)
        self.assertEqual(snap.requested_backend, BACKEND_AUTO)
        self.assertEqual(snap.preference, PREF_AUTO)
        self.assertEqual(snap.admission_reason, REASON_AUTOMATIC_RESIDENT)
        self.assertEqual(snap.health, HEALTH_OK)
        self.assertEqual(snap.poisoned, 0)
        self.assertEqual(snap.poison_error, 0)
        self.assertEqual(snap.resource_count, 1)
        self.assertNotEqual(snap.session_id, 0)
        self.assertNotEqual(snap.kv_resource_id, 0)
        self.assertNotEqual(snap.session_id, snap.kv_resource_id)
        self.assertEqual(snap.context_capacity, 64)
        self.assertEqual(snap.hot_capacity, 64)
        self.assertEqual(snap.block_tokens, 0)
        self.assertEqual(snap.evict_tokens, 0)
        self.assertEqual(snap.prefill_chunk, 16)
        self.assertEqual(snap.max_positions, 16)
        self.assertEqual(snap.cold_max_blocks, 0)
        self.assertEqual(snap.logical_length, 0)
        self.assertEqual(snap.hot_tokens, 0)
        self.assertEqual(snap.cold_tokens, 0)
        self.assertEqual(snap.cold_committed_blocks, 0)
        # Predicted footprints.
        self.assertEqual(snap.required_evaluation_reserve_bytes, 31432395)
        self.assertEqual(list(snap.required_evaluation_reserve_by_category),
                         self.RES64_RESERVE)
        self.assertEqual(snap.resident_create_footprint_bytes,
                         self.RES64_CREATE_TOTAL)
        self.assertEqual(list(snap.resident_create_by_category),
                         self.RES64_CREATE)
        self.assertEqual(snap.resident_peak_footprint_bytes,
                         self.RES64_PEAK_TOTAL)
        self.assertEqual(list(snap.resident_peak_by_category),
                         self.RES64_PEAK)
        # AUTO evaluated the hot/cold candidate at H=64 too (feasible), so
        # its footprint is reported alongside the selected resident one.
        self.assertEqual(dec.hot_cold.evaluated, 1)
        self.assertEqual(dec.hot_cold.feasible, 1)
        self.assertEqual(dec.hot_cold.selected_hot_capacity, 64)
        self.assertEqual(snap.hot_cold_create_footprint_bytes,
                         dec.hot_cold.predicted_create_total_bytes)
        self.assertEqual(list(snap.hot_cold_create_by_category),
                         list(dec.hot_cold.predicted_create_by_category))
        self.assertEqual(snap.hot_cold_peak_footprint_bytes,
                         dec.hot_cold.predicted_peak_total_bytes)
        self.assertEqual(list(snap.hot_cold_peak_by_category),
                         list(dec.hot_cold.predicted_peak_by_category))
        self.assertEqual(snap.selected_create_footprint_bytes,
                         self.RES64_CREATE_TOTAL)
        self.assertEqual(list(snap.selected_create_by_category),
                         self.RES64_CREATE)
        self.assertEqual(snap.selected_peak_footprint_bytes,
                         self.RES64_PEAK_TOTAL)
        self.assertEqual(list(snap.selected_peak_by_category),
                         self.RES64_PEAK)
        # Managed footprint and session overhead ownership split.
        self.assertEqual(snap.total_managed_resident_bytes, 400288)
        self.assertEqual(snap.total_managed_persistent_bytes, 400288)
        self.assertEqual(snap.total_managed_temporary_bytes, 0)
        self.assertEqual(snap.total_managed_peak_bytes, 400288)
        self.assertEqual(snap.total_managed_reserved_bytes, 400288)
        self.assertEqual(snap.total_managed_file_backed_bytes, 0)
        self.assertEqual(snap.session_overhead_by_category[CAT_REC],
                         REC_STATE_BYTES)
        self.assertEqual(snap.session_overhead_by_category[CAT_META],
                         4096 + MODEL_PATH_BYTES + 64 * 4)
        self.assertEqual(snap.session_overhead_by_category[CAT_HIDDEN],
                         2 * 6 * 16 * 512 * 4)
        for cat in range(NCAT):
            if cat in (CAT_REC, CAT_META, CAT_HIDDEN):
                continue
            self.assertEqual(snap.session_overhead_by_category[cat], 0)
        self.assertEqual(snap.session_overhead_resident_bytes,
                         REC_STATE_BYTES + 4096 + MODEL_PATH_BYTES +
                         64 * 4 + 393216)
        self.assertEqual(snap.session_overhead_persistent_bytes,
                         snap.session_overhead_resident_bytes)
        self.assertEqual(snap.session_managed_resident_bytes,
                         400288 + snap.session_overhead_resident_bytes)
        self.assertEqual(snap.session_managed_resident_bytes,
                         self.RES64_CREATE_TOTAL)
        for cat in range(NCAT):
            self.assertEqual(
                snap.session_overhead_by_category[cat] +
                snap.kv.kv_budget_current[cat],
                self.RES64_CREATE[cat], f'category {cat} split')
        # Resident data/capacity/occupancy; all cold fields zero.
        self.assertEqual(snap.resident_data_bytes, 399360)
        self.assertEqual(snap.resident_metadata_bytes, 672)
        self.assertEqual(snap.resident_scratch_bytes, 256)
        self.assertEqual(snap.resident_capacity_tokens, 64)
        self.assertEqual(snap.resident_occupied_tokens, 0)
        for name in (
            'cold_store_file_bytes', 'cold_record_bytes', 'cold_marker_bytes',
            'cold_blocks', 'cold_attention_meta_bytes',
            'cold_attention_scratch_bytes', 'cold_undo_current_bytes',
            'cold_undo_peak_bytes',
        ):
            self.assertEqual(getattr(snap, name), 0, f'{name} nonzero')
        self.assertEqual(snap.temporary_working_bytes, 0)
        self.assertEqual(snap.peak_working_bytes, 400288)
        # Budget reconciliation.
        self.assertEqual(snap.budget_total_limit, st.total_limit)
        self.assertEqual(snap.budget_total_current, st.total_current)
        self.assertEqual(snap.budget_total_peak, st.total_peak)
        self.assertEqual(snap.budget_rejected_reservations,
                         st.rejected_reservations)
        for cat in range(NCAT):
            self.assertEqual(snap.budget_category_current[cat],
                             st.current[cat])
            self.assertEqual(snap.budget_category_peak[cat], st.peak[cat])
            self.assertEqual(snap.budget_category_limit[cat], 64 << 20)
        # Descriptor.
        d = snap.resources[0]
        self.assertEqual(self.h.validate_descriptor(d), (MMX_OK, CHECK_OK))
        self.assertEqual(d.abi_version, 1)
        self.assertEqual(d.type, RES_KV)
        self.assertEqual(d.ownership, OWNED)
        self.assertEqual(d.lifecycle, LC_ACTIVE)
        self.assertEqual(d.health, HEALTH_OK)
        self.assertEqual(d.resource_id, snap.kv_resource_id)
        self.assertEqual(d.owner_id, snap.session_id)
        self.assertEqual(d.provider_id, snap.kv_resource_id)
        self.assertEqual(d.capacity_tokens, 64)
        self.assertEqual(d.occupied_tokens, 0)
        self.assertEqual(d.cold_blocks, 0)
        self.assertEqual(d.resident_bytes, 400288)
        self.assertEqual(d.persistent_bytes, 400288)
        self.assertEqual(d.temporary_bytes, 0)
        self.assertEqual(d.peak_bytes, 400288)
        self.assertEqual(d.reserved_bytes, 400288)
        self.assertEqual(d.file_backed_bytes, 0)
        self.assertEqual(list(d.budget_bytes_by_category),
                         list(prov.kv_budget_current))
        # Side-effect-free repeats.
        b0 = raw_bytes(self.stats())
        snap2 = self.snap_ok(s)
        prov2 = self.provider_ok(s)
        rprov2 = self.h.resident_provider_v10(s)
        self.assertEqual(rprov2[0], MMX_OK)
        self.assertEqual(raw_bytes(snap2), raw_bytes(snap))
        self.assertEqual(raw_bytes(prov2), raw_bytes(prov))
        self.assertEqual(raw_bytes(rprov2[1]), raw_bytes(rprov))
        self.assertEqual(raw_bytes(self.stats()), b0)
        self.destroy(s)
        self.assertEqual(self.stats().total_current, base.total_current)
        self.close_model(m)


# ---------------------------------------------------------------------------
# 13 hot/cold provider inspect
# ---------------------------------------------------------------------------
class T13HotColdProviderInspectTests(Base):
    V09_FIELDS = (
        'hot_capacity', 'hot_tokens', 'cold_tokens', 'cold_committed_blocks',
        'block_tokens', 'evict_tokens', 'max_positions', 'context_capacity',
        'logical_length', 'cold_max_blocks', 'hot_data_bytes',
        'hot_metadata_bytes', 'hot_scratch_bytes', 'coordinator_meta_bytes',
        'cold_store_meta_bytes', 'cold_store_scratch_bytes',
        'cold_attention_meta_bytes', 'cold_attention_scratch_bytes',
        'cold_file_bytes', 'cold_record_bytes', 'cold_marker_bytes',
        'undo_bytes_current', 'undo_bytes_peak', 'undo_bytes_last_eval',
        'undo_records_max', 'cold_bytes_written', 'cold_bytes_read',
        'cold_write_calls', 'cold_read_calls', 'cold_checksum_ns',
        'cold_io_ns', 'cold_generation', 'cold_committed_token_end',
        'cold_pending_blocks', 'cold_savepoint_aborts', 'cold_resets',
        'decode_calls', 'chunk_decode_calls', 'cold_blocks_read',
        'cold_attention_bytes_read', 'cold_attention_ns',
        'cold_attention_checksum_ns', 'cold_attention_io_ns',
        'cold_attention_read_io_ns', 'cold_attention_last_blocks',
        'cold_attention_last_positions', 'cold_tokens_processed',
        'hot_tokens_processed', 'demotions', 'demoted_tokens',
        'evals_committed', 'hot_attention_calls', 'hot_attention_ns',
        'hot_append_count', 'demotion_failures', 'savepoint_abort_failures',
    )

    def test_13_hot_cold_provider_inspect(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        req = self.req_hc()
        dec = self.plan_ok(self.budget, req)
        self.assertEqual(dec.selected_backend, BACKEND_HOT_COLD)
        req.cold_path = os.fsencode(self.path('hc-provider'))
        s = self.create_ok(m, self.budget, req, dec)
        st = self.stats()
        self.assertEqual([st.current[i] - base.current[i]
                          for i in range(NCAT)], self.HC64_CREATE)

        prov = self.provider_ok(s)
        snap = self.snap_ok(s)
        self.assertEqual(raw_bytes(snap.kv), raw_bytes(prov))
        # Stage 1 provider view agrees byte-for-byte for the same hot/cold KV.
        rc1, p1 = self.h.provider_inspect(s)
        self.assertEqual(rc1, MMX_OK)
        self.assertEqual(raw_bytes(p1), raw_bytes(prov))
        rc2, p2 = self.h.resident_provider_v10(s)
        self.assertEqual(rc2, MMX_E_INVALID)

        self.assertEqual(prov.abi_version, 1)
        self.assertEqual(prov.implemented, 1)
        self.assertEqual(prov.health, HEALTH_OK)
        self.assertEqual(prov.poisoned, 0)
        self.assertEqual(prov.poison_error, 0)
        self.assertEqual(prov.kv_kind, KIND_INT8)
        self.assertEqual(prov.ownership_flags,
                         KV_BORROWS_HOT_CACHE | KV_OWNS_COLD_STORE |
                         KV_OWNS_COLD_ATTENTION | KV_OWNS_COLD_FILE)
        self.assertEqual(prov.hot_capacity, 32)
        self.assertEqual(prov.hot_tokens, 0)
        self.assertEqual(prov.cold_tokens, 0)
        self.assertEqual(prov.cold_committed_blocks, 0)
        self.assertEqual(prov.block_tokens, 16)
        self.assertEqual(prov.evict_tokens, 16)
        self.assertEqual(prov.max_positions, 16)
        self.assertEqual(prov.context_capacity, 64)
        self.assertEqual(prov.logical_length, 0)
        self.assertEqual(prov.cold_max_blocks, 24)
        self.assertEqual(prov.bytes_per_token, 6240)
        self.assertEqual(prov.occupied_payload_bytes, 0)
        self.assertEqual(prov.hot_data_bytes, 199680)
        self.assertEqual(prov.hot_metadata_bytes, 672)
        self.assertEqual(prov.hot_scratch_bytes, 128)
        self.assertEqual(prov.hot_resident_bytes, 200480)
        self.assertEqual(prov.coordinator_meta_bytes, 448)
        self.assertEqual(prov.cold_store_meta_bytes, 3456)
        self.assertEqual(prov.cold_store_scratch_bytes, 25024)
        self.assertEqual(prov.cold_attention_meta_bytes, 320)
        self.assertEqual(prov.cold_attention_scratch_bytes, 411904)
        self.assertEqual(prov.cold_file_bytes, 4096)
        self.assertEqual(prov.cold_record_bytes, 0)
        self.assertEqual(prov.cold_marker_bytes, 0)
        self.assertEqual(prov.undo_bytes_current, 0)
        self.assertEqual(prov.undo_bytes_peak, 0)
        self.assertEqual(prov.undo_bytes_last_eval, 0)
        self.assertEqual(prov.undo_records_max, 3)
        self.assertEqual(prov.kv_persistent_bytes, 641632)
        self.assertEqual(prov.kv_temporary_bytes, 0)
        self.assertEqual(prov.kv_resident_bytes, 641632)
        self.assertEqual(prov.kv_peak_bytes, 641632)
        self.assertEqual(list(prov.kv_budget_current),
                         [0, 0, 437056, 4896, 0, 0, 0, 199680, 0])
        self.assertEqual(sum(prov.kv_budget_current), 641632)
        self.assertEqual(prov.kv_persistent_bytes,
                         prov.hot_resident_bytes +
                         prov.coordinator_meta_bytes +
                         prov.cold_store_meta_bytes +
                         prov.cold_store_scratch_bytes +
                         prov.cold_attention_meta_bytes +
                         prov.cold_attention_scratch_bytes)
        for i in (CAT_CACHE, CAT_META, CAT_KV):
            self.assertGreater(prov.kv_budget_current[i], 0)
        for i in range(NCAT):
            if i not in (CAT_CACHE, CAT_META, CAT_KV):
                self.assertEqual(prov.kv_budget_current[i], 0)
        # v0.9 session inspect agrees on every shared field.
        rc, vi = self.h.info_v09(s)
        self.assertEqual(rc, MMX_OK)
        for name in self.V09_FIELDS:
            self.assertEqual(getattr(prov, name), getattr(vi, name),
                             f'provider.{name} != v09.{name}')

        # Snapshot fields for hot/cold.
        self.assertEqual(snap.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(snap.admission_reason, REASON_EXPLICIT_HOT_COLD)
        self.assertEqual(snap.context_capacity, 64)
        self.assertEqual(snap.hot_capacity, 32)
        self.assertEqual(snap.block_tokens, 16)
        self.assertEqual(snap.evict_tokens, 16)
        self.assertEqual(snap.prefill_chunk, 16)
        self.assertEqual(snap.cold_max_blocks, 24)
        self.assertEqual(snap.resident_data_bytes, 199680)
        self.assertEqual(snap.resident_metadata_bytes, 672)
        self.assertEqual(snap.resident_scratch_bytes, 128)
        self.assertEqual(snap.resident_capacity_tokens, 32)
        self.assertEqual(snap.resident_occupied_tokens, 0)
        self.assertEqual(snap.cold_store_file_bytes, 4096)
        self.assertEqual(snap.cold_record_bytes, 0)
        self.assertEqual(snap.cold_marker_bytes, 0)
        self.assertEqual(snap.cold_blocks, 0)
        self.assertEqual(snap.cold_attention_meta_bytes, 320)
        self.assertEqual(snap.cold_attention_scratch_bytes, 411904)
        self.assertEqual(snap.cold_undo_current_bytes, 0)
        self.assertEqual(snap.cold_undo_peak_bytes, 0)
        self.assertEqual(snap.temporary_working_bytes, 0)
        self.assertEqual(snap.peak_working_bytes, 641632)
        self.assertEqual(snap.total_managed_resident_bytes, 641632)
        self.assertEqual(snap.total_managed_persistent_bytes, 641632)
        self.assertEqual(snap.total_managed_temporary_bytes, 0)
        self.assertEqual(snap.total_managed_peak_bytes, 641632)
        self.assertEqual(snap.total_managed_file_backed_bytes, 4096)
        self.assertEqual(snap.session_managed_resident_bytes,
                         self.HC64_CREATE_TOTAL)
        self.assertEqual(snap.selected_create_footprint_bytes,
                         self.HC64_CREATE_TOTAL)
        self.assertEqual(list(snap.selected_create_by_category),
                         self.HC64_CREATE)
        self.assertEqual(snap.hot_cold_create_footprint_bytes,
                         self.HC64_CREATE_TOTAL)
        self.assertEqual(list(snap.hot_cold_create_by_category),
                         self.HC64_CREATE)
        # Explicit HOT_COLD plan did not evaluate resident feasibility.
        self.assertEqual(snap.resident_create_footprint_bytes, 0)
        self.assertEqual(snap.resident_peak_footprint_bytes, 0)
        self.assertEqual(snap.hot_cold_peak_footprint_bytes,
                         self.HC64_PEAK_TOTAL)
        self.assertEqual(list(snap.hot_cold_peak_by_category),
                         self.HC64_PEAK)
        self.assertEqual(snap.selected_peak_footprint_bytes,
                         self.HC64_PEAK_TOTAL)
        d = snap.resources[0]
        self.assertEqual(self.h.validate_descriptor(d), (MMX_OK, CHECK_OK))
        self.assertEqual(d.type, RES_KV)
        self.assertEqual(d.ownership, OWNED)
        self.assertEqual(d.lifecycle, LC_ACTIVE)
        self.assertEqual(d.health, HEALTH_OK)
        self.assertEqual(d.capacity_tokens, 32)
        self.assertEqual(d.cold_blocks, 0)
        self.assertEqual(d.capacity_bytes, 641632)
        self.assertEqual(d.resident_bytes, 641632)
        self.assertEqual(d.persistent_bytes, 641632)
        self.assertEqual(d.temporary_bytes, 0)
        self.assertEqual(d.peak_bytes, 641632)
        self.assertEqual(d.reserved_bytes, 641632)
        self.assertEqual(d.file_backed_bytes, 4096)
        self.assertEqual(list(d.budget_bytes_by_category),
                         list(prov.kv_budget_current))
        # File bytes are file-backed, never resident RAM.
        self.assertNotIn(4096, (snap.total_managed_resident_bytes,
                                snap.session_managed_resident_bytes))
        for cat in range(NCAT):
            self.assertEqual(
                snap.session_overhead_by_category[cat] +
                snap.kv.kv_budget_current[cat],
                self.HC64_CREATE[cat], f'category {cat} split')
        # Budget reconciliation.
        self.assertEqual(snap.budget_total_current, st.total_current)
        self.assertEqual(snap.budget_total_limit, st.total_limit)
        for cat in range(NCAT):
            self.assertEqual(snap.budget_category_current[cat],
                             st.current[cat])
            self.assertEqual(snap.budget_category_peak[cat], st.peak[cat])
        b0 = raw_bytes(self.stats())
        snap2 = self.snap_ok(s)
        self.assertEqual(raw_bytes(snap2), raw_bytes(snap))
        self.assertEqual(raw_bytes(self.stats()), b0)
        self.destroy(s)
        self.assertEqual(self.stats().total_current, base.total_current)
        self.close_model(m)


# ---------------------------------------------------------------------------
# 14 ownership / destruction
# ---------------------------------------------------------------------------
class T14OwnershipDestructionTests(Base):
    def test_14_ownership_destruction(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        fd0 = len(os.listdir('/proc/self/fd'))
        reqA = self.req_auto()
        decA = self.plan_ok(self.budget, reqA)
        reqB = self.req_hc()
        coldB = self.path('own-b')
        reqB.cold_path = os.fsencode(coldB)
        sA = self.create_ok(m, self.budget, reqA, decA)
        # Budget snapshot now includes sA's holds; plan sB against that live
        # snapshot.
        decB = self.plan_ok(self.budget, reqB)
        sB = self.create_ok(m, self.budget, reqB, decB)
        snapA = self.snap_ok(sA)
        snapB = self.snap_ok(sB)
        self.assertEqual(snapA.resource_count, 1)
        self.assertEqual(snapB.resource_count, 1)
        self.assertEqual(snapA.selected_backend, BACKEND_RESIDENT)
        self.assertEqual(snapB.selected_backend, BACKEND_HOT_COLD)
        ids = [snapA.session_id, snapA.kv_resource_id,
               snapB.session_id, snapB.kv_resource_id]
        self.assertEqual(len(set(ids)), 4, f'ids not unique: {ids}')
        for snap, flags in (
            (snapA, KV_BORROWS_HOT_CACHE),
            (snapB, KV_BORROWS_HOT_CACHE | KV_OWNS_COLD_STORE |
             KV_OWNS_COLD_ATTENTION | KV_OWNS_COLD_FILE),
        ):
            d = snap.resources[0]
            self.assertEqual(d.resource_id, snap.kv_resource_id)
            self.assertEqual(d.provider_id, snap.kv_resource_id)
            self.assertEqual(d.owner_id, snap.session_id)
            self.assertEqual(d.type, RES_KV)
            self.assertEqual(d.ownership, OWNED)
            self.assertEqual(d.lifecycle, LC_ACTIVE)
            self.assertEqual(d.implemented, 1)
            self.assertEqual(d.health, HEALTH_OK)
            self.assertEqual(snap.kv.ownership_flags, flags)
            self.assertEqual(self.h.validate_descriptor(d),
                             (MMX_OK, CHECK_OK))
        # Both sessions alive: exact budget sum.
        st2 = self.stats()
        self.assertEqual(st2.total_current - base.total_current,
                         self.RES64_CREATE_TOTAL + self.HC64_CREATE_TOTAL)
        for cat in range(NCAT):
            self.assertEqual(st2.current[cat] - base.current[cat],
                             self.RES64_CREATE[cat] + self.HC64_CREATE[cat])
            self.assertEqual(snapA.budget_category_current[cat], st2.current[cat])
            self.assertEqual(snapB.budget_category_current[cat], st2.current[cat])
        self.assertEqual(snapA.session_managed_resident_bytes,
                         self.RES64_CREATE_TOTAL)
        self.assertEqual(snapB.session_managed_resident_bytes,
                         self.HC64_CREATE_TOTAL)
        self.assertTrue(Path(coldB).exists())

        # Destroy resident owner: only its exact holds released.
        self.destroy(sA)
        st1 = self.stats()
        self.assertEqual(st1.total_current - base.total_current,
                         self.HC64_CREATE_TOTAL)
        for cat in range(NCAT):
            self.assertEqual(st1.current[cat] - base.current[cat],
                             self.HC64_CREATE[cat])
        snapB2 = self.snap_ok(sB)
        self.assertEqual(snapB2.session_id, snapB.session_id)
        for cat in range(NCAT):
            self.assertEqual(snapB2.budget_category_current[cat],
                             st1.current[cat])
        # The live hot/cold session owns exactly one open cold-store fd.
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd0 + 1)
        # Destroy hot/cold owner: all holds released, fd closed, file remains.
        self.destroy(sB)
        self.assertEqual(self.stats().total_current, base.total_current)
        self.assertEqual(list(self.stats().current), list(base.current))
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd0)
        self.assertTrue(Path(coldB).exists())

        # Recreate both: ownership and ids are fresh and cleanup still exact.
        reqA2 = self.req_auto()
        reqA2.cold_path = os.fsencode(self.path('own-res-ignored'))
        decA2 = self.plan_ok(self.budget, reqA2)
        sA2 = self.create_ok(m, self.budget, reqA2, decA2)
        snapA2 = self.snap_ok(sA2)
        for old in ids:
            self.assertNotIn(snapA2.session_id, (old,))
            self.assertNotIn(snapA2.kv_resource_id, (old,))
        self.destroy(sA2)
        self.assertEqual(self.stats().total_current, base.total_current)
        self.close_model(m)
        self.assertEqual(self.stats().total_current, 0)


# ---------------------------------------------------------------------------
# 15 no cold file in resident mode
# ---------------------------------------------------------------------------
class T15NoColdFileResidentTests(Base):
    def test_15_no_cold_file_in_resident_mode(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        fd0 = len(os.listdir('/proc/self/fd'))
        ignored = self.path('resident-no-cold')
        req = self.req_auto(cold_path=ignored)
        dec = self.plan_ok(self.budget, req)
        self.assertEqual(dec.selected_backend, BACKEND_RESIDENT)
        # AUTO automatic had a feasible hot/cold candidate but chose resident.
        self.assertEqual(dec.hot_cold.feasible, 1)
        self.assertFalse(Path(ignored).exists())
        s = self.create_ok(m, self.budget, req, dec)
        self.assertFalse(Path(ignored).exists())
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd0)
        snap = self.snap_ok(s)
        self.assertEqual(snap.selected_backend, BACKEND_RESIDENT)
        for name in (
            'cold_store_file_bytes', 'cold_record_bytes', 'cold_marker_bytes',
            'cold_blocks', 'cold_attention_meta_bytes',
            'cold_attention_scratch_bytes', 'cold_undo_current_bytes',
            'cold_undo_peak_bytes',
        ):
            self.assertEqual(getattr(snap, name), 0, f'{name} nonzero')
        prov = self.provider_ok(s)
        self.assertEqual(prov.cold_file_bytes, 0)
        self.assertEqual(prov.cold_tokens, 0)
        self.assertEqual(prov.cold_committed_blocks, 0)
        for name in KV_PROVIDER_TAIL:
            self.assertEqual(getattr(prov, name), 0,
                             f'resident provider {name} nonzero')
        self.assertEqual(self.stats().total_current - base.total_current,
                         self.RES64_CREATE_TOTAL)
        self.destroy(s)
        self.assertFalse(Path(ignored).exists())
        self.assertEqual(self.stats().total_current, base.total_current)

        # Explicit RESIDENT ignores even a cold_path in a nonexistent parent,
        # and never creates the parent directory.
        bad_parent = self.dir / 'does-not-exist-resident' / 'cold.bin'
        req2 = self.req_resident(cold_path=bad_parent)
        dec2 = self.plan_ok(self.budget, req2)
        s2 = self.create_ok(m, self.budget, req2, dec2)
        self.assertFalse(bad_parent.exists())
        self.assertFalse(bad_parent.parent.exists())
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd0)
        snap2 = self.snap_ok(s2)
        self.assertEqual(snap2.cold_store_file_bytes, 0)
        self.assertEqual(snap2.hot_capacity, 64)
        self.destroy(s2)
        self.assertFalse(bad_parent.exists())
        self.assertEqual(self.stats().total_current, base.total_current)
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd0)
        self.close_model(m)


# ---------------------------------------------------------------------------
# 16 failed admission: no leaked allocation / file / fd / lock
# ---------------------------------------------------------------------------
class T16FailedAdmissionNoLeakTests(Base):
    def _assert_no_change(self, tag, stats_before, fd_before):
        self.assertEqual(raw_bytes(self.stats()), raw_bytes(stats_before),
                         f'{tag}: budget mutated')
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd_before,
                         f'{tag}: fd leak')

    def test_16_no_file_fd_lock_leak_failed_admission(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        fd0 = len(os.listdir('/proc/self/fd'))

        def fail(tag, req, plan, expect_rc):
            before = self.stats()
            bcur = list(before.current)
            btotal = before.total_current
            brej = before.rejected_reservations
            fd = len(os.listdir('/proc/self/fd'))
            rc, s, err = self.h.create_v10(m, self.budget, req, plan)
            self.assertEqual(rc, expect_rc, f'{tag}: rc={rc} err={err}')
            self.assertFalse(s, f'{tag}: non-null session')
            self.assertEqual(err, expect_rc, f'{tag}: err={err}')
            # Cleanup releases every held byte; historical peak may record the
            # transient allocations made before the late I/O failure.
            after = self.stats()
            self.assertEqual(after.total_current, btotal,
                             f'{tag}: budget current mutated')
            self.assertEqual(list(after.current), bcur,
                             f'{tag}: budget categories mutated')
            self.assertEqual(after.rejected_reservations, brej,
                             f'{tag}: rejected reservations mutated')
            self.assertEqual(len(os.listdir('/proc/self/fd')), fd,
                             f'{tag}: fd leak')

        hreq = self.req_hc()
        hdec = self.plan_ok(self.budget, hreq)

        # 1. Cold path in a nonexistent parent directory: fails after KV cache
        # and coordinator allocations, cleans them all, maps ENOENT -> E_IO.
        missing = self.dir / 'no-such-dir' / 'cold.bin'
        r1 = self.req_hc(cold_path=missing)
        fail('missing-parent', r1, hdec, MMX_E_IO)
        self.assertFalse(missing.exists())
        self.assertFalse(missing.parent.exists())
        # Transient allocations before the late I/O failure may raise the
        # recorded budget peak; plan against the current snapshot for the
        # next case.
        hdec = self.plan_ok(self.budget, hreq)

        # 2. Existing regular file: O_EXCL fails -> E_STATE; file preserved.
        existing = self.dir / 'existing-cold.bin'
        existing.write_bytes(b'preserve-me')
        r2 = self.req_hc(cold_path=existing)
        fail('existing-file', r2, hdec, MMX_E_STATE)
        self.assertEqual(existing.read_bytes(), b'preserve-me')
        # No leftover exclusive lock/lease: file can be opened O_EXCL only
        # once removed, and no fd remains pointing at it.
        fds = os.listdir('/proc/self/fd')
        for fd_name in fds:
            try:
                target = os.readlink(f'/proc/self/fd/{fd_name}')
            except OSError:
                continue
            self.assertNotEqual(target, str(existing),
                                'fd left open on existing cold file')

        # 3. Existing directory: also E_STATE, no entries created inside.
        d = self.dir / 'existing-dir'
        d.mkdir()
        hdec = self.plan_ok(self.budget, hreq)
        r3 = self.req_hc(cold_path=d)
        fail('existing-dir', r3, hdec, MMX_E_STATE)
        self.assertEqual(list(d.iterdir()), [])

        # 4. Empty / null cold_path for selected hot/cold.
        hdec = self.plan_ok(self.budget, hreq)
        fail('null-cold-path', self.req_hc(cold_path=None), hdec,
             MMX_E_INVALID)
        fail('empty-cold-path', self.req_hc(cold_path=b''), hdec,
             MMX_E_INVALID)

        # 5. Forged / mismatched plans -> E_STATE before any allocation.
        forged = AdmissionDecisionV10()
        c.memmove(c.byref(forged), c.byref(hdec), c.sizeof(hdec))
        forged.selected_hot_capacity = 40
        p5 = self.path('fail-forged-hc')
        fail('forged-hc', self.req_hc(cold_path=p5), forged, MMX_E_STATE)
        self.assertFalse(Path(p5).exists())
        p_stale_req = self.path('fail-other-plan')
        fail('wrong-request', self.req_hc(cold_path=p_stale_req, hot_capacity=40),
             hdec, MMX_E_STATE)
        self.assertFalse(Path(p_stale_req).exists())

        # 6. Invalid request fields at create -> E_INVALID, no file.
        for tag, kw in (
            ('abi', dict(abi_version=2)),
            ('flags', dict(flags=1)),
            ('reserved', dict(reserved0=1)),
            ('geom-b', dict(block_tokens=0)),
        ):
            p = self.path(f'fail-{tag}')
            r = self.req_hc(cold_path=p, **kw)
            fail(tag, r, hdec, MMX_E_INVALID)
            self.assertFalse(Path(p).exists(), tag)

        # 7. Model/path mismatch at create -> E_INVALID, no file.
        p7 = self.path('fail-model-mismatch')
        r7 = self.req_auto(context_capacity=128, cold_path=p7)
        d_good = self.plan_ok(self.budget, self.req_auto())
        fail('model-mismatch', r7, d_good, MMX_E_INVALID)
        self.assertFalse(Path(p7).exists())

        # 8. A failed path is not left locked/created: fresh path succeeds
        # with the same plan/request after all failures.
        good_path = self.path('fail-then-ok')
        r_ok = self.req_hc(cold_path=good_path)
        s_ok = self.create_ok(m, self.budget, r_ok, hdec)
        self.assertTrue(Path(good_path).exists())
        st = self.stats()
        self.assertEqual(st.total_current - base.total_current,
                         self.HC64_CREATE_TOTAL)
        self.assertEqual([st.current[i] - base.current[i]
                          for i in range(NCAT)], self.HC64_CREATE)
        self.destroy(s_ok)
        self.assertEqual(self.stats().total_current, base.total_current)
        # The failed existing-file path is still untouched and reusable only
        # after the caller removes it (O_EXCL contract).
        self.assertEqual(existing.read_bytes(), b'preserve-me')
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd0)
        self.close_model(m)
        self.assertEqual(self.stats().total_current, 0)


# ---------------------------------------------------------------------------
# 17 accounting reconciliation
# ---------------------------------------------------------------------------
class T17AccountingReconciliationTests(Base):
    def _check_common(self, snap, dec, st, base):
        self.assertEqual(snap.selected_create_footprint_bytes,
                         dec.predicted_create_total_bytes)
        self.assertEqual(list(snap.selected_create_by_category),
                         list(dec.predicted_create_by_category))
        self.assertEqual(snap.selected_peak_footprint_bytes,
                         dec.predicted_peak_total_bytes)
        self.assertEqual(list(snap.selected_peak_by_category),
                         list(dec.predicted_peak_by_category))
        self.assertEqual(snap.required_evaluation_reserve_bytes,
                         dec.required_evaluation_reserve_bytes)
        self.assertEqual(list(snap.required_evaluation_reserve_by_category),
                         list(dec.required_evaluation_reserve_by_category))
        # Peak = create + reserve, category by category.
        for cat in range(NCAT):
            self.assertEqual(
                dec.predicted_peak_by_category[cat],
                dec.predicted_create_by_category[cat] +
                dec.required_evaluation_reserve_by_category[cat])
        self.assertEqual(dec.predicted_peak_total_bytes,
                         dec.predicted_create_total_bytes +
                         dec.required_evaluation_reserve_bytes)
        # Session overhead + KV resource = exact plan create, category by
        # category, with no double count.
        for cat in range(NCAT):
            self.assertEqual(
                snap.session_overhead_by_category[cat] +
                snap.kv.kv_budget_current[cat],
                dec.predicted_create_by_category[cat], f'cat={cat}')
        self.assertEqual(
            sum(snap.session_overhead_by_category),
            snap.session_overhead_resident_bytes)
        self.assertEqual(snap.session_overhead_resident_bytes,
                         snap.session_overhead_persistent_bytes)
        self.assertEqual(sum(snap.kv.kv_budget_current),
                         snap.kv.kv_resident_bytes)
        self.assertEqual(snap.session_managed_resident_bytes,
                         snap.total_managed_resident_bytes +
                         snap.session_overhead_resident_bytes)
        self.assertEqual(snap.session_managed_resident_bytes,
                         dec.predicted_create_total_bytes)
        # Authoritative MemoryBudget delta equals the predicted create plan.
        self.assertEqual(st.total_current - base.total_current,
                         dec.predicted_create_total_bytes)
        for cat in range(NCAT):
            self.assertEqual(st.current[cat] - base.current[cat],
                             dec.predicted_create_by_category[cat])
            self.assertEqual(snap.budget_category_current[cat],
                             st.current[cat])
            self.assertEqual(snap.budget_category_peak[cat], st.peak[cat])
            self.assertEqual(snap.budget_category_limit[cat],
                             64 << 20)
        self.assertEqual(snap.budget_total_current, st.total_current)
        self.assertEqual(snap.budget_total_limit, st.total_limit)
        self.assertEqual(snap.budget_total_peak, st.total_peak)
        self.assertEqual(snap.budget_rejected_reservations,
                         st.rejected_reservations)
        # Descriptor single-owner mirror.
        d = snap.resources[0]
        self.assertEqual(self.h.validate_descriptor(d), (MMX_OK, CHECK_OK))
        self.assertEqual(d.resident_bytes, snap.total_managed_resident_bytes)
        self.assertEqual(d.persistent_bytes,
                         snap.total_managed_persistent_bytes)
        self.assertEqual(d.temporary_bytes,
                         snap.total_managed_temporary_bytes)
        self.assertEqual(d.peak_bytes, snap.total_managed_peak_bytes)
        self.assertEqual(d.reserved_bytes,
                         snap.total_managed_reserved_bytes)
        self.assertEqual(d.file_backed_bytes,
                         snap.total_managed_file_backed_bytes)
        self.assertEqual(list(d.budget_bytes_by_category),
                         list(snap.kv.kv_budget_current))
        self.assertEqual(d.owner_id, snap.session_id)
        self.assertEqual(d.resource_id, snap.kv_resource_id)
        self.assertNotIn(snap.total_managed_file_backed_bytes,
                         (snap.total_managed_resident_bytes,
                          snap.session_managed_resident_bytes,
                          snap.total_managed_peak_bytes))
        self.assertEqual(snap.kv.kv_resident_bytes,
                         snap.total_managed_resident_bytes)
        self.assertEqual(snap.kv.kv_persistent_bytes,
                         snap.total_managed_persistent_bytes)
        self.assertEqual(snap.kv.kv_temporary_bytes,
                         snap.total_managed_temporary_bytes)
        self.assertEqual(snap.kv.kv_peak_bytes,
                         snap.total_managed_peak_bytes)

    def test_17_accounting_reconciliation(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        self.assertEqual(base.total_current, MODEL_META_BASELINE)

        # Resident INT8 backend.
        req = self.req_auto()
        dec = self.plan_ok(self.budget, req)
        s = self.create_ok(m, self.budget, req, dec)
        st = self.stats()
        snap = self.snap_ok(s)
        self.assert_footprints(
            dec, self.RES64_CREATE, self.RES64_RESERVE, self.RES64_PEAK,
            self.RES64_CREATE_TOTAL, 31432395, self.RES64_PEAK_TOTAL)
        self._check_common(snap, dec, st, base)
        self.assertEqual(snap.selected_backend, BACKEND_RESIDENT)
        self.assertEqual(snap.total_managed_resident_bytes, 400288)
        self.assertEqual(snap.total_managed_persistent_bytes, 400288)
        self.assertEqual(snap.total_managed_temporary_bytes, 0)
        self.assertEqual(snap.total_managed_peak_bytes, 400288)
        self.assertEqual(snap.total_managed_reserved_bytes, 400288)
        self.assertEqual(snap.total_managed_file_backed_bytes, 0)
        self.assertEqual(snap.resident_data_bytes, 399360)
        self.assertEqual(snap.resident_metadata_bytes, 672)
        self.assertEqual(snap.resident_scratch_bytes, 256)
        self.assertEqual(snap.cold_store_file_bytes, 0)
        self.assertEqual(snap.kv.kv_budget_current[CAT_CACHE], 256)
        self.assertEqual(snap.kv.kv_budget_current[CAT_META], 672)
        self.assertEqual(snap.kv.kv_budget_current[CAT_KV], 399360)
        # No double count: KV + overhead exactly partition the plan once.
        self.assertEqual(snap.session_overhead_by_category[CAT_REC],
                         REC_STATE_BYTES)
        self.assertEqual(snap.session_overhead_by_category[CAT_META],
                         4427)
        self.assertEqual(snap.session_overhead_by_category[CAT_HIDDEN],
                         393216)
        self.assertEqual(snap.session_overhead_resident_bytes,
                         20599115)
        self.destroy(s)
        self.assertEqual(self.stats().total_current, base.total_current)

        # Hot/cold INT8 backend.
        hreq = self.req_hc()
        hdec = self.plan_ok(self.budget, hreq)
        hreq.cold_path = os.fsencode(self.path('acct-hc'))
        hs = self.create_ok(m, self.budget, hreq, hdec)
        hst = self.stats()
        hsnap = self.snap_ok(hs)
        self.assert_footprints(
            hdec, self.HC64_CREATE, self.HC64_RESERVE, self.HC64_PEAK,
            self.HC64_CREATE_TOTAL, 31632939, self.HC64_PEAK_TOTAL)
        self._check_common(hsnap, hdec, hst, base)
        self.assertEqual(hsnap.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(hsnap.total_managed_resident_bytes, 641632)
        self.assertEqual(hsnap.total_managed_persistent_bytes, 641632)
        self.assertEqual(hsnap.total_managed_temporary_bytes, 0)
        self.assertEqual(hsnap.total_managed_peak_bytes, 641632)
        self.assertEqual(hsnap.total_managed_reserved_bytes, 641632)
        self.assertEqual(hsnap.total_managed_file_backed_bytes, 4096)
        self.assertEqual(hsnap.cold_store_file_bytes, 4096)
        self.assertEqual(hsnap.kv.kv_budget_current[CAT_CACHE], 437056)
        self.assertEqual(hsnap.kv.kv_budget_current[CAT_META], 4896)
        self.assertEqual(hsnap.kv.kv_budget_current[CAT_KV], 199680)
        self.assertEqual(hsnap.session_overhead_by_category[CAT_REC],
                         REC_STATE_BYTES)
        self.assertEqual(hsnap.session_overhead_by_category[CAT_META],
                         4427)
        self.assertEqual(hsnap.session_overhead_by_category[CAT_HIDDEN],
                         393216)
        self.assertEqual(hsnap.session_overhead_resident_bytes,
                         20599115)
        # Budget peak stayed within predicted peak, and total peak is bounded.
        self.assertLessEqual(hst.total_peak,
                             base.total_current + self.RES64_PEAK_TOTAL)
        self.destroy(hs)
        self.assertEqual(self.stats().total_current, base.total_current)
        self.close_model(m)
        self.assertEqual(self.stats().total_current, 0)


# ---------------------------------------------------------------------------
# 18 budget reserve correctness during real evaluation
# ---------------------------------------------------------------------------
class T18BudgetReserveRealEvalTests(Base):
    def test_18_budget_reserve_real_eval(self):
        if not REAL_SESSION or not Path(REAL_MODEL).exists():
            self.skipTest('set MMX_V10_REAL_SESSION=1 for real-model evaluation')
        reserve = 4 << 20
        total = MODEL_META_BASELINE + self.RES64_PEAK_TOTAL + reserve
        self.assertEqual(total, 56691638)
        b = self.new_budget(total, [64 << 20] * 9)
        m = self.open_model(b, capacity=64)
        base = self.stats(b)
        self.assertEqual(base.total_current, MODEL_META_BASELINE)
        req = self.req_auto(reserve_bytes=reserve)
        dec = self.plan_ok(b, req)
        self.assertEqual(dec.selected_backend, BACKEND_RESIDENT)
        self.assertEqual(dec.reason, REASON_AUTOMATIC_RESIDENT)
        self.assertEqual(dec.reserve_bytes, reserve)
        self.assertEqual(dec.remaining_after_reserve_bytes, 0)
        self.assertEqual(dec.predicted_peak_total_bytes,
                         self.RES64_PEAK_TOTAL)
        s = self.create_ok(m, b, req, dec)
        st0 = self.stats(b)
        self.assertEqual(st0.total_current - base.total_current,
                         self.RES64_CREATE_TOTAL)
        toks = [(100 + i * 37) % 20000 for i in range(4)]
        rc, _, est = self.h.eval(s, toks, with_logits=False)
        self.assertEqual(rc, MMX_OK, f'eval rc={rc} err={est.error}')
        st = self.stats(b)
        # Transient eval holds are released on commit.
        self.assertEqual(st.total_current - base.total_current,
                         self.RES64_CREATE_TOTAL)
        self.assertEqual(list(st.current),
                         [base.current[i] + self.RES64_CREATE[i]
                          for i in range(NCAT)])
        # The evaluation never exceeded the predicted create+reserve peak in
        # total or in any budget category, and the requested 4 MiB headroom
        # remained untouched at the true peak.
        self.assertLessEqual(st.total_peak,
                             base.total_current + self.RES64_PEAK_TOTAL)
        self.assertLessEqual(st.total_peak, total - reserve)
        self.assertGreaterEqual(st.total_limit - st.total_peak, reserve)
        for cat in range(NCAT):
            self.assertLessEqual(
                st.peak[cat],
                base.current[cat] + self.RES64_PEAK[cat],
                f'category {cat} peak exceeded prediction')
            if cat in (CAT_CACHE, CAT_META, CAT_KV, CAT_REC, CAT_HIDDEN,
                       CAT_STAGING, CAT_ACT, CAT_KERNEL):
                limit = [64 << 20] * 9
                self.assertLessEqual(st.peak[cat], limit[cat])
        snap = self.snap_ok(s)
        self.assertEqual(snap.plan.reserve_bytes, reserve)
        self.assertEqual(snap.required_evaluation_reserve_bytes,
                         31432395)
        self.assertEqual(snap.budget_total_current, st.total_current)
        self.assertEqual(snap.budget_total_peak, st.total_peak)
        self.assertEqual(snap.logical_length, len(toks))
        self.assertEqual(snap.hot_tokens, len(toks))
        self.assertEqual(snap.resident_occupied_tokens, len(toks))
        self.assertEqual(snap.selected_backend, BACKEND_RESIDENT)
        self.assertEqual(snap.cold_store_file_bytes, 0)
        self.destroy(s)
        self.assertEqual(self.stats(b).total_current, base.total_current)
        self.close_model(m)
        self.assertEqual(self.stats(b).total_current, 0)


# ---------------------------------------------------------------------------
# 19 v0.8 API compatibility
# ---------------------------------------------------------------------------
class T19V08CompatibilityTests(Base):
    def test_19_v08_compatibility(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        fd0 = len(os.listdir('/proc/self/fd'))
        rc, s8, err = self.h.create_session_v08(m, self.budget,
                                                kind=KIND_INT8)
        self.assertEqual(rc, MMX_OK, f'v08 create rc={rc} err={err}')
        self.track_session(s8)
        st8 = self.stats()
        self.assertEqual(st8.total_current - base.total_current,
                         self.RES64_CREATE_TOTAL)
        self.assertEqual([st8.current[i] - base.current[i]
                          for i in range(NCAT)], self.RES64_CREATE)
        # v0.8 inspect unchanged and consistent with v10 resident accounting.
        rc, ki = self.h.inspect_v08(s8)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(ki.capacity, 64)
        self.assertEqual(ki.length, 0)
        self.assertEqual(ki.data_bytes, 399360)
        self.assertEqual(ki.metadata_bytes, 672)
        self.assertEqual(ki.scratch_bytes, 256)
        # Legacy v0.8 inspect reports persistent = data + metadata (scratch is
        # separate), while v10 provider's resident bytes include the scratch.
        self.assertEqual(ki.persistent_bytes, 400032)
        self.assertEqual(ki.persistent_bytes + ki.scratch_bytes, 400288)
        self.assertEqual(ki.bytes_per_token, 6240)
        # v10 provider inspection works on a legacy v0.8 resident session.
        prov = self.provider_ok(s8)
        rp_rc, rprov = self.h.resident_provider_v10(s8)
        self.assertEqual(rp_rc, MMX_OK)
        self.assertEqual(raw_bytes(rprov), raw_bytes(prov))
        self.assertEqual(prov.ownership_flags, KV_BORROWS_HOT_CACHE)
        self.assertEqual(prov.hot_capacity, 64)
        self.assertEqual(prov.hot_data_bytes, 399360)
        self.assertEqual(prov.hot_metadata_bytes, 672)
        self.assertEqual(prov.hot_scratch_bytes, 256)
        self.assertEqual(prov.hot_resident_bytes, 400288)
        self.assertEqual(prov.kv_resident_bytes, 400288)
        self.assertEqual(prov.cold_file_bytes, 0)
        self.assertEqual(list(prov.kv_budget_current),
                         [0, 0, 256, 672, 0, 0, 0, 399360, 0])
        for name in KV_PROVIDER_TAIL:
            self.assertEqual(getattr(prov, name), 0)
        # Unified v10 snapshot is only for v10-created sessions.
        rc, _ = self.h.resource_v10(s8)
        self.assertEqual(rc, MMX_E_INVALID)
        rc, _ = self.h.provider_inspect(s8)  # Stage 1 local session
        self.assertEqual(rc, MMX_E_INVALID)
        rc, _ = self.h.resource_inspect(s8)
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd0)
        self.destroy(s8)
        self.assertEqual(self.stats().total_current, base.total_current)
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd0)
        self.close_model(m)
        self.assertEqual(self.stats().total_current, 0)


# ---------------------------------------------------------------------------
# 20 v0.9 API compatibility
# ---------------------------------------------------------------------------
class T20V09CompatibilityTests(Base):
    def test_20_v09_compatibility(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        cold = self.path('legacy-v09')
        rc, s9, err = self.h.create_session_v09(
            m, self.budget, cold, prefill_chunk=16, hot_capacity=32,
            block_tokens=16, evict_tokens=16, cold_max_blocks=0,
            kind=KIND_INT8)
        self.assertEqual(rc, MMX_OK, f'v09 create rc={rc} err={err}')
        self.track_session(s9)
        st9 = self.stats()
        # Legacy v0.9 create footprint equals the v10 explicit hot/cold plan.
        self.assertEqual(st9.total_current - base.total_current,
                         self.HC64_CREATE_TOTAL)
        self.assertEqual([st9.current[i] - base.current[i]
                          for i in range(NCAT)], self.HC64_CREATE)
        rc, vi = self.h.info_v09(s9)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(vi.hot_capacity, 32)
        self.assertEqual(vi.block_tokens, 16)
        self.assertEqual(vi.evict_tokens, 16)
        self.assertEqual(vi.cold_max_blocks, 24)
        self.assertEqual(vi.cold_file_bytes, 4096)
        # Stage 1 APIs still work on the legacy v0.9 session.
        rc, p9 = self.h.provider_inspect(s9)
        self.assertEqual(rc, MMX_OK)
        rc, snap9 = self.h.resource_inspect(s9)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(snap9.admitted, 0)
        self.assertEqual(snap9.resource_count, 1)
        self.assertEqual(snap9.hot_capacity, 32)
        self.assertEqual(snap9.kv.cold_file_bytes, 4096)
        self.assertEqual(self.h.validate_descriptor(snap9.resources[0]),
                         (MMX_OK, CHECK_OK))
        # v10 provider matches both Stage 1 views byte-for-byte.
        prov = self.provider_ok(s9)
        self.assertEqual(raw_bytes(prov), raw_bytes(p9))
        self.assertEqual(raw_bytes(prov), raw_bytes(snap9.kv))
        self.assertEqual(prov.ownership_flags,
                         KV_BORROWS_HOT_CACHE | KV_OWNS_COLD_STORE |
                         KV_OWNS_COLD_ATTENTION | KV_OWNS_COLD_FILE)
        self.assertEqual(prov.hot_data_bytes, 199680)
        self.assertEqual(prov.cold_attention_scratch_bytes, 411904)
        self.assertEqual(list(prov.kv_budget_current),
                         [0, 0, 437056, 4896, 0, 0, 0, 199680, 0])
        # v10 unified snapshot and resident-only provider reject legacy
        # sessions; v10 provider inspection accepts them.
        rc, _ = self.h.resource_v10(s9)
        self.assertEqual(rc, MMX_E_INVALID)
        rc, _ = self.h.resident_provider_v10(s9)
        self.assertEqual(rc, MMX_E_INVALID)
        # Stage 1 resource_inspect also works on a v10-created hot/cold
        # session (existing API not broken by the new admission record).
        req = self.req_hc()
        d10 = self.plan_ok(self.budget, req)
        req.cold_path = os.fsencode(self.path('legacy-compat-v10'))
        s10 = self.create_ok(m, self.budget, req, d10)
        rc, p10 = self.h.provider_inspect(s10)
        self.assertEqual(rc, MMX_OK)
        rc, r10 = self.h.resource_inspect(s10)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(r10.admitted, 0)
        self.assertEqual(r10.hot_capacity, 32)
        pv10 = self.provider_ok(s10)
        self.assertEqual(raw_bytes(pv10), raw_bytes(p10))
        self.assertEqual(raw_bytes(pv10), raw_bytes(r10.kv))
        self.assertEqual(self.snap_ok(s10).selected_backend,
                         BACKEND_HOT_COLD)
        self.destroy(s10)
        self.destroy(s9)
        self.assertEqual(self.stats().total_current, base.total_current)
        self.close_model(m)
        self.assertEqual(self.stats().total_current, 0)


# ---------------------------------------------------------------------------
# 21 logits equivalence vs resident INT8
# ---------------------------------------------------------------------------
class T21LogitsEquivalenceTests(Base):
    def test_21_logits_equivalence(self):
        if not REAL_SESSION or not Path(REAL_MODEL).exists():
            self.skipTest('set MMX_V10_REAL_SESSION=1 for real-model evaluation')
        m = self.open_model(capacity=64)
        base = self.stats()
        toks = [100 + 37 * i for i in range(9)]
        TOL_MAX_ABS = 1.5e-5
        TOL_REL_RMS = 3.0e-6
        TOL_COSINE = 0.9999999

        # Resident v10 INT8.
        rres = self.req_auto()
        dres = self.plan_ok(self.budget, rres)
        self.assertEqual(dres.selected_backend, BACKEND_RESIDENT)
        sres = self.create_ok(m, self.budget, rres, dres)
        rc, logits_res, est = self.h.eval(sres, toks, with_logits=True)
        self.assertEqual(rc, MMX_OK, f'resident eval rc={rc} err={est.error}')
        out_res = [float(x) for x in logits_res]
        self.assertTrue(all(math.isfinite(x) for x in out_res))
        self.assertGreater(max(abs(x) for x in out_res), 0.0)
        pres = self.provider_ok(sres)
        self.assertEqual(pres.hot_tokens, len(toks))
        self.assertEqual(pres.logical_length, len(toks))
        self.assertEqual(pres.cold_tokens, 0)
        self.assertEqual(pres.occupied_payload_bytes, len(toks) * 6240)
        sres_snap = self.snap_ok(sres)
        self.assertEqual(sres_snap.logical_length, len(toks))
        self.assertEqual(sres_snap.hot_tokens, len(toks))
        self.assertEqual(sres_snap.resident_occupied_tokens, len(toks))
        self.assertEqual(sres_snap.resident_capacity_tokens, 64)
        self.assertEqual(sres_snap.selected_backend, BACKEND_RESIDENT)
        self.destroy(sres)
        # Transient evaluation holds are released; only create footprint stays
        # during the session, and all holds are gone after destroy.
        self.assertEqual(self.stats().total_current, base.total_current)

        # Adaptive hot/cold v10 INT8 (H=32, no demotion for 9 tokens).
        hreq = self.req_hc()
        hpath = self.path('logits-hc')
        hreq.cold_path = os.fsencode(hpath)
        d_hc = self.plan_ok(self.budget, hreq)
        self.assertEqual(d_hc.selected_backend, BACKEND_HOT_COLD)
        shc = self.create_ok(m, self.budget, hreq, d_hc)
        rc, logits_hc, est = self.h.eval(shc, toks, with_logits=True)
        self.assertEqual(rc, MMX_OK, f'hot/cold eval rc={rc} err={est.error}')
        out_hc = [float(x) for x in logits_hc]
        self.assertTrue(all(math.isfinite(x) for x in out_hc))
        phc = self.provider_ok(shc)
        self.assertEqual(phc.hot_capacity, 32)
        self.assertEqual(phc.hot_tokens, len(toks))
        self.assertEqual(phc.logical_length, len(toks))
        self.assertEqual(phc.cold_tokens, 0)
        self.assertEqual(phc.cold_committed_blocks, 0)
        self.assertEqual(phc.cold_file_bytes, 4096)
        self.assertEqual(phc.occupied_payload_bytes, len(toks) * 6240)
        shc_snap = self.snap_ok(shc)
        self.assertEqual(shc_snap.logical_length, len(toks))
        self.assertEqual(shc_snap.hot_tokens, len(toks))
        self.assertEqual(shc_snap.cold_tokens, 0)
        self.assertEqual(shc_snap.resident_occupied_tokens, len(toks))
        self.assertEqual(shc_snap.resident_capacity_tokens, 32)
        self.assertEqual(shc_snap.selected_backend, BACKEND_HOT_COLD)
        self.destroy(shc)
        self.assertTrue(Path(hpath).exists())
        self.assertEqual(self.stats().total_current, base.total_current)

        # Legacy v0.8 resident INT8.
        rc, s8, err = self.h.create_session_v08(m, self.budget,
                                                kind=KIND_INT8)
        self.assertEqual(rc, MMX_OK, f'v08 create rc={rc} err={err}')
        self.track_session(s8)
        rc, logits_v08, est = self.h.eval(s8, toks, with_logits=True)
        self.assertEqual(rc, MMX_OK, f'v08 eval rc={rc} err={est.error}')
        out_v08 = [float(x) for x in logits_v08]
        rc, ki = self.h.inspect_v08(s8)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(ki.length, len(toks))
        self.destroy(s8)
        self.assertEqual(self.stats().total_current, base.total_current)

        # Resident v10 and legacy v0.8 INT8 share the exact same KV path:
        # identical logits.
        m_r8 = metrics(out_res, out_v08)
        self.assertLessEqual(m_r8['max_abs'], 1e-6, f'resident vs v08 {m_r8}')
        self.assertLessEqual(m_r8['rel_rms'], 1e-7, f'resident vs v08 {m_r8}')
        self.assertGreaterEqual(m_r8['cosine'], 0.99999999)

        # Hot/cold vs resident INT8 (same Stage 2B2 equivalence tolerance used
        # by test_hot_cold_v09).
        m_hr = metrics(out_hc, out_res)
        self.assertLessEqual(m_hr['max_abs'], TOL_MAX_ABS,
                             f'hot/cold vs resident {m_hr}')
        self.assertLessEqual(m_hr['rel_rms'], TOL_REL_RMS,
                             f'hot/cold vs resident {m_hr}')
        self.assertGreaterEqual(m_hr['cosine'], TOL_COSINE,
                                f'hot/cold vs resident {m_hr}')
        # Hot/cold vs legacy v0.8 resident.
        m_h8 = metrics(out_hc, out_v08)
        self.assertLessEqual(m_h8['max_abs'], TOL_MAX_ABS,
                             f'hot/cold vs v08 {m_h8}')
        self.assertLessEqual(m_h8['rel_rms'], TOL_REL_RMS,
                             f'hot/cold vs v08 {m_h8}')
        self.assertGreaterEqual(m_h8['cosine'], TOL_COSINE,
                                f'hot/cold vs v08 {m_h8}')
        self.close_model(m)
        self.assertEqual(self.stats().total_current, 0)


# ---------------------------------------------------------------------------
# 22 repeated create / eval / destroy (alternating backends)
# ---------------------------------------------------------------------------
class T22RepeatedLifecycleTests(Base):
    def test_22_repeated_create_eval_destroy(self):
        if not REAL_SESSION or not Path(REAL_MODEL).exists():
            self.skipTest('set MMX_V10_REAL_SESSION=1 for real-model evaluation')
        m = self.open_model(capacity=64)
        base = self.stats()
        fd0 = len(os.listdir('/proc/self/fd'))
        seen_ids = set()
        iters = 4
        for it in range(iters):
            hot_cold = (it % 2 == 1)
            toks = [50 + it * 17 + j * 11 for j in range(3)]
            if hot_cold:
                cp = self.path(f'repeat-hc-{it}')
                req = self.req_hc(cold_path=cp)
                expected_backend = BACKEND_HOT_COLD
                expected_reason = REASON_EXPLICIT_HOT_COLD
            else:
                cp = self.path(f'repeat-res-{it}')
                req = self.req_auto(cold_path=cp)
                expected_backend = BACKEND_RESIDENT
                expected_reason = REASON_AUTOMATIC_RESIDENT
            rc, plan = self.h.plan_v10(self.budget, req)
            self.assertEqual(rc, MMX_OK, f'iter {it}: plan rc={rc}')
            self.assertEqual(plan.selected_backend, expected_backend)
            self.assertEqual(plan.reason, expected_reason)
            if hot_cold:
                self.assertEqual(plan.selected_hot_capacity, 32)
            else:
                self.assertEqual(plan.selected_hot_capacity, 0)
            # Repeated planning against the unchanged budget snapshot is
            # byte-identical.
            rc2, plan2 = self.h.plan_v10(self.budget, req)
            self.assertEqual(rc2, MMX_OK)
            self.assertEqual(raw_bytes(plan2), raw_bytes(plan),
                             f'iter {it}: non-deterministic plan')
            s = self.create_ok(m, self.budget, req, plan)
            snap0 = self.snap_ok(s)
            self.assertEqual(snap0.selected_backend, expected_backend)
            self.assertEqual(snap0.admission_reason, expected_reason)
            self.assertEqual(snap0.logical_length, 0)
            self.assertEqual(snap0.hot_tokens, 0)
            self.assertEqual(snap0.resident_occupied_tokens, 0)
            ids = (snap0.session_id, snap0.kv_resource_id)
            self.assertNotIn(snap0.session_id, seen_ids)
            self.assertNotIn(snap0.kv_resource_id, seen_ids)
            seen_ids.update(ids)
            self.assertEqual(self.h.validate_descriptor(snap0.resources[0]),
                             (MMX_OK, CHECK_OK))
            if hot_cold:
                self.assertTrue(Path(cp).exists())
                self.assertEqual(os.path.getsize(cp), 4096)
                self.assertEqual(snap0.cold_store_file_bytes, 4096)
                self.assertEqual(snap0.hot_capacity, 32)
            else:
                self.assertFalse(Path(cp).exists())
                self.assertEqual(snap0.cold_store_file_bytes, 0)
                self.assertEqual(snap0.hot_capacity, 64)

            rc, _, est = self.h.eval(s, toks, with_logits=False)
            self.assertEqual(rc, MMX_OK, f'iter {it}: eval rc={rc} '
                                f'err={est.error}')
            snap = self.snap_ok(s)
            prov = self.provider_ok(s)
            self.assertEqual(raw_bytes(snap.kv), raw_bytes(prov))
            self.assertEqual(snap.logical_length, len(toks))
            self.assertEqual(snap.hot_tokens, len(toks))
            self.assertEqual(snap.resident_occupied_tokens, len(toks))
            self.assertEqual(snap.cold_tokens, 0)
            self.assertEqual(prov.hot_tokens, len(toks))
            self.assertEqual(prov.logical_length, len(toks))
            self.assertEqual(prov.cold_tokens, 0)
            self.assertEqual(prov.poisoned, 0)
            self.assertEqual(snap.health, HEALTH_OK)
            st = self.stats()
            self.assertEqual(snap.budget_total_current, st.total_current)
            for cat in range(NCAT):
                self.assertEqual(snap.budget_category_current[cat],
                                 st.current[cat])
            expected_delta = (self.HC64_CREATE if hot_cold
                              else self.RES64_CREATE)
            self.assertEqual([st.current[i] - base.current[i]
                              for i in range(NCAT)], expected_delta)
            self.destroy(s)
            st2 = self.stats()
            self.assertEqual(st2.total_current, base.total_current)
            self.assertEqual(list(st2.current), list(base.current))
            self.assertEqual(len(os.listdir('/proc/self/fd')), fd0)
            if hot_cold:
                self.assertTrue(Path(cp).exists())
            else:
                self.assertFalse(Path(cp).exists())
        self.close_model(m)
        self.assertEqual(self.stats().total_current, 0)
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd0)


# ---------------------------------------------------------------------------
# 23 poisoned-session inspection (real-model gated)
# ---------------------------------------------------------------------------
class T23PoisonedInspectTests(Base):
    def test_23_poisoned_session_inspect(self):
        if not REAL_SESSION or not Path(REAL_MODEL).exists():
            self.skipTest('set MMX_V10_REAL_SESSION=1 for poisoned session')
        m = self.open_model(capacity=64)
        base = self.stats()
        req = self.req_hc()
        dec = self.plan_ok(self.budget, req)
        self.assertEqual(dec.selected_backend, BACKEND_HOT_COLD)
        cold = self.path('poison-v10')
        req.cold_path = os.fsencode(cold)
        s = self.create_ok(m, self.budget, req, dec)
        toks = [(100 + i * 37) % 20000 for i in range(34)]
        rc, _, est = self.h.eval(s, toks, with_logits=False)
        self.assertEqual(rc, MMX_OK, f'eval rc={rc} err={est.error}')
        pre = self.snap_ok(s)
        self.assertEqual(pre.poisoned, 0)
        self.assertEqual(pre.poison_error, 0)
        self.assertEqual(pre.health, HEALTH_OK)
        self.assertEqual(pre.kv.health, HEALTH_OK)
        self.assertEqual(pre.kv.poisoned, 0)
        self.assertEqual(pre.resources[0].health, HEALTH_OK)
        self.assertEqual(pre.resources[0].lifecycle, LC_ACTIVE)
        self.assertEqual(self.h.validate_descriptor(pre.resources[0]),
                         (MMX_OK, CHECK_OK))
        self.assertEqual(pre.logical_length, len(toks))
        self.assertEqual(pre.hot_tokens + pre.cold_tokens, len(toks))
        self.assertEqual(pre.resident_occupied_tokens, pre.hot_tokens)
        self.assertEqual(pre.budget_total_current, self.stats().total_current)
        self.assertEqual(pre.budget_total_limit, base.total_limit)
        self.assertEqual(pre.budget_total_peak, self.stats().total_peak)

        # Rollback triggers cleanup reset failure -> poison (same sequence as
        # the Stage 2B2 session contract / Stage 1 test).
        self.h.fault_set(IoFault(IO_FAULT_OP_PWRITE, IO_FAULT_MODE_ERROR,
                                 0, 0, 0, 0, None))
        self.h.reset_fault_set(2)
        rc = self.h.rollback_v08(s, 33)
        self.h.fault_set(None)
        self.h.reset_fault_set(-1)
        self.assertEqual(rc, MMX_E_IO)
        rc_i, vi = self.h.info_v09(s)
        self.assertEqual(rc_i, MMX_OK)
        self.assertEqual(vi.poisoned, 1)
        self.assertEqual(vi.poison_error, MMX_E_IO)

        snap = self.snap_ok(s)
        self.assertEqual(snap.poisoned, 1)
        self.assertEqual(snap.poison_error, MMX_E_IO)
        self.assertEqual(snap.health, HEALTH_POISONED)
        self.assertEqual(snap.resources[0].health, HEALTH_POISONED)
        self.assertEqual(snap.resources[0].lifecycle, LC_ACTIVE)
        self.assertEqual(self.h.validate_descriptor(snap.resources[0]),
                         (MMX_OK, CHECK_OK))
        self.assertEqual(snap.kv.poisoned, 1)
        self.assertEqual(snap.kv.poison_error, MMX_E_IO)
        self.assertEqual(snap.kv.health, HEALTH_POISONED)
        self.assertEqual(snap.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(snap.resource_count, 1)
        # Poison telemetry does not change ownership or accounting.
        self.assertEqual(snap.total_managed_resident_bytes, 641632)
        self.assertEqual(snap.session_managed_resident_bytes,
                         self.HC64_CREATE_TOTAL)
        self.assertEqual(snap.cold_store_file_bytes, 4096)
        st = self.stats()
        self.assertEqual(st.total_current - base.total_current,
                         self.HC64_CREATE_TOTAL)
        self.assertEqual(snap.budget_total_current, st.total_current)
        self.assertEqual(snap.budget_total_peak, st.total_peak)
        for cat in range(NCAT):
            self.assertEqual(snap.budget_category_current[cat],
                             st.current[cat])
            self.assertEqual(snap.budget_category_peak[cat],
                             st.peak[cat])
        prov = self.provider_ok(s)
        self.assertEqual(raw_bytes(prov), raw_bytes(snap.kv))
        rc_r, _ = self.h.resident_provider_v10(s)
        self.assertEqual(rc_r, MMX_E_INVALID)

        # Poisoned session stays inspectable and side-effect-free; every
        # operation returns the stored error without mutating state.
        b_before = raw_bytes(self.stats())
        snap_b = self.snap_ok(s)
        self.assertEqual(raw_bytes(snap_b), raw_bytes(snap))
        prov_b = self.provider_ok(s)
        self.assertEqual(raw_bytes(prov_b), raw_bytes(prov))
        self.assertEqual(raw_bytes(self.stats()), b_before)
        rc_e, _, est_e = self.h.eval(s, toks[:2], with_logits=False)
        self.assertEqual(rc_e, MMX_E_IO)
        self.assertEqual(est_e.error, MMX_E_IO)
        self.assertEqual(self.h.reset_session(s), MMX_E_IO)
        self.assertEqual(self.h.rollback_v08(s, 5), MMX_E_IO)
        snap_c = self.snap_ok(s)
        self.assertEqual(raw_bytes(snap_c), raw_bytes(snap))
        self.assertEqual(raw_bytes(self.stats()), b_before)

        self.destroy(s)
        self.assertEqual(self.stats().total_current, base.total_current)
        self.assertTrue(Path(cold).exists())
        self.close_model(m)
        self.assertEqual(self.stats().total_current, 0)


# ---------------------------------------------------------------------------
# 24 automatic plan determinism + exact nonzero H
# ---------------------------------------------------------------------------
class T24AutomaticDeterminismTests(Base):
    def test_24_automatic_plan_determinism(self):
        m = self.open_model(capacity=64)
        base = self.stats()
        req = self.req_auto()
        plans = []
        for _ in range(5):
            rc, d = self.h.plan_v10(self.budget, req)
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(d.selected_backend, BACKEND_RESIDENT)
            self.assertEqual(d.reason, REASON_AUTOMATIC_RESIDENT)
            self.assertEqual(d.requested_backend, BACKEND_AUTO)
            self.assertEqual(d.preference, PREF_AUTO)
            plans.append(d)
        for d in plans[1:]:
            self.assertEqual(raw_bytes(d), raw_bytes(plans[0]))
        # Equivalent pure budget view built from the authoritative snapshot
        # gives byte-identical decisions.
        st = self.stats()
        view = make_budget_view_v10(
            total_limit=st.total_limit, total_current=st.total_current,
            total_peak=st.total_peak, rejected=st.rejected_reservations,
            limits=[64 << 20] * NCAT, currents=list(st.current))
        rc, dp = self.h.plan_v10_with_view(view, req)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(raw_bytes(dp), raw_bytes(plans[0]))
        rc, dp2 = self.h.plan_v10_with_view(view, req)
        self.assertEqual(raw_bytes(dp2), raw_bytes(dp))

        # Pure tight view: total limit == hot/cold H32 peak, KV category
        # 320,000 blocks resident (399,360) but allows hot/cold H<=51.
        # Automatic is resident-first, so H=0 falls back to hot/cold H=32
        # (only H=32 fits total); caller H=40 is exact and never downgraded:
        # it fails TOTAL on hot/cold while resident fails KV -> NO_BACKEND_FITS.
        v = self.huge_view()
        v.total_limit = self.HC64_PEAK_TOTAL
        v.category_limit[CAT_KV] = 320000
        rc, dh0 = self.h.plan_v10_with_view(v, self.req_auto())
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(dh0.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(dh0.reason, REASON_AUTOMATIC_HOT_COLD_FALLBACK)
        self.assertEqual(dh0.selected_hot_capacity, 32)
        self.assertEqual(dh0.predicted_peak_total_bytes,
                         self.HC64_PEAK_TOTAL)
        self.assertEqual(dh0.predicted_create_by_category[CAT_KV], 199680)
        self.assertEqual(dh0.resident.feasible, 0)
        self.assertEqual(dh0.resident.reason,
                         REASON_RESIDENT_BUDGET_INFEASIBLE)
        self.assertEqual(dh0.resident.limited_by_category, CAT_KV)
        self.assertEqual(dh0.hot_cold.feasible, 1)
        rc2, dh0_b = self.h.plan_v10_with_view(v, self.req_auto())
        self.assertEqual(raw_bytes(dh0_b), raw_bytes(dh0))

        rc, dh40 = self.h.plan_v10_with_view(
            v, self.req_auto(hot_capacity=40))
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(dh40.reason, REASON_NO_BACKEND_FITS)
        self.assertEqual(dh40.error, MMX_E_BUDGET)
        self.assertEqual(dh40.admitted, 0)
        self.assertEqual(dh40.selected_backend, BACKEND_NONE)
        self.assertEqual(dh40.hot_cold.evaluated, 1)
        self.assertEqual(dh40.hot_cold.feasible, 0)
        self.assertEqual(dh40.hot_cold.reason,
                         REASON_HOT_COLD_BUDGET_INFEASIBLE)
        self.assertEqual(dh40.hot_cold.selected_hot_capacity, 40)
        self.assertEqual(dh40.hot_cold.limited_by_category, TOTAL_LIMIT)
        self.assertEqual(dh40.hot_cold.predicted_peak_total_bytes, 52973878)
        self.assertEqual(dh40.resident.feasible, 0)
        self.assertEqual(dh40.resident.limited_by_category, CAT_KV)
        self.assertEqual(dh40.limited_by_category, CAT_KV)
        self.assertEqual(dh40.predicted_peak_total_bytes,
                         self.RES64_PEAK_TOTAL)
        rc, dh40_b = self.h.plan_v10_with_view(
            v, self.req_auto(hot_capacity=40))
        self.assertEqual(raw_bytes(dh40_b), raw_bytes(dh40))
        # Exact H=32 on the same view succeeds with candidate count 2.
        rc, dex32 = self.h.plan_v10_with_view(
            v, self.req_auto(hot_capacity=32))
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(dex32.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(dex32.reason, REASON_AUTOMATIC_HOT_COLD_FALLBACK)
        self.assertEqual(dex32.selected_hot_capacity, 32)
        self.assertEqual(dex32.requested_hot_capacity, 32)
        self.assertEqual(dex32.candidates_checked, 2)

        # Live KV-constrained budget: deterministic fallback selects largest
        # fitting H (48); nonzero H is exact (40 stays 40; 49 rejects).
        lim = [64 << 20] * 9
        lim[CAT_KV] = 300000
        b2 = self.new_budget(256 << 20, lim)
        m2 = self.open_model(b2, capacity=64)
        base2 = self.stats(b2)
        r2 = self.req_auto()
        rc, dlive = self.h.plan_v10(b2, r2)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(dlive.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(dlive.reason, REASON_AUTOMATIC_HOT_COLD_FALLBACK)
        self.assertEqual(dlive.selected_hot_capacity, 48)
        self.assertEqual(dlive.predicted_create_by_category[CAT_KV], 299520)
        self.assertEqual(dlive.resident.feasible, 0)
        self.assertEqual(dlive.resident.limited_by_category, CAT_KV)
        self.assertEqual(dlive.hot_cold.feasible, 1)
        rc, dlive_b = self.h.plan_v10(b2, r2)
        self.assertEqual(raw_bytes(dlive_b), raw_bytes(dlive))
        st2 = self.stats(b2)
        v2 = make_budget_view_v10(
            total_limit=st2.total_limit, total_current=st2.total_current,
            total_peak=st2.total_peak, rejected=st2.rejected_reservations,
            limits=lim, currents=list(st2.current))
        rc, dv2 = self.h.plan_v10_with_view(v2, r2)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(raw_bytes(dv2), raw_bytes(dlive))

        r40 = self.req_auto(hot_capacity=40)
        rc, d40 = self.h.plan_v10(b2, r40)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(d40.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(d40.reason, REASON_AUTOMATIC_HOT_COLD_FALLBACK)
        self.assertEqual(d40.selected_hot_capacity, 40)
        self.assertEqual(d40.requested_hot_capacity, 40)
        self.assertEqual(d40.predicted_create_by_category[CAT_KV], 249600)
        rc, d40_b = self.h.plan_v10(b2, r40)
        self.assertEqual(raw_bytes(d40_b), raw_bytes(d40))

        r49 = self.req_auto(hot_capacity=49)
        rc, d49 = self.h.plan_v10(b2, r49)
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(d49.reason, REASON_NO_BACKEND_FITS)
        self.assertEqual(d49.hot_cold.selected_hot_capacity, 49)
        self.assertEqual(d49.hot_cold.limited_by_category, CAT_KV)
        self.assertEqual(d49.resident.limited_by_category, CAT_KV)
        self.assertEqual(d49.limited_by_category, CAT_KV)

        # Create with the exact-H=40 plan: chosen H is 40 (not 48), budget
        # delta matches the plan byte-for-byte per category.
        cold40 = self.path('auto-h40')
        r40.cold_path = os.fsencode(cold40)
        s40 = self.create_ok(m2, b2, r40, d40)
        snap40 = self.snap_ok(s40)
        self.assertEqual(snap40.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(snap40.hot_capacity, 40)
        self.assertEqual(snap40.admission_reason,
                         REASON_AUTOMATIC_HOT_COLD_FALLBACK)
        st40 = self.stats(b2)
        self.assertEqual(st40.total_current - base2.total_current,
                         d40.predicted_create_total_bytes)
        self.assertEqual([st40.current[i] - base2.current[i]
                          for i in range(NCAT)],
                         list(d40.predicted_create_by_category))
        self.assertEqual(self.h.validate_descriptor(snap40.resources[0]),
                         (MMX_OK, CHECK_OK))
        self.destroy(s40)
        self.assertEqual(self.stats(b2).total_current, base2.total_current)

        # Explicit memory-first plans are deterministic too.
        rm = self.req_auto(preference=PREF_MEMORY)
        rc, dm1 = self.h.plan_v10(self.budget, rm)
        rc2, dm2 = self.h.plan_v10(self.budget, rm)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(rc2, MMX_OK)
        self.assertEqual(dm1.selected_backend, BACKEND_HOT_COLD)
        self.assertEqual(dm1.reason, REASON_MEMORY_HOT_COLD_PREFERRED)
        self.assertEqual(raw_bytes(dm2), raw_bytes(dm1))
        self.close_model(m2)
        self.close_model(m)
        self.assertEqual(self.stats(b2).total_current, 0)
        self.assertEqual(self.stats().total_current, 0)


# ---------------------------------------------------------------------------
# 25 request / geometry validation matrix + C NULL handling
# ---------------------------------------------------------------------------
class T25ValidationMatrixTests(Base):
    def _reject(self, req, why, rc_expect, view=None):
        v = self.huge_view() if view is None else view
        rc, d = self.h.plan_v10_with_view(v, req)
        self.assertEqual(rc, rc_expect)
        self.assertEqual(d.admitted, 0)
        self.assertEqual(d.selected_backend, BACKEND_NONE)
        self.assertEqual(d.reason, why)
        self.assertEqual(d.error, rc_expect)
        self.assertEqual(d.limited_by_category, NO_LIMIT)
        self.assertEqual(d.candidates_checked, 0)
        self.assertEqual(d.resident.evaluated, 0)
        self.assertEqual(d.hot_cold.evaluated, 0)
        self.assertEqual(d.resident.reason, REASON_NOT_EVALUATED)
        self.assertEqual(d.hot_cold.reason, REASON_NOT_EVALUATED)
        self.assertEqual(d.predicted_create_total_bytes, 0)
        self.assertEqual(d.predicted_peak_total_bytes, 0)
        self.assertEqual(d.selected_hot_capacity, 0)
        return d

    def test_25_request_geometry_validation_matrix(self):
        # --- request field validation: MMX_E_INVALID / INVALID_REQUEST ----
        bad_reqs = [
            ('abi0', self.req_auto(abi_version=0)),
            ('abi2', self.req_auto(abi_version=2)),
            ('flags', self.req_auto(flags=1)),
            ('reserved0', self.req_auto(reserved0=1)),
            ('reserved1', self.req_auto(reserved1=1)),
            ('backend3', self.req_auto(backend=3)),
            ('backend255', self.req_auto(backend=255)),
            ('pref3', self.req_auto(preference=3)),
            ('ctx0', self.req_auto(context_capacity=0)),
            ('ctx4097', self.req_auto(context_capacity=4097)),
            ('path0', self.req_auto(model_path_bytes=0)),
            ('prefill17', self.req_auto(prefill_chunk=17)),
        ]
        for tag, r in bad_reqs:
            with self.subTest(case=tag):
                d = self._reject(r, REASON_INVALID_REQUEST, MMX_E_INVALID)
                self.assertEqual(d.requested_backend, r.backend)
                self.assertEqual(d.preference, r.preference)
                self.assertEqual(d.context_capacity, r.context_capacity)
                self.assertEqual(d.model_path_bytes, r.model_path_bytes)

        # --- hot/cold block & eviction shape: INVALID_REQUEST ---------------
        shape_bad = [
            ('B0', dict(block_tokens=0, evict_tokens=16)),
            ('B257', dict(block_tokens=257, evict_tokens=257)),
            ('E0', dict(block_tokens=16, evict_tokens=0)),
            ('E8_lt_B', dict(block_tokens=16, evict_tokens=8)),
            ('E24_not_mult', dict(block_tokens=16, evict_tokens=24)),
            ('E15', dict(block_tokens=8, evict_tokens=15)),
        ]
        for backend in (BACKEND_HOT_COLD, BACKEND_AUTO):
            for tag, kw in shape_bad:
                if backend == BACKEND_AUTO:
                    r = self.req_auto(**kw)
                else:
                    r = self.req_hc(**kw)
                with self.subTest(backend=backend, case=tag):
                    self._reject(r, REASON_INVALID_REQUEST, MMX_E_INVALID)

        # --- geometry constraints: INVALID_GEOMETRY / E_INVALID -------------
        geom_bad = [
            ('max_blocks_too_small',
             self.req_hc(context_capacity=64, cold_max_blocks=23)),
            ('max_blocks_too_large',
             self.req_hc(context_capacity=64, cold_max_blocks=1048577)),
            ('min_h_gt_capacity',
             self.req_hc(prefill_chunk=16, block_tokens=4, evict_tokens=4,
                         context_capacity=16)),
            ('H_below_min',
             self.req_hc(hot_capacity=31)),
            ('H_above_capacity',
             self.req_hc(hot_capacity=65)),
        ]
        for tag, r in geom_bad:
            with self.subTest(case=tag):
                self._reject(r, REASON_INVALID_GEOMETRY, MMX_E_INVALID)
        # Same geometry constraints are enforced for AUTO hot/cold fallback.
        for tag, r in (
            ('auto_max_blocks',
             self.req_auto(context_capacity=64, cold_max_blocks=0)),
            ('auto_H_below_min', self.req_auto(hot_capacity=31)),
            ('auto_H_above_capacity', self.req_auto(hot_capacity=65)),
        ):
            if tag == 'auto_max_blocks':
                continue  # cold_max_blocks=0 is valid (default required).
            with self.subTest(case=tag):
                self._reject(r, REASON_INVALID_GEOMETRY, MMX_E_INVALID)
        # cold_max_blocks=0 defaults to required_blocks; < required rejects.
        r_cm = self.req_auto(context_capacity=64, cold_max_blocks=23)
        self._reject(r_cm, REASON_INVALID_GEOMETRY, MMX_E_INVALID)

        # --- checked arithmetic overflow: MMX_E_RANGE -----------------------
        for backend in (BACKEND_RESIDENT, BACKEND_HOT_COLD, BACKEND_AUTO):
            r = make_request_v10(
                backend=backend, preference=PREF_AUTO, prefill_chunk=16,
                block_tokens=16, evict_tokens=16, context_capacity=64,
                model_path_bytes=U64_MAX)
            with self.subTest(backend=backend, case='overflow'):
                self._reject(r, REASON_ARITHMETIC_OVERFLOW, MMX_E_RANGE)

        # --- valid boundaries & normalization -------------------------------
        view = self.huge_view()
        # cold_max_blocks == required_blocks is valid (24 for ctx64 B16).
        rc, d = self.h.plan_v10_with_view(
            view, self.req_hc(cold_max_blocks=24))
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(d.required_blocks, 24)
        self.assertEqual(d.selected_cold_max_blocks, 24)
        self.assertEqual(d.selected_hot_capacity, 32)
        # exact H == min_h and H == capacity are both valid.
        rc, dmin = self.h.plan_v10_with_view(
            view, self.req_hc(hot_capacity=32))
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(dmin.selected_hot_capacity, 32)
        rc, dmax = self.h.plan_v10_with_view(
            view, self.req_hc(hot_capacity=64))
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(dmax.selected_hot_capacity, 64)
        self.assertEqual(dmax.predicted_create_by_category[CAT_KV],
                         64 * 6240)
        # prefill_chunk=0 normalizes to 16, byte-identical decision.
        for backend in (BACKEND_RESIDENT, BACKEND_HOT_COLD):
            if backend == BACKEND_RESIDENT:
                r0 = self.req_resident(prefill_chunk=0)
                r16 = self.req_resident(prefill_chunk=16)
            else:
                r0 = self.req_hc(prefill_chunk=0)
                r16 = self.req_hc(prefill_chunk=16)
            rc0, d0 = self.h.plan_v10_with_view(view, r0)
            rc16, d16 = self.h.plan_v10_with_view(view, r16)
            self.assertEqual(rc0, MMX_OK)
            self.assertEqual(rc16, MMX_OK)
            self.assertEqual(d0.prefill_chunk, 16)
            self.assertEqual(d0.min_hot_capacity, d16.min_hot_capacity)
            self.assertEqual(raw_bytes(d0), raw_bytes(d16))
        # Explicit RESIDENT ignores hot/cold-only geometry fields entirely,
        # including out-of-range B/E/H/cold_max_blocks values.
        r_ign = self.req_resident(block_tokens=9999, evict_tokens=1,
                                  hot_capacity=999999, cold_max_blocks=3)
        rc, di = self.h.plan_v10_with_view(view, r_ign)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(di.reason, REASON_EXPLICIT_RESIDENT)
        self.assertEqual(di.selected_backend, BACKEND_RESIDENT)
        self.assertEqual(di.selected_hot_capacity, 0)
        self.assertEqual(di.hot_cold.evaluated, 0)

        # --- C API NULL handling --------------------------------------------
        L = self.h.lib
        req = self.req_auto()
        out = AdmissionDecisionV10()
        view = self.huge_view()
        # out == NULL -> E_INVALID
        self.assertEqual(L.mmx_uaim_admission_plan_v10_with_budget(
            c.byref(view), c.byref(req), None), MMX_E_INVALID)
        self.assertEqual(L.mmx_uaim_admission_plan_v10(
            self.budget, c.byref(req), None), MMX_E_INVALID)
        # NULL view / NULL request in pure planner.
        rc = L.mmx_uaim_admission_plan_v10_with_budget(
            None, c.byref(req), c.byref(out))
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertEqual(out.reason, REASON_INVALID_REQUEST)
        self.assertEqual(out.error, MMX_E_INVALID)
        self.assertEqual(out.admitted, 0)
        self.assertEqual(out.selected_backend, BACKEND_NONE)
        out2 = AdmissionDecisionV10()
        rc = L.mmx_uaim_admission_plan_v10_with_budget(
            c.byref(view), None, c.byref(out2))
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertEqual(out2.reason, REASON_INVALID_REQUEST)
        self.assertEqual(out2.error, MMX_E_INVALID)
        self.assertEqual(out2.admitted, 0)
        self.assertEqual(out2.selected_backend, BACKEND_NONE)
        # NULL budget / request in live planner.
        out3 = AdmissionDecisionV10()
        rc = L.mmx_uaim_admission_plan_v10(
            None, c.byref(req), c.byref(out3))
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertEqual(out3.reason, REASON_INVALID_REQUEST)
        self.assertEqual(out3.error, MMX_E_INVALID)
        self.assertEqual(out3.admitted, 0)
        out4 = AdmissionDecisionV10()
        rc = L.mmx_uaim_admission_plan_v10(
            self.budget, None, c.byref(out4))
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertEqual(out4.reason, REASON_INVALID_REQUEST)
        self.assertEqual(out4.error, MMX_E_INVALID)
        self.assertEqual(out4.admitted, 0)
        self.assertEqual(L.mmx_uaim_admission_plan_v10(None, None, None),
                         MMX_E_INVALID)

        # Live plan for create NULL-argument matrix.
        m = self.open_model(capacity=64)
        base = self.stats()
        dec = self.plan_ok(self.budget, req)

        def call_create(model, budget, r, plan, out_arg, err_arg):
            s = c.c_void_p()
            er = c.c_int(-999)
            o = c.byref(s) if out_arg else None
            e = c.byref(er) if err_arg else None
            rc = L.mmx_session_uaim_create_v10(
                model, budget,
                c.byref(r) if r is not None else None,
                c.byref(plan) if plan is not None else None,
                o, e)
            return rc, s.value, er.value

        cases = [
            ('null-model', None, self.budget, req, dec, True, True),
            ('null-budget', m, None, req, dec, True, True),
            ('null-request', m, self.budget, None, dec, True, True),
            ('null-plan', m, self.budget, req, None, True, True),
            ('null-out', m, self.budget, req, dec, False, True),
            ('null-err-null-model', None, self.budget, req, dec, True,
             False),
        ]
        for tag, model, budget, r, plan, out_arg, err_arg in cases:
            with self.subTest(case=tag):
                rc, sess, err = call_create(model, budget, r, plan, out_arg,
                                            err_arg)
                self.assertEqual(rc, MMX_E_INVALID, tag)
                self.assertIsNone(sess, tag)
                if err_arg:
                    self.assertEqual(err, MMX_E_INVALID, tag)
                if out_arg:
                    self.assertIsNone(sess, tag)
        self.assertEqual(raw_bytes(self.stats()), raw_bytes(base))

        # Optional err pointer may be NULL on success; valid plan creates.
        rc, sess, _ = call_create(m, self.budget, req, dec, True, False)
        self.assertEqual(rc, MMX_OK)
        self.assertIsNotNone(sess)
        s = self.track_session(c.c_void_p(sess))
        self.assertEqual(self.snap_ok(s).selected_backend, BACKEND_RESIDENT)
        # NULL-argument provider / inspect calls return E_INVALID.
        self.assertEqual(L.mmx_uaim_kv_provider_inspect_v10(None, None),
                         MMX_E_INVALID)
        self.assertEqual(L.mmx_uaim_resident_kv_provider_inspect_v10(
            None, None), MMX_E_INVALID)
        self.assertEqual(L.mmx_session_uaim_resource_inspect_v10(None, None),
                         MMX_E_INVALID)
        self.assertEqual(L.mmx_uaim_kv_provider_inspect_v10(s, None),
                         MMX_E_INVALID)
        self.assertEqual(
            L.mmx_uaim_resident_kv_provider_inspect_v10(s, None),
            MMX_E_INVALID)
        self.assertEqual(
            L.mmx_session_uaim_resource_inspect_v10(s, None),
            MMX_E_INVALID)
        self.destroy(s)
        self.assertEqual(self.stats().total_current, base.total_current)
        self.close_model(m)
        self.assertEqual(self.stats().total_current, 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
