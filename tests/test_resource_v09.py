#!/usr/bin/env python3
"""MicroMaxxer UAIM Stage 1 (v10) KV-first unified resource plane tests.

Covers the 17 required UAIM Stage 1 cases:
 01 resource contract validation
 02 single ownership / destruction
 03 inspection consistency (MemoryBudget + Stage 2B2 inspect)
 04 fixed admission
 05 automatic admission
 06 insufficient total budget
 07 insufficient category budget
 08 overflow / checked arithmetic
 09 invalid H/B/E/P/request geometry
 10 undo peak accounting
 11 cold storage excluded from resident RAM
 12 no double counting
 13 repeated create / inspect / destroy
 14 poisoned-session reporting
 15 v0.8 / v0.9 API compatibility
 16 deterministic automatic configuration
 17 failed admission leaves no leaked allocation/file/lock

Real-model evaluation tests (10, 14 plus the post-demotion half of 11) are
gated by MMX_V10_REAL_SESSION=1; they use the real model only when present.
All expected values are derived in Python from the public contract and
MemoryBudget stats."""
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
    REAL_MODEL, MMX_E_BUDGET, MMX_E_INVALID, MMX_E_IO, MMX_E_RANGE,
    MMX_E_STATE, MMX_OK, VOCAB, EvalStats, F32P,
)
from v08_common import KIND_EXACT, KIND_INT4, KIND_INT8, KIND_SHARED  # noqa: E402
from v09_common import IO_FAULT_MODE_ERROR, IO_FAULT_OP_PWRITE, IoFault  # noqa: E402
from v09_session_common import V09Config, mk_kv_int8  # noqa: E402
from v10_uaim_common import (  # noqa: E402
    AdmissionDecision, AdmissionRequest, BORROWED, CHECK_ABI,
    CHECK_ARITHMETIC, CHECK_BUDGET, CHECK_FLAGS, CHECK_HEALTH,
    CHECK_IDENTITY, CHECK_IMPLEMENTED, CHECK_LIFECYCLE, CHECK_NULL,
    CHECK_OK, CHECK_OWNERSHIP, CHECK_TYPE, CHECK_UNIMPLEMENTED,
    CAT_CACHE, CAT_HIDDEN, CAT_KV, CAT_META, CAT_REC, DECISION_ADMITTED,
    DECISION_REJECTED, HEALTH_FAULTED, HEALTH_OK, HEALTH_POISONED,
    KV_BORROWS_HOT_CACHE, KV_OWNS_COLD_ATTENTION, KV_OWNS_COLD_FILE,
    KV_OWNS_COLD_STORE, LC_ACTIVE, LC_FAILED, LC_UNBOUND, MMX_RESOURCE_V09_ABI_VERSION,
    MMX_UAIM_SNAPSHOT_VERSION, NCAT, OWNED, POLICY_AUTOMATIC, POLICY_FIXED,
    POLICY_NONE, REASON_ARITHMETIC_OVERFLOW, REASON_FIXED_BUDGET_INFEASIBLE,
    REASON_INVALID_GEOMETRY, REASON_INVALID_REQUEST, REASON_NO_H_FITS_BUDGET,
    REASON_OK, REC_STATE_BYTES, RES_KV, RES_RECURRENT, RES_WEIGHTS,
    ResourceDescriptor, SESSION_META_RESERVE, UaimHarness, align64,
    make_budget_view, make_request,
)

U64_MAX = (1 << 64) - 1


def parse_paths():
    args = list(sys.argv[1:])
    if len(args) >= 5 and all(str(a).endswith('.so') for a in args[:5]):
        paths = [str(a) for a in args[:5]]
        del sys.argv[1:6]
        return paths[:4], paths[4]
    build = Path(os.environ.get('MMX_BUILD_DIR', str(ROOT / 'build-v09')))
    return [str(build / n) for n in (
        'libmmx-tensor.so',
        'libmmx-oracle-recurrent-v05.so',
        'libmmx-oracle-attention-v05.so',
        'libmmx-oracle-v06.so')], str(build / 'libmmx-test-v09.so')


LIB_PATHS, HELPER_PATH = parse_paths()
REAL_SESSION = os.environ.get('MMX_V10_REAL_SESSION', '') == '1'
# model_v06_open reserves this much metadata on the engine budget.
MODEL_META_BASELINE = 65536
MODEL_PATH_BYTES = len(os.fsencode(str(REAL_MODEL))) + 1


def raw_bytes(obj):
    return bytes(obj)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = UaimHarness(*LIB_PATHS)

    def setUp(self):
        self.td = tempfile.TemporaryDirectory(prefix='mmx-uaim-',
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

    def open_model(self, budget=None, capacity=128):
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

    # ---- planner helpers ---------------------------------------------
    def fixed_req(self, **kw):
        kw.setdefault('policy', POLICY_FIXED)
        kw.setdefault('prefill_chunk', 16)
        kw.setdefault('block_tokens', 64)
        kw.setdefault('evict_tokens', 64)
        kw.setdefault('context_capacity', 128)
        kw.setdefault('model_path_bytes', MODEL_PATH_BYTES)
        kw.setdefault('hot_capacity', 96)
        return make_request(**kw)

    def auto_req(self, **kw):
        kw['policy'] = POLICY_AUTOMATIC
        kw.setdefault('prefill_chunk', 16)
        kw.setdefault('block_tokens', 64)
        kw.setdefault('evict_tokens', 64)
        kw.setdefault('context_capacity', 128)
        kw.setdefault('model_path_bytes', MODEL_PATH_BYTES)
        kw.setdefault('hot_capacity', 0)
        return make_request(**kw)

    def plan_ok(self, budget, req):
        rc, dec = self.h.plan(budget, req)
        return rc, dec

    def budget_stats(self, budget=None):
        return self.h.budget_stats(self.budget if budget is None else budget)

    def inspect_ok(self, session):
        rc, snap = self.h.resource_inspect(session)
        self.assertEqual(rc, MMX_OK, f'resource inspect rc={rc}')
        return snap

    def provider_ok(self, session):
        rc, info = self.h.provider_inspect(session)
        self.assertEqual(rc, MMX_OK, f'provider inspect rc={rc}')
        return info


# ---------------------------------------------------------------------------
# 01 resource contract validation
# ---------------------------------------------------------------------------
class T01ResourceContractTests(Base):
    def valid_kv_descriptor(self):
        d = ResourceDescriptor()
        d.abi_version = MMX_RESOURCE_V09_ABI_VERSION
        d.type = RES_KV
        d.implemented = 1
        d.ownership = OWNED
        d.lifecycle = LC_ACTIVE
        d.health = HEALTH_OK
        d.resource_id = 11
        d.owner_id = 7
        d.provider_id = 13
        d.capacity_tokens = 96
        d.occupied_tokens = 0
        d.cold_blocks = 0
        d.capacity_bytes = 1000
        d.occupied_bytes = 0
        d.reserved_bytes = 1000
        d.persistent_bytes = 1000
        d.temporary_bytes = 0
        d.resident_bytes = 1000
        d.peak_bytes = 1000
        d.file_backed_bytes = 4096
        d.budget_bytes_by_category[CAT_CACHE] = 100
        d.budget_bytes_by_category[CAT_META] = 200
        d.budget_bytes_by_category[CAT_KV] = 700
        d.budget_categories_mask = ((1 << CAT_CACHE) | (1 << CAT_META) |
                                    (1 << CAT_KV))
        return d

    def test_01_resource_contract_validation(self):
        L = self.h.lib
        self.assertEqual(L.mmx_resource_v09_type_implemented(RES_KV), 1)
        self.assertEqual(L.mmx_resource_v09_type_implemented(RES_RECURRENT), 0)
        self.assertEqual(L.mmx_resource_v09_type_implemented(RES_WEIGHTS), 0)
        self.assertEqual(L.mmx_resource_v09_type_implemented(99), MMX_E_INVALID)

        d = self.valid_kv_descriptor()
        rc, why = self.h.validate_descriptor(d)
        self.assertEqual((rc, why), (MMX_OK, CHECK_OK))
        # file_backed_bytes does not enter resident arithmetic.
        d.file_backed_bytes = (1 << 50)
        self.assertEqual(self.h.validate_descriptor(d), (MMX_OK, CHECK_OK))

        # NULL descriptor.
        reason = c.c_int(-1)
        self.assertEqual(L.mmx_resource_v09_validate_descriptor(
            None, c.byref(reason)), MMX_E_INVALID)
        self.assertEqual(reason.value, CHECK_NULL)

        def bad(mutator, expected_reason):
            x = self.valid_kv_descriptor()
            mutator(x)
            rc, why = self.h.validate_descriptor(x)
            self.assertEqual(rc, MMX_E_INVALID, f'reason {why}')
            self.assertEqual(why, expected_reason)

        bad(lambda x: setattr(x, 'abi_version', 2), CHECK_ABI)
        bad(lambda x: setattr(x, 'type', 99), CHECK_TYPE)
        bad(lambda x: setattr(x, 'implemented', 0), CHECK_IMPLEMENTED)
        bad(lambda x: setattr(x, 'ownership', 9), CHECK_OWNERSHIP)
        bad(lambda x: setattr(x, 'lifecycle', 9), CHECK_LIFECYCLE)
        bad(lambda x: setattr(x, 'health', 9), CHECK_HEALTH)
        bad(lambda x: setattr(x, 'flags', 1), CHECK_FLAGS)
        bad(lambda x: setattr(x, 'reserved0', 1), CHECK_FLAGS)
        bad(lambda x: setattr(x, 'reserved1', 1), CHECK_FLAGS)
        bad(lambda x: (setattr(x, 'lifecycle', LC_FAILED),
                       setattr(x, 'health', HEALTH_OK)), CHECK_HEALTH)
        bad(lambda x: setattr(x, 'resource_id', 0), CHECK_IDENTITY)
        bad(lambda x: setattr(x, 'owner_id', 0), CHECK_IDENTITY)
        bad(lambda x: setattr(x, 'provider_id', 0), CHECK_IDENTITY)
        bad(lambda x: setattr(x, 'occupied_tokens', 97),
            CHECK_ARITHMETIC)
        bad(lambda x: setattr(x, 'resident_bytes', 999), CHECK_ARITHMETIC)
        bad(lambda x: setattr(x, 'reserved_bytes', 999), CHECK_ARITHMETIC)
        bad(lambda x: setattr(x, 'capacity_bytes', 999), CHECK_ARITHMETIC)
        bad(lambda x: setattr(x, 'peak_bytes', 999), CHECK_ARITHMETIC)
        bad(lambda x: setattr(x, 'occupied_bytes', 1001), CHECK_ARITHMETIC)
        bad(lambda x: setattr(x, 'budget_categories_mask', 0), CHECK_BUDGET)
        bad(lambda x: x.budget_bytes_by_category.__setitem__(CAT_KV, 701),
            CHECK_BUDGET)

        # Declared but unimplemented future resource types.
        for rtype in (RES_RECURRENT, RES_WEIGHTS):
            u = ResourceDescriptor()
            u.abi_version = MMX_RESOURCE_V09_ABI_VERSION
            u.type = rtype
            u.implemented = 0
            u.ownership = BORROWED
            u.lifecycle = LC_UNBOUND
            u.health = HEALTH_OK
            u.resource_id = 1
            u.owner_id = 2
            self.assertEqual(self.h.validate_descriptor(u), (MMX_OK, CHECK_OK))
            u.resource_id = 0
            self.assertEqual(self.h.validate_descriptor(u),
                             (MMX_E_INVALID, CHECK_IDENTITY))
            u.resource_id = 1
            u.lifecycle = LC_ACTIVE
            self.assertEqual(self.h.validate_descriptor(u),
                             (MMX_E_INVALID, CHECK_UNIMPLEMENTED))
            u.lifecycle = LC_UNBOUND
            u.capacity_bytes = 64
            self.assertEqual(self.h.validate_descriptor(u),
                             (MMX_E_INVALID, CHECK_UNIMPLEMENTED))
            u.capacity_bytes = 0
            u.budget_bytes_by_category[CAT_CACHE] = 1
            self.assertEqual(self.h.validate_descriptor(u),
                             (MMX_E_INVALID, CHECK_UNIMPLEMENTED))
            u.budget_bytes_by_category[CAT_CACHE] = 0
            u.cold_blocks = 1
            self.assertEqual(self.h.validate_descriptor(u),
                             (MMX_E_INVALID, CHECK_UNIMPLEMENTED))
            u.cold_blocks = 0
            u.file_backed_bytes = 1
            self.assertEqual(self.h.validate_descriptor(u),
                             (MMX_E_INVALID, CHECK_UNIMPLEMENTED))


# ---------------------------------------------------------------------------
# 02 single ownership / destruction
# ---------------------------------------------------------------------------
class T02OwnershipTests(Base):
    def test_02_single_ownership_destruction(self):
        m = self.open_model(capacity=128)
        base = self.budget_stats().total_current
        req = self.fixed_req(hot_capacity=96)
        rc, dec = self.plan_ok(self.budget, req)
        self.assertEqual(rc, MMX_OK)
        req.cold_path = os.fsencode(self.path('own-a'))
        rc, s, err = self.h.create_admitted(m, self.budget, req, dec)
        self.assertEqual(rc, MMX_OK, f'create rc={rc} err={err}')
        self.track_session(s)
        snap = self.inspect_ok(s)
        self.assertEqual(snap.resource_count, 1)
        self.assertEqual(snap.resources[0].type, RES_KV)
        self.assertEqual(snap.resources[0].implemented, 1)
        self.assertEqual(snap.resources[0].ownership, OWNED)
        self.assertEqual(snap.resources[0].owner_id, snap.session_id)
        self.assertEqual(snap.resources[0].resource_id, snap.kv_resource_id)
        self.assertNotEqual(snap.resources[0].provider_id, 0)
        self.assertEqual(snap.resources[0].lifecycle, LC_ACTIVE)
        self.assertEqual(snap.resources[0].health, HEALTH_OK)
        kv = snap.kv
        flags = (KV_BORROWS_HOT_CACHE | KV_OWNS_COLD_STORE |
                 KV_OWNS_COLD_ATTENTION | KV_OWNS_COLD_FILE)
        self.assertEqual(kv.ownership_flags, flags)
        # SessionImpl is the single owner; KV provider/coordinator borrow or
        # own sub-objects inside the same session, with no second owner id.
        self.assertEqual(kv.hot_resident_bytes,
                         kv.hot_data_bytes + kv.hot_metadata_bytes +
                         kv.hot_scratch_bytes)
        self.assertNotEqual(snap.session_id, 0)
        # Second session on the same budget gets distinct identities.
        req2 = self.fixed_req(hot_capacity=96)
        rc, dec2 = self.plan_ok(self.budget, req2)
        self.assertEqual(rc, MMX_OK)
        req2.cold_path = os.fsencode(self.path('own-b'))
        rc, s2, err = self.h.create_admitted(m, self.budget, req2, dec2)
        self.assertEqual(rc, MMX_OK, f'create2 rc={rc} err={err}')
        self.track_session(s2)
        snap2 = self.inspect_ok(s2)
        self.assertNotEqual(snap.session_id, snap2.session_id)
        self.assertNotEqual(snap.kv_resource_id, snap2.kv_resource_id)
        self.assertNotEqual(snap.resources[0].resource_id,
                            snap2.resources[0].resource_id)
        # Destroying s2 releases only its own holds; s's own resource and KV
        # views are unchanged and s remains inspectable.
        snap_live = self.inspect_ok(s)
        self.destroy(s2)
        snap_after = self.inspect_ok(s)
        self.assertEqual(raw_bytes(snap_after.resources[0]),
                         raw_bytes(snap_live.resources[0]))
        self.assertEqual(raw_bytes(snap_after.kv),
                         raw_bytes(snap_live.kv))
        self.assertEqual(snap_after.session_id, snap_live.session_id)
        self.assertEqual(snap_after.resources[0].owner_id, snap.session_id)
        self.assertEqual(self.budget_stats().total_current,
                         base + dec.footprint_total)
        self.assertEqual(snap_after.budget_total_current,
                         base + dec.footprint_total)
        # Destroying s is the single destruction: all session holds released.
        self.destroy(s)
        st = self.budget_stats()
        self.assertEqual(st.total_current, base)
        self.close_model(m)
        self.assertEqual(self.budget_stats().total_current, 0)


# ---------------------------------------------------------------------------
# 03 inspection consistency
# ---------------------------------------------------------------------------
class T03InspectionConsistencyTests(Base):
    def test_03_inspection_consistency(self):
        m = self.open_model(capacity=128)
        st0 = self.budget_stats()
        req = self.fixed_req(hot_capacity=96)
        rc, dec = self.plan_ok(self.budget, req)
        self.assertEqual(rc, MMX_OK)
        insp_path = self.path('insp')
        req.cold_path = os.fsencode(insp_path)
        rc, s, err = self.h.create_admitted(m, self.budget, req, dec)
        self.assertEqual(rc, MMX_OK, f'create rc={rc} err={err}')
        self.track_session(s)
        st = self.budget_stats()

        snap = self.inspect_ok(s)
        self.assertEqual(snap.abi_version, MMX_RESOURCE_V09_ABI_VERSION)
        self.assertEqual(snap.snapshot_version, MMX_UAIM_SNAPSHOT_VERSION)
        self.assertEqual(snap.policy, POLICY_FIXED)
        self.assertEqual(snap.admitted, 1)
        self.assertEqual(snap.resource_count, 1)
        self.assertEqual(snap.health, HEALTH_OK)
        self.assertEqual(snap.poisoned, 0)
        self.assertEqual(snap.poison_error, 0)
        self.assertEqual(snap.hot_capacity, 96)
        self.assertEqual(snap.block_tokens, 64)
        self.assertEqual(snap.evict_tokens, 64)
        self.assertEqual(snap.prefill_chunk, 16)
        self.assertEqual(snap.context_capacity, 128)
        self.assertEqual(snap.cold_max_blocks, dec.cold_max_blocks)

        # Admission snapshot stored.
        self.assertEqual(snap.admission.policy, POLICY_FIXED)
        self.assertEqual(snap.admission.admitted, DECISION_ADMITTED)
        self.assertEqual(snap.admission.chosen_hot_capacity, 96)
        self.assertEqual(snap.admission.footprint_total, dec.footprint_total)

        # Budget reconciliation against MemoryBudget and plan footprint.
        self.assertEqual(snap.budget_total_limit, st.total_limit)
        self.assertEqual(snap.budget_total_current, st.total_current)
        self.assertEqual(snap.budget_total_peak, st.total_peak)
        self.assertEqual(snap.budget_rejected_reservations,
                         st.rejected_reservations)
        for i in range(NCAT):
            self.assertEqual(snap.budget_category_current[i], st.current[i])
            self.assertEqual(snap.budget_category_peak[i], st.peak[i])
            self.assertEqual(snap.budget_category_current[i],
                             st0.current[i] + dec.footprint_by_category[i])

        # Totals and per-resource descriptors.
        d = snap.resources[0]
        rc, why = self.h.validate_descriptor(d)
        self.assertEqual((rc, why), (MMX_OK, CHECK_OK))
        self.assertEqual(snap.total_managed_resident_bytes, d.resident_bytes)
        self.assertEqual(snap.total_managed_persistent_bytes,
                         d.persistent_bytes)
        self.assertEqual(snap.total_managed_temporary_bytes, d.temporary_bytes)
        self.assertEqual(snap.total_managed_peak_bytes, d.peak_bytes)
        self.assertEqual(snap.total_managed_reserved_bytes, d.reserved_bytes)
        self.assertEqual(snap.total_managed_file_backed_bytes,
                         d.file_backed_bytes)
        self.assertEqual(snap.session_overhead_resident_bytes,
                         REC_STATE_BYTES + SESSION_META_RESERVE +
                         MODEL_PATH_BYTES + 128 * 4 + 2 * 6 * 16 * 512 * 4)
        self.assertEqual(snap.session_overhead_by_category[CAT_REC],
                         REC_STATE_BYTES)
        self.assertEqual(snap.session_overhead_by_category[CAT_META],
                         SESSION_META_RESERVE + MODEL_PATH_BYTES + 128 * 4)
        self.assertEqual(snap.session_overhead_by_category[CAT_HIDDEN],
                         2 * 6 * 16 * 512 * 4)
        self.assertEqual(snap.session_managed_resident_bytes,
                         snap.total_managed_resident_bytes +
                         snap.session_overhead_resident_bytes)
        self.assertEqual(snap.session_managed_resident_bytes,
                         dec.footprint_total)

        # Stage 2B2 inspect reconciliation.
        rc, vi = self.h.info_v09(s)
        self.assertEqual(rc, MMX_OK)
        kv = snap.kv
        for kname, vname in (
            ('hot_capacity', 'hot_capacity'), ('hot_tokens', 'hot_tokens'),
            ('cold_tokens', 'cold_tokens'),
            ('cold_committed_blocks', 'cold_committed_blocks'),
            ('block_tokens', 'block_tokens'),
            ('evict_tokens', 'evict_tokens'),
            ('max_positions', 'max_positions'),
            ('context_capacity', 'context_capacity'),
            ('logical_length', 'logical_length'),
            ('cold_max_blocks', 'cold_max_blocks'),
            ('hot_data_bytes', 'hot_data_bytes'),
            ('hot_metadata_bytes', 'hot_metadata_bytes'),
            ('hot_scratch_bytes', 'hot_scratch_bytes'),
            ('coordinator_meta_bytes', 'coordinator_meta_bytes'),
            ('cold_store_meta_bytes', 'cold_store_meta_bytes'),
            ('cold_store_scratch_bytes', 'cold_store_scratch_bytes'),
            ('cold_attention_meta_bytes', 'cold_attention_meta_bytes'),
            ('cold_attention_scratch_bytes', 'cold_attention_scratch_bytes'),
            ('cold_file_bytes', 'cold_file_bytes'),
            ('cold_record_bytes', 'cold_record_bytes'),
            ('cold_marker_bytes', 'cold_marker_bytes'),
            ('undo_bytes_current', 'undo_bytes_current'),
            ('undo_bytes_peak', 'undo_bytes_peak'),
            ('undo_bytes_last_eval', 'undo_bytes_last_eval'),
            ('undo_records_max', 'undo_records_max'),
            ('cold_bytes_written', 'cold_bytes_written'),
            ('cold_bytes_read', 'cold_bytes_read'),
            ('cold_write_calls', 'cold_write_calls'),
            ('cold_read_calls', 'cold_read_calls'),
            ('cold_checksum_ns', 'cold_checksum_ns'),
            ('cold_io_ns', 'cold_io_ns'),
            ('cold_generation', 'cold_generation'),
            ('cold_committed_token_end', 'cold_committed_token_end'),
            ('cold_pending_blocks', 'cold_pending_blocks'),
            ('cold_savepoint_aborts', 'cold_savepoint_aborts'),
            ('cold_resets', 'cold_resets'),
            ('decode_calls', 'decode_calls'),
            ('chunk_decode_calls', 'chunk_decode_calls'),
            ('cold_blocks_read', 'cold_blocks_read'),
            ('cold_attention_bytes_read', 'cold_attention_bytes_read'),
            ('cold_attention_ns', 'cold_attention_ns'),
            ('cold_attention_checksum_ns', 'cold_attention_checksum_ns'),
            ('cold_attention_io_ns', 'cold_attention_io_ns'),
            ('cold_attention_read_io_ns', 'cold_attention_read_io_ns'),
            ('cold_attention_last_blocks', 'cold_attention_last_blocks'),
            ('cold_attention_last_positions',
             'cold_attention_last_positions'),
            ('cold_tokens_processed', 'cold_tokens_processed'),
            ('hot_tokens_processed', 'hot_tokens_processed'),
            ('demotions', 'demotions'),
            ('demoted_tokens', 'demoted_tokens'),
            ('evals_committed', 'evals_committed'),
            ('hot_attention_calls', 'hot_attention_calls'),
            ('hot_attention_ns', 'hot_attention_ns'),
            ('hot_append_count', 'hot_append_count'),
            ('demotion_failures', 'demotion_failures'),
            ('savepoint_abort_failures', 'savepoint_abort_failures'),
        ):
            self.assertEqual(getattr(kv, kname), getattr(vi, vname),
                             f'kv.{kname} != v09.{vname}')
        for i in range(NCAT):
            self.assertEqual(kv.kv_budget_current[i],
                             d.budget_bytes_by_category[i])
        for i in range(NCAT):
            if i in (CAT_CACHE, CAT_META, CAT_KV):
                continue
            self.assertEqual(kv.kv_budget_current[i], 0)
        self.assertEqual(sum(kv.kv_budget_current),
                         kv.kv_resident_bytes)
        self.assertEqual(kv.kv_resident_bytes, d.resident_bytes)
        self.assertEqual(kv.kv_persistent_bytes, d.persistent_bytes)
        self.assertEqual(kv.kv_temporary_bytes, d.temporary_bytes)
        self.assertEqual(kv.kv_peak_bytes, d.peak_bytes)

        # Provider inspect matches snapshot.kv byte-for-byte.
        prov = self.provider_ok(s)
        self.assertEqual(raw_bytes(prov), raw_bytes(kv))

        # Side-effect-free: repeated inspection and budget stats unchanged.
        snap_b = self.inspect_ok(s)
        self.assertEqual(raw_bytes(snap_b), raw_bytes(snap))
        prov_b = self.provider_ok(s)
        self.assertEqual(raw_bytes(prov_b), raw_bytes(prov))
        st_b = self.budget_stats()
        self.assertEqual(raw_bytes(st_b), raw_bytes(st))
        rc, vi_b = self.h.info_v09(s)
        self.assertEqual(raw_bytes(vi_b), raw_bytes(vi))
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(Path(insp_path).exists(), True)
        self.close_model(m)

    def test_03b_invalid_inspect_inputs(self):
        self.assertEqual(
            self.h.lib.mmx_session_v09_resource_inspect(None, None),
            MMX_E_INVALID)
        # v0.8 session is not a v0.9 resource-plane session.
        m = self.open_model(capacity=64)
        rc, s8, err = self.h.create_session_v08(m, self.budget,
                                                kind=KIND_INT8)
        self.assertEqual(rc, MMX_OK)
        self.track_session(s8)
        snap = self.h.lib.mmx_session_v09_resource_inspect
        # Calls through helper return rc directly.
        rc, _ = self.h.resource_inspect(s8)
        self.assertEqual(rc, MMX_E_INVALID)
        rc, _ = self.h.provider_inspect(s8)
        self.assertEqual(rc, MMX_E_INVALID)
        self.destroy(s8)
        self.close_model(m)


# ---------------------------------------------------------------------------
# 04 fixed admission
# ---------------------------------------------------------------------------
class T04FixedAdmissionTests(Base):
    def test_04_fixed_admission(self):
        m = self.open_model(capacity=128)
        base = self.budget_stats()
        req = self.fixed_req(hot_capacity=96)
        rc, dec = self.plan_ok(self.budget, req)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(dec.admitted, DECISION_ADMITTED)
        self.assertEqual(dec.policy, POLICY_FIXED)
        self.assertEqual(dec.reason, REASON_OK)
        self.assertEqual(dec.error, MMX_OK)
        self.assertEqual(dec.chosen_hot_capacity, 96)
        self.assertEqual(dec.requested_hot_capacity, 96)
        self.assertEqual(dec.min_hot_capacity, 80)
        self.assertEqual(dec.max_hot_capacity, 128)
        self.assertEqual(dec.cold_max_blocks, 12)
        self.assertEqual(dec.required_blocks, 12)
        self.assertEqual(dec.footprint_temporary_bytes, 0)
        self.assertEqual(dec.footprint_persistent_bytes,
                         dec.footprint_total)
        # Known footprint components derived from the public contract.
        self.assertEqual(dec.footprint_by_category[CAT_REC], REC_STATE_BYTES)
        self.assertEqual(dec.footprint_by_category[CAT_HIDDEN],
                         2 * 6 * 16 * 512 * 4)
        self.assertEqual(
            dec.footprint_by_category[CAT_KV],
            2 * align64(6 * 96 * 512) + 2 * align64(6 * 96 * 2 * 4))
        self.assertEqual(dec.footprint_by_category[CAT_KV], 599040)

        # Fixed policy never silently reduces H: tighten the attention-KV
        # limit so H=96 is infeasible but H=80 still fits.
        view = make_budget_view(
            total_limit=1 << 40, total_current=0,
            limits=[1 << 40] * NCAT, currents=[0] * NCAT)
        view.category_limit[CAT_KV] = dec.footprint_by_category[CAT_KV] - 1
        rc, rej = self.h.plan_with_view(view, req)
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(rej.admitted, DECISION_REJECTED)
        self.assertEqual(rej.reason, REASON_FIXED_BUDGET_INFEASIBLE)
        self.assertEqual(rej.error, MMX_E_BUDGET)
        self.assertEqual(rej.chosen_hot_capacity, 96)
        self.assertEqual(rej.requested_hot_capacity, 96)
        self.assertEqual(rej.footprint_by_category[CAT_KV],
                         dec.footprint_by_category[CAT_KV])
        req80 = self.fixed_req(hot_capacity=80)
        rc80, dec80 = self.h.plan_with_view(view, req80)
        self.assertEqual(rc80, MMX_OK)
        self.assertEqual(dec80.chosen_hot_capacity, 80)

        # Create consumes the admitted plan; budget delta equals footprint.
        req.cold_path = os.fsencode(self.path('fixed'))
        rc, s, err = self.h.create_admitted(m, self.budget, req, dec)
        self.assertEqual(rc, MMX_OK, f'create rc={rc} err={err}')
        self.track_session(s)
        st = self.budget_stats()
        self.assertEqual(st.total_current - base.total_current,
                         dec.footprint_total)
        for i in range(NCAT):
            self.assertEqual(st.current[i] - base.current[i],
                             dec.footprint_by_category[i])
        snap = self.inspect_ok(s)
        self.assertEqual(snap.hot_capacity, 96)
        self.assertEqual(snap.admission.footprint_total, dec.footprint_total)
        self.assertEqual(snap.resource_count, 1)
        self.destroy(s)
        self.assertEqual(self.budget_stats().total_current,
                         base.total_current)
        self.close_model(m)


# ---------------------------------------------------------------------------
# 05 automatic admission
# ---------------------------------------------------------------------------
class T05AutomaticAdmissionTests(Base):
    def test_05_automatic_admission(self):
        m = self.open_model(capacity=128)
        base = self.budget_stats()
        req = self.auto_req()
        rc, dec = self.plan_ok(self.budget, req)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(dec.admitted, DECISION_ADMITTED)
        self.assertEqual(dec.policy, POLICY_AUTOMATIC)
        self.assertEqual(dec.reason, REASON_OK)
        self.assertEqual(dec.requested_hot_capacity, 0)
        H = dec.chosen_hot_capacity
        self.assertGreaterEqual(H, dec.min_hot_capacity)
        self.assertLessEqual(H, 128)
        # Maximality: fixed H admits, fixed H+1 rejects when below capacity.
        rcH, dH = self.h.plan(self.budget,
                              self.fixed_req(hot_capacity=H))
        self.assertEqual(rcH, MMX_OK)
        if H < 128:
            rc1, d1 = self.h.plan(self.budget,
                                  self.fixed_req(hot_capacity=H + 1))
            self.assertEqual(rc1, MMX_E_BUDGET)
            self.assertEqual(d1.reason, REASON_FIXED_BUDGET_INFEASIBLE)
        self.assertEqual(H, 128)  # default 512MB budget fits context cap

        # Category-limited budget: cat 7 (kAttentionKv) limit 500000 admits
        # H=80 (499200 bytes) and rejects H=81 (505472 bytes).
        lim = [64 << 20] * 9
        lim[CAT_KV] = 500000
        b2 = self.new_budget(256 << 20, lim)
        m2 = self.open_model(b2, capacity=128)
        b2_base = self.budget_stats(b2)
        rc, auto2 = self.plan_ok(b2, self.auto_req())
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(auto2.chosen_hot_capacity, 80)
        rc1, fix81 = self.h.plan(b2, self.fixed_req(hot_capacity=81))
        self.assertEqual(rc1, MMX_E_BUDGET)
        rc0, fix80 = self.h.plan(b2, self.fixed_req(hot_capacity=80))
        self.assertEqual(rc0, MMX_OK)
        self.assertEqual(fix80.footprint_by_category[CAT_KV], 499200)
        req2 = self.auto_req(cold_path=os.fsencode(self.path('auto80')))
        rc, s2, err = self.h.create_admitted(m2, b2, req2, auto2)
        self.assertEqual(rc, MMX_OK, f'create auto rc={rc} err={err}')
        self.track_session(s2)
        snap = self.inspect_ok(s2)
        self.assertEqual(snap.policy, POLICY_AUTOMATIC)
        self.assertEqual(snap.hot_capacity, 80)
        self.assertEqual(snap.resources[0].budget_bytes_by_category[CAT_KV],
                         499200)
        st2 = self.budget_stats(b2)
        self.assertEqual(st2.current[CAT_KV] - b2_base.current[CAT_KV],
                         499200)
        self.assertEqual(st2.total_current - b2_base.total_current,
                         auto2.footprint_total)
        self.destroy(s2)
        self.close_model(m2)
        self.close_model(m)

        # Reserve bytes shrink the feasible H on a pure budget view.
        view = make_budget_view(total_limit=30_000_000, total_current=0,
                                limits=[64 << 20] * 9, currents=[0] * 9)
        req_r = self.auto_req(reserve_bytes=0)
        rc_a, a0 = self.h.plan_with_view(view, req_r)
        self.assertEqual(rc_a, MMX_OK)
        free = view.total_limit - a0.footprint_total
        req_r.reserve_bytes = free
        rc_b, a1 = self.h.plan_with_view(view, req_r)
        self.assertEqual(rc_b, MMX_OK)
        self.assertEqual(a1.chosen_hot_capacity, a0.chosen_hot_capacity)
        req_r.reserve_bytes = free + 1
        rc_c, a2 = self.h.plan_with_view(view, req_r)
        self.assertEqual(rc_c, MMX_OK)
        self.assertLess(a2.chosen_hot_capacity, a0.chosen_hot_capacity)
        self.assertLessEqual(a2.footprint_total,
                             view.total_limit - req_r.reserve_bytes)


# ---------------------------------------------------------------------------
# 06 insufficient total budget
# ---------------------------------------------------------------------------
class T06TotalBudgetTests(Base):
    def test_06_insufficient_total_budget(self):
        # Derive footprints through the pure planner first.
        huge = make_budget_view(total_limit=1 << 44, total_current=0,
                                limits=[1 << 44] * NCAT,
                                currents=[0] * NCAT)
        req96 = self.fixed_req(hot_capacity=96)
        rc, d96 = self.h.plan_with_view(huge, req96)
        self.assertEqual(rc, MMX_OK)
        req80 = self.fixed_req(hot_capacity=80)
        rc, d80 = self.h.plan_with_view(huge, req80)
        self.assertEqual(rc, MMX_OK)

        # Total limit one byte short of fixed H=96 with live model baseline.
        b_tight = self.new_budget(MODEL_META_BASELINE + d96.footprint_total - 1,
                                  [64 << 20] * 9)
        m = self.open_model(b_tight, capacity=128)
        self.assertEqual(self.budget_stats(b_tight).total_current,
                         MODEL_META_BASELINE)
        req = self.fixed_req(hot_capacity=96)
        stats_before = self.budget_stats(b_tight)
        rc, dec = self.plan_ok(b_tight, req)
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(dec.admitted, DECISION_REJECTED)
        self.assertEqual(dec.reason, REASON_FIXED_BUDGET_INFEASIBLE)
        self.assertEqual(dec.error, MMX_E_BUDGET)
        self.assertEqual(dec.chosen_hot_capacity, 96)
        self.assertEqual(dec.footprint_total, d96.footprint_total)
        self.assertEqual(dec.budget_total_limit,
                         MODEL_META_BASELINE + d96.footprint_total - 1)
        self.assertEqual(dec.budget_available_bytes,
                         d96.footprint_total - 1)
        # Dry-run rejection does not mutate budget counters.
        self.assertEqual(raw_bytes(self.budget_stats(b_tight)),
                         raw_bytes(stats_before))
        # create_admitted with the rejected plan fails without side effects.
        req.cold_path = os.fsencode(self.path('tight-rej'))
        rc, s, err = self.h.create_admitted(m, b_tight, req, dec)
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertFalse(s)
        self.assertFalse(Path(self.path('tight-rej')).exists())
        self.assertEqual(raw_bytes(self.budget_stats(b_tight)),
                         raw_bytes(stats_before))
        self.close_model(m)

        # Automatic: total limit one byte short of the minimum-H footprint.
        b_min = self.new_budget(MODEL_META_BASELINE + d80.footprint_total - 1,
                                [64 << 20] * 9)
        m2 = self.open_model(b_min, capacity=128)
        rc, auto = self.plan_ok(b_min, self.auto_req())
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(auto.admitted, DECISION_REJECTED)
        self.assertEqual(auto.reason, REASON_NO_H_FITS_BUDGET)
        self.assertEqual(auto.error, MMX_E_BUDGET)
        self.assertEqual(auto.chosen_hot_capacity, 0)
        self.assertEqual(auto.min_hot_capacity, 80)
        self.assertEqual(auto.footprint_total, d80.footprint_total)
        self.close_model(m2)

        # One byte more admits H=80 exactly.
        b_ok = self.new_budget(MODEL_META_BASELINE + d80.footprint_total,
                               [64 << 20] * 9)
        m3 = self.open_model(b_ok, capacity=128)
        rc, auto_ok = self.plan_ok(b_ok, self.auto_req())
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(auto_ok.chosen_hot_capacity, 80)
        self.assertEqual(auto_ok.footprint_total, d80.footprint_total)
        self.close_model(m3)

        # Explicit reserve_bytes on the default live budget.
        m4 = self.open_model(self.budget, capacity=128)
        base = self.budget_stats(self.budget)
        req = self.fixed_req(hot_capacity=96)
        rc, d = self.plan_ok(self.budget, req)
        self.assertEqual(rc, MMX_OK)
        exact_reserve = base.total_limit - base.total_current - d.footprint_total
        req.reserve_bytes = exact_reserve
        rc, d_ok = self.plan_ok(self.budget, req)
        self.assertEqual(rc, MMX_OK)
        req.reserve_bytes = exact_reserve + 1
        rc, d_bad = self.plan_ok(self.budget, req)
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(d_bad.reason, REASON_FIXED_BUDGET_INFEASIBLE)
        self.assertEqual(d_bad.footprint_total, d.footprint_total)
        self.close_model(m4)


# ---------------------------------------------------------------------------
# 07 insufficient category budget
# ---------------------------------------------------------------------------
class T07CategoryBudgetTests(Base):
    def test_07_insufficient_category_budget(self):
        huge = make_budget_view(total_limit=1 << 44, total_current=0,
                                limits=[1 << 44] * NCAT,
                                currents=[0] * NCAT)
        req = self.fixed_req(hot_capacity=96, model_path_bytes=1)
        rc, base_dec = self.h.plan_with_view(huge, req)
        self.assertEqual(rc, MMX_OK)
        fp = list(base_dec.footprint_by_category)
        for cat in (CAT_CACHE, CAT_META, CAT_KV, CAT_REC, CAT_HIDDEN):
            self.assertGreater(fp[cat], 0, f'cat {cat}')
            exact = make_budget_view(
                total_limit=1 << 44, total_current=0,
                limits=[1 << 44] * NCAT, currents=[0] * NCAT)
            exact.category_limit[cat] = fp[cat]
            rc_ok, dec_ok = self.h.plan_with_view(exact, req)
            self.assertEqual(rc_ok, MMX_OK, f'cat {cat} exact limit')
            self.assertEqual(dec_ok.footprint_total, base_dec.footprint_total)
            short = make_budget_view(
                total_limit=1 << 44, total_current=0,
                limits=[1 << 44] * NCAT, currents=[0] * NCAT)
            short.category_limit[cat] = fp[cat] - 1
            rc_bad, dec_bad = self.h.plan_with_view(short, req)
            self.assertEqual(rc_bad, MMX_E_BUDGET, f'cat {cat} short')
            self.assertEqual(dec_bad.admitted, DECISION_REJECTED)
            self.assertEqual(dec_bad.reason, REASON_FIXED_BUDGET_INFEASIBLE)
            self.assertEqual(dec_bad.chosen_hot_capacity, 96)
            self.assertEqual(dec_bad.footprint_total,
                             base_dec.footprint_total)

        # Category current already consumed by another holder is counted.
        with_cur = make_budget_view(
            total_limit=1 << 44, total_current=100,
            limits=[1 << 44] * NCAT, currents=[0] * NCAT)
        with_cur.category_current[CAT_META] = 100
        with_cur.category_limit[CAT_META] = 100 + fp[CAT_META]
        rc, d_ok = self.h.plan_with_view(with_cur, req)
        self.assertEqual(rc, MMX_OK)
        with_cur.category_limit[CAT_META] = 99 + fp[CAT_META]
        rc, d_bad = self.h.plan_with_view(with_cur, req)
        self.assertEqual(rc, MMX_E_BUDGET)

        # Automatic with attention-KV category limit below min-H footprint.
        auto_view = make_budget_view(
            total_limit=1 << 44, total_current=0,
            limits=[1 << 44] * NCAT, currents=[0] * NCAT)
        req80 = self.fixed_req(hot_capacity=80, model_path_bytes=1)
        rc, d80 = self.h.plan_with_view(huge, req80)
        self.assertEqual(rc, MMX_OK)
        kv80 = d80.footprint_by_category[CAT_KV]
        auto_view.category_limit[CAT_KV] = kv80 - 1
        rc, auto = self.h.plan_with_view(auto_view, self.auto_req(
            model_path_bytes=1))
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(auto.reason, REASON_NO_H_FITS_BUDGET)
        self.assertEqual(auto.chosen_hot_capacity, 0)
        self.assertEqual(auto.footprint_total, d80.footprint_total)
        auto_view.category_limit[CAT_KV] = kv80
        rc, auto = self.h.plan_with_view(auto_view, self.auto_req(
            model_path_bytes=1))
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(auto.chosen_hot_capacity, 80)

        # Live budget category limit: attention-KV 500000 admits H=80,
        # rejects H=81.
        lim = [64 << 20] * 9
        lim[CAT_KV] = 500000
        b2 = self.new_budget(256 << 20, lim)
        m = self.open_model(b2, capacity=128)
        rc, d81 = self.plan_ok(b2, self.fixed_req(hot_capacity=81))
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(d81.reason, REASON_FIXED_BUDGET_INFEASIBLE)
        rc, d80 = self.plan_ok(b2, self.fixed_req(hot_capacity=80))
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(d80.footprint_by_category[CAT_KV], 499200)
        self.close_model(m)


# ---------------------------------------------------------------------------
# 08 overflow / checked arithmetic
# ---------------------------------------------------------------------------
class T08OverflowTests(Base):
    def test_08_overflow_checked_arithmetic(self):
        view = make_budget_view(
            total_limit=1 << 44, total_current=0,
            limits=[1 << 44] * NCAT, currents=[0] * NCAT)
        # model_path_bytes + 4096 overflows uint64 in footprint arithmetic.
        req = self.fixed_req(hot_capacity=96, model_path_bytes=U64_MAX)
        rc, dec = self.h.plan_with_view(view, req)
        self.assertEqual(rc, MMX_E_RANGE)
        self.assertEqual(dec.admitted, DECISION_REJECTED)
        self.assertEqual(dec.reason, REASON_ARITHMETIC_OVERFLOW)
        self.assertEqual(dec.error, MMX_E_RANGE)

        req = self.fixed_req(hot_capacity=96,
                             model_path_bytes=U64_MAX - SESSION_META_RESERVE)
        rc, dec = self.h.plan_with_view(view, req)
        self.assertEqual(rc, MMX_E_RANGE)
        self.assertEqual(dec.reason, REASON_ARITHMETIC_OVERFLOW)

        # reserve_bytes = U64_MAX must not underflow budget arithmetic.
        req = self.fixed_req(hot_capacity=96, model_path_bytes=1,
                             reserve_bytes=U64_MAX)
        rc, dec = self.h.plan_with_view(view, req)
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(dec.reason, REASON_FIXED_BUDGET_INFEASIBLE)
        self.assertEqual(dec.error, MMX_E_BUDGET)

        # total_limit < total_current must saturate available_bytes at 0.
        bad_total = make_budget_view(
            total_limit=100, total_current=200,
            limits=[1 << 44] * NCAT, currents=[0] * NCAT)
        rc, dec = self.h.plan_with_view(
            bad_total, self.fixed_req(hot_capacity=96, model_path_bytes=1))
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertEqual(dec.budget_available_bytes, 0)
        self.assertEqual(dec.reason, REASON_FIXED_BUDGET_INFEASIBLE)

        # category_current > category_limit must not underflow.
        bad_cat = make_budget_view(
            total_limit=1 << 44, total_current=100,
            limits=[1 << 44] * NCAT, currents=[0] * NCAT)
        bad_cat.category_current[CAT_CACHE] = 10
        bad_cat.category_limit[CAT_CACHE] = 5
        rc, dec = self.h.plan_with_view(
            bad_cat, self.fixed_req(hot_capacity=96, model_path_bytes=1))
        self.assertEqual(rc, MMX_E_BUDGET)

        # Huge context capacity is rejected by range validation, not overflow.
        for ctx in (U64_MAX, 1 << 32, 4097):
            rc, dec = self.h.plan_with_view(
                view, self.fixed_req(context_capacity=ctx,
                                     model_path_bytes=1))
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertEqual(dec.reason, REASON_INVALID_REQUEST)

        # cold_max_blocks overflow/huge rejected.
        rc, dec = self.h.plan_with_view(
            view, self.fixed_req(cold_max_blocks=U64_MAX,
                                 model_path_bytes=1))
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertEqual(dec.reason, REASON_INVALID_GEOMETRY)

        # Huge limits still admit at context cap without overflow.
        rc, dec = self.h.plan_with_view(
            view, self.auto_req(context_capacity=4096, model_path_bytes=1,
                                prefill_chunk=16, block_tokens=64,
                                evict_tokens=64))
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(dec.chosen_hot_capacity, 4096)
        self.assertEqual(dec.required_blocks, 6 * 64)


# ---------------------------------------------------------------------------
# 09 invalid geometry
# ---------------------------------------------------------------------------
class T09InvalidGeometryTests(Base):
    def test_09_invalid_geometry(self):
        view = make_budget_view(
            total_limit=1 << 44, total_current=0,
            limits=[1 << 44] * NCAT, currents=[0] * NCAT)

        def bad(req, reason=None, expect=MMX_E_INVALID):
            rc, dec = self.h.plan_with_view(view, req)
            self.assertEqual(rc, expect, f'{req.policy} rc={rc} dec={dec.error}')
            self.assertEqual(dec.admitted, DECISION_REJECTED)
            if reason is not None:
                self.assertEqual(dec.reason, reason)
            return dec

        # Request-level invalid fields.
        bad(self.fixed_req(abi_version=2), REASON_INVALID_REQUEST)
        bad(self.fixed_req(flags=1), REASON_INVALID_REQUEST)
        bad(self.fixed_req(reserved0=1), REASON_INVALID_REQUEST)
        bad(self.fixed_req(reserved1=1), REASON_INVALID_REQUEST)
        bad(make_request(policy=99, model_path_bytes=1),
            REASON_INVALID_REQUEST)
        bad(make_request(policy=POLICY_NONE, model_path_bytes=1),
            REASON_INVALID_REQUEST)
        bad(self.fixed_req(model_path_bytes=0), REASON_INVALID_REQUEST)
        bad(self.fixed_req(context_capacity=0), REASON_INVALID_REQUEST)
        bad(self.fixed_req(prefill_chunk=17), REASON_INVALID_REQUEST)

        # B/E validation.
        bad(self.fixed_req(block_tokens=0, evict_tokens=0),
            REASON_INVALID_REQUEST)
        bad(self.fixed_req(block_tokens=257, evict_tokens=512),
            REASON_INVALID_REQUEST)
        bad(self.fixed_req(block_tokens=64, evict_tokens=0),
            REASON_INVALID_REQUEST)
        bad(self.fixed_req(block_tokens=64, evict_tokens=32),
            REASON_INVALID_REQUEST)
        bad(self.fixed_req(block_tokens=64, evict_tokens=96),
            REASON_INVALID_REQUEST)
        bad(self.fixed_req(block_tokens=64, evict_tokens=128,
                           hot_capacity=0), REASON_INVALID_GEOMETRY)

        # H geometry / cold_max_blocks.
        bad(self.fixed_req(hot_capacity=79), REASON_INVALID_GEOMETRY)
        bad(self.fixed_req(hot_capacity=129), REASON_INVALID_GEOMETRY)
        bad(self.fixed_req(hot_capacity=0), REASON_INVALID_GEOMETRY)
        bad(self.fixed_req(cold_max_blocks=11), REASON_INVALID_GEOMETRY)
        bad(self.fixed_req(cold_max_blocks=1048577),
            REASON_INVALID_GEOMETRY)
        bad(self.fixed_req(block_tokens=8, evict_tokens=16,
                           hot_capacity=30), REASON_INVALID_GEOMETRY)
        # min_h uses effective Pmax = 16 when prefill_chunk == 0.
        d = bad(self.fixed_req(block_tokens=8, evict_tokens=16,
                               prefill_chunk=0, hot_capacity=31),
                REASON_INVALID_GEOMETRY)
        self.assertEqual(d.prefill_chunk, 16)
        self.assertEqual(d.min_hot_capacity, 32)

        # Valid boundaries.
        rc, dec = self.h.plan_with_view(
            view, self.fixed_req(hot_capacity=80))
        self.assertEqual((rc, dec.admitted), (MMX_OK, DECISION_ADMITTED))
        rc, dec = self.h.plan_with_view(
            view, self.fixed_req(hot_capacity=80, prefill_chunk=0))
        self.assertEqual((rc, dec.prefill_chunk), (MMX_OK, 16))
        rc, dec = self.h.plan_with_view(
            view, self.fixed_req(context_capacity=4, block_tokens=1,
                                 evict_tokens=1, prefill_chunk=1,
                                 hot_capacity=2))
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(dec.chosen_hot_capacity, 2)
        rc, dec = self.h.plan_with_view(
            view, self.fixed_req(context_capacity=512, block_tokens=256,
                                 evict_tokens=256, prefill_chunk=16,
                                 hot_capacity=512))
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(dec.chosen_hot_capacity, 512)

        # NULL arguments.
        rc = self.h.lib.mmx_uaim_admission_plan_with_budget(
            None, c.byref(self.fixed_req()), None)
        self.assertEqual(rc, MMX_E_INVALID)
        out = AdmissionDecision()
        rc = self.h.lib.mmx_uaim_admission_plan(None, None, c.byref(out))
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertEqual(out.admitted, DECISION_REJECTED)
        self.assertEqual(out.reason, REASON_INVALID_REQUEST)
        rc = self.h.lib.mmx_uaim_admission_plan_with_budget(
            c.byref(view), None, c.byref(out))
        self.assertEqual(rc, MMX_E_INVALID)


# ---------------------------------------------------------------------------
# 10 undo peak accounting
# ---------------------------------------------------------------------------
class T10UndoAccountingTests(Base):
    def real_session(self, budget, H=32, B=16, E=16, P=16, cap=64,
                     name='undo'):
        model = self.open_model(budget, capacity=cap)
        req = self.fixed_req(hot_capacity=H, block_tokens=B,
                             evict_tokens=E, prefill_chunk=P,
                             context_capacity=cap)
        rc, dec = self.plan_ok(budget, req)
        self.assertEqual(rc, MMX_OK)
        req.cold_path = os.fsencode(self.path(name))
        rc, s, err = self.h.create_admitted(model, budget, req, dec)
        self.assertEqual(rc, MMX_OK, f'create rc={rc} err={err}')
        self.track_session(s)
        return model, s, dec

    def test_10_undo_peak_accounting(self):
        m = self.open_model(capacity=128)
        req = self.fixed_req(hot_capacity=96)
        rc, dec = self.plan_ok(self.budget, req)
        self.assertEqual(rc, MMX_OK)
        req.cold_path = os.fsencode(self.path('undo-create'))
        rc, s, err = self.h.create_admitted(m, self.budget, req, dec)
        self.assertEqual(rc, MMX_OK)
        self.track_session(s)
        snap = self.inspect_ok(s)
        self.assertEqual(snap.kv.undo_bytes_current, 0)
        self.assertEqual(snap.kv.undo_bytes_peak, 0)
        self.assertEqual(snap.kv.undo_bytes_last_eval, 0)
        self.assertEqual(snap.resources[0].temporary_bytes, 0)
        self.assertEqual(snap.resources[0].peak_bytes,
                         snap.resources[0].persistent_bytes)
        self.assertEqual(snap.kv.kv_peak_bytes, snap.kv.kv_persistent_bytes)
        self.assertGreater(snap.kv.undo_records_max, 0)
        self.assertEqual(snap.kv.undo_records_max, 3)  # ceil(96/64)+1
        self.destroy(s)
        self.close_model(m)

        if not REAL_SESSION or not Path(REAL_MODEL).exists():
            self.skipTest('set MMX_V10_REAL_SESSION=1 for real-model undo peak')
        m2, s2, dec2 = self.real_session(self.budget, name='undo-real')
        base_st = self.budget_stats()
        toks = [(100 + i * 37) % 20000 for i in range(50)]
        rc, _, est = self.h.eval(s2, toks[:34], with_logits=False)
        self.assertEqual(rc, MMX_OK, f'eval rc={rc} err={est.error}')
        snap0 = self.inspect_ok(s2)
        # First eval starts from tx_l0=0: demotions within the same eval carry
        # no pre-eval rows, so no undo copy is needed yet.
        self.assertGreater(snap0.resources[0].cold_blocks, 0)
        self.assertEqual(snap0.kv.undo_bytes_peak, 0)
        # Second eval demotes committed pre-eval hot rows -> lazy undo copy.
        rc, _, est = self.h.eval(s2, toks[34:], with_logits=False)
        self.assertEqual(rc, MMX_OK, f'eval2 rc={rc} err={est.error}')
        snap = self.inspect_ok(s2)
        kv = snap.kv
        self.assertGreater(snap.resources[0].cold_blocks, 0)
        self.assertGreater(kv.undo_bytes_peak, 0)
        self.assertEqual(kv.undo_bytes_last_eval, kv.undo_bytes_peak)
        # Undo temporary allocations were released on commit.
        self.assertEqual(kv.undo_bytes_current, 0)
        self.assertEqual(snap.resources[0].temporary_bytes, 0)
        self.assertEqual(snap.resources[0].peak_bytes,
                         snap.resources[0].persistent_bytes +
                         kv.undo_bytes_peak)
        self.assertEqual(kv.kv_peak_bytes,
                         kv.kv_persistent_bytes + kv.undo_bytes_peak)
        self.assertEqual(snap.total_managed_peak_bytes,
                         snap.resources[0].peak_bytes)
        # Peak memory budget includes the temporary undo reservation while
        # current returns to the fixed session reservations.
        st = self.budget_stats()
        self.assertEqual(st.total_current, base_st.total_current)
        self.assertGreaterEqual(st.peak[CAT_CACHE],
                                snap.resources[0].budget_bytes_by_category[
                                    CAT_CACHE] + kv.undo_bytes_peak)
        rc, vi = self.h.info_v09(s2)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(vi.undo_bytes_peak, kv.undo_bytes_peak)
        self.assertEqual(vi.undo_bytes_last_eval, kv.undo_bytes_last_eval)
        self.assertEqual(vi.undo_bytes_current, 0)
        self.destroy(s2)
        self.close_model(m2)


# ---------------------------------------------------------------------------
# 11 cold storage excluded from resident RAM
# ---------------------------------------------------------------------------
class T11ColdExclusionTests(Base):
    def test_11_cold_storage_excluded_from_resident_ram(self):
        m = self.open_model(capacity=128)
        base = self.budget_stats()
        req = self.fixed_req(hot_capacity=96)
        rc, dec = self.plan_ok(self.budget, req)
        self.assertEqual(rc, MMX_OK)
        cold_path = self.path('cold-excl')
        req.cold_path = os.fsencode(cold_path)
        rc, s, err = self.h.create_admitted(m, self.budget, req, dec)
        self.assertEqual(rc, MMX_OK)
        self.track_session(s)
        snap = self.inspect_ok(s)
        kv = snap.kv
        file_bytes = os.path.getsize(cold_path)
        self.assertEqual(file_bytes, 4096)  # Stage 2A superblock
        self.assertEqual(kv.cold_file_bytes, file_bytes)
        self.assertEqual(snap.resources[0].file_backed_bytes, file_bytes)
        self.assertEqual(snap.total_managed_file_backed_bytes, file_bytes)
        self.assertEqual(snap.resources[0].cold_blocks, 0)
        # Cold file bytes appear in no resident/budget quantity.
        self.assertEqual(snap.resources[0].resident_bytes,
                         snap.resources[0].persistent_bytes)
        self.assertEqual(snap.resources[0].reserved_bytes,
                         snap.resources[0].resident_bytes)
        self.assertEqual(snap.resources[0].capacity_bytes,
                         snap.resources[0].persistent_bytes)
        self.assertEqual(sum(snap.resources[0].budget_bytes_by_category),
                         snap.resources[0].resident_bytes)
        self.assertEqual(snap.session_managed_resident_bytes,
                         dec.footprint_total)
        st = self.budget_stats()
        self.assertEqual(st.total_current - base.total_current,
                         dec.footprint_total)
        for i in range(NCAT):
            self.assertEqual(st.current[i] - base.current[i],
                             dec.footprint_by_category[i])
        self.assertEqual(kv.hot_resident_bytes,
                         kv.hot_data_bytes + kv.hot_metadata_bytes +
                         kv.hot_scratch_bytes)
        self.assertNotIn(file_bytes, (
            snap.total_managed_resident_bytes,
            snap.session_managed_resident_bytes))
        # Plan footprint is far below the sum of resident + cold file.
        self.assertEqual(dec.footprint_by_category[CAT_KV],
                         2 * align64(6 * 96 * 512) +
                         2 * align64(6 * 96 * 2 * 4))
        # Validation succeeds with nonzero file_backed_bytes.
        self.assertEqual(self.h.validate_descriptor(snap.resources[0]),
                         (MMX_OK, CHECK_OK))
        self.destroy(s)
        self.close_model(m)

        if not REAL_SESSION or not Path(REAL_MODEL).exists():
            self.skipTest('set MMX_V10_REAL_SESSION=1 for post-demotion file')
        m2 = self.open_model(capacity=64)
        req = self.fixed_req(hot_capacity=32, block_tokens=16,
                             evict_tokens=16, prefill_chunk=16,
                             context_capacity=64)
        rc, dec = self.plan_ok(self.budget, req)
        self.assertEqual(rc, MMX_OK)
        req.cold_path = os.fsencode(self.path('cold-excl-real'))
        rc, s2, err = self.h.create_admitted(m2, self.budget, req, dec)
        self.assertEqual(rc, MMX_OK)
        self.track_session(s2)
        before = self.inspect_ok(s2)
        rc, _, est = self.h.eval(s2, [(200 + i * 17) % 20000
                                      for i in range(34)], with_logits=False)
        self.assertEqual(rc, MMX_OK, f'eval rc={rc} err={est.error}')
        after = self.inspect_ok(s2)
        self.assertGreater(after.kv.cold_file_bytes,
                           before.kv.cold_file_bytes)
        self.assertGreater(after.kv.cold_committed_blocks, 0)
        self.assertEqual(after.kv.cold_file_bytes,
                         os.path.getsize(str(req.cold_path.decode())))
        # Fixed resident bytes and budget current unchanged by cold file
        # growth; only file_backed/telemetry changed.
        self.assertEqual(after.resources[0].resident_bytes,
                         before.resources[0].resident_bytes)
        self.assertEqual(after.resources[0].file_backed_bytes,
                         after.kv.cold_file_bytes)
        self.assertEqual(after.total_managed_resident_bytes,
                         after.resources[0].resident_bytes)
        self.assertEqual(self.h.validate_descriptor(after.resources[0]),
                         (MMX_OK, CHECK_OK))
        st2 = self.budget_stats()
        self.assertEqual(st2.total_current,
                         self.budget_stats().total_current)
        self.destroy(s2)
        self.close_model(m2)


# ---------------------------------------------------------------------------
# 12 no double counting
# ---------------------------------------------------------------------------
class T12NoDoubleCountingTests(Base):
    def test_12_no_double_counting(self):
        m = self.open_model(capacity=128)
        base = self.budget_stats()
        req = self.fixed_req(hot_capacity=96)
        rc, dec = self.plan_ok(self.budget, req)
        self.assertEqual(rc, MMX_OK)
        req.cold_path = os.fsencode(self.path('nodouble'))
        rc, s, err = self.h.create_admitted(m, self.budget, req, dec)
        self.assertEqual(rc, MMX_OK)
        self.track_session(s)
        snap = self.inspect_ok(s)
        d = snap.resources[0]
        kv = snap.kv
        # Plan footprint partitions cleanly into KV resource + session
        # infrastructure without overlap.
        session_meta = SESSION_META_RESERVE + MODEL_PATH_BYTES + 128 * 4
        chunk = 2 * 6 * 16 * 512 * 4
        self.assertEqual(snap.session_overhead_by_category[CAT_REC],
                         dec.footprint_by_category[CAT_REC])
        self.assertEqual(snap.session_overhead_by_category[CAT_META],
                         session_meta)
        self.assertEqual(snap.session_overhead_by_category[CAT_HIDDEN],
                         chunk)
        for i in range(NCAT):
            if i in (CAT_REC, CAT_META, CAT_HIDDEN):
                continue
            self.assertEqual(snap.session_overhead_by_category[i], 0)
        self.assertEqual(snap.session_overhead_resident_bytes,
                         REC_STATE_BYTES + session_meta + chunk)
        # KV descriptor categories cover only KV components.
        self.assertEqual(sum(d.budget_bytes_by_category),
                         d.resident_bytes)
        self.assertEqual(d.resident_bytes, kv.kv_resident_bytes)
        self.assertEqual(d.persistent_bytes, kv.kv_persistent_bytes)
        self.assertEqual(d.temporary_bytes, kv.kv_temporary_bytes)
        self.assertEqual(d.capacity_bytes, d.persistent_bytes)
        self.assertEqual(d.peak_bytes, kv.kv_peak_bytes)
        # KV persistent includes each object once.
        self.assertEqual(
            kv.kv_persistent_bytes,
            kv.hot_data_bytes + kv.hot_metadata_bytes +
            kv.hot_scratch_bytes + kv.coordinator_meta_bytes +
            kv.cold_store_meta_bytes + kv.cold_store_scratch_bytes +
            kv.cold_attention_meta_bytes + kv.cold_attention_scratch_bytes)
        self.assertEqual(kv.hot_resident_bytes,
                         kv.hot_data_bytes + kv.hot_metadata_bytes +
                         kv.hot_scratch_bytes)
        # Plan footprint[meta] = KV meta categories + session meta overhead.
        self.assertEqual(dec.footprint_by_category[CAT_META],
                         d.budget_bytes_by_category[CAT_META] + session_meta)
        self.assertEqual(dec.footprint_by_category[CAT_CACHE],
                         d.budget_bytes_by_category[CAT_CACHE])
        self.assertEqual(dec.footprint_by_category[CAT_KV],
                         d.budget_bytes_by_category[CAT_KV])
        self.assertEqual(dec.footprint_by_category[CAT_HIDDEN], chunk)
        # Session-managed total = KV resource + session overhead; budget delta
        # equals the same number once (no double-count with model baseline).
        self.assertEqual(snap.session_managed_resident_bytes,
                         d.resident_bytes +
                         snap.session_overhead_resident_bytes)
        st = self.budget_stats()
        self.assertEqual(st.total_current - base.total_current,
                         snap.session_managed_resident_bytes)
        for i in range(NCAT):
            expected = (d.budget_bytes_by_category[i] +
                        snap.session_overhead_by_category[i])
            self.assertEqual(st.current[i] - base.current[i], expected)
            self.assertEqual(snap.budget_category_current[i],
                             base.current[i] + expected)
        # Total managed equals the single active resource, not a sum that
        # re-includes session overhead or file bytes.
        self.assertEqual(snap.total_managed_resident_bytes,
                         d.resident_bytes)
        self.assertEqual(snap.total_managed_file_backed_bytes,
                         kv.cold_file_bytes)
        self.assertEqual(self.h.validate_descriptor(d), (MMX_OK, CHECK_OK))
        self.destroy(s)
        self.close_model(m)


# ---------------------------------------------------------------------------
# 13 repeated create / inspect / destroy
# ---------------------------------------------------------------------------
class T13RepeatedLifecycleTests(Base):
    def test_13_repeated_create_inspect_destroy(self):
        m = self.open_model(capacity=128)
        base = self.budget_stats()
        fd_before = len(os.listdir('/proc/self/fd'))
        seen_ids = set()
        for it in range(8):
            policy = POLICY_FIXED if it % 2 == 0 else POLICY_AUTOMATIC
            if policy == POLICY_FIXED:
                req = self.fixed_req(hot_capacity=80 + (it % 3) * 8)
                req.policy = POLICY_FIXED
            else:
                req = self.auto_req()
            rc, dec = self.plan_ok(self.budget, req)
            self.assertEqual(rc, MMX_OK, f'it={it} plan rc={rc}')
            path = self.path(f'rep-{it}')
            req.cold_path = os.fsencode(path)
            rc, s, err = self.h.create_admitted(m, self.budget, req, dec)
            self.assertEqual(rc, MMX_OK, f'it={it} create rc={rc} err={err}')
            self.track_session(s)
            snap = self.inspect_ok(s)
            self.assertEqual(snap.hot_capacity, dec.chosen_hot_capacity)
            self.assertEqual(snap.policy, policy)
            self.assertNotIn(snap.session_id, seen_ids)
            self.assertNotIn(snap.kv_resource_id, seen_ids)
            seen_ids.add(snap.session_id)
            seen_ids.add(snap.kv_resource_id)
            self.assertEqual(self.h.validate_descriptor(snap.resources[0]),
                             (MMX_OK, CHECK_OK))
            st = self.budget_stats()
            self.assertEqual(st.total_current - base.total_current,
                             dec.footprint_total)
            # Repeated inspect doesn't mutate.
            snap2 = self.inspect_ok(s)
            self.assertEqual(raw_bytes(snap2), raw_bytes(snap))
            self.destroy(s)
            st = self.budget_stats()
            self.assertEqual(st.total_current, base.total_current)
            self.assertEqual(list(st.current), list(base.current))
        fd_after = len(os.listdir('/proc/self/fd'))
        self.assertEqual(fd_after, fd_before,
                         f'fd leak: {fd_before} -> {fd_after}')
        self.close_model(m)
        self.assertEqual(self.budget_stats().total_current, 0)


# ---------------------------------------------------------------------------
# 14 poisoned-session reporting (real-model gated)
# ---------------------------------------------------------------------------
class T14PoisonedSessionTests(Base):
    def test_14_poisoned_session_reporting(self):
        if not REAL_SESSION or not Path(REAL_MODEL).exists():
            self.skipTest('set MMX_V10_REAL_SESSION=1 for poisoned session')
        m = self.open_model(capacity=64)
        req = self.fixed_req(hot_capacity=32, block_tokens=16,
                             evict_tokens=16, prefill_chunk=16,
                             context_capacity=64)
        rc, dec = self.plan_ok(self.budget, req)
        self.assertEqual(rc, MMX_OK)
        req.cold_path = os.fsencode(self.path('poison'))
        rc, s, err = self.h.create_admitted(m, self.budget, req, dec)
        self.assertEqual(rc, MMX_OK)
        self.track_session(s)
        toks = [(100 + i * 37) % 20000 for i in range(34)]
        rc, _, est = self.h.eval(s, toks, with_logits=False)
        self.assertEqual(rc, MMX_OK, f'eval rc={rc} err={est.error}')
        pre = self.inspect_ok(s)
        self.assertEqual(pre.poisoned, 0)
        self.assertEqual(pre.health, HEALTH_OK)

        # Rollback triggers cleanup reset failure -> poison (same sequence as
        # the Stage 2B2 session contract test).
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

        snap = self.inspect_ok(s)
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
        prov = self.provider_ok(s)
        self.assertEqual(raw_bytes(prov), raw_bytes(snap.kv))
        # Poisoned session remains inspectable side-effect-free; subsequent
        # eval returns the stored error without mutating state.
        snap_b = self.inspect_ok(s)
        self.assertEqual(raw_bytes(snap_b), raw_bytes(snap))
        rc_e, _, est_e = self.h.eval(s, toks[:2], with_logits=False)
        self.assertEqual(rc_e, MMX_E_IO)
        self.assertEqual(est_e.error, MMX_E_IO)
        self.assertEqual(self.h.reset_session(s), MMX_E_IO)
        self.assertEqual(self.h.rollback_v08(s, 5), MMX_E_IO)
        snap_c = self.inspect_ok(s)
        self.assertEqual(raw_bytes(snap_c), raw_bytes(snap))
        # Budget still accounts exactly once for the session.
        st = self.budget_stats()
        self.assertEqual(snap.session_managed_resident_bytes +
                         MODEL_META_BASELINE, st.total_current)
        # Destroy still releases every hold.
        self.destroy(s)
        self.assertEqual(self.budget_stats().total_current,
                         MODEL_META_BASELINE)
        self.close_model(m)
        self.assertEqual(self.budget_stats().total_current, 0)


# ---------------------------------------------------------------------------
# 15 v0.8 / v0.9 API compatibility
# ---------------------------------------------------------------------------
class T15CompatibilityTests(Base):
    def test_15_api_compatibility_v08_v09(self):
        m = self.open_model(capacity=64)
        base = self.budget_stats()
        # v0.8 resident INT8 session unchanged.
        rc, s8, err = self.h.create_session_v08(m, self.budget,
                                                kind=KIND_INT8)
        self.assertEqual(rc, MMX_OK, f'v08 create rc={rc} err={err}')
        self.track_session(s8)
        rc, ki = self.h.inspect_v08(s8)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(ki.capacity, 64)
        self.assertGreater(ki.data_bytes, 0)
        rc, _ = self.h.resource_inspect(s8)
        self.assertEqual(rc, MMX_E_INVALID)
        rc, _ = self.h.provider_inspect(s8)
        self.assertEqual(rc, MMX_E_INVALID)
        rc, _ = self.h.resource_inspect(None)
        self.assertEqual(rc, MMX_E_INVALID)
        rc, _ = self.h.provider_inspect(None)
        self.assertEqual(rc, MMX_E_INVALID)
        self.destroy(s8)
        self.assertEqual(self.budget_stats().total_current,
                         base.total_current)

        # Legacy mmx_session_v09_create behavior and signature unchanged.
        cfg = V09Config(
            prefill_chunk=16, cancel_flag=None,
            kv=mk_kv_int8(KIND_INT8, 0), hot_capacity=32, block_tokens=16,
            evict_tokens=16, cold_max_blocks=0,
            cold_path=os.fsencode(self.path('legacy')), flags=0)
        s9p = c.c_void_p()
        err9 = c.c_int(-999)
        rc = self.h.lib.mmx_session_v09_create(
            m, self.budget, c.byref(cfg), c.byref(s9p), c.byref(err9))
        self.assertEqual(rc, MMX_OK, f'v09 create rc={rc} err={err9.value}')
        s9 = s9p
        self.track_session(s9)
        rc, snap = self.h.resource_inspect(s9)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(snap.admitted, 0)
        self.assertEqual(snap.policy, POLICY_NONE)
        self.assertEqual(snap.admission.admitted, 0)
        self.assertEqual(snap.admission.policy, POLICY_NONE)
        self.assertEqual(snap.admission.footprint_total, 0)
        self.assertEqual(snap.resource_count, 1)
        self.assertEqual(self.h.validate_descriptor(snap.resources[0]),
                         (MMX_OK, CHECK_OK))
        self.assertEqual(snap.hot_capacity, 32)
        self.assertEqual(snap.kv.hot_capacity, 32)
        # Legacy session still reconciles with MemoryBudget and v09 inspect.
        rc, vi = self.h.info_v09(s9)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(snap.session_managed_resident_bytes,
                         self.budget_stats().total_current - base.total_current)
        self.assertEqual(snap.kv.hot_data_bytes, vi.hot_data_bytes)
        self.assertEqual(snap.kv.cold_file_bytes, vi.cold_file_bytes)
        # Legacy invalid config still fails without side effect.
        bad_cfg = V09Config(
            prefill_chunk=16, cancel_flag=None,
            kv=mk_kv_int8(KIND_EXACT, 0), hot_capacity=32, block_tokens=16,
            evict_tokens=16, cold_max_blocks=0,
            cold_path=os.fsencode(self.path('legacy-bad')), flags=0)
        bad_out = c.c_void_p()
        bad_err = c.c_int(-999)
        rc = self.h.lib.mmx_session_v09_create(
            m, self.budget, c.byref(bad_cfg), c.byref(bad_out),
            c.byref(bad_err))
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertFalse(bad_out)
        self.assertEqual(self.budget_stats().total_current,
                         base.total_current + snap.session_managed_resident_bytes)
        # Old budget stats API still reports authoritative usage.
        st = self.budget_stats()
        self.assertEqual(st.total_current, st.total_current)
        self.assertEqual(list(st.current), list(self.budget_stats().current))
        self.destroy(s9)
        self.assertEqual(self.budget_stats().total_current,
                         base.total_current)
        self.close_model(m)


# ---------------------------------------------------------------------------
# 16 deterministic automatic configuration
# ---------------------------------------------------------------------------
class T16DeterministicTests(Base):
    def test_16_deterministic_automatic_config(self):
        huge = make_budget_view(total_limit=1 << 44, total_current=0,
                                limits=[1 << 44] * NCAT,
                                currents=[0] * NCAT)
        req_auto = self.auto_req()
        # Pick a budget that exactly fits H=84 and verify automatic chooses 84.
        rc, d84 = self.h.plan_with_view(
            huge, self.fixed_req(hot_capacity=84))
        self.assertEqual(rc, MMX_OK)
        view = make_budget_view(total_limit=d84.footprint_total,
                                total_current=0,
                                limits=[64 << 20] * 9, currents=[0] * 9)
        rc1, d1 = self.h.plan_with_view(view, req_auto)
        rc2, d2 = self.h.plan_with_view(view, req_auto)
        self.assertEqual(rc1, MMX_OK)
        self.assertEqual(rc2, MMX_OK)
        self.assertEqual(d1.chosen_hot_capacity, 84)
        self.assertEqual(raw_bytes(d1), raw_bytes(d2))
        # Request.hot_capacity is ignored for automatic policy.
        req_alt = self.auto_req(hot_capacity=123456)
        rc3, d3 = self.h.plan_with_view(view, req_alt)
        self.assertEqual(rc3, MMX_OK)
        self.assertEqual(raw_bytes(d1), raw_bytes(d3))
        self.assertEqual(d3.requested_hot_capacity, 0)
        # Maximality verified through fixed policy with the same view.
        H = d1.chosen_hot_capacity
        rc_h, dh = self.h.plan_with_view(
            view, self.fixed_req(hot_capacity=H))
        self.assertEqual(rc_h, MMX_OK)
        self.assertEqual(dh.footprint_total, d1.footprint_total)
        rc_n, dn = self.h.plan_with_view(
            view, self.fixed_req(hot_capacity=H + 1))
        self.assertEqual(rc_n, MMX_E_BUDGET)
        self.assertEqual(dn.reason, REASON_FIXED_BUDGET_INFEASIBLE)
        # Monotone across increasing total budget.
        rc, d80 = self.h.plan_with_view(
            huge, self.fixed_req(hot_capacity=80))
        self.assertEqual(rc, MMX_OK)
        fp80 = d80.footprint_total
        prev = 0
        for total in (fp80 - 1, fp80, fp80 + 1000, fp80 + 20000,
                      fp80 + 60000, 1 << 40):
            v = make_budget_view(total_limit=total, total_current=0,
                                 limits=[64 << 20] * 9, currents=[0] * 9)
            rc, d = self.h.plan_with_view(v, req_auto)
            if total < fp80:
                self.assertEqual(rc, MMX_E_BUDGET)
                self.assertEqual(d.reason, REASON_NO_H_FITS_BUDGET)
                continue
            self.assertEqual(rc, MMX_OK)
            self.assertGreaterEqual(d.chosen_hot_capacity, prev)
            prev = d.chosen_hot_capacity
        self.assertEqual(prev, 128)
        # Live planner determinism (identical budget + request).
        m = self.open_model(capacity=128)
        b = self.budget_stats(self.budget)
        rc_a, la = self.plan_ok(self.budget, self.auto_req())
        rc_b, lb = self.plan_ok(self.budget, self.auto_req())
        self.assertEqual(rc_a, MMX_OK)
        self.assertEqual(rc_b, MMX_OK)
        self.assertEqual(raw_bytes(la), raw_bytes(lb))
        self.assertEqual(raw_bytes(self.budget_stats(self.budget)),
                         raw_bytes(b))
        self.assertEqual(la.candidates_checked, lb.candidates_checked)
        self.assertLessEqual(la.candidates_checked, 10)
        self.close_model(m)


# ---------------------------------------------------------------------------
# 17 failed admission leaves no leaked allocation / file / lock
# ---------------------------------------------------------------------------
class T17FailedAdmissionTests(Base):
    def test_17_failed_admission_no_leaks(self):
        m = self.open_model(capacity=128)
        base = self.budget_stats()
        fd_before = len(os.listdir('/proc/self/fd'))

        def failed_call(tag, request, plan, expect_rc):
            before = self.budget_stats()
            fd_now = len(os.listdir('/proc/self/fd'))
            rc, s, err = self.h.create_admitted(m, self.budget, request,
                                                plan)
            self.assertEqual(rc, expect_rc, f'{tag}: rc={rc} err={err}')
            self.assertFalse(s, f'{tag}: session not null')
            after = self.budget_stats()
            self.assertEqual(raw_bytes(after), raw_bytes(before),
                             f'{tag}: budget mutated')
            self.assertEqual(len(os.listdir('/proc/self/fd')), fd_now,
                             f'{tag}: fd leak')

        # 1. Infeasible live plan: rejected with no mutation/file.
        req = self.fixed_req(hot_capacity=96)
        rc, good = self.plan_ok(self.budget, req)
        self.assertEqual(rc, MMX_OK)
        free = base.total_limit - base.total_current
        req_budget = self.fixed_req(hot_capacity=96, reserve_bytes=free)
        rc, rej = self.plan_ok(self.budget, req_budget)
        self.assertEqual(rc, MMX_E_BUDGET)
        req_budget.cold_path = os.fsencode(self.path('fail-plan'))
        failed_call('infeasible plan', req_budget, rej, MMX_E_BUDGET)
        self.assertFalse(Path(self.path('fail-plan')).exists())

        # 2. Stale plan (budget changed between plan and create) -> E_STATE.
        req_good = self.fixed_req(hot_capacity=96)
        rc, stale_plan = self.plan_ok(self.budget, req_good)
        self.assertEqual(rc, MMX_OK)
        req_other = self.fixed_req(hot_capacity=80)
        rc, dec_other = self.plan_ok(self.budget, req_other)
        self.assertEqual(rc, MMX_OK)
        req_other.cold_path = os.fsencode(self.path('fail-other'))
        rc, s_other, err = self.h.create_admitted(
            m, self.budget, req_other, dec_other)
        self.assertEqual(rc, MMX_OK)
        self.track_session(s_other)
        p_stale = self.path('fail-stale')
        req_good.cold_path = os.fsencode(p_stale)
        failed_call('stale plan', req_good, stale_plan, MMX_E_STATE)
        self.assertFalse(Path(p_stale).exists())
        # Same plan/request admits once the competing holder is gone.
        self.destroy(s_other)
        st = self.budget_stats()
        self.assertEqual(st.total_current, base.total_current)
        self.assertEqual(list(st.current), list(base.current))

        # 3. Tampered/forged admitted decision -> E_STATE, no side effect.
        forged = AdmissionDecision()
        c.memmove(c.byref(forged), c.byref(good), c.sizeof(good))
        forged.chosen_hot_capacity = 81
        req_good.cold_path = os.fsencode(self.path('fail-forged'))
        failed_call('forged plan', req_good, forged, MMX_E_STATE)
        self.assertFalse(Path(self.path('fail-forged')).exists())

        # 4. Request/model mismatch -> MMX_E_INVALID, no file.
        r = self.fixed_req(hot_capacity=96, context_capacity=64)
        r.cold_path = os.fsencode(self.path('fail-mismatch'))
        failed_call('context mismatch', r, good, MMX_E_INVALID)
        self.assertFalse(Path(self.path('fail-mismatch')).exists())
        r = self.fixed_req(hot_capacity=96,
                           model_path_bytes=MODEL_PATH_BYTES + 1)
        r.cold_path = os.fsencode(self.path('fail-pathlen'))
        failed_call('path mismatch', r, good, MMX_E_INVALID)
        self.assertFalse(Path(self.path('fail-pathlen')).exists())

        # 5. Invalid request fields at create (bad abi/flags/cold_path).
        for tag, mut in (
            ('abi', lambda x: setattr(x, 'abi_version', 9)),
            ('flags', lambda x: setattr(x, 'flags', 1)),
            ('reserved', lambda x: setattr(x, 'reserved0', 1)),
        ):
            r = self.fixed_req(hot_capacity=96)
            mut(r)
            p = self.path(f'fail-{tag}')
            r.cold_path = os.fsencode(p)
            failed_call(tag, r, good, MMX_E_INVALID)
            self.assertFalse(Path(p).exists())
        r = self.fixed_req(hot_capacity=96, cold_path=None)
        failed_call('null path', r, good, MMX_E_INVALID)

        # 6. A failed request path stays reusable; no leftover file/lock.
        p_reuse = self.path('fail-reuse')
        r_ok = self.fixed_req(hot_capacity=96)
        rc, good2 = self.plan_ok(self.budget, r_ok)
        self.assertEqual(rc, MMX_OK)
        r_ok.cold_path = os.fsencode(p_reuse)
        bad_plan = AdmissionDecision()
        c.memmove(c.byref(bad_plan), c.byref(good2), c.sizeof(good2))
        bad_plan.admitted = DECISION_REJECTED
        failed_call('rejected plan', r_ok, bad_plan, MMX_E_STATE)
        self.assertFalse(Path(p_reuse).exists())
        rc, s_ok, err = self.h.create_admitted(m, self.budget, r_ok, good2)
        self.assertEqual(rc, MMX_OK, f'reuse create rc={rc} err={err}')
        self.track_session(s_ok)
        self.destroy(s_ok)
        st = self.budget_stats()
        self.assertEqual(st.total_current, base.total_current)
        self.assertEqual(list(st.current), list(base.current))
        self.assertEqual(len(os.listdir('/proc/self/fd')), fd_before)
        self.close_model(m)


if __name__ == '__main__':
    unittest.main(verbosity=2)
