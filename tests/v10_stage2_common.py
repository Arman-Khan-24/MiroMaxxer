#!/usr/bin/env python3
"""Shared ctypes bindings for UAIM Stage 2 (v10) adaptive KV backend tests and
benchmarks. Layered on v10_uaim_common.UaimHarness; expected values are
derived from the public contract and MemoryBudget stats, never from engine
internals."""
import ctypes as c
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    MMX_E_BUDGET, MMX_E_INVALID, MMX_E_RANGE, MMX_E_STATE, MMX_OK,
)
from v10_uaim_common import (  # noqa: E402
    AdmissionDecision, BudgetView, KvProviderInfo, NCAT, ResourceDescriptor,
    ResourceSnapshot, UaimHarness, KV_PROVIDER_HEAD, KV_PROVIDER_TAIL,
    make_budget_view,
)

MMX_RESOURCE_V10_ABI_VERSION = 1
MMX_UAIM_PLAN_V10_VERSION = 1
MMX_UAIM_SNAPSHOT_V10_VERSION = 1

BACKEND_RESIDENT = 0
BACKEND_HOT_COLD = 1
BACKEND_AUTO = 2
BACKEND_NONE = 255

PREF_LATENCY = 0
PREF_MEMORY = 1
PREF_AUTO = 2

REASON_NONE = 0
REASON_EXPLICIT_RESIDENT = 1
REASON_EXPLICIT_HOT_COLD = 2
REASON_LATENCY_RESIDENT = 3
REASON_LATENCY_HOT_COLD_FALLBACK = 4
REASON_MEMORY_HOT_COLD_PREFERRED = 5
REASON_MEMORY_RESIDENT_FALLBACK = 6
REASON_AUTOMATIC_RESIDENT = 7
REASON_AUTOMATIC_HOT_COLD_FALLBACK = 8
REASON_NOT_EVALUATED = 9
REASON_CANDIDATE_FITS = 10
REASON_INVALID_REQUEST = 100
REASON_INVALID_GEOMETRY = 101
REASON_ARITHMETIC_OVERFLOW = 102
REASON_RESIDENT_BUDGET_INFEASIBLE = 103
REASON_HOT_COLD_BUDGET_INFEASIBLE = 104
REASON_NO_BACKEND_FITS = 105
REASON_PLAN_STALE = 106
REASON_MODEL_MISMATCH = 107

NO_LIMIT = 0xFFFFFFFF
TOTAL_LIMIT = 0xFE

CAT_STAGING = 0
CAT_READER = 1
CAT_CACHE = 2
CAT_META = 3
CAT_KERNEL = 4
CAT_ACT = 5
CAT_REC = 6
CAT_KV = 7
CAT_HIDDEN = 8

MODEL_PATH_BYTES = 75
MODEL_META_BASELINE = 65536
REC_STATE_BYTES = 18 * (3 * 6144 + 16 * 128 * 128) * 4  # 20,201,472

HOT_ROW_BYTES = 6240
EVAL_SMALL_CACHE_BYTES = 28832 * 4
EVAL_ACT_FLOATS_PER_POS = 55328
LOGITS_BYTES = 248320 * 4
CHUNK_STAGE_BYTES_PER_POS = 2 * 6 * 512 * 4
STREAM_STAGING = 2 * 2 * 1024 * 1024  # 2 workers * 2 buffers * 1 MiB
STREAM_META = 2 * 4096
KERNEL_WS = 2 * 512


def align64(x):
    return (x + 63) & ~63


class UaimRequestV10(c.Structure):
    _fields_ = [
        ('abi_version', c.c_uint32), ('backend', c.c_uint32),
        ('preference', c.c_uint32), ('prefill_chunk', c.c_uint32),
        ('block_tokens', c.c_uint32), ('evict_tokens', c.c_uint32),
        ('flags', c.c_uint32),
        ('context_capacity', c.c_uint64),
        ('model_path_bytes', c.c_uint64),
        ('hot_capacity', c.c_uint64),
        ('cold_max_blocks', c.c_uint64),
        ('reserve_bytes', c.c_uint64),
        ('cold_path', c.c_char_p),
        ('cancel_flag', c.c_void_p),
        ('reserved0', c.c_uint32), ('reserved1', c.c_uint32),
    ]


class BudgetViewV10(c.Structure):
    _fields_ = [
        ('total_limit', c.c_uint64), ('total_current', c.c_uint64),
        ('total_peak', c.c_uint64), ('rejected', c.c_uint64),
        ('category_limit', c.c_uint64 * NCAT),
        ('category_current', c.c_uint64 * NCAT),
    ]


class BackendFeasibilityV10(c.Structure):
    _fields_ = [
        ('backend', c.c_uint32), ('evaluated', c.c_uint32),
        ('feasible', c.c_uint32), ('geometry_valid', c.c_uint32),
        ('reason', c.c_uint32), ('error', c.c_int32),
        ('limited_by_category', c.c_uint32),
        ('candidates_checked', c.c_uint32),
    ] + [(n, c.c_uint64) for n in (
        'selected_hot_capacity', 'block_tokens', 'evict_tokens',
        'required_cold_max_blocks', 'required_evaluation_reserve_bytes',
        'predicted_create_total_bytes', 'predicted_peak_total_bytes')] + [
        ('required_evaluation_reserve_by_category', c.c_uint64 * NCAT),
        ('predicted_create_by_category', c.c_uint64 * NCAT),
        ('predicted_peak_by_category', c.c_uint64 * NCAT),
    ]


class AdmissionDecisionV10(c.Structure):
    _fields_ = [
        ('abi_version', c.c_uint32), ('plan_version', c.c_uint32),
        ('admitted', c.c_uint32), ('requested_backend', c.c_uint32),
        ('selected_backend', c.c_uint32), ('preference', c.c_uint32),
        ('reason', c.c_uint32), ('prefill_chunk', c.c_uint32),
        ('requested_block_tokens', c.c_uint32),
        ('requested_evict_tokens', c.c_uint32),
        ('selected_block_tokens', c.c_uint32),
        ('selected_evict_tokens', c.c_uint32),
        ('flags', c.c_uint32), ('error', c.c_int32),
        ('limited_by_category', c.c_uint32), ('reserved0', c.c_uint32),
    ] + [(n, c.c_uint64) for n in (
        'context_capacity', 'model_path_bytes', 'requested_hot_capacity',
        'selected_hot_capacity', 'min_hot_capacity', 'max_hot_capacity',
        'selected_cold_max_blocks', 'required_blocks', 'reserve_bytes',
        'candidates_checked', 'required_evaluation_reserve_bytes',
        'predicted_create_total_bytes', 'predicted_create_persistent_bytes',
        'predicted_create_temporary_bytes', 'predicted_peak_total_bytes',
        'budget_total_limit', 'budget_total_current', 'budget_total_peak',
        'budget_rejected_reservations', 'budget_available_bytes',
        'remaining_budget_bytes', 'remaining_after_reserve_bytes')] + [
        ('required_evaluation_reserve_by_category', c.c_uint64 * NCAT),
        ('predicted_create_by_category', c.c_uint64 * NCAT),
        ('predicted_peak_by_category', c.c_uint64 * NCAT),
        ('budget_current_by_category', c.c_uint64 * NCAT),
        ('budget_limit_by_category', c.c_uint64 * NCAT),
        ('remaining_by_category', c.c_uint64 * NCAT),
        ('resident', BackendFeasibilityV10),
        ('hot_cold', BackendFeasibilityV10),
    ]


class ResourceSnapshotV10(c.Structure):
    _fields_ = [
        ('abi_version', c.c_uint32), ('snapshot_version', c.c_uint32),
        ('admitted', c.c_uint32), ('requested_backend', c.c_uint32),
        ('selected_backend', c.c_uint32), ('preference', c.c_uint32),
        ('admission_reason', c.c_uint32), ('health', c.c_uint32),
        ('poisoned', c.c_uint32), ('poison_error', c.c_int32),
        ('resource_count', c.c_uint32), ('reserved0', c.c_uint32),
        ('reserved1', c.c_uint32), ('reserved2', c.c_uint32),
        ('session_id', c.c_uint64), ('kv_resource_id', c.c_uint64),
        ('context_capacity', c.c_uint64), ('hot_capacity', c.c_uint64),
        ('block_tokens', c.c_uint64), ('evict_tokens', c.c_uint64),
        ('prefill_chunk', c.c_uint64), ('max_positions', c.c_uint64),
        ('cold_max_blocks', c.c_uint64), ('logical_length', c.c_uint64),
        ('hot_tokens', c.c_uint64), ('cold_tokens', c.c_uint64),
        ('cold_committed_blocks', c.c_uint64),
        ('required_evaluation_reserve_bytes', c.c_uint64),
        ('required_evaluation_reserve_by_category', c.c_uint64 * NCAT),
        ('resident_create_footprint_bytes', c.c_uint64),
        ('resident_create_by_category', c.c_uint64 * NCAT),
        ('hot_cold_create_footprint_bytes', c.c_uint64),
        ('hot_cold_create_by_category', c.c_uint64 * NCAT),
        ('selected_create_footprint_bytes', c.c_uint64),
        ('selected_create_by_category', c.c_uint64 * NCAT),
        ('resident_peak_footprint_bytes', c.c_uint64),
        ('resident_peak_by_category', c.c_uint64 * NCAT),
        ('hot_cold_peak_footprint_bytes', c.c_uint64),
        ('hot_cold_peak_by_category', c.c_uint64 * NCAT),
        ('selected_peak_footprint_bytes', c.c_uint64),
        ('selected_peak_by_category', c.c_uint64 * NCAT),
    ] + [(n, c.c_uint64) for n in (
        'total_managed_resident_bytes', 'total_managed_persistent_bytes',
        'total_managed_temporary_bytes', 'total_managed_peak_bytes',
        'total_managed_reserved_bytes', 'total_managed_file_backed_bytes',
        'session_overhead_resident_bytes',
        'session_overhead_persistent_bytes')] + [
        ('session_overhead_by_category', c.c_uint64 * NCAT),
    ] + [(n, c.c_uint64) for n in (
        'session_managed_resident_bytes', 'resident_data_bytes',
        'resident_metadata_bytes', 'resident_scratch_bytes',
        'resident_capacity_tokens', 'resident_occupied_tokens',
        'cold_store_file_bytes', 'cold_record_bytes', 'cold_marker_bytes',
        'cold_blocks', 'cold_attention_meta_bytes',
        'cold_attention_scratch_bytes', 'cold_undo_current_bytes',
        'cold_undo_peak_bytes', 'temporary_working_bytes',
        'peak_working_bytes', 'budget_total_limit', 'budget_total_current',
        'budget_total_peak', 'budget_rejected_reservations')] + [
        ('budget_category_current', c.c_uint64 * NCAT),
        ('budget_category_peak', c.c_uint64 * NCAT),
        ('budget_category_limit', c.c_uint64 * NCAT),
        ('resources', ResourceDescriptor * 4),
        ('plan', AdmissionDecisionV10),
        ('kv', KvProviderInfo),
    ]


def make_request_v10(backend=BACKEND_AUTO, preference=PREF_AUTO,
                     prefill_chunk=16, block_tokens=16, evict_tokens=16,
                     context_capacity=64, model_path_bytes=MODEL_PATH_BYTES,
                     hot_capacity=0, cold_max_blocks=0, reserve_bytes=0,
                     cold_path=None, cancel_flag=None,
                     abi_version=MMX_RESOURCE_V10_ABI_VERSION, flags=0,
                     reserved0=0, reserved1=0):
    r = UaimRequestV10()
    r.abi_version = abi_version
    r.backend = backend
    r.preference = preference
    r.prefill_chunk = prefill_chunk
    r.block_tokens = block_tokens
    r.evict_tokens = evict_tokens
    r.flags = flags
    r.context_capacity = context_capacity
    r.model_path_bytes = model_path_bytes
    r.hot_capacity = hot_capacity
    r.cold_max_blocks = cold_max_blocks
    r.reserve_bytes = reserve_bytes
    if cold_path is None:
        r.cold_path = None
    elif isinstance(cold_path, (bytes, bytearray)):
        r.cold_path = bytes(cold_path)
    else:
        r.cold_path = os.fsencode(str(cold_path))
    r.cancel_flag = (c.cast(cancel_flag, c.c_void_p)
                     if cancel_flag is not None else None)
    r.reserved0 = reserved0
    r.reserved1 = reserved1
    return r


def make_budget_view_v10(total_limit=1 << 30, total_current=0, total_peak=0,
                         rejected=0, limits=None, currents=None):
    v = BudgetViewV10()
    v.total_limit = total_limit
    v.total_current = total_current
    v.total_peak = total_peak
    v.rejected = rejected
    lim = limits if limits is not None else [1 << 30] * NCAT
    cur = currents if currents is not None else [0] * NCAT
    for i in range(NCAT):
        v.category_limit[i] = lim[i]
        v.category_current[i] = cur[i]
    return v


class Stage2Harness(UaimHarness):
    def __init__(self, *paths):
        super().__init__(*paths)
        L = self.lib
        L.mmx_uaim_admission_plan_v10.argtypes = [
            c.c_void_p, c.POINTER(UaimRequestV10),
            c.POINTER(AdmissionDecisionV10)]
        L.mmx_uaim_admission_plan_v10.restype = c.c_int
        L.mmx_uaim_admission_plan_v10_with_budget.argtypes = [
            c.POINTER(BudgetViewV10), c.POINTER(UaimRequestV10),
            c.POINTER(AdmissionDecisionV10)]
        L.mmx_uaim_admission_plan_v10_with_budget.restype = c.c_int
        L.mmx_session_uaim_create_v10.argtypes = [
            c.c_void_p, c.c_void_p, c.POINTER(UaimRequestV10),
            c.POINTER(AdmissionDecisionV10), c.POINTER(c.c_void_p),
            c.POINTER(c.c_int)]
        L.mmx_session_uaim_create_v10.restype = c.c_int
        L.mmx_uaim_kv_provider_inspect_v10.argtypes = [
            c.c_void_p, c.POINTER(KvProviderInfo)]
        L.mmx_uaim_kv_provider_inspect_v10.restype = c.c_int
        L.mmx_uaim_resident_kv_provider_inspect_v10.argtypes = [
            c.c_void_p, c.POINTER(KvProviderInfo)]
        L.mmx_uaim_resident_kv_provider_inspect_v10.restype = c.c_int
        L.mmx_session_uaim_resource_inspect_v10.argtypes = [
            c.c_void_p, c.POINTER(ResourceSnapshotV10)]
        L.mmx_session_uaim_resource_inspect_v10.restype = c.c_int

    def plan_v10(self, budget, req):
        out = AdmissionDecisionV10()
        rc = self.lib.mmx_uaim_admission_plan_v10(budget, c.byref(req),
                                                  c.byref(out))
        return rc, out

    def plan_v10_with_view(self, view, req):
        out = AdmissionDecisionV10()
        rc = self.lib.mmx_uaim_admission_plan_v10_with_budget(
            c.byref(view), c.byref(req), c.byref(out))
        return rc, out

    def create_v10(self, model, budget, req, plan):
        sess = c.c_void_p()
        err = c.c_int(-999)
        rc = self.lib.mmx_session_uaim_create_v10(
            model, budget, c.byref(req), c.byref(plan), c.byref(sess),
            c.byref(err))
        return rc, sess, err.value

    def provider_v10(self, session):
        info = KvProviderInfo()
        rc = self.lib.mmx_uaim_kv_provider_inspect_v10(session,
                                                       c.byref(info))
        return rc, info

    def resident_provider_v10(self, session):
        info = KvProviderInfo()
        rc = self.lib.mmx_uaim_resident_kv_provider_inspect_v10(
            session, c.byref(info))
        return rc, info

    def resource_v10(self, session):
        snap = ResourceSnapshotV10()
        rc = self.lib.mmx_session_uaim_resource_inspect_v10(session,
                                                            c.byref(snap))
        return rc, snap


def raw_bytes(obj):
    return bytes(c.string_at(c.byref(obj), c.sizeof(obj)))
