#!/usr/bin/env python3
"""Shared ctypes bindings for UAIM Stage 1 tests/benchmarks (v10).

Layered on v09_session_common.V09Harness. Expected values are derived in
Python from the public contract and MemoryBudget stats, never from engine
internals."""
import ctypes as c
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    BudgetStatsV04, MMX_E_BUDGET, MMX_E_INVALID, MMX_E_RANGE,
    MMX_E_STATE, MMX_OK,
)
from v08_common import KIND_INT8  # noqa: E402
from v09_session_common import V09Harness, mk_kv_int8  # noqa: E402

MMX_RESOURCE_V09_ABI_VERSION = 1
MMX_UAIM_SNAPSHOT_VERSION = 1
MMX_UAIM_MAX_RESOURCES = 4
NCAT = 9

RES_KV = 0
RES_RECURRENT = 1
RES_WEIGHTS = 2
OWNED = 0
BORROWED = 1
LC_UNBOUND = 0
LC_ACTIVE = 1
LC_DESTROYED = 2
LC_FAILED = 3
HEALTH_OK = 0
HEALTH_POISONED = 1
HEALTH_FAULTED = 2

POLICY_FIXED = 0
POLICY_AUTOMATIC = 1
POLICY_NONE = 2
DECISION_REJECTED = 0
DECISION_ADMITTED = 1

REASON_OK = 0
REASON_INVALID_REQUEST = 1
REASON_INVALID_GEOMETRY = 2
REASON_ARITHMETIC_OVERFLOW = 3
REASON_FIXED_BUDGET_INFEASIBLE = 4
REASON_NO_H_FITS_BUDGET = 5
REASON_PLAN_STALE = 6

CHECK_OK = 0
CHECK_NULL = 1
CHECK_ABI = 2
CHECK_TYPE = 3
CHECK_IMPLEMENTED = 4
CHECK_OWNERSHIP = 5
CHECK_LIFECYCLE = 6
CHECK_HEALTH = 7
CHECK_FLAGS = 8
CHECK_IDENTITY = 9
CHECK_ARITHMETIC = 10
CHECK_BUDGET = 11
CHECK_UNIMPLEMENTED = 12

KV_BORROWS_HOT_CACHE = 0x1
KV_OWNS_COLD_STORE = 0x2
KV_OWNS_COLD_ATTENTION = 0x4
KV_OWNS_COLD_FILE = 0x8

CAT_CACHE = 2
CAT_META = 3
CAT_KV = 7
CAT_HIDDEN = 8
CAT_REC = 6

REC_STATE_BYTES = 18 * (3 * 6144 + 16 * 128 * 128) * 4  # 20,201,472
SESSION_META_RESERVE = 4096


def align64(x):
    return (x + 63) & ~63


class ResourceDescriptor(c.Structure):
    _fields_ = [
        ('abi_version', c.c_uint32), ('type', c.c_uint32),
        ('implemented', c.c_uint32), ('ownership', c.c_uint32),
        ('lifecycle', c.c_uint32), ('health', c.c_uint32),
        ('flags', c.c_uint32), ('reserved0', c.c_uint32),
    ] + [(n, c.c_uint64) for n in (
        'resource_id', 'owner_id', 'provider_id', 'capacity_tokens',
        'occupied_tokens', 'cold_blocks', 'capacity_bytes',
        'occupied_bytes', 'reserved_bytes', 'persistent_bytes',
        'temporary_bytes', 'resident_bytes', 'peak_bytes',
        'file_backed_bytes')] + [
        ('budget_categories_mask', c.c_uint32),
        ('reserved1', c.c_uint32),
        ('budget_bytes_by_category', c.c_uint64 * NCAT),
    ]


class AdmissionRequest(c.Structure):
    _fields_ = [
        ('abi_version', c.c_uint32), ('policy', c.c_uint32),
        ('prefill_chunk', c.c_uint32), ('block_tokens', c.c_uint32),
        ('evict_tokens', c.c_uint32), ('flags', c.c_uint32),
    ] + [(n, c.c_uint64) for n in (
        'context_capacity', 'model_path_bytes', 'hot_capacity',
        'cold_max_blocks', 'reserve_bytes')] + [
        ('cold_path', c.c_char_p), ('cancel_flag', c.c_void_p),
        ('reserved0', c.c_uint32), ('reserved1', c.c_uint32),
    ]


class AdmissionDecision(c.Structure):
    _fields_ = [
        ('abi_version', c.c_uint32), ('admitted', c.c_uint32),
        ('policy', c.c_uint32), ('reason', c.c_uint32),
        ('prefill_chunk', c.c_uint32), ('block_tokens', c.c_uint32),
        ('evict_tokens', c.c_uint32), ('flags', c.c_uint32),
        ('error', c.c_int32), ('reserved0', c.c_uint32),
    ] + [(n, c.c_uint64) for n in (
        'context_capacity', 'model_path_bytes', 'chosen_hot_capacity',
        'min_hot_capacity', 'max_hot_capacity', 'requested_hot_capacity',
        'cold_max_blocks', 'required_blocks', 'reserve_bytes',
        'candidates_checked', 'budget_total_limit', 'budget_total_current',
        'budget_total_peak', 'budget_rejected_reservations',
        'budget_available_bytes')] + [
        ('budget_current_by_category', c.c_uint64 * NCAT),
        ('budget_limit_by_category', c.c_uint64 * NCAT),
        ('footprint_total', c.c_uint64),
        ('footprint_persistent_bytes', c.c_uint64),
        ('footprint_temporary_bytes', c.c_uint64),
        ('footprint_by_category', c.c_uint64 * NCAT),
    ]


class BudgetView(c.Structure):
    _fields_ = [
        ('total_limit', c.c_uint64), ('total_current', c.c_uint64),
        ('total_peak', c.c_uint64), ('rejected', c.c_uint64),
        ('category_limit', c.c_uint64 * NCAT),
        ('category_current', c.c_uint64 * NCAT),
    ]


KV_PROVIDER_HEAD = [
    'hot_capacity', 'hot_tokens', 'cold_tokens', 'cold_committed_blocks',
    'block_tokens', 'evict_tokens', 'max_positions', 'context_capacity',
    'logical_length', 'cold_max_blocks', 'bytes_per_token',
    'occupied_payload_bytes', 'hot_data_bytes', 'hot_metadata_bytes',
    'hot_scratch_bytes', 'hot_resident_bytes', 'coordinator_meta_bytes',
    'cold_store_meta_bytes', 'cold_store_scratch_bytes',
    'cold_attention_meta_bytes', 'cold_attention_scratch_bytes',
    'cold_file_bytes', 'cold_record_bytes', 'cold_marker_bytes',
    'undo_bytes_current', 'undo_bytes_peak', 'undo_bytes_last_eval',
    'undo_records_max', 'kv_persistent_bytes', 'kv_temporary_bytes',
    'kv_resident_bytes', 'kv_peak_bytes',
]
KV_PROVIDER_TAIL = [
    'cold_bytes_written', 'cold_bytes_read', 'cold_bytes_truncated',
    'cold_write_calls', 'cold_read_calls', 'cold_checksum_ns', 'cold_io_ns',
    'cold_generation', 'cold_committed_token_end', 'cold_pending_blocks',
    'cold_savepoint_aborts', 'cold_resets',
    'decode_calls', 'chunk_decode_calls', 'cold_blocks_read',
    'cold_attention_bytes_read', 'cold_attention_ns',
    'cold_attention_checksum_ns', 'cold_attention_io_ns',
    'cold_attention_read_io_ns', 'cold_attention_last_blocks',
    'cold_attention_last_positions', 'cold_tokens_processed',
    'hot_tokens_processed', 'demotions', 'demoted_tokens',
    'evals_committed', 'hot_attention_calls', 'hot_attention_ns',
    'hot_append_count', 'demotion_failures', 'savepoint_abort_failures',
]

class KvProviderInfo(c.Structure):
    _fields_ = [
        ('abi_version', c.c_uint32), ('implemented', c.c_uint32),
        ('health', c.c_uint32), ('poisoned', c.c_uint32),
        ('poison_error', c.c_int32), ('kv_kind', c.c_uint32),
        ('ownership_flags', c.c_uint32), ('reserved0', c.c_uint32),
    ] + [(n, c.c_uint64) for n in KV_PROVIDER_HEAD] + [
        ('kv_budget_current', c.c_uint64 * NCAT),
    ] + [(n, c.c_uint64) for n in KV_PROVIDER_TAIL]


class ResourceSnapshot(c.Structure):
    _fields_ = [
        ('abi_version', c.c_uint32), ('snapshot_version', c.c_uint32),
        ('policy', c.c_uint32), ('admitted', c.c_uint32),
        ('health', c.c_uint32), ('poisoned', c.c_uint32),
        ('poison_error', c.c_int32), ('resource_count', c.c_uint32),
        ('reserved0', c.c_uint32), ('reserved1', c.c_uint32),
        ('session_id', c.c_uint64), ('kv_resource_id', c.c_uint64),
    ] + [(n, c.c_uint64) for n in (
        'hot_capacity', 'block_tokens', 'evict_tokens', 'prefill_chunk',
        'context_capacity', 'cold_max_blocks', 'logical_length',
        'cold_tokens', 'hot_tokens', 'total_managed_resident_bytes',
        'total_managed_persistent_bytes', 'total_managed_temporary_bytes',
        'total_managed_peak_bytes', 'total_managed_reserved_bytes',
        'total_managed_file_backed_bytes',
        'session_overhead_resident_bytes',
        'session_overhead_persistent_bytes',
        'session_managed_resident_bytes')] + [
        ('session_overhead_by_category', c.c_uint64 * NCAT),
    ] + [(n, c.c_uint64) for n in (
        'budget_total_limit', 'budget_total_current', 'budget_total_peak',
        'budget_rejected_reservations')] + [
        ('budget_category_current', c.c_uint64 * NCAT),
        ('budget_category_peak', c.c_uint64 * NCAT),
        ('budget_category_limit', c.c_uint64 * NCAT),
        ('resources', ResourceDescriptor * MMX_UAIM_MAX_RESOURCES),
        ('admission', AdmissionDecision),
        ('kv', KvProviderInfo),
    ]


def make_request(policy=POLICY_FIXED, prefill_chunk=16, block_tokens=64,
                 evict_tokens=256, context_capacity=128,
                 model_path_bytes=1, hot_capacity=512, cold_max_blocks=0,
                 reserve_bytes=0, cold_path=None, cancel_flag=None,
                 abi_version=MMX_RESOURCE_V09_ABI_VERSION, flags=0,
                 reserved0=0, reserved1=0):
    r = AdmissionRequest()
    r.abi_version = abi_version
    r.policy = policy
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


class UaimHarness(V09Harness):
    def __init__(self, *paths):
        super().__init__(*paths)
        L = self.lib
        L.mmx_resource_v09_type_implemented.argtypes = [c.c_uint32]
        L.mmx_resource_v09_type_implemented.restype = c.c_int
        L.mmx_resource_v09_validate_descriptor.argtypes = [
            c.POINTER(ResourceDescriptor), c.POINTER(c.c_int)]
        L.mmx_resource_v09_validate_descriptor.restype = c.c_int
        L.mmx_uaim_admission_plan.argtypes = [
            c.c_void_p, c.POINTER(AdmissionRequest),
            c.POINTER(AdmissionDecision)]
        L.mmx_uaim_admission_plan.restype = c.c_int
        L.mmx_uaim_admission_plan_with_budget.argtypes = [
            c.POINTER(BudgetView), c.POINTER(AdmissionRequest),
            c.POINTER(AdmissionDecision)]
        L.mmx_uaim_admission_plan_with_budget.restype = c.c_int
        L.mmx_session_v09_create_admitted.argtypes = [
            c.c_void_p, c.c_void_p, c.POINTER(AdmissionRequest),
            c.POINTER(AdmissionDecision), c.POINTER(c.c_void_p),
            c.POINTER(c.c_int)]
        L.mmx_session_v09_create_admitted.restype = c.c_int
        L.mmx_uaim_kv_provider_inspect.argtypes = [
            c.c_void_p, c.POINTER(KvProviderInfo)]
        L.mmx_uaim_kv_provider_inspect.restype = c.c_int
        L.mmx_session_v09_resource_inspect.argtypes = [
            c.c_void_p, c.POINTER(ResourceSnapshot)]
        L.mmx_session_v09_resource_inspect.restype = c.c_int

    def plan(self, budget, req):
        out = AdmissionDecision()
        rc = self.lib.mmx_uaim_admission_plan(budget, c.byref(req),
                                              c.byref(out))
        return rc, out

    def plan_with_view(self, view, req):
        out = AdmissionDecision()
        rc = self.lib.mmx_uaim_admission_plan_with_budget(
            c.byref(view), c.byref(req), c.byref(out))
        return rc, out

    def create_admitted(self, model, budget, req, plan):
        sess = c.c_void_p()
        err = c.c_int(-999)
        rc = self.lib.mmx_session_v09_create_admitted(
            model, budget, c.byref(req), c.byref(plan), c.byref(sess),
            c.byref(err))
        return rc, sess, err.value

    def provider_inspect(self, session):
        info = KvProviderInfo()
        rc = self.lib.mmx_uaim_kv_provider_inspect(session, c.byref(info))
        return rc, info

    def resource_inspect(self, session):
        snap = ResourceSnapshot()
        rc = self.lib.mmx_session_v09_resource_inspect(session,
                                                       c.byref(snap))
        return rc, snap

    def validate_descriptor(self, desc):
        reason = c.c_int(-1)
        rc = self.lib.mmx_resource_v09_validate_descriptor(
            c.byref(desc), c.byref(reason))
        return rc, reason.value

    def budget_snapshot(self, handle):
        return self.budget_stats(handle)


def make_budget_view(total_limit=1 << 30, total_current=0, total_peak=0,
                     rejected=0, limits=None, currents=None):
    v = BudgetView()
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
