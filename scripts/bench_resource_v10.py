#!/usr/bin/env python3
"""MicroMaxxer v10 UAIM Stage 2 benchmark.

Tier E2E (real model, feasible contexts):
  Five session variants on identical deterministic token sequences:
    1. v0.8_resident          - legacy mmx_session_v08_create INT8
    2. v0.9_fixed             - legacy mmx_session_v09_create hot/cold H
    3. uaim_stage1_fixed      - Stage 1 planner fixed H + create_admitted
    4. uaim_stage1_automatic  - Stage 1 planner automatic + create_admitted
    5. uaim_stage2_auto       - Stage 2 v10 planner AUTO with a live
                                MemoryBudget category (CAT_KV) limit that
                                blocks resident and selects hot/cold with
                                fallback reason code 8.
  Each run is split into prefill and continuation phases. Conditions:
    warm             - phase 2 immediately after phase 1
    best_effort_cold - fsync + posix_fadvise(DONTNEED) on the cold file
                       before phase 2 (advisory, file-local)
  Variant order alternates each pass; repeats report median/range/min/max.
  Records selection/backend/reason, predicted vs actual footprints and
  accounting, resident/cold bytes, hot capacity, RSS/VmHWM, cgroup memory,
  cold read/write calls/bytes, CRC/IO times, eval latency/tok/s, budget
  rejections and logits diffs vs resident. Pure planner decision tables per
  context (resident, latency-first, memory-first, automatic, category-capped
  fallback/rejection) are recorded separately from live runs.

Tier SYNTHETIC (no model; all six attention layers):
  Reuses the Stage 2B2 Tier A coordinator benchmark (bench_hot_cold_v09)
  for the full valid matrix at contexts 64/128/512/1024/2048/4096, comparing
  all-six-layer hot/cold attention against the resident INT8 cache, warm vs
  best-effort cold HDD passes. Adds Stage 2 planner selection/decision tables
  and predicted footprints for every context and matrix config. No model
  tok/s claim is made from synthetic attention.

Run under scripts/v06-safe-run.sh; disposable cold files live under
--work-dir and are removed at exit.
"""
import argparse
import ctypes as c
import hashlib
import json
import os
import platform
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'scripts'))
import bench_hot_cold_v09 as b9  # noqa: E402
from v06_common import MMX_OK, VOCAB  # noqa: E402
from v08_common import KIND_INT8  # noqa: E402
from v10_uaim_common import POLICY_AUTOMATIC, POLICY_FIXED  # noqa: E402
from v10_stage2_common import (  # noqa: E402
    BACKEND_AUTO, BACKEND_HOT_COLD, BACKEND_RESIDENT,
    CAT_CACHE, CAT_KV, CAT_META, NCAT, PREF_AUTO, PREF_LATENCY, PREF_MEMORY,
    REASON_AUTOMATIC_HOT_COLD_FALLBACK, REASON_AUTOMATIC_RESIDENT,
    REASON_LATENCY_RESIDENT, REASON_MEMORY_HOT_COLD_PREFERRED,
    REASON_NO_BACKEND_FITS, Stage2Harness, make_budget_view_v10,
    make_request_v10,
)
from v10_uaim_common import make_request  # noqa: E402

PMAX = 16
EVAL_DELTA_FIELDS = (
    'cold_bytes_read', 'cold_read_calls', 'cold_bytes_written',
    'cold_write_calls', 'cold_checksum_ns', 'cold_io_ns',
    'cold_blocks_read', 'cold_attention_bytes_read',
    'cold_attention_ns', 'cold_attention_checksum_ns',
    'cold_attention_io_ns', 'cold_attention_read_io_ns',
    'cold_attention_last_blocks', 'cold_attention_last_positions',
    'cold_tokens_processed', 'hot_tokens_processed',
    'hot_attention_calls', 'hot_attention_ns',
    'decode_calls', 'chunk_decode_calls', 'demotions', 'demoted_tokens',
    'evals_committed', 'hot_append_count',
    'attention_ns', 'quantize_ns', 'query_count', 'append_count',
)
VARIANTS = [
    'v0.8_resident',
    'v0.9_fixed',
    'uaim_stage1_fixed',
    'uaim_stage1_automatic',
    'uaim_stage2_auto',
]
STAGE2_KV_LIMIT = 350000


def jsonable(v):
    if isinstance(v, c.Array):
        return [jsonable(x) for x in v]
    if isinstance(v, c.Structure):
        return {n: jsonable(getattr(v, n)) for n, _ in v._fields_}
    if isinstance(v, (bytes, bytearray)):
        return bytes(v).decode('utf-8', 'replace')
    if isinstance(v, c.c_void_p):
        return v.value
    return v


def struct_dict(st):
    return jsonable(st)


def budget_stats_dict(st):
    return {
        'total_limit': st.total_limit,
        'total_current': st.total_current,
        'total_peak': st.total_peak,
        'rejected_reservations': st.rejected_reservations,
        'current_by_category': list(st.current),
        'peak_by_category': list(st.peak),
    }


def logits_summary(logits):
    raw = bytes(logits)
    vals = list(logits)
    return {
        'sha256': hashlib.sha256(raw).hexdigest(),
        'head_argmax': max(range(VOCAB), key=lambda i: vals[i]),
        'head_max': float(max(vals)),
        'sample_16': [float(vals[i]) for i in range(0, VOCAB, VOCAB // 16)],
    }


def logits_metrics(a, b):
    la = [float(x) for x in a]
    lb = [float(x) for x in b]
    m = b9.metrics_vec(a, b)
    na = sum(x * x for x in la) ** 0.5
    nb = sum(y * y for y in lb) ** 0.5
    if na == 0.0 and nb == 0.0:
        cos = 1.0
    elif na == 0.0 or nb == 0.0:
        cos = 0.0
    else:
        cos = sum(x * y for x, y in zip(la, lb)) / (na * nb)
    m['cosine'] = cos
    return m


def stats_summary(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return {
        'n': len(vals),
        'median': statistics.median(vals),
        'min': min(vals),
        'max': max(vals),
        'values': vals,
    }


def probe_model_baseline(h, args, max_ctx):
    budget = h.budget(total=1 << 30, limits=[256 << 20] * 9)
    rc, model, err = h.open_model(budget, path=args.model,
                                  capacity=max_ctx)
    if rc != MMX_OK:
        h.budget_destroy(budget)
        raise SystemExit(f'probe open_model rc={rc} err={err}')
    base = h.budget_stats(budget).total_current
    base_cats = list(h.budget_stats(budget).current)
    h.close_model(model)
    st = h.budget_stats(budget)
    if st.total_current != 0:
        raise SystemExit(f'probe budget leak {st.total_current}')
    h.budget_destroy(budget)
    return base, base_cats


def pure_view_v10(total_limit=1 << 46, limits=None, currents=None,
                  total_current=0):
    return make_budget_view_v10(
        total_limit=total_limit, total_current=total_current,
        limits=limits if limits is not None else [1 << 46] * NCAT,
        currents=currents if currents is not None else [0] * NCAT)


def make_v10_req(backend, preference, ctx, path_bytes, cold_path,
                 hot_capacity=0, B=16, E=16, reserve=0):
    return make_request_v10(
        backend=backend, preference=preference, prefill_chunk=PMAX,
        block_tokens=B, evict_tokens=E, context_capacity=ctx,
        model_path_bytes=path_bytes, hot_capacity=hot_capacity,
        cold_max_blocks=0, reserve_bytes=reserve,
        cold_path=(os.fsencode(str(cold_path))
                   if cold_path is not None else None))


def plan_dict(rc, d):
    out = struct_dict(d)
    out['rc'] = rc
    return out


def planning_table(h, ctx, path_bytes, args):
    """Pure planner decisions for this context across preferences/budgets."""
    cold = b'/tmp/uaim-stage2-plan-dummy.mmxcold'
    huge = [1 << 46] * NCAT
    out = {}

    def run(name, req, view):
        rc, d = h.plan_v10_with_view(view, req)
        out[name] = plan_dict(rc, d)
        return rc, d

    auto_req = make_v10_req(BACKEND_AUTO, PREF_AUTO, ctx, path_bytes, cold,
                            B=args.B, E=args.E, reserve=args.reserve_bytes)
    rc_auto, auto_d = run('auto_unbounded', auto_req,
                          pure_view_v10(limits=huge))
    run('auto_latency_first', make_v10_req(
        BACKEND_AUTO, PREF_LATENCY, ctx, path_bytes, cold, B=args.B,
        E=args.E, reserve=args.reserve_bytes), pure_view_v10(limits=huge))
    run('auto_memory_first', make_v10_req(
        BACKEND_AUTO, PREF_MEMORY, ctx, path_bytes, cold, B=args.B,
        E=args.E, reserve=args.reserve_bytes), pure_view_v10(limits=huge))

    # Category-limited automatic: CAT_KV cap below resident KV blocks the
    # resident backend and forces hot/cold fallback with the largest H whose
    # KV peak fits (H=48 for a 300,000 byte cap).
    kv300 = list(huge)
    kv300[CAT_KV] = 300000
    rc_kv, kv_d = run('auto_category_kv_300k', make_v10_req(
        BACKEND_AUTO, PREF_AUTO, ctx, path_bytes, cold, B=args.B,
        E=args.E, reserve=args.reserve_bytes),
        pure_view_v10(limits=kv300))

    # No backend fits: category cap below hot/cold minimum-H KV footprint.
    kvno = list(huge)
    kvno[CAT_KV] = 100000
    run('auto_no_fit_kv_100k', make_v10_req(
        BACKEND_AUTO, PREF_AUTO, ctx, path_bytes, cold, B=args.B,
        E=args.E, reserve=args.reserve_bytes),
        pure_view_v10(limits=kvno))

    # Tight total budget sized to the hot/cold minimum-H peak: automatic
    # selects resident at small contexts (resident peak lower) and falls
    # back to hot/cold at larger contexts where resident peak is higher.
    min_h = args.E + PMAX
    hc_min_req = make_v10_req(BACKEND_HOT_COLD, PREF_AUTO, ctx, path_bytes,
                              cold, hot_capacity=min_h, B=args.B, E=args.E,
                              reserve=0)
    rc_hcmin, hc_min = h.plan_v10_with_view(pure_view_v10(limits=huge),
                                            hc_min_req)
    out['hot_cold_min_H_plan'] = plan_dict(rc_hcmin, hc_min)
    if rc_hcmin == MMX_OK:
        tight = pure_view_v10(total_limit=hc_min.predicted_peak_total_bytes,
                              limits=huge)
        run('auto_tight_total_min_H_peak', make_v10_req(
            BACKEND_AUTO, PREF_AUTO, ctx, path_bytes, cold, B=args.B,
            E=args.E, reserve=0), tight)
        run('latency_first_tight_total_min_H_peak', make_v10_req(
            BACKEND_AUTO, PREF_LATENCY, ctx, path_bytes, cold, B=args.B,
            E=args.E, reserve=0), tight)

    # Explicit backends: resident, fixed H, and fixed H with reserve.
    rc_res, res_d = run('explicit_resident', make_v10_req(
        BACKEND_RESIDENT, PREF_AUTO, ctx, path_bytes, None, B=args.B,
        E=args.E, reserve=args.reserve_bytes), pure_view_v10(limits=huge))
    rc_hc, hc_d = run('explicit_hot_cold_H', make_v10_req(
        BACKEND_HOT_COLD, PREF_AUTO, ctx, path_bytes, cold,
        hot_capacity=args.H, B=args.B, E=args.E,
        reserve=args.reserve_bytes), pure_view_v10(limits=huge))
    return out, auto_d, res_d, hc_d


def cold_kv_info(variant, h, session):
    if variant == 'v0.9_fixed':
        rc, vi = h.info_v09(session)
        if rc != MMX_OK:
            raise RuntimeError(f'info_v09 rc={rc}')
        return struct_dict(vi)
    if variant in ('uaim_stage1_fixed', 'uaim_stage1_automatic'):
        rc, prov = h.provider_inspect(session)
        if rc != MMX_OK:
            raise RuntimeError(f'provider_inspect rc={rc}')
        return struct_dict(prov)
    if variant == 'uaim_stage2_auto':
        rc, prov = h.provider_v10(session)
        if rc != MMX_OK:
            raise RuntimeError(f'provider_v10 rc={rc}')
        return struct_dict(prov)
    if variant == 'v0.8_resident':
        rc, ki = h.inspect_v08(session)
        if rc != MMX_OK:
            raise RuntimeError(f'inspect_v08 rc={rc}')
        return struct_dict(ki)
    raise ValueError(variant)


def delta_fields(after, before, fields):
    out = {}
    for name in fields:
        if name in after and name in before:
            out[name] = after[name] - before[name]
    return out


def run_variant(h, args, ctx, variant, condition, pass_index,
                expected, cold_total, cold_limits, stage2_total,
                stage2_limits, path_bytes, baseline_meta, tmp_root,
                ref_logits):
    tokens = [(100 + i * 37) % 20000 for i in range(ctx)]
    H_fixed = args.H
    B, E, P = args.B, args.E, PMAX
    split = min(ctx - 1, H_fixed + 8)
    if ctx - split > P:
        split = ctx - P

    if variant == 'v0.8_resident':
        total_budget = 1 << 30
        limits = [256 << 20] * 9
    elif variant == 'uaim_stage2_auto':
        total_budget = stage2_total
        limits = stage2_limits
    else:
        total_budget = cold_total
        limits = cold_limits

    budget = h.budget(total=total_budget, limits=limits)
    rec = {
        'variant': variant,
        'condition': condition,
        'pass_index': pass_index,
        'context_tokens': ctx,
        'prefill_tokens': split,
        'decode_tokens': ctx - split,
        'geometry_requested': {'B': B, 'E': E, 'H_fixed': H_fixed,
                               'prefill_chunk': P},
        'budget_config': {'total_limit': total_budget,
                          'category_limit': list(limits)},
        'memory_before_create': b9.memory_snapshot('before_create'),
    }
    cold_path = tmp_root / f'{variant}-p{pass_index}-ctx{ctx}.mmxcold'
    if cold_path.exists():
        cold_path.unlink()
    rc, model, err = h.open_model(budget, path=args.model, capacity=ctx)
    base_st = h.budget_stats(budget)
    rec['budget_after_open_model'] = budget_stats_dict(base_st)
    if rc != MMX_OK:
        rec['error'] = f'open_model rc={rc} err={err}'
        h.budget_destroy(budget)
        return rec
    base_cur = list(base_st.current)
    base_total = base_st.total_current
    session = c.c_void_p()
    admission = None
    request = None
    active_plan = None
    try:
        t_create0 = time.perf_counter_ns()
        if variant == 'v0.8_resident':
            rc, session, err = h.create_session_v08(
                model, budget, kind=KIND_INT8, prefill_chunk=P)
            admission = {
                'mode': 'legacy_v08_resident',
                'policy': None,
                'admitted': 0,
                'chosen_hot_capacity': ctx,
                'selected_backend': BACKEND_RESIDENT,
                'reason': None,
            }
        elif variant == 'v0.9_fixed':
            rc, session, err = h.create_session_v09(
                model, budget, cold_path, prefill_chunk=P,
                hot_capacity=H_fixed, block_tokens=B, evict_tokens=E)
            admission = {
                'mode': 'legacy_v09_create',
                'policy': None,
                'admitted': 0,
                'requested_hot_capacity': H_fixed,
                'chosen_hot_capacity': H_fixed,
                'selected_backend': BACKEND_HOT_COLD,
                'reason': None,
            }
        elif variant in ('uaim_stage1_fixed', 'uaim_stage1_automatic'):
            policy = (POLICY_FIXED if variant == 'uaim_stage1_fixed'
                      else POLICY_AUTOMATIC)
            request = make_request(
                policy=policy, prefill_chunk=P, block_tokens=B,
                evict_tokens=E, context_capacity=ctx,
                model_path_bytes=path_bytes,
                hot_capacity=(H_fixed if policy == POLICY_FIXED else 0),
                reserve_bytes=args.reserve_bytes,
                cold_path=os.fsencode(str(cold_path)))
            rc_p, plan = h.plan(budget, request)
            admission = struct_dict(plan)
            admission['plan_rc'] = rc_p
            admission['selected_backend'] = BACKEND_HOT_COLD
            if rc_p != MMX_OK:
                rec['error'] = f'plan rc={rc_p}'
                rec['admission'] = admission
                rc = rc_p
                session = c.c_void_p()
            else:
                rc_adm, session, err = h.create_admitted(
                    model, budget, request, plan)
                admission['create_rc'] = rc_adm
                rc = rc_adm
                if rc == MMX_OK:
                    admission['admitted'] = plan.admitted
                    admission['chosen_hot_capacity'] = (
                        plan.chosen_hot_capacity)
                    admission['policy'] = plan.policy
        elif variant == 'uaim_stage2_auto':
            request = make_request_v10(
                backend=BACKEND_AUTO, preference=PREF_AUTO,
                prefill_chunk=P, block_tokens=B, evict_tokens=E,
                context_capacity=ctx, model_path_bytes=path_bytes,
                hot_capacity=0, cold_max_blocks=0,
                reserve_bytes=args.reserve_bytes,
                cold_path=os.fsencode(str(cold_path)))
            rc_p, plan = h.plan_v10(budget, request)
            admission = struct_dict(plan)
            admission['plan_rc'] = rc_p
            if rc_p != MMX_OK:
                rec['error'] = f'plan_v10 rc={rc_p}'
                rec['admission'] = admission
                rc = rc_p
                session = c.c_void_p()
            else:
                active_plan = plan
                rc_adm, session, err = h.create_v10(
                    model, budget, request, plan)
                admission['create_rc'] = rc_adm
                rc = rc_adm
                if rc == MMX_OK:
                    admission['admitted'] = plan.admitted
                    admission['chosen_hot_capacity'] = (
                        plan.selected_hot_capacity)
                    admission['selected_backend'] = plan.selected_backend
                    admission['reason'] = plan.reason
        else:
            raise ValueError(variant)
        create_ns = time.perf_counter_ns() - t_create0
        rec['create_ns'] = create_ns
        rec['admission'] = admission
        after_create_st = h.budget_stats(budget)
        rec['budget_after_create'] = budget_stats_dict(after_create_st)
        rec['memory_after_create'] = b9.memory_snapshot('after_create')
        if rc != MMX_OK or not session:
            rec['error'] = f'create rc={rc} err={err}'
            return rec

        # Resource / provider inspection at creation.
        if variant == 'uaim_stage2_auto':
            rc_i, snap = h.resource_v10(session)
            if rc_i != MMX_OK:
                raise RuntimeError(f'resource_v10 rc={rc_i}')
            rec['resource_snapshot_after_create'] = struct_dict(snap)
            rc_pi, prov = h.provider_v10(session)
            if rc_pi == MMX_OK:
                rec['provider_after_create'] = struct_dict(prov)
        elif variant in ('uaim_stage1_fixed', 'uaim_stage1_automatic'):
            rc_i, snap = h.resource_inspect(session)
            if rc_i != MMX_OK:
                raise RuntimeError(f'resource_inspect rc={rc_i}')
            rec['resource_snapshot_after_create'] = struct_dict(snap)
            rc_pi, prov = h.provider_inspect(session)
            if rc_pi == MMX_OK:
                rec['provider_after_create'] = struct_dict(prov)
        elif variant == 'v0.9_fixed':
            rc_i, vi = h.info_v09(session)
            if rc_i != MMX_OK:
                raise RuntimeError(f'info_v09 rc={rc_i}')
            rec['v09_after_create'] = struct_dict(vi)
        else:
            rc_i, ki = h.inspect_v08(session)
            if rc_i != MMX_OK:
                raise RuntimeError(f'inspect_v08 rc={rc_i}')
            rec['v08_after_create'] = struct_dict(ki)

        # Predicted vs actual create/peak reconciliation.
        actual_create_total = after_create_st.total_current - base_total
        actual_create_cats = [after_create_st.current[i] - base_cur[i]
                              for i in range(NCAT)]
        rec['predicted_vs_actual'] = {
            'source': expected['source'],
            'predicted_create_total': expected['create_total'],
            'predicted_create_by_category': expected['create_by_category'],
            'predicted_peak_total': expected['peak_total'],
            'predicted_peak_by_category': expected['peak_by_category'],
            'required_evaluation_reserve_total':
                expected.get('reserve_total'),
            'required_evaluation_reserve_by_category':
                expected.get('reserve_by_category'),
            'requested_reserve_bytes': args.reserve_bytes,
            'actual_create_total_delta': actual_create_total,
            'actual_create_by_category_delta': actual_create_cats,
            'create_total_matches': actual_create_total ==
                expected['create_total'],
            'create_categories_match':
                actual_create_cats == expected['create_by_category'],
        }

        rec['cold_file_after_create_bytes'] = (
            cold_path.stat().st_size if cold_path.exists() else 0)

        # Phase 1: prefill tokens[0:split].
        mem_p1_before = b9.memory_snapshot('phase1_before')
        io_p1_before = b9.track_io_before()
        t_p1 = time.perf_counter_ns()
        rc1, _, st1 = h.eval(session, tokens[:split], with_logits=False)
        wall_p1 = time.perf_counter_ns() - t_p1
        io_p1 = b9.io_delta(io_p1_before)
        mem_p1_after = b9.memory_snapshot('phase1_after')
        rec['phase1'] = {
            'wall_ns': wall_p1,
            'tokens': split,
            'tokens_per_s': (split * 1e9 / wall_p1) if wall_p1 else 0,
            'eval_error': st1.error,
            'eval_stats': struct_dict(st1),
            'proc_io_delta': io_p1,
            'memory_before': mem_p1_before,
            'memory_after': mem_p1_after,
        }
        if rc1 != MMX_OK:
            rec['error'] = f'phase1 eval rc={rc1} err={st1.error}'
            return rec
        rec['kv_telemetry_after_phase1'] = cold_kv_info(variant, h, session)
        rec['budget_after_phase1'] = budget_stats_dict(
            h.budget_stats(budget))
        rec['cold_file_after_phase1_bytes'] = (
            cold_path.stat().st_size if cold_path.exists() else 0)

        conditioned = False
        if condition == 'best_effort_cold' and cold_path.exists():
            b9.best_effort_cold(cold_path)
            conditioned = True
        rec['phase2_cache_conditioned'] = conditioned
        rec['memory_before_phase2'] = b9.memory_snapshot('phase2_before')
        before_p2 = rec['kv_telemetry_after_phase1']

        # Phase 2: continuation tokens with final logits.
        io_p2_before = b9.track_io_before()
        t_p2 = time.perf_counter_ns()
        rc2, logits, st2 = h.eval(session, tokens[split:],
                                  with_logits=True)
        wall_p2 = time.perf_counter_ns() - t_p2
        io_p2 = b9.io_delta(io_p2_before)
        mem_p2_after = b9.memory_snapshot('phase2_after')
        rec['phase2'] = {
            'wall_ns': wall_p2,
            'tokens': ctx - split,
            'tokens_per_s': ((ctx - split) * 1e9 / wall_p2)
                            if wall_p2 else 0,
            'eval_error': st2.error,
            'eval_stats': struct_dict(st2),
            'proc_io_delta': io_p2,
            'memory_after': mem_p2_after,
        }
        if rc2 != MMX_OK:
            rec['error'] = f'phase2 eval rc={rc2} err={st2.error}'
            return rec

        after_p2 = cold_kv_info(variant, h, session)
        rec['kv_telemetry_after_phase2'] = after_p2
        rec['phase2_kv_delta'] = delta_fields(
            after_p2, before_p2, EVAL_DELTA_FIELDS)
        rec['phase2_delta_fields'] = list(EVAL_DELTA_FIELDS)

        eval_wall = wall_p1 + wall_p2
        rec['eval_wall_ns'] = eval_wall
        rec['eval_tokens_per_s'] = (ctx * 1e9 / eval_wall) if eval_wall else 0
        after_eval_st = h.budget_stats(budget)
        rec['budget_after_eval'] = budget_stats_dict(after_eval_st)
        rec['cold_file_after_eval_bytes'] = (
            cold_path.stat().st_size if cold_path.exists() else 0)
        rec['cold_file_final_bytes'] = rec['cold_file_after_eval_bytes']

        # Peak reconciliation against predicted peak (categories relative to
        # the post-open_model baseline).
        actual_peak_total = after_eval_st.total_peak - base_total
        actual_peak_cats = [after_eval_st.peak[i] - base_cur[i]
                            for i in range(NCAT)]
        pva = rec['predicted_vs_actual']
        pva['actual_peak_total_delta'] = actual_peak_total
        pva['actual_peak_by_category_delta'] = actual_peak_cats
        if expected['peak_total'] is not None:
            pva['peak_within_prediction_total'] = (
                actual_peak_total <= expected['peak_total'])
            pva['peak_within_prediction_by_category'] = all(
                actual_peak_cats[i] <= expected['peak_by_category'][i]
                for i in range(NCAT))
        pva['budget_rejections'] = after_eval_st.rejected_reservations
        pva['budget_remaining_after_peak_bytes'] = (
            total_budget - after_eval_st.total_peak)
        pva['budget_remaining_after_total_peak_bytes'] = (
            total_budget - after_eval_st.total_peak)
        # For Stage 2 AUTO the budget is sized as baseline + predicted peak
        # + requested reserve, so this is the true headroom above the reserve.
        # Other variants sized budgets from create + reserve; not comparable.
        if variant == 'uaim_stage2_auto':
            pva['reserve_remaining_after_peak_bytes'] = (
                total_budget - after_eval_st.total_peak - args.reserve_bytes)
        else:
            pva['reserve_remaining_after_peak_bytes'] = None

        if variant == 'uaim_stage2_auto':
            rc_i, snap = h.resource_v10(session)
            if rc_i == MMX_OK:
                rec['resource_snapshot_after_eval'] = struct_dict(snap)
            rc_pi, prov = h.provider_v10(session)
            if rc_pi == MMX_OK:
                rec['provider_after_eval'] = struct_dict(prov)
        elif variant in ('uaim_stage1_fixed', 'uaim_stage1_automatic'):
            rc_i, snap = h.resource_inspect(session)
            if rc_i == MMX_OK:
                rec['resource_snapshot_after_eval'] = struct_dict(snap)
            rc_pi, prov = h.provider_inspect(session)
            if rc_pi == MMX_OK:
                rec['provider_after_eval'] = struct_dict(prov)
        elif variant == 'v0.9_fixed':
            rc_i, vi = h.info_v09(session)
            if rc_i == MMX_OK:
                rec['v09_after_eval'] = struct_dict(vi)
        else:
            rc_i, ki = h.inspect_v08(session)
            if rc_i == MMX_OK:
                rec['v08_after_eval'] = struct_dict(ki)

        lsum = logits_summary(logits)
        if ref_logits is not None:
            lsum['vs_resident'] = logits_metrics(logits, ref_logits)
        rec['logits'] = lsum
        rec['_logits'] = logits
    finally:
        if session:
            h.destroy_session(session)
        rec['budget_after_destroy'] = budget_stats_dict(
            h.budget_stats(budget))
        h.close_model(model)
        rec['budget_after_model_close'] = budget_stats_dict(
            h.budget_stats(budget))
        rec['memory_after_destroy'] = b9.memory_snapshot('after_destroy')
        h.budget_destroy(budget)
        if cold_path.exists():
            cold_path.unlink()
        rec['cold_file_removed'] = not cold_path.exists()
    return rec


def expected_from_plan(source, plan):
    """Build expected create/peak dict from a v10 AdmissionDecision."""
    return {
        'source': source,
        'create_total': plan.predicted_create_total_bytes,
        'create_by_category': list(plan.predicted_create_by_category),
        'peak_total': plan.predicted_peak_total_bytes,
        'peak_by_category': list(plan.predicted_peak_by_category),
        'reserve_total': plan.required_evaluation_reserve_bytes,
        'reserve_by_category': list(
            plan.required_evaluation_reserve_by_category),
    }


def expected_from_stage1(source, plan):
    return {
        'source': source,
        'create_total': plan.footprint_total,
        'create_by_category': list(plan.footprint_by_category),
        'peak_total': None,
        'peak_by_category': None,
        'reserve_total': None,
        'reserve_by_category': None,
    }


def e2e_tier(h, args, result):
    ctxs = [int(x) for x in args.contexts.split(',') if x.strip()]
    max_ctx = max(ctxs)
    work_dir = Path(args.work_dir)
    if not work_dir.is_dir():
        raise SystemExit(f'work dir missing: {work_dir}')
    if not Path(args.model).exists():
        raise SystemExit(f'model missing: {args.model}')
    if not Path(args.helper).exists():
        raise SystemExit(f'helper missing: {args.helper}')
    path_bytes = len(os.fsencode(args.model)) + 1
    baseline_meta, baseline_cats = probe_model_baseline(h, args, max_ctx)
    tmp_root = Path(tempfile.mkdtemp(prefix='mmx-v10-stage2-bench-',
                                     dir=str(work_dir)))
    e2e = {
        'model_meta_baseline_bytes': baseline_meta,
        'model_meta_baseline_by_category': baseline_cats,
        'model_path_bytes': path_bytes,
        'requested_contexts': ctxs,
        'variants': VARIANTS,
        'stage2_auto_budget': {
            'category_limits': [64 << 20] * NCAT,
            'kv_limit': STAGE2_KV_LIMIT,
            'note': ('Stage 2 AUTO budget total = baseline + H=H '
                     'predicted peak + reserve; CAT_KV limit blocks the '
                     'resident backend so AUTO selects hot/cold fallback '
                     'with explicit reason code.'),
        },
        'conditions': {
            'warm': 'phase 2 runs directly after phase 1 prefill; cold file '
                    'pages left as the OS left them',
            'best_effort_cold': 'fsync + posix_fadvise(DONTNEED) on the cold '
                                'file before phase 2; advisory, file-local, '
                                'shared host cache/HDD state not isolated',
        },
        'note': ('Real-model session end-to-end on identical deterministic '
                 'token sequences split into prefill and continuation phases. '
                 'Only completed runs are recorded. RSS/VmHWM are process-'
                 'wide measurements, not per-session claims; no lower total '
                 'RAM claim is made from KV-only reductions.'),
        'results': {},
    }
    try:
        for ctx in ctxs:
            print(f'[stage2-e2e] ctx={ctx} planning', flush=True)
            planning, auto_d, res_d, hc_d = planning_table(
                h, ctx, path_bytes, args)
            # Budgets per variant.
            cold_limits = [64 << 20] * 9
            # Stage 1 planning rule (matches Stage 1 benchmark sizing).
            v_fix_req = make_request(
                policy=POLICY_FIXED, prefill_chunk=PMAX,
                block_tokens=args.B, evict_tokens=args.E,
                context_capacity=ctx, model_path_bytes=path_bytes,
                hot_capacity=args.H, reserve_bytes=args.reserve_bytes,
                cold_path=b'/tmp/uaim-stage1-plan-dummy.mmxcold')
            rc_vf, vf_plan = h.plan_with_view(
                _stage1_view(1 << 44), v_fix_req)
            if rc_vf != MMX_OK:
                raise SystemExit(f'stage1 fixed plan rc={rc_vf} ctx={ctx}')
            cold_total = (baseline_meta + vf_plan.footprint_total +
                          args.reserve_bytes)
            # Verify Stage 1 automatic picks fixed H at this budget.
            v_auto_req = make_request(
                policy=POLICY_AUTOMATIC, prefill_chunk=PMAX,
                block_tokens=args.B, evict_tokens=args.E,
                context_capacity=ctx, model_path_bytes=path_bytes,
                hot_capacity=0, reserve_bytes=args.reserve_bytes,
                cold_path=b'/tmp/uaim-stage1-plan-dummy.mmxcold')
            rc_va, va_plan = h.plan_with_view(
                _stage1_view(cold_total - baseline_meta), v_auto_req)
            if rc_va != MMX_OK:
                raise SystemExit(f'stage1 auto plan rc={rc_va} ctx={ctx}')
            # Stage 2 auto budget: baseline + H predicted peak + reserve.
            stage2_total = (baseline_meta + hc_d.predicted_peak_total_bytes +
                            args.reserve_bytes)
            stage2_limits = [64 << 20] * 9
            stage2_limits[CAT_KV] = STAGE2_KV_LIMIT
            # Verify pure Stage 2 auto planning under the live-shaped budget
            # selects hot/cold fallback H=args.H.
            rc_s2check, s2check = h.plan_v10_with_view(
                pure_view_v10(total_limit=stage2_total,
                              total_current=baseline_meta,
                              limits=stage2_limits),
                make_v10_req(BACKEND_AUTO, PREF_AUTO, ctx, path_bytes,
                             b'/tmp/uaim-stage2-check.mmxcold',
                             B=args.B, E=args.E,
                             reserve=args.reserve_bytes))
            if rc_s2check != MMX_OK or \
                    s2check.selected_backend != BACKEND_HOT_COLD or \
                    s2check.reason != REASON_AUTOMATIC_HOT_COLD_FALLBACK or \
                    s2check.selected_hot_capacity != args.H:
                raise SystemExit(
                    f'stage2 auto selection check failed ctx={ctx}: '
                    f'rc={rc_s2check} backend={s2check.selected_backend} '
                    f'reason={s2check.reason} H={s2check.selected_hot_capacity}')

            ctx_entry = {
                'context_tokens': ctx,
                'planning': planning,
                'budgets': {
                    'cold_total_limit': cold_total,
                    'cold_category_limits': cold_limits,
                    'stage2_total_limit': stage2_total,
                    'stage2_category_limits': stage2_limits,
                    'v08_resident_total_limit': 1 << 30,
                    'v08_resident_category_limits': [256 << 20] * 9,
                    'stage1_fixed_footprint_total':
                        vf_plan.footprint_total,
                    'stage1_fixed_footprint_by_category':
                        list(vf_plan.footprint_by_category),
                    'stage1_auto_pure_choice_H':
                        va_plan.chosen_hot_capacity,
                    'stage1_auto_pure_candidates':
                        va_plan.candidates_checked,
                    'stage2_auto_pure_check': {
                        'selected_backend': s2check.selected_backend,
                        'reason': s2check.reason,
                        'selected_hot_capacity':
                            s2check.selected_hot_capacity,
                        'predicted_create_total':
                            s2check.predicted_create_total_bytes,
                        'predicted_peak_total':
                            s2check.predicted_peak_total_bytes,
                    },
                },
                'runs': [],
                'by_variant': {},
                'by_condition': {},
            }

            def expected_for(variant):
                if variant == 'v0.8_resident':
                    return expected_from_plan(
                        'v10_pure_explicit_resident', res_d)
                if variant == 'v0.9_fixed':
                    return expected_from_plan(
                        'v10_pure_explicit_hot_cold_fixed_H', hc_d)
                if variant == 'uaim_stage1_fixed':
                    return expected_from_stage1(
                        'v09_planner_fixed_H', vf_plan)
                if variant == 'uaim_stage1_automatic':
                    return expected_from_stage1(
                        'v09_planner_automatic_budget', va_plan)
                if variant == 'uaim_stage2_auto':
                    return expected_from_plan(
                        'v10_live_plan_AUTO_category_fallback', s2check)
                raise ValueError(variant)

            schedule = ([('warm', i) for i in range(args.warm_runs)] +
                        [('best_effort_cold', i)
                         for i in range(args.cold_runs)])
            ref_logits = None
            global_pass = 0
            for cond, ci in schedule:
                order = (VARIANTS if (global_pass % 2 == 0)
                         else list(reversed(VARIANTS)))
                for variant in order:
                    print(f'[stage2-e2e] ctx={ctx} cond={cond} '
                          f'pass={ci} variant={variant}', flush=True)
                    exp = expected_for(variant)
                    # For stage2_auto use the exact live plan expected values:
                    # create the request/plan inside run_variant; s2check is
                    # deterministic and identical for the same snapshot.
                    t0 = time.perf_counter_ns()
                    rec = run_variant(
                        h, args, ctx, variant, cond, ci, exp,
                        cold_total, cold_limits, stage2_total,
                        stage2_limits, path_bytes, baseline_meta,
                        tmp_root, ref_logits)
                    rec['run_order_index'] = global_pass
                    rec['run_wall_ns'] = time.perf_counter_ns() - t0
                    if variant == 'v0.8_resident' and \
                            ref_logits is None and '_logits' in rec:
                        ref_logits = rec['_logits']
                    ctx_entry['runs'].append(rec)
                    print(
                        f'[stage2-e2e]   rc='
                        f'{"error" if "error" in rec else "ok"} '
                        f'eval={rec.get("eval_wall_ns", 0)/1e6:.1f}ms '
                        f'{rec.get("eval_tokens_per_s", 0):.2f} tok/s '
                        f'cold_file={rec.get("cold_file_final_bytes", 0)}B',
                        flush=True)
                    global_pass += 1

            # Per-variant summary with repeats.
            for rec in ctx_entry['runs']:
                logits = rec.pop('_logits', None)
                key = f'{rec["condition"]}'
                entry = {
                    'pass_index': rec['pass_index'],
                    'run_order_index': rec.get('run_order_index'),
                    'ok': 'error' not in rec,
                    'error': rec.get('error'),
                    'eval_wall_ns': rec.get('eval_wall_ns'),
                    'eval_tokens_per_s': rec.get('eval_tokens_per_s'),
                    'phase1_wall_ns': rec.get('phase1', {}).get('wall_ns'),
                    'phase2_wall_ns': rec.get('phase2', {}).get('wall_ns'),
                    'phase2_kv_delta': rec.get('phase2_kv_delta'),
                    'selected_backend':
                        rec.get('admission', {}).get('selected_backend'),
                    'reason': rec.get('admission', {}).get('reason'),
                    'chosen_hot_capacity':
                        rec.get('admission', {}).get('chosen_hot_capacity'),
                    'phase2_cache_conditioned':
                        rec.get('phase2_cache_conditioned'),
                    'cold_file_final_bytes':
                        rec.get('cold_file_final_bytes'),
                    'cold_file_after_phase1_bytes':
                        rec.get('cold_file_after_phase1_bytes'),
                    'logits_vs_resident':
                        rec.get('logits', {}).get('vs_resident'),
                    'predicted_vs_actual': rec.get('predicted_vs_actual'),
                    'proc_vm_rss_kb_after':
                        rec.get('memory_after_create', {}).get(
                            'proc_vm_rss_kb'),
                    'proc_vm_hwm_kb_after':
                        rec.get('memory_after_destroy', {}).get(
                            'proc_vm_hwm_kb'),
                }
                ctx_entry['by_variant'].setdefault(
                    rec['variant'], {}).setdefault(key, []).append(entry)
                ctx_entry['by_condition'].setdefault(key, []).append({
                    'variant': rec['variant'],
                    'pass_index': rec['pass_index'],
                    'run_order_index': rec.get('run_order_index'),
                    'ok': 'error' not in rec,
                    'eval_tokens_per_s': rec.get('eval_tokens_per_s'),
                })
                if logits is not None:
                    rec['logits']['sample_32'] = [
                        float(logits[i])
                        for i in range(0, VOCAB, max(1, VOCAB // 32))]

            # Repeats summary: medians/ranges of eval and tokens/s per
            # variant+condition.
            summaries = {}
            for variant in VARIANTS:
                vsum = {}
                for cond in ('warm', 'best_effort_cold'):
                    entries = ctx_entry['by_variant'].get(
                        variant, {}).get(cond, [])
                    ok = [e for e in entries if e['ok']]
                    vsum[cond] = {
                        'runs': len(entries),
                        'ok_runs': len(ok),
                        'eval_wall_ns': stats_summary(
                            [e['eval_wall_ns'] for e in ok]),
                        'eval_tokens_per_s': stats_summary(
                            [e['eval_tokens_per_s'] for e in ok]),
                        'phase1_wall_ns': stats_summary(
                            [e['phase1_wall_ns'] for e in ok]),
                        'phase2_wall_ns': stats_summary(
                            [e['phase2_wall_ns'] for e in ok]),
                        'cold_file_final_bytes': stats_summary(
                            [e['cold_file_final_bytes'] for e in ok]),
                    }
                summaries[variant] = vsum
            ctx_entry['summary'] = summaries
            e2e['results'][f'ctx{ctx}'] = ctx_entry
        e2e['memory_snapshots'] = {
            'start': b9.memory_snapshot('e2e_start'),
            'end': b9.memory_snapshot('e2e_end'),
        }
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
        e2e['tmp_root_removed'] = not tmp_root.exists()
    result['e2e'] = e2e


def _stage1_view(total_limit):
    from v10_uaim_common import make_budget_view
    return make_budget_view(
        total_limit=total_limit, total_current=0,
        limits=[1 << 46] * 9, currents=[0] * 9)


def synthetic_tier(h, args, result):
    work_dir = Path(args.work_dir)
    if not work_dir.is_dir():
        raise SystemExit(f'work dir missing: {work_dir}')
    if not Path(args.helper).exists():
        raise SystemExit(f'helper missing: {args.helper}')
    ctxs = [int(x) for x in args.synthetic_contexts.split(',') if x.strip()]
    path_bytes = len(os.fsencode(args.model)) + 1
    shim = b9.InternalShim(args.helper)
    h._shim = shim
    h.fault_set(None)
    # Reuse the Stage 2B2 Tier A coordinator benchmark full valid matrix.
    sargs = argparse.Namespace(
        work_dir=args.work_dir, contexts=ctxs, runs=args.synthetic_runs,
        helper=args.helper, lib=args.lib, model=args.model)
    b9.tier_a(h, shim, sargs, result)
    ta = result['tier_a']
    ta['stage2_selection'] = {}
    cold = b'/tmp/uaim-stage2-synth-plan.mmxcold'
    huge = [1 << 46] * NCAT
    for ctx in ctxs:
        # Planner decision table per context.
        decisions = {}

        def run(name, backend, pref, hot, limits, total=1 << 46,
                reserve=None):
            req = make_v10_req(backend, pref, ctx, path_bytes, cold,
                               hot_capacity=hot, B=args.B, E=args.E,
                               reserve=(args.reserve_bytes if reserve is None
                                        else reserve))
            rc, d = h.plan_v10_with_view(
                pure_view_v10(total_limit=total, limits=limits), req)
            decisions[name] = plan_dict(rc, d)
            return rc, d

        run('auto_unbounded', BACKEND_AUTO, PREF_AUTO, 0, huge)
        run('latency_first', BACKEND_AUTO, PREF_LATENCY, 0, huge)
        run('memory_first', BACKEND_AUTO, PREF_MEMORY, 0, huge)
        kv300 = list(huge)
        kv300[CAT_KV] = 300000
        run('auto_cat_kv_300k', BACKEND_AUTO, PREF_AUTO, 0, kv300)
        kvno = list(huge)
        kvno[CAT_KV] = 100000
        run('auto_cat_kv_100k_reject', BACKEND_AUTO, PREF_AUTO, 0, kvno)
        # Tight total = hot/cold minimum-H peak.
        rc_m, dmin = h.plan_v10_with_view(
            pure_view_v10(limits=huge),
            make_v10_req(BACKEND_HOT_COLD, PREF_AUTO, ctx, path_bytes, cold,
                         hot_capacity=args.E + PMAX, B=args.B, E=args.E,
                         reserve=args.reserve_bytes))
        if rc_m == MMX_OK:
            run('auto_tight_minH_peak', BACKEND_AUTO, PREF_AUTO, 0, huge,
                total=dmin.predicted_peak_total_bytes, reserve=0)
            run('latency_first_tight_minH_peak', BACKEND_AUTO, PREF_LATENCY,
                0, huge, total=dmin.predicted_peak_total_bytes, reserve=0)
        decisions['hot_cold_minH_plan'] = plan_dict(rc_m, dmin)

        cfg_plans = {}
        # Tier A creates every coordinator session with capacity=max(contexts)
        # (4096 for the full matrix), then evaluates at context_tokens=ctx.
        # The planner's H <= context_capacity constraint must use that same
        # capacity, not the evaluated token count.
        matrix_capacity = max(ctxs)
        for (B, E, H) in b9.VALID_MATRIX:
            key = f'B{B}_E{E}_H{H}_ctx{ctx}'
            req = make_v10_req(BACKEND_HOT_COLD, PREF_AUTO, matrix_capacity,
                               path_bytes, cold, hot_capacity=H, B=B, E=E,
                               reserve=args.reserve_bytes)
            rc, d = h.plan_v10_with_view(pure_view_v10(limits=huge), req)
            cfg_plans[key] = plan_dict(rc, d)
            entry = ta['results'].get(key)
            if entry is not None:
                entry['stage2_plan'] = cfg_plans[key]
        ta['stage2_selection'][f'ctx{ctx}'] = {
            'decisions': decisions,
            'matrix_config_plans': cfg_plans,
        }
    result['tier_a'] = ta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', default=str(ROOT / 'build-v09/libmmx-tensor.so'))
    ap.add_argument('--helper',
                    default=str(ROOT / 'build-v09/libmmx-test-v09.so'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--tier', choices=('e2e', 'synthetic', 'all'),
                    default='all')
    ap.add_argument('--work-dir', default='/tmp/opencode')
    ap.add_argument('--model', default='/home/aakaa/opt/local-2b/models/'
                    'Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf')
    ap.add_argument('--contexts', default='64,128',
                    help='full-model e2e contexts')
    ap.add_argument('--synthetic-contexts',
                    default='64,128,512,1024,2048,4096')
    ap.add_argument('--B', type=int, default=16)
    ap.add_argument('--E', type=int, default=16)
    ap.add_argument('--H', type=int, default=48)
    ap.add_argument('--reserve-bytes', type=int, default=32 << 20)
    ap.add_argument('--warm-runs', type=int, default=2)
    ap.add_argument('--cold-runs', type=int, default=1)
    ap.add_argument('--synthetic-runs', type=int, default=5)
    args = ap.parse_args()

    lib = Path(args.lib)
    build = lib.resolve().parent
    oracles = [build / n for n in (
        'libmmx-oracle-recurrent-v05.so',
        'libmmx-oracle-attention-v05.so',
        'libmmx-oracle-v06.so')]
    if not lib.exists():
        raise SystemExit(f'lib missing: {lib}')
    h = Stage2Harness(str(lib), *[str(p) for p in oracles])
    h.fault_set(None)
    work_dir = Path(args.work_dir)
    result = {
        'stage': 'v10-uaim-stage2',
        'library': str(lib),
        'helper': str(args.helper),
        'model_path': args.model,
        'python': platform.python_version(),
        'platform': platform.platform(),
        'cpu_count': os.cpu_count(),
        'invocation': sys.argv,
        'work_dir': str(work_dir),
        'backing': b9.mount_info(work_dir),
        'host_pressure_memory': (
            Path('/proc/pressure/memory').read_text().strip()
            if Path('/proc/pressure/memory').exists() else None),
        'snapshots': {'start': b9.memory_snapshot('start')},
    }
    try:
        if args.tier in ('e2e', 'all'):
            e2e_tier(h, args, result)
        if args.tier in ('synthetic', 'all'):
            synthetic_tier(h, args, result)
        result['snapshots']['end'] = b9.memory_snapshot('end')
    finally:
        h.fault_set(None)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
