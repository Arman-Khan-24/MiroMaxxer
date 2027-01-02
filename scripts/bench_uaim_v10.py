#!/usr/bin/env python3
"""MicroMaxxer v10 UAIM Stage 1 real-model benchmark (four session variants).

For each context (default 64) and identical deterministic token sequence:
  1. v0.8 resident INT8 KV session (full context in RAM),
  2. v0.9 fixed hot/cold session via legacy mmx_session_v09_create,
  3. UAIM fixed - planner fixed H, then mmx_session_v09_create_admitted,
  4. UAIM automatic - planner automatic against the same budget, then
     mmx_session_v09_create_admitted.

The cold/UAIM budget total is exactly one baseline model metadata hold plus
the fixed-H=48 session footprint, so automatic admission deterministically
selects the largest valid H that fits (verified H=48, same as fixed).
Every token sequence runs as two eval calls (prefill_tokens + rest) so the
cold-file pass can apply fsync + posix_fadvise(DONTNEED) between phases:
  - condition "warm": phase 2 runs with whatever page cache phase 1 left;
  - condition "best_effort_cold": phase 2 runs after dropping the cold
    file's clean page cache (best effort; shared host I/O remains).
Resident v0.8 is measured under the same two-phase token split and both
conditions for sequence parity (condition label still recorded; v0.8 has no
cold file).

All claimed metrics are measured per completed run. No synthetic-to-e2e
extrapolation; no whole-process RAM claims beyond the recorded RSS/VmHWM and
cgroup counters. Cold files live in a disposable subdirectory under
--work-dir and are removed at exit. Run via scripts/v06-safe-run.sh.
"""
import argparse
import ctypes as c
import hashlib
import json
import os
import platform
import shutil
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
from v10_uaim_common import (  # noqa: E402
    POLICY_AUTOMATIC, POLICY_FIXED, POLICY_NONE, UaimHarness,
    make_request,
)

PMAX = 16
U64 = (1 << 64) - 1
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


def budget_config(total, limits):
    return {
        'total_limit': total,
        'category_limit': list(limits),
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


def logits_metrics(logits, ref):
    return b9.metrics_vec(logits, ref)


def probe_model_baseline(h, args, max_ctx):
    """Return the MemoryBudget total_current after open_model metadata only."""
    budget = h.budget(total=1 << 30, limits=[256 << 20] * 9)
    rc, model, err = h.open_model(budget, path=args.model,
                                  capacity=max_ctx)
    if rc != MMX_OK:
        h.budget_destroy(budget)
        raise SystemExit(f'probe open_model rc={rc} err={err}')
    base = h.budget_stats(budget).total_current
    h.close_model(model)
    st = h.budget_stats(budget)
    if st.total_current != 0:
        raise SystemExit(f'probe budget leak {st.total_current}')
    h.budget_destroy(budget)
    return base


def plan_fixed_footprint(h, ctx, B, E, H, path_bytes):
    view = b9_make_view(1 << 44)
    req = make_request(
        policy=POLICY_FIXED, prefill_chunk=PMAX, block_tokens=B,
        evict_tokens=E, context_capacity=ctx,
        model_path_bytes=path_bytes, hot_capacity=H)
    return h.plan_with_view(view, req)


def b9_make_view(total):
    from v10_uaim_common import make_budget_view
    return make_budget_view(
        total_limit=total, total_current=0,
        limits=[1 << 44] * 9, currents=[0] * 9)


def cold_kv_info(variant, h, session):
    """Return provider-level KV telemetry dict for cold/UAIM/RES variants."""
    if variant == 'v0.9_fixed':
        rc, vi = h.info_v09(session)
        if rc != MMX_OK:
            raise RuntimeError(f'info_v09 rc={rc}')
        return struct_dict(vi)
    if variant in ('uaim_fixed', 'uaim_automatic'):
        rc, prov = h.provider_inspect(session)
        if rc != MMX_OK:
            raise RuntimeError(f'provider_inspect rc={rc}')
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
                cold_total, cold_limits, path_bytes, baseline_meta,
                tmp_root, ref_logits):
    tokens = [(100 + i * 37) % 20000 for i in range(ctx)]
    H_fixed = args.H
    B, E, P = args.B, args.E, PMAX
    if not (1 <= B <= 256 and E >= B and E % B == 0 and
            H_fixed >= E + P and H_fixed <= ctx):
        raise SystemExit(f'invalid benchmark geometry B={B} E={E} '
                         f'H={H_fixed} ctx={ctx}')
    # Prefill enough tokens to exceed H and force a demotion, leaving the
    # remainder for phase 2 cold attention. With H=48, B=16, ctx=64 this is
    # 56 + 8: phase 1 demotes one 16-token block to the cold store.
    split = min(ctx - 1, H_fixed + 8)
    if ctx - split > P:
        split = ctx - P

    if variant == 'v0.8_resident':
        total_budget = 1 << 30
        limits = [256 << 20] * 9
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
        'budget_config': budget_config(total_budget, limits),
        'memory_before_create': b9.memory_snapshot('before_create'),
    }
    rc, model, err = h.open_model(budget, path=args.model, capacity=ctx)
    rec['budget_after_open_model'] = budget_stats_dict(
        h.budget_stats(budget))
    if rc != MMX_OK:
        rec['error'] = f'open_model rc={rc} err={err}'
        h.budget_destroy(budget)
        return rec
    cold_path = tmp_root / f'{variant}-p{pass_index}-ctx{ctx}.mmxcold'
    if cold_path.exists():
        cold_path.unlink()
    session = c.c_void_p()
    admission = None
    request = None
    try:
        t_create0 = time.perf_counter_ns()
        if variant == 'v0.8_resident':
            rc, session, err = h.create_session_v08(
                model, budget, kind=KIND_INT8, prefill_chunk=P)
            admission = {
                'mode': 'legacy_v08_resident',
                'policy': POLICY_NONE,
                'admitted': 0,
                'chosen_hot_capacity': ctx,
            }
        elif variant == 'v0.9_fixed':
            rc, session, err = h.create_session_v09(
                model, budget, cold_path, prefill_chunk=P,
                hot_capacity=H_fixed, block_tokens=B, evict_tokens=E)
            admission = {
                'mode': 'legacy_v09_create',
                'policy': POLICY_NONE,
                'admitted': 0,
                'requested_hot_capacity': H_fixed,
                'chosen_hot_capacity': H_fixed,
            }
        else:
            policy = (POLICY_FIXED if variant == 'uaim_fixed'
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
            if rc_p != MMX_OK:
                rec['error'] = f'plan rc={rc_p}'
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
        create_ns = time.perf_counter_ns() - t_create0
        rec['create_ns'] = create_ns
        rec['admission'] = admission
        rec['budget_after_create'] = budget_stats_dict(
            h.budget_stats(budget))
        rec['memory_after_create'] = b9.memory_snapshot('after_create')
        if rc != MMX_OK or not session:
            rec['error'] = f'create rc={rc} err={err}'
            return rec

        # UAIM resource inspection at creation.
        if variant in ('uaim_fixed', 'uaim_automatic'):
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

        rec['cold_file_after_create_bytes'] = (
            cold_path.stat().st_size if cold_path.exists() else 0)

        # Phase 1: prefill tokens[0:split] (no logits needed).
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
            'proc_io_delta': io_p1,
            'memory_before': mem_p1_before,
            'memory_after': mem_p1_after,
        }
        if rc1 != MMX_OK:
            rec['error'] = f'phase1 eval rc={rc1} err={st1.error}'
            return rec

        rec['kv_telemetry_after_phase1'] = cold_kv_info(
            variant, h, session)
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

        # Phase 2: remaining tokens, with final logits.
        io_p2_before = b9.track_io_before()
        t_p2 = time.perf_counter_ns()
        rc2, logits, st2 = h.eval(session, tokens[split:], with_logits=True)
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
        rec['budget_after_eval'] = budget_stats_dict(
            h.budget_stats(budget))
        rec['cold_file_after_eval_bytes'] = (
            cold_path.stat().st_size if cold_path.exists() else 0)
        rec['cold_file_final_bytes'] = (
            cold_path.stat().st_size if cold_path.exists() else 0)

        if variant in ('uaim_fixed', 'uaim_automatic'):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', default=str(ROOT / 'build-v09/libmmx-tensor.so'))
    ap.add_argument('--helper',
                    default=str(ROOT / 'build-v09/libmmx-test-v09.so'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--work-dir', default='/tmp/opencode')
    ap.add_argument('--contexts', default='64')
    ap.add_argument('--B', type=int, default=16)
    ap.add_argument('--E', type=int, default=16)
    ap.add_argument('--H', type=int, default=48)
    ap.add_argument('--reserve-bytes', type=int, default=32 << 20,
                    help='budget headroom reserved from admission so eval '
                         'scratch (shadow recurrent state, hidden/logits) fits; '
                         'planner subtracts it, budget has it available')
    ap.add_argument('--warm-runs', type=int, default=2)
    ap.add_argument('--cold-runs', type=int, default=1)
    ap.add_argument('--model', default='/home/aakaa/opt/local-2b/models/'
                    'Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf')
    args = ap.parse_args()
    work_dir = Path(args.work_dir)
    if not work_dir.is_dir():
        raise SystemExit(f'work dir missing: {work_dir}')
    if not Path(args.model).exists():
        raise SystemExit(f'model missing: {args.model}')
    lib = Path(args.lib)
    build = lib.resolve().parent
    oracles = [build / n for n in (
        'libmmx-oracle-recurrent-v05.so',
        'libmmx-oracle-attention-v05.so',
        'libmmx-oracle-v06.so')]
    h = UaimHarness(str(lib), *[str(p) for p in oracles])
    h.fault_set(None)
    ctxs = [int(x) for x in args.contexts.split(',') if x.strip()]
    max_ctx = max(ctxs)
    path_bytes = len(os.fsencode(args.model)) + 1
    baseline_meta = probe_model_baseline(h, args, max_ctx)

    tmp_root = Path(tempfile.mkdtemp(prefix='mmx-v10-uaim-bench-',
                                     dir=str(work_dir)))
    result = {
        'stage': 'v10-uaim-stage1',
        'library': str(lib),
        'helper': str(args.helper),
        'model_path': args.model,
        'model_path_bytes': path_bytes,
        'python': platform.python_version(),
        'platform': platform.platform(),
        'cpu_count': os.cpu_count(),
        'invocation': sys.argv,
        'work_dir': str(work_dir),
        'backing': b9.mount_info(tmp_root),
        'host_pressure_memory': (
            Path('/proc/pressure/memory').read_text().strip()
            if Path('/proc/pressure/memory').exists() else None),
        'model_meta_baseline_bytes': baseline_meta,
        'conditions': {
            'warm': 'phase 2 runs directly after phase 1 prefill; cold file '
                    'pages left as the OS left them',
            'best_effort_cold': 'fsync + posix_fadvise(DONTNEED) on the cold '
                                'file before phase 2; best effort only, shared '
                                'host cache/HDD state is not isolated',
        },
        'note': ('Real-model session e2e for four variants on identical '
                 'deterministic token sequences split into prefill and '
                 'continuation phases. Only completed runs are recorded. '
                 'Resident v0.8 has no cold file; both conditions still run '
                 'it for sequence parity. RSS/VmHWM are process-wide '
                 'measurements, not per-session claims.'),
        'snapshots': {'start': b9.memory_snapshot('start')},
        'results': {},
    }
    variants = ['v0.8_resident', 'v0.9_fixed', 'uaim_fixed',
                'uaim_automatic']
    try:
        for ctx in ctxs:
            ctx_entry = {'context_tokens': ctx, 'runs': [], 'by_variant': {},
                         'by_condition': {}}
            rc, d_fixed = plan_fixed_footprint(
                h, ctx, args.B, args.E, args.H, path_bytes)
            if rc != MMX_OK or d_fixed.admitted != 1:
                raise SystemExit(f'plan fixed H={args.H} ctx={ctx} rc={rc}')
            # Prove the automatic policy picks the same H on a pure view
            # sized to exactly the fixed-H footprint.
            from v10_uaim_common import (make_budget_view,
                                         POLICY_AUTOMATIC as PA)
            view = make_budget_view(
                total_limit=(d_fixed.footprint_total +
                             args.reserve_bytes),
                total_current=0, limits=[64 << 20] * 9, currents=[0] * 9)
            req_auto = make_request(
                policy=PA, prefill_chunk=PMAX, block_tokens=args.B,
                evict_tokens=args.E, context_capacity=ctx,
                model_path_bytes=path_bytes, hot_capacity=0,
                reserve_bytes=args.reserve_bytes)
            rc_a, auto_pure = h.plan_with_view(view, req_auto)
            if rc_a != MMX_OK or auto_pure.chosen_hot_capacity != args.H:
                raise SystemExit(
                    f'auto pure plan expected H={args.H}, got rc={rc_a} '
                    f'H={auto_pure.chosen_hot_capacity}')
            cold_total = (baseline_meta + d_fixed.footprint_total +
                          args.reserve_bytes)
            cold_limits = [64 << 20] * 9
            ctx_entry['admission'] = {
                'fixed_footprint_total': d_fixed.footprint_total,
                'fixed_footprint_by_category':
                    list(d_fixed.footprint_by_category),
                'reserve_bytes': args.reserve_bytes,
                'eval_headroom_note': ('budget carries footprint + '
                                       'reserve_bytes above open_model '
                                       'baseline; planner subtracts '
                                       'reserve_bytes so automatic selects '
                                       'exactly H=args.H while eval scratch '
                                       '(shadow recurrent state, hidden, '
                                       'logits) fits'),
                'cold_budget_total_limit': cold_total,
                'cold_budget_category_limits': cold_limits,
                'model_meta_baseline_bytes': baseline_meta,
                'automatic_pure_view_choice': auto_pure.chosen_hot_capacity,
                'automatic_pure_view_candidates_checked':
                    auto_pure.candidates_checked,
            }
            schedule = ([('warm', i) for i in range(args.warm_runs)] +
                        [('best_effort_cold', i)
                         for i in range(args.cold_runs)])
            ref_logits = None
            global_pass = 0
            for cond, ci in schedule:
                order = variants if (global_pass % 2 == 0) \
                    else list(reversed(variants))
                for variant in order:
                    print(f'[uaim-bench] ctx={ctx} cond={cond} '
                          f'pass={ci} variant={variant}', flush=True)
                    t0 = time.perf_counter_ns()
                    rec = run_variant(
                        h, args, ctx, variant, cond, ci,
                        cold_total, cold_limits, path_bytes, baseline_meta,
                        tmp_root, ref_logits)
                    rec['run_order_index'] = global_pass
                    run_wall = time.perf_counter_ns() - t0
                    rec['run_wall_ns'] = run_wall
                    if variant == 'v0.8_resident' and ref_logits is None \
                            and '_logits' in rec:
                        ref_logits = rec['_logits']
                    ctx_entry['runs'].append(rec)
                    print(f'[uaim-bench]   rc={"error" if "error" in rec else "ok"} '
                          f'eval={rec.get("eval_wall_ns", 0)/1e6:.1f}ms '
                          f'{rec.get("eval_tokens_per_s", 0):.2f} tok/s '
                          f'cold_file={rec.get("cold_file_final_bytes", 0)}B',
                          flush=True)
                    global_pass += 1
            # Compact per-variant summary (drop raw logits arrays).
            for rec in ctx_entry['runs']:
                logits = rec.pop('_logits', None)
                key = f'{rec["condition"]}'
                ctx_entry['by_variant'].setdefault(rec['variant'], {}) \
                    .setdefault(key, []).append({
                        'pass_index': rec['pass_index'],
                        'ok': 'error' not in rec,
                        'error': rec.get('error'),
                        'eval_wall_ns': rec.get('eval_wall_ns'),
                        'eval_tokens_per_s': rec.get('eval_tokens_per_s'),
                        'phase1_wall_ns': rec.get('phase1', {}).get(
                            'wall_ns'),
                        'phase2_wall_ns': rec.get('phase2', {}).get(
                            'wall_ns'),
                        'phase2_kv_delta': rec.get('phase2_kv_delta'),
                        'chosen_hot_capacity': rec.get(
                            'admission', {}).get('chosen_hot_capacity'),
                        'phase2_cache_conditioned':
                            rec.get('phase2_cache_conditioned'),
                        'cold_file_final_bytes':
                            rec.get('cold_file_final_bytes'),
                        'cold_file_after_phase1_bytes':
                            rec.get('cold_file_after_phase1_bytes'),
                        'logits_vs_resident':
                            rec.get('logits', {}).get('vs_resident'),
                        'proc_vm_rss_kb_after': rec.get(
                            'memory_after_create', {}).get(
                                'proc_vm_rss_kb'),
                        'proc_vm_hwm_kb_after': rec.get(
                            'memory_after_destroy', {}).get(
                                'proc_vm_hwm_kb'),
                    })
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
            result['results'][f'ctx{ctx}'] = ctx_entry
        result['snapshots']['end'] = b9.memory_snapshot('end')
    finally:
        h.fault_set(None)
        shutil.rmtree(tmp_root, ignore_errors=True)
        result['tmp_root_removed'] = not tmp_root.exists()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
