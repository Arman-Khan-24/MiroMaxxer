#!/usr/bin/env python3
"""MicroMaxxer v0.8 benchmark: KV-backend memory/attention scaling and
real-model autoregressive generation for exact / INT8 / INT4 / shared codec.

Modes:
  micro  cache memory + attention compute vs context 128/512/1024/4096
  e2e    real 2B model prompt + greedy decode, exact/INT8/INT4(/shared)
Run heavy modes through scripts/v06-safe-run.sh with MMX_TEST_MEMORY_MAX=1280M
(Stage 0.2 full-residency baseline: warm ~2.21-2.23 s/token, ~0.45 tok/s).
"""
import argparse
import ctypes as c
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from v06_common import (  # noqa: E402
    EvalStats, F32P, MMX_OK, REAL_MODEL, ProfileV06, VOCAB,
)
from v08_common import (  # noqa: E402
    KIND_EXACT, KIND_INT4, KIND_INT8, KIND_SHARED, KVInspect, V08Harness,
    parse_v08_paths,
)

HIDDEN = 2048
KD = 256
KW = 512
QH = 8
LAYERS = 6
ATTN_BLOCKS = (3, 7, 11, 15, 19, 23)
LAYERS_NAMES = {KIND_EXACT: 'exact', KIND_INT8: 'int8',
                KIND_INT4: 'int4_g32', KIND_SHARED: 'shared'}
PROMPT = [760, 6511, 314, 9338, 369]
NEXT_TOKENS = [11751, 13]


def get_meminfo():
    out = {}
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith(('VmHWM:', 'VmRSS:')):
                k, v = line.split(':', 1)
                out[k] = int(v.strip().split()[0]) * 1024
    except OSError:
        pass
    try:
        cg = Path('/proc/self/cgroup').read_text().strip().splitlines()[-1]
        rel = cg.split(':', 2)[2]
        base = Path('/sys/fs/cgroup') / rel.lstrip('/')
        for name in ('memory.current', 'memory.peak'):
            p = base / name
            if p.exists():
                out[name.replace('.', '_')] = int(p.read_text().strip())
        if 'memory_peak' not in out:
            p = base / 'memory.max'
            if p.exists():
                out['memory_max'] = p.read_text().strip()
    except (OSError, IndexError):
        pass
    return out


def read_io_bytes():
    try:
        for line in Path('/proc/self/io').read_text().splitlines():
            if line.startswith('read_bytes:'):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def cgroup_stat():
    out = {}
    try:
        cg = Path('/proc/self/cgroup').read_text().strip().splitlines()[-1]
        rel = cg.split(':', 2)[2]
        base = Path('/sys/fs/cgroup') / rel.lstrip('/')
        for name in ('memory.current', 'memory.peak'):
            p = base / name
            if p.exists():
                out[name.replace('.', '_')] = int(p.read_text().strip())
        p = base / 'memory.stat'
        if p.exists():
            for line in p.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0] in ('file', 'anon', 'kernel'):
                    out[parts[0]] = int(parts[1])
    except (OSError, IndexError):
        pass
    return out


def drop_model_cache(path=REAL_MODEL):
    """Drop clean page cache for the read-only model file before the
    conditioning pass so the benchmark's own cgroup owns the resident pages."""
    import ctypes as _c
    try:
        libc = _c.CDLL(None, use_errno=True)
        libc.posix_fadvise.argtypes = [_c.c_int, _c.c_long, _c.c_long, _c.c_int]
        libc.posix_fadvise.restype = _c.c_int
        fd = os.open(path, os.O_RDONLY)
        try:
            return int(libc.posix_fadvise(fd, 0, 0, 4))  # POSIX_FADV_DONTNEED
        finally:
            os.close(fd)
    except OSError:
        return -1


def host_avail_kb():
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def fill_template(seed=1234):
    """Per-layer 16-token K/V template as ctypes float arrays [6][16*512]."""
    rng = random.Random(seed)
    k = []; v = []
    for l in range(LAYERS):
        k.append((c.c_float * (16 * KW))(
            *[rng.gauss(0, 0.7) for _ in range(16 * KW)]))
        v.append((c.c_float * (16 * KW))(
            *[rng.gauss(0, 0.7) for _ in range(16 * KW)]))
    return k, v


def kv_fill(h, cache, k_template, v_template, n_tokens):
    kptrs = (F32P * LAYERS)()
    vptrs = (F32P * LAYERS)()
    for l in range(LAYERS):
        kptrs[l] = c.cast(k_template[l], F32P)
        vptrs[l] = c.cast(v_template[l], F32P)
    past = 0
    while past < n_tokens:
        n = min(16, n_tokens - past)
        rc = h.lib.mmx_kv_cache_append(cache, past, n, kptrs, vptrs, None)
        if rc != MMX_OK:
            raise RuntimeError(f'append rc={rc} past={past}')
        past += n


def bench_micro(args):
    paths = parse_v08_paths()
    h = V08Harness(*paths)
    L = h.lib
    L.mmx_kv_cache_append.argtypes = [
        c.c_void_p, c.c_uint64, c.c_uint64, c.POINTER(F32P),
        c.POINTER(F32P), c.POINTER(c.c_int32)]
    L.mmx_kv_cache_append.restype = c.c_int
    L.mmx_kv_cache_attention.argtypes = [
        c.c_void_p, c.c_uint32, F32P, c.c_uint64, F32P, F32P, c.c_uint64,
        F32P, c.POINTER(c.c_int32)]
    L.mmx_kv_cache_attention.restype = c.c_int
    k_t, v_t = fill_template()
    rng = random.Random(77)
    q = (c.c_float * HIDDEN)(*[rng.gauss(0, 0.5) for _ in range(HIDDEN)])
    out = (c.c_float * HIDDEN)()
    kinds = [KIND_EXACT, KIND_INT8, KIND_INT4]
    if args.codec:
        kinds.append(KIND_SHARED)
    contexts = [int(x) for x in args.contexts.split(',')]
    results = []
    for kind in kinds:
        for ctx in contexts:
            # fresh budget per cell so category currents are exact for the cache
            limits = [256 << 20, 8 << 20, 32 << 20, 64 << 20, 64 << 20,
                      64 << 20, 64 << 20, 256 << 20, 64 << 20]
            budget = h.budget(total=2 << 30, limits=limits)
            try:
                kw = {}
                if kind == KIND_INT4:
                    kw['int4_group'] = 32
                if kind == KIND_SHARED:
                    kw.update(recent_window=16, sinks=4,
                              codec_path=args.codec)
                rc, cache, err = h.kv_cache(budget, kind, ctx, **kw)
                if rc != MMX_OK:
                    results.append(dict(kind=LAYERS_NAMES[kind], context=ctx,
                                        error=rc))
                    continue
                rc, ins = h.inspect_cache(cache)
                bstats = h.budget_stats(budget)
                temp = get_meminfo()
                t0 = time.perf_counter_ns()
                kv_fill(h, cache, k_t, v_t, ctx - 1)
                fill_ms = (time.perf_counter_ns() - t0) / 1e6
                rc, ins_f = h.inspect_cache(cache)
                # attention: one query at absolute position ctx-1 over ctx-1
                # history plus its own exact local row; all 6 layers.
                lk = (F32P * LAYERS)()
                lv = (F32P * LAYERS)()
                for l in range(LAYERS):
                    lk[l] = c.cast(k_t[l], F32P)
                    lv[l] = c.cast(v_t[l], F32P)
                reps = 5 if ctx <= 1024 else 3
                times = []
                outs = None
                for _ in range(reps):
                    qa = (c.c_float * HIDDEN)()
                    t1 = time.perf_counter_ns()
                    first_out = None
                    for l in range(LAYERS):
                        rc = L.mmx_kv_cache_attention(
                            cache, l, c.cast(q, F32P), ctx - 1,
                            c.cast(k_t[l], F32P), c.cast(v_t[l], F32P),
                            1, c.cast(out, F32P), None)
                        if rc != MMX_OK:
                            raise RuntimeError(f'attention rc={rc}')
                        if l == 0:
                            first_out = list(out)
                    times.append((time.perf_counter_ns() - t1) / 1e6)
                    if outs is None:
                        outs = first_out
                times.sort()
                attn_ms = times[len(times) // 2]
                # reference exact attention for numerical comparison at ctx=128
                err_rel = None
                if ctx == 128:
                    b2 = h.budget(total=2 << 30, limits=limits)
                    rc, ce, _ = h.kv_cache(b2, KIND_EXACT, ctx)
                    kv_fill(h, ce, k_t, v_t, ctx - 1)
                    ref = (c.c_float * HIDDEN)()
                    ok = L.mmx_kv_cache_attention(
                        ce, 0, c.cast(q, F32P), ctx - 1,
                        c.cast(k_t[0], F32P), c.cast(v_t[0], F32P),
                        1, c.cast(ref, F32P), None)
                    if ok == MMX_OK:
                        num = sum((outs[i] - ref[i]) ** 2 for i in range(HIDDEN))
                        den = sum(ref[i] ** 2 for i in range(HIDDEN))
                        err_rel = math.sqrt(num / max(den, 1e-30))
                    L.mmx_kv_cache_destroy(ce)
                    h.budget_destroy(b2)
                rc, ins2 = h.inspect_cache(cache)
                rec = dict(
                    kind=LAYERS_NAMES[kind], context=ctx,
                    capacity=ctx,
                    data_bytes=ins.data_bytes,
                    metadata_bytes=ins.metadata_bytes,
                    scratch_bytes=ins.scratch_bytes,
                    persistent_bytes=ins.persistent_bytes,
                    bytes_per_token=ins.bytes_per_token,
                    budget_current_kv=bstats.current[7],
                    budget_current_cache=bstats.current[2],
                    fill_ms=fill_ms,
                    encode_ns=ins2.quantize_ns,
                    attention_ms_all6=attn_ms,
                    attention_us_per_token_all6=attn_ms * 1000.0,
                    attention_ns_per_query=ins2.attention_ns /
                    max(1, ins2.query_count),
                    attn_vs_exact_rel=err_rel,
                    rss_bytes=temp.get('VmRSS'),
                    cgroup_current=temp.get('memory_current'),
                )
                results.append(rec)
                L.mmx_kv_cache_destroy(cache)
                assert h.budget_stats(budget).total_current == 0
            finally:
                h.budget_destroy(budget)
    return dict(mode='micro', codec=args.codec, results=results)


def _bind_ws(L):
    L.mmx_eval_v07_workspace_create.argtypes = [
        c.c_void_p, c.c_void_p, c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
    L.mmx_eval_v07_workspace_create.restype = c.c_int
    L.mmx_eval_v07_workspace_destroy.argtypes = [c.c_void_p]
    L.mmx_eval_v07_workspace_destroy.restype = None
    L.mmx_session_v07_eval.argtypes = [
        c.c_void_p, c.c_void_p, c.POINTER(c.c_int32), c.c_size_t, F32P,
        c.c_size_t, c.POINTER(F32P), c.POINTER(EvalStats)]
    L.mmx_session_v07_eval.restype = c.c_int
    L.mmx_session_v06_last_profile.argtypes = [
        c.c_void_p, c.POINTER(ProfileV06)]
    L.mmx_session_v06_last_profile.restype = c.c_int


def _argmax_ptr(ptr):
    arr = c.cast(ptr, c.POINTER(c.c_float * VOCAB)).contents
    best = 0
    bv = arr[0]
    for i in range(1, VOCAB):
        v = arr[i]
        if v > bv:
            bv = v
            best = i
    return best


def run_e2e_one(h, budget, model, kind, gen_tokens, codec_path=None,
                capacity=64, model_hold=0, repeats=1):
    L = h.lib
    kvkw = {}
    if kind == KIND_INT4:
        kvkw['int4_group'] = 32
    if kind == KIND_SHARED:
        kvkw.update(recent_window=16, sinks=4, codec_path=codec_path)
    rc, sess, err = h.create_session_v08(
        model, budget, kind=kind, prefill_chunk=16, **kvkw)
    if rc != MMX_OK:
        raise RuntimeError(f'create kind={kind} rc={rc} err={err}')
    wp = c.c_void_p()
    werr = c.c_int(0)
    rc = L.mmx_eval_v07_workspace_create(sess, budget, c.byref(wp),
                                         c.byref(werr))
    if rc != MMX_OK:
        h.destroy_session(sess)
        raise RuntimeError(f'workspace rc={rc} err={werr.value}')
    workspace_cur = h.budget_stats(budget).total_current - model_hold
    tokens = (c.c_int32 * 1)()
    logits_ptr = F32P()
    st = EvalStats()
    prof_acc = dict(embed_ns=0, attention_blocks_ns=0, recurrent_blocks_ns=0,
                    other_blocks_ns=0, final_norm_ns=0, tied_head_ns=0,
                    block_ns=[0] * 24)
    prof = ProfileV06()

    def eval_raw(seq):
        arr = (c.c_int32 * len(seq))(*seq)
        est = EvalStats()
        cpu0 = time.process_time_ns()
        t0 = time.perf_counter_ns()
        rc = L.mmx_session_v07_eval(sess, wp, arr, len(seq), None, 0,
                                    c.byref(logits_ptr), c.byref(est))
        dt = time.perf_counter_ns() - t0
        cpu = time.process_time_ns() - cpu0
        if rc != MMX_OK:
            raise RuntimeError(f'eval rc={rc} err={est.error}')
        return dt, cpu

    def eval_tokens(seq):
        dt, cpu = eval_raw(seq)
        L.mmx_session_v06_last_profile(sess, c.byref(prof))
        prof_acc['embed_ns'] += prof.embed_ns
        prof_acc['final_norm_ns'] += prof.final_norm_ns
        prof_acc['tied_head_ns'] += prof.tied_head_ns
        for b in range(24):
            prof_acc['block_ns'][b] += prof.block_ns[b]
            if b in ATTN_BLOCKS:
                prof_acc['attention_blocks_ns'] += prof.block_ns[b]
            else:
                prof_acc['recurrent_blocks_ns'] += prof.block_ns[b]
        return dt, cpu

    # Per-backend warmup: fill the OS page cache and exercise this backend's
    # append/attention path once, then reset to an empty context. Untimed.
    eval_raw(PROMPT)
    eval_raw([NEXT_TOKENS[0]])
    rc = h.reset_session(sess)
    if rc != MMX_OK:
        h.destroy_session(sess)
        raise RuntimeError(f'warmup reset rc={rc}')
    reps = []
    last_ins = None
    for rep in range(repeats):
        if rep > 0:
            rc = h.reset_session(sess)
            if rc != MMX_OK:
                h.destroy_session(sess)
                raise RuntimeError(f'rep reset rc={rc}')
        io_before = read_io_bytes()
        cpu_wall0 = time.perf_counter_ns()
        cpu0 = time.process_time_ns()
        prefill_ns, prefill_cpu_ns = eval_tokens(PROMPT)
        generated = [_argmax_ptr(logits_ptr)]
        decode_ns = 0
        decode_cpu_ns = 0
        per_token_ns = []
        while len(generated) < gen_tokens:
            dt, dcpu = eval_tokens([generated[-1]])
            decode_ns += dt
            decode_cpu_ns += dcpu
            per_token_ns.append(dt)
            generated.append(_argmax_ptr(logits_ptr))
        wall_ns = time.perf_counter_ns() - cpu_wall0
        cpu_ns = time.process_time_ns() - cpu0
        io_after = read_io_bytes()
        mem = get_meminfo()
        rc, ins = h.inspect_v08(sess)
        last_ins = ins
        n_dec = max(1, gen_tokens - 1)
        tok_ms = [x / 1e6 for x in per_token_ns]
        tok_sorted = sorted(tok_ms)
        if tok_sorted:
            median_ms = statistics.median(tok_sorted)
            p95_ms = tok_sorted[min(len(tok_sorted) - 1,
                                    math.ceil(0.95 * len(tok_sorted)) - 1)]
            mean_ms = sum(tok_sorted) / len(tok_sorted)
            min_ms = tok_sorted[0]
            max_ms = tok_sorted[-1]
        else:
            median_ms = p95_ms = mean_ms = min_ms = max_ms = 0.0
        reps.append(dict(
            rep=rep,
            generated=generated,
            prefill_tokens=len(PROMPT),
            generated_tokens=gen_tokens,
            prefill_s=prefill_ns / 1e9,
            prefill_ms=prefill_ns / 1e6,
            ttft_s=prefill_ns / 1e9,
            ttft_ms=prefill_ns / 1e6,
            decode_s=decode_ns / 1e9,
            total_s=(prefill_ns + decode_ns) / 1e9,
            wall_s=wall_ns / 1e9,
            decode_ms_per_token=(decode_ns / n_dec) / 1e6,
            mean_ms_per_token=mean_ms,
            median_ms_per_token=median_ms,
            p95_ms_per_token=p95_ms,
            min_ms_per_token=min_ms,
            max_ms_per_token=max_ms,
            decode_tok_s=n_dec / (decode_ns / 1e9),
            total_tok_s=gen_tokens / ((prefill_ns + decode_ns) / 1e9),
            per_token_ms=tok_ms,
            physical_read_bytes_measured=max(0, io_after - io_before),
            process_cpu_s=cpu_ns / 1e9,
            process_cpu_util_pct=100.0 * cpu_ns / max(1, wall_ns),
            prefill_cpu_util_pct=100.0 * prefill_cpu_ns / max(1, prefill_ns),
            decode_cpu_util_pct=100.0 * decode_cpu_ns / max(1, decode_ns),
            process_memory=mem,
        ))
    rc, ins = h.inspect_v08(sess)
    last_ins = ins
    bs = h.budget_stats(budget)
    L.mmx_eval_v07_workspace_destroy(wp)
    h.destroy_session(sess)
    assert h.budget_stats(budget).total_current == model_hold
    r0 = reps[0]
    all_tok_ms = sorted(x for r in reps for x in r['per_token_ms'])
    if all_tok_ms:
        all_median = statistics.median(all_tok_ms)
        all_p95 = all_tok_ms[min(len(all_tok_ms) - 1,
                                 math.ceil(0.95 * len(all_tok_ms)) - 1)]
        all_mean = sum(all_tok_ms) / len(all_tok_ms)
    else:
        all_median = all_p95 = all_mean = 0.0
    def mean_of(key):
        return sum(r[key] for r in reps) / len(reps)
    summary = dict(
        repeats=len(reps),
        all_greedy_identical=all(r['generated'] == r0['generated'] for r in reps),
        generated=r0['generated'],
        prefill_s_mean=mean_of('prefill_s'),
        ttft_s_mean=mean_of('ttft_s'),
        decode_ms_per_token_mean=mean_of('decode_ms_per_token'),
        decode_tok_s_mean=mean_of('decode_tok_s'),
        total_tok_s_mean=mean_of('total_tok_s'),
        per_token_ms_all_mean=all_mean,
        per_token_ms_all_median=all_median,
        per_token_ms_all_p95=all_p95,
        physical_read_bytes_total=sum(r['physical_read_bytes_measured'] for r in reps),
        process_cpu_util_pct_mean=mean_of('process_cpu_util_pct'),
        decode_cpu_util_pct_mean=mean_of('decode_cpu_util_pct'),
        decode_ms_per_token_values=[r['decode_ms_per_token'] for r in reps],
        prefill_s_values=[r['prefill_s'] for r in reps],
        physical_read_bytes_values=[r['physical_read_bytes_measured'] for r in reps],
    )
    return dict(
        kind=LAYERS_NAMES[kind],
        generated=r0['generated'],
        prefill_tokens=len(PROMPT),
        generated_tokens=gen_tokens,
        prefill_s=r0['prefill_s'],
        prefill_ms=r0['prefill_ms'],
        ttft_s=r0['ttft_s'],
        ttft_ms=r0['ttft_ms'],
        decode_s=r0['decode_s'],
        total_s=r0['total_s'],
        decode_ms_per_token=r0['decode_ms_per_token'],
        mean_ms_per_token=r0['mean_ms_per_token'],
        median_ms_per_token=r0['median_ms_per_token'],
        p95_ms_per_token=r0['p95_ms_per_token'],
        decode_tok_s=r0['decode_tok_s'],
        total_tok_s=r0['total_tok_s'],
        per_token_ms=r0['per_token_ms'],
        process_cpu_s=r0['process_cpu_s'],
        process_cpu_util_pct=r0['process_cpu_util_pct'],
        prefill_cpu_util_pct=r0['prefill_cpu_util_pct'],
        decode_cpu_util_pct=r0['decode_cpu_util_pct'],
        repetitions=reps,
        summary=summary,
        cache=dict(
            data_bytes=ins.data_bytes, metadata_bytes=ins.metadata_bytes,
            scratch_bytes=ins.scratch_bytes,
            persistent_bytes=ins.persistent_bytes,
            bytes_per_token=ins.bytes_per_token,
            quantize_ns=ins.quantize_ns, attention_ns=ins.attention_ns,
            attention_ops=ins.attention_ops, encode_ops=ins.encode_ops,
            query_count=ins.query_count, append_count=ins.append_count,
            codec_bytes=ins.codec_bytes),
        session_workspace_current_bytes=workspace_cur,
        engine_budget_peak_bytes=bs.total_peak,
        engine_budget_current_after_destroy=h.budget_stats(budget).total_current,
        profile=dict(
            embed_ns=prof_acc['embed_ns'],
            attention_blocks_ns=prof_acc['attention_blocks_ns'],
            recurrent_blocks_ns=prof_acc['recurrent_blocks_ns'],
            final_norm_ns=prof_acc['final_norm_ns'],
            tied_head_ns=prof_acc['tied_head_ns'],
            block_ns=prof_acc['block_ns']),
        process_memory=get_meminfo(),
        physical_read_bytes_measured=r0['physical_read_bytes_measured'],
    )


def bench_e2e(args):
    paths = parse_v08_paths()
    h = V08Harness(*paths)
    _bind_ws(h.lib)
    gen_tokens = args.gen_tokens
    capacity = args.capacity
    budget = h.budget(total=1 << 30, limits=[
        64 << 20, 8 << 20, 16 << 20, 32 << 20, 64 << 20, 64 << 20,
        64 << 20, 64 << 20, 64 << 20])
    out = dict(mode='e2e', baseline='Stage 0.2 1.25 GiB full-residency warm '
               '2.21-2.23 s/token (~0.45 tok/s), prefill 3.53-3.57 s')
    try:
        rc, model, err = h.open_model(budget, capacity=capacity, workers=2,
                                      buffers=2, tile=0)
        assert rc == MMX_OK, f'open err={err}'
        # Deterministic cache conditioning: drop the model's clean host page
        # cache, then read the model inside this cgroup until a full eval
        # records ~0 block-device bytes. Keeps the 1.2 GB working set resident
        # within MemoryMax so backend comparisons are compute-bound, matching
        # the Stage 0.2 1.25 GiB warm operating point.
        drop_rc = drop_model_cache()
        rc, warm, err = h.create_session_v08(model, budget, kind=KIND_EXACT)
        assert rc == MMX_OK, f'warm create err={err}'
        wp = c.c_void_p()
        werr = c.c_int(0)
        rc = h.lib.mmx_eval_v07_workspace_create(warm, budget, c.byref(wp),
                                                 c.byref(werr))
        assert rc == MMX_OK, f'warm ws err={werr.value}'
        tarr = (c.c_int32 * len(PROMPT))(*PROMPT)
        wlp = F32P()
        warm_passes = []
        converged = False
        for it in range(12):
            st = EvalStats()
            before = read_io_bytes()
            t0 = time.perf_counter()
            rc = h.lib.mmx_session_v07_eval(warm, wp, tarr, len(PROMPT),
                                            None, 0, c.byref(wlp), c.byref(st))
            dt = time.perf_counter() - t0
            after = read_io_bytes()
            assert rc == MMX_OK, f'warm eval rc={rc} err={st.error}'
            rc = h.reset_session(warm)
            assert rc == MMX_OK
            cg = cgroup_stat()
            warm_passes.append(dict(pass_index=it, seconds=dt,
                                    physical_read_bytes=max(0, after - before),
                                    memory_current=cg.get('memory_current'),
                                    file_bytes=cg.get('file'),
                                    anon_bytes=cg.get('anon')))
            if after - before < (4 << 20) and it >= 1:
                converged = True
                break
        h.lib.mmx_eval_v07_workspace_destroy(wp)
        h.destroy_session(warm)
        out['cache_conditioning'] = dict(
            drop_model_cache_rc=drop_rc, converged=converged,
            low=os.environ.get('MMX_TEST_MEMORY_LOW'),
            min=os.environ.get('MMX_TEST_MEMORY_MIN'),
            passes=warm_passes, cgroup_after=cgroup_stat())
        if not converged:
            summary = [(p['pass_index'], round(p['seconds'], 2),
                        p['physical_read_bytes']) for p in warm_passes]
            raise RuntimeError(
                'cache conditioning did not converge; refusing to report '
                f'disk-bound timings: passes={summary} '
                f'host_MemAvailable_KiB={host_avail_kb()}')
        model_hold = h.budget_stats(budget).total_current
        kinds = [KIND_EXACT, KIND_INT8, KIND_INT4]
        if args.codec and KIND_SHARED in args.kind_set:
            kinds.append(KIND_SHARED)
        runs = []
        for kind in kinds:
            if kind not in args.kind_set:
                continue
            runs.append(run_e2e_one(h, budget, model, kind, gen_tokens,
                                    codec_path=args.codec,
                                    capacity=capacity,
                                    model_hold=model_hold,
                                    repeats=args.repeats))
        out['repeats'] = args.repeats
        out['runs'] = runs
        base_tokens = runs[0]['generated']
        for r in runs:
            r['greedy_matches_exact'] = (r['generated'] == base_tokens)
            for rep in r['repetitions']:
                rep['greedy_matches_exact'] = (rep['generated'] == base_tokens)
        out['host_avail_kb_end'] = host_avail_kb()
        h.close_model(model)
        assert h.budget_stats(budget).total_current == 0
    finally:
        h.budget_destroy(budget)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['micro', 'e2e', 'both'], default='both')
    ap.add_argument('--out', default=None)
    ap.add_argument('--codec', default=None)
    ap.add_argument('--contexts', default='128,512,1024,4096')
    ap.add_argument('--gen-tokens', type=int, default=8)
    ap.add_argument('--capacity', type=int, default=64)
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--kinds', default=None)
    ap.add_argument('--lib', default=None)
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error('--repeats must be >= 1')
    kind_map = {'exact': KIND_EXACT, 'int8': KIND_INT8,
                'int4': KIND_INT4, 'shared': KIND_SHARED}
    if args.kinds is None:
        args.kind_set = {KIND_EXACT, KIND_INT8, KIND_INT4}
        if args.codec:
            args.kind_set.add(KIND_SHARED)
    else:
        args.kind_set = {kind_map[x.strip()] for x in args.kinds.split(',')
                         if x.strip()}
        if not args.kind_set:
            ap.error('--kinds must name at least one backend')
        if KIND_SHARED in args.kind_set and not args.codec:
            ap.error('--kinds shared requires --codec')
    if args.lib:
        lib = Path(args.lib)
        oracle_dir = lib.parent
        if not (oracle_dir / 'libmmx-oracle-v06.so').exists():
            oracle_dir = ROOT / 'build-v06'
        sys.argv = [sys.argv[0], str(lib)] + [
            str(oracle_dir / name) for name in (
                'libmmx-oracle-recurrent-v05.so',
                'libmmx-oracle-attention-v05.so',
                'libmmx-oracle-v06.so')]
    res = {}
    if args.mode in ('micro', 'both'):
        res['micro'] = bench_micro(args)
    if args.mode in ('e2e', 'both'):
        res['e2e'] = bench_e2e(args)
    text = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    print(text)


if __name__ == '__main__':
    main()
