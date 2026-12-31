#!/usr/bin/env python3
"""MicroMaxxer v0.7 Task 4 — memory, page-cache and storage telemetry matrix.

Runs each configuration in a fresh child process (so RSS/VmHWM, getrusage
faults, /proc/self/io counters and per-eval deltas are isolated) and records:
engine MemoryBudget bytes, process RSS/VmHWM/RssAnon/RssFile, cgroup memory and
swap counters, file page-cache residency (mincore), logical weight bytes vs
actual block-device bytes (/proc/self/io), major/minor faults, PSI memory
pressure totals, IO wait vs compute time, and cache hit/miss estimates.

Cache conditioning is per model file: 'drop' issues POSIX_FADV_DONTNEED on a
separate read-only descriptor before the measured run; 'keep' leaves cache as
is. Runtime readahead advice is selected with MMX_V06_FADVISE (none,
sequential, willneed, noreuse, dontneed_after) and applies inside TileStream.
The model is always opened read-only and never modified.
"""
import argparse
import ctypes as c
import datetime
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from v06_common import (  # noqa: E402
    LOGITS_BYTES, REAL_MODEL, VOCAB, V06Harness,
)

CAT_NAMES = ['staging', 'reader_workspace', 'cache', 'scheduler_metadata',
             'kernel_workspace', 'activations', 'recurrent_conv_state',
             'attention_kv', 'hidden_io']
PAGE = 4096
FADVISE_MODES = ['none', 'sequential', 'willneed', 'noreuse', 'dontneed_after']


def read_kv(path, key):
    out = {}
    try:
        with open(path) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    out[parts[0].rstrip(':')] = int(parts[1])
    except OSError:
        pass
    return out.get(key)


def _all_meminfo():
    out = {}
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                k, _, v = line.partition(':')
                parts = v.split()
                if parts and parts[0].isdigit():
                    out[k] = int(parts[0])
    except OSError:
        pass
    return out


def proc_status():
    out = {}
    try:
        with open('/proc/self/status') as f:
            for line in f:
                k, _, v = line.partition(':')
                parts = v.split()
                if parts and parts[0].isdigit():
                    out[k] = int(parts[0])
    except OSError:
        pass
    return out


def proc_io():
    out = {}
    try:
        with open('/proc/self/io') as f:
            for line in f:
                k, _, v = line.partition(':')
                v = v.strip()
                if v.isdigit():
                    out[k] = int(v)
    except OSError:
        pass
    return out


def psi_memory():
    out = {}
    try:
        with open('/proc/pressure/memory') as f:
            for line in f:
                parts = line.split()
                kind = parts[0]
                d = {}
                for p in parts[1:]:
                    k, _, v = p.partition('=')
                    if k == 'total' and v.isdigit():
                        d[k] = int(v)
                if d:
                    out[kind] = d
    except OSError:
        pass
    return out


VMSTAT_KEYS = (
    'pgscan_direct', 'pgsteal_direct', 'pgscan_kswapd', 'pgsteal_kswapd',
    'pgmajfault', 'pswpin', 'pswpout', 'nr_file_pages', 'nr_shmem',
    'workingset_refault_file', 'workingset_activate_file',
)


def vmstat_selected():
    out = {}
    try:
        with open('/proc/vmstat') as f:
            for line in f:
                k, _, v = line.partition(' ')
                if k in VMSTAT_KEYS and v.strip().isdigit():
                    out[k] = int(v.strip())
    except OSError:
        pass
    return out


def cgroup_path():
    try:
        with open('/proc/self/cgroup') as f:
            for line in f:
                if line.startswith('0::'):
                    return line.strip().split('::', 1)[1]
    except OSError:
        pass
    return None


def cgroup_read(name):
    rel = cgroup_path()
    if not rel:
        return None
    p = Path('/sys/fs/cgroup') / rel.lstrip('/') / name
    try:
        txt = p.read_text().strip()
        return int(txt) if txt.isdigit() else txt
    except (OSError, ValueError):
        return None


def cgroup_events():
    rel = cgroup_path()
    if not rel:
        return {}
    p = Path('/sys/fs/cgroup') / rel.lstrip('/') / 'memory.events'
    out = {}
    try:
        for line in p.read_text().splitlines():
            k, _, v = line.partition(' ')
            if v.strip().isdigit():
                out[k] = int(v)
    except OSError:
        pass
    return out


def swap_info():
    out = {'swaps': [], 'vmstat_pswpin': read_kv('/proc/vmstat', 'pswpin'),
           'vmstat_pswpout': read_kv('/proc/vmstat', 'pswpout')}
    try:
        with open('/proc/swaps') as f:
            lines = f.read().splitlines()[1:]
        for line in lines:
            parts = line.split()
            if len(parts) >= 5:
                out['swaps'].append({
                    'path': parts[0], 'type': parts[1],
                    'size_kib': int(parts[2]), 'used_kib': int(parts[3]),
                    'priority': int(parts[4]),
                })
    except (OSError, ValueError):
        pass
    try:
        txt = Path('/sys/block/zram0/mm_stat').read_text().split()
        keys = ['orig_data_size', 'compr_data_size', 'mem_used_total',
                'mem_limit', 'mem_used_max', 'same_pages', 'pages_compacted',
                'huge_pages', 'pages_shown']
        out['zram0_mm_stat'] = {
            keys[i]: int(v) for i, v in enumerate(txt) if i < len(keys)}
        out['zram0_comp_algorithm'] = (
            Path('/sys/block/zram0/comp_algorithm').read_text().strip()
            if Path('/sys/block/zram0/comp_algorithm').exists() else None)
    except (OSError, ValueError):
        out['zram0_mm_stat'] = None
    return out


def cache_residency(path):
    size = os.path.getsize(path)
    pages = (size + PAGE - 1) // PAGE
    libc = c.CDLL(None, use_errno=True)
    libc.mmap.restype = c.c_void_p
    libc.mmap.argtypes = [c.c_void_p, c.c_size_t, c.c_int, c.c_int, c.c_int,
                          c.c_long]
    libc.mincore.argtypes = [c.c_void_p, c.c_size_t, c.c_void_p]
    libc.munmap.argtypes = [c.c_void_p, c.c_size_t]
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        addr = libc.mmap(None, size, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
        if addr is None or addr == c.c_void_p(-1).value:
            return {'error': os.strerror(c.get_errno())}
        try:
            vec = (c.c_ubyte * pages)()
            rc = libc.mincore(addr, size, vec)
            if rc != 0:
                return {'error': os.strerror(c.get_errno())}
            resident = sum(b & 1 for b in vec)
            return {'resident_pages': resident, 'total_pages': pages,
                    'resident_bytes': resident * PAGE, 'file_bytes': size,
                    'resident_fraction': round(resident / pages, 4)}
        finally:
            libc.munmap(addr, size)
    finally:
        os.close(fd)


def drop_file_cache(path):
    """Evict clean page-cache pages for the model via POSIX_FADV_DONTNEED."""
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        libc = c.CDLL(None, use_errno=True)
        libc.posix_fadvise.argtypes = [c.c_int, c.c_long, c.c_long, c.c_int]
        libc.posix_fadvise.restype = c.c_int
        rc = libc.posix_fadvise(fd, 0, 0, 4)  # POSIX_FADV_DONTNEED
        return {'rc': rc, 'errno': c.get_errno() if rc else 0}
    finally:
        os.close(fd)


class Sampler(threading.Thread):
    def __init__(self, interval=0.02):
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_evt = threading.Event()
        self.peak_rss_kib = 0
        self.peak_cgroup_bytes = 0
        self.min_mem_available_kib = None
        self.min_swap_free_kib = None
        self.samples = 0

    def run(self):
        while not self.stop_evt.is_set():
            st = proc_status()
            rss = st.get('VmRSS', 0)
            if rss > self.peak_rss_kib:
                self.peak_rss_kib = rss
            cg = cgroup_read('memory.current')
            if isinstance(cg, int) and cg > self.peak_cgroup_bytes:
                self.peak_cgroup_bytes = cg
            mi = _all_meminfo()
            ma = mi.get('MemAvailable')
            if ma is not None and (self.min_mem_available_kib is None or
                                   ma < self.min_mem_available_kib):
                self.min_mem_available_kib = ma
            sf = mi.get('SwapFree')
            if sf is not None and (self.min_swap_free_kib is None or
                                   sf < self.min_swap_free_kib):
                self.min_swap_free_kib = sf
            self.samples += 1
            self.stop_evt.wait(self.interval)


def diff_delta(before, after, keys=None):
    out = {}
    for k in (keys or sorted(set(before) | set(after))):
        if k in before and k in after:
            out[k] = after[k] - before[k]
    return out


def child_run(args):
    model_path = Path(args.model)
    tokens = [int(x) for x in args.tokens.split(',') if x.strip()]
    os.environ['MMX_V06_FADVISE'] = args.fadvise
    h = V06Harness(
        Path(args.build_dir) / 'libmmx-tensor.so',
        Path(args.build_dir) / 'libmmx-oracle-recurrent-v05.so',
        Path(args.build_dir) / 'libmmx-oracle-attention-v05.so',
        Path(args.build_dir) / 'libmmx-oracle-v06.so')

    cache_before = cache_residency(model_path)
    io_before_run = proc_io()
    drop = None
    if args.cache == 'drop':
        drop = drop_file_cache(model_path)
    cache_conditioned = cache_residency(model_path)
    mi_before = _all_meminfo()
    swap_before = swap_info()
    psi_before = psi_memory()
    cg_events_before = cgroup_events()
    cg_swap_before = {'current': cgroup_read('memory.swap.current'),
                      'peak': cgroup_read('memory.swap.peak')}
    fault_before = resource.getrusage(resource.RUSAGE_SELF)
    status_before = proc_status()

    budget = h.budget(total=256 << 20)
    sampler = Sampler()
    sampler.start()
    t0 = time.perf_counter_ns()
    rc_open, model, err = h.open_model(
        budget, path=model_path, capacity=args.capacity,
        workers=args.workers, buffers=args.buffers, tile=args.tile)
    if rc_open != 0:
        sampler.stop_evt.set()
        sampler.join()
        raise SystemExit(f'model open failed rc={rc_open} err={err}')
    info = h.info(model)
    rc_sess, sess, serr = h.create_session(model, budget,
                                           prefill_chunk=args.chunk)
    if rc_sess != 0:
        raise SystemExit(f'session create failed rc={rc_sess} err={serr}')
    tarr = (c.c_int32 * len(tokens))(*tokens)
    logits = (c.c_float * VOCAB)()
    from v06_common import EvalStats, ProfileV06, F32P
    st = EvalStats()
    io_before_eval = proc_io()
    psi_before_eval = psi_memory()
    vmstat_before_eval = vmstat_selected()
    ru_before_eval = resource.getrusage(resource.RUSAGE_SELF)
    t_eval0 = time.perf_counter_ns()
    rc = h.lib.mmx_session_v06_eval(
        sess, tarr, len(tokens), c.cast(logits, F32P), VOCAB, c.byref(st))
    t_eval1 = time.perf_counter_ns()
    io_after_eval = proc_io()
    psi_after_eval = psi_memory()
    vmstat_after_eval = vmstat_selected()
    ru_after_eval = resource.getrusage(resource.RUSAGE_SELF)
    sampler.stop_evt.set()
    sampler.join()
    if rc != 0:
        raise SystemExit(f'eval failed rc={rc} err={st.error}')
    prof = ProfileV06()
    prc = h.lib.mmx_session_v06_last_profile(sess, c.byref(prof))
    if prc != 0:
        raise SystemExit(f'profile failed rc={prc}')

    budget_after_eval = h.budget_stats(budget)
    finite = True
    argmax_i = 0
    argmax_v = float(logits[0])
    for i in range(VOCAB):
        v = float(logits[i])
        if not math.isfinite(v):
            finite = False
        if v > argmax_v:
            argmax_i = i
            argmax_v = v
    logits_sha = hashlib.sha256(
        memoryview(logits).cast('B')).hexdigest()

    h.destroy_session(sess)
    h.close_model(model)
    budget_after_close = h.budget_stats(budget)
    h.budget_destroy(budget)
    t1 = time.perf_counter_ns()

    cache_after = cache_residency(model_path)
    mi_after = _all_meminfo()
    swap_after = swap_info()
    psi_after = psi_memory()
    cg_events_after = cgroup_events()
    cg_swap_after = {'current': cgroup_read('memory.swap.current'),
                     'peak': cgroup_read('memory.swap.peak')}
    cg_peak = cgroup_read('memory.peak')
    fault_after = resource.getrusage(resource.RUSAGE_SELF)
    status_after = proc_status()
    io_after = proc_io()

    eval_io = diff_delta(io_before_eval, io_after_eval)
    run_io = diff_delta(io_before_run, io_after)
    eval_ru = {'minflt': ru_after_eval.ru_minflt - ru_before_eval.ru_minflt,
               'majflt': ru_after_eval.ru_majflt - ru_before_eval.ru_majflt,
               'nvcsw': ru_after_eval.ru_nvcsw - ru_before_eval.ru_nvcsw,
               'nivcsw': ru_after_eval.ru_nivcsw - ru_before_eval.ru_nivcsw}
    run_ru = {'minflt': fault_after.ru_minflt - fault_before.ru_minflt,
              'majflt': fault_after.ru_majflt - fault_before.ru_majflt,
              'nvcsw': fault_after.ru_nvcsw - fault_before.ru_nvcsw,
              'nivcsw': fault_after.ru_nivcsw - fault_before.ru_nivcsw}
    logical = int(st.weights_bytes_read)
    physical = int(eval_io.get('read_bytes', 0))
    rchar = int(eval_io.get('rchar', 0))
    hits_est = max(0, logical - physical)
    # /proc/self/io read_bytes counts block-device bytes, rchar counts bytes
    # returned by read syscalls (page-cache or disk). Keep both plus a clearly
    # labelled estimate.
    blocks = []
    rec_ns = attn_ns = rec_bytes = attn_bytes = rec_tiles = attn_tiles = 0
    for b in range(24):
        is_attn = (b % 4) == 3
        ns = int(prof.block_ns[b])
        by = int(prof.block_bytes[b])
        tiles = int(prof.block_tiles[b])
        blocks.append({'block': b, 'kind': 'attention' if is_attn else 'recurrent',
                       'wall_ms': round(ns / 1e6, 3), 'bytes_read': by,
                       'tiles': tiles})
        if is_attn:
            attn_ns += ns
            attn_bytes += by
            attn_tiles += tiles
        else:
            rec_ns += ns
            rec_bytes += by
            rec_tiles += tiles

    def psi_vals(p):
        return {k: v.get('total', 0) for k, v in p.items()}

    psi_ev = diff_delta(psi_vals(psi_before_eval), psi_vals(psi_after_eval),
                        ['some', 'full'])

    out = {
        'schema': 'micromaxxer-v07-memory-bench-run-v1',
        'config': {
            'label': args.label, 'cache_mode': args.cache,
            'fadvise': args.fadvise, 'capacity': args.capacity,
            'workers': args.workers, 'buffers': args.buffers,
            'tile_bytes': args.tile, 'prefill_chunk': args.chunk,
            'tokens': tokens,
        },
        'model': {'path': str(model_path),
                  'file_bytes': model_path.stat().st_size,
                  'read_only': True,
                  'tensor_storage_bytes': info.tensor_storage_bytes,
                  'tensor_count': info.tensor_count,
                  'tied_lm_head': info.tied_lm_head},
        'eval': {
            'rc': rc, 'error': int(st.error),
            'wall_ns': int(st.wall_ns),
            'measured_eval_ns': t_eval1 - t_eval0,
            'whole_child_post_harness_ns': t1 - t0,
            'io_ns': int(st.io_ns), 'io_wait_ns': int(st.io_wait_ns),
            'compute_ns': int(st.compute_ns),
            'weights_bytes_read_logical': logical,
            'tokens_evaluated': int(st.tokens_evaluated),
            'prefill_chunks': int(st.prefill_chunks),
            'budget_peak_bytes': int(st.budget_peak_bytes),
            'budget_rejected': int(st.budget_rejected),
            'logits': {'all_finite': finite, 'argmax_token': argmax_i,
                       'argmax_logit': round(float(argmax_v), 6),
                       'sha256_raw_le_f32': logits_sha},
        },
        'breakdown': {
            'embedding': {'wall_ms': round(prof.embed_ns / 1e6, 3),
                          'bytes_read': int(prof.embed_bytes),
                          'tiles': int(prof.embed_tiles)},
            'recurrent': {'wall_ms': round(rec_ns / 1e6, 3),
                          'bytes_read': rec_bytes, 'tiles': rec_tiles},
            'attention': {'wall_ms': round(attn_ns / 1e6, 3),
                          'bytes_read': attn_bytes, 'tiles': attn_tiles},
            'final_norm': {'wall_ms': round(prof.final_norm_ns / 1e6, 3),
                           'bytes_read': int(prof.final_norm_bytes)},
            'tied_head': {'wall_ms': round(prof.tied_head_ns / 1e6, 3),
                          'bytes_read': int(prof.tied_head_bytes),
                          'tiles': int(prof.tied_head_tiles)},
            'profile_chunks': int(prof.chunks),
            'profile_tokens': int(prof.tokens),
        },
        'memory': {
            'budget_limit': int(budget_after_eval.total_limit),
            'budget_peak_total': int(budget_after_eval.total_peak),
            'budget_peak_by_category': {
                CAT_NAMES[i]: int(budget_after_eval.peak[i])
                for i in range(len(CAT_NAMES))},
            'budget_current_after_eval': int(budget_after_eval.total_current),
            'budget_current_after_close': int(budget_after_close.total_current),
            'rss_peak_kib': int(max(sampler.peak_rss_kib,
                                    status_after.get('VmHWM', 0))),
            'rss_hwm_kib': int(status_after.get('VmHWM', 0)),
            'rss_after_kib': int(status_after.get('VmRSS', 0)),
            'rss_anon_kib': int(status_after.get('RssAnon', 0)),
            'rss_file_kib': int(status_after.get('RssFile', 0)),
            'rss_shmem_kib': int(status_after.get('RssShmem', 0)),
            'vmrss_before_kib': int(status_before.get('VmRSS', 0)),
            'cgroup_path': cgroup_path(),
            'cgroup_memory_current_before': cgroup_read('memory.current'),
            'cgroup_memory_current_after': cgroup_read('memory.current'),
            'cgroup_memory_peak_observed': cg_peak,
            'cgroup_memory_sampled_peak': int(sampler.peak_cgroup_bytes),
            'cgroup_memory_events_delta': diff_delta(
                cg_events_before, cg_events_after),
            'cgroup_memory_swap_before': cg_swap_before,
            'cgroup_memory_swap_after': cg_swap_after,
            'mem_available_before_kib': int(mi_before.get('MemAvailable', 0)),
            'mem_available_min_kib': int(sampler.min_mem_available_kib or 0),
            'mem_available_after_kib': int(mi_after.get('MemAvailable', 0)),
            'mem_free_before_kib': int(mi_before.get('MemFree', 0)),
            'mem_free_after_kib': int(mi_after.get('MemFree', 0)),
            'cached_before_kib': int(mi_before.get('Cached', 0)),
            'cached_after_kib': int(mi_after.get('Cached', 0)),
            'swap_free_before_kib': int(mi_before.get('SwapFree', 0)),
            'swap_free_min_kib': int(sampler.min_swap_free_kib or 0),
            'swap_free_after_kib': int(mi_after.get('SwapFree', 0)),
            'sampler_samples': int(sampler.samples),
            'swap_note': 'host swap is zram0; no custom swap manager; '
                         'MemorySwapMax=0 confines this run cgroup',
        },
        'storage': {
            'cache_residency_before': cache_before,
            'cache_drop': drop,
            'cache_residency_conditioned': cache_conditioned,
            'cache_residency_after': cache_after,
            'eval_io': eval_io,
            'run_io': run_io,
            'physical_read_bytes_eval': physical,
            'logical_bytes_rchar_eval': rchar,
            'weights_bytes_logical': logical,
            'cache_served_bytes_estimate': hits_est,
            'cache_hit_ratio_estimate': round(hits_est / logical, 4)
                if logical else None,
            'physical_read_bytes_per_logical': round(physical / logical, 4)
                if logical else None,
            'major_faults_run': run_ru['majflt'],
            'minor_faults_run': run_ru['minflt'],
            'context_switches_run': {
                'voluntary': run_ru['nvcsw'],
                'involuntary': run_ru['nivcsw']},
            'major_faults_eval': eval_ru['majflt'],
            'minor_faults_eval': eval_ru['minflt'],
            'context_switches_eval': {
                'voluntary': eval_ru['nvcsw'],
                'involuntary': eval_ru['nivcsw']},
            'psi_memory_eval_delta_us': psi_ev,
            'psi_memory_after': psi_after,
            'vmstat_eval_delta': diff_delta(vmstat_before_eval,
                                            vmstat_after_eval),
            'swap_before': swap_before,
            'swap_after': swap_after,
            'swap_pswpin_delta': (
                (swap_after.get('vmstat_pswpin') or 0) -
                (swap_before.get('vmstat_pswpin') or 0)),
            'swap_pswpout_delta': (
                (swap_after.get('vmstat_pswpout') or 0) -
                (swap_before.get('vmstat_pswpout') or 0)),
        },
        'notes': [
            '/proc/self/io read_bytes counts block-device bytes; rchar counts '
            'bytes returned by read syscalls. cache_served_bytes_estimate = '
            'max(0, logical - physical_read_bytes_eval).',
            'Page cache faulted from the model is charged to the run cgroup '
            'and is reclaimable; it is not engine-managed memory.',
            'Host swap is zram0 (configured by the host, not by MicroMaxxer); '
            'runs use MemorySwapMax=0 so any host swap activity is not from '
            'this scope.',
        ],
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'label': args.label, 'out': args.out}), flush=True)


def build_configs():
    base = dict(capacity=128, workers=2, buffers=2, tile=1 << 20,
                chunk=16, fadvise='none', tokens='9707,11')
    cfgs = []

    def add(label, cache='keep', **kw):
        d = dict(base)
        d.update(kw)
        d.update(label=label, cache_mode=cache)
        cfgs.append(d)

    # Cold-ish vs warm and runtime posix_fadvise modes.
    add('cold_default', cache='drop')
    add('cold_sequential', cache='drop', fadvise='sequential')
    add('cold_willneed', cache='drop', fadvise='willneed')
    add('warm_default_first', cache='keep')
    add('warm_default_repeat', cache='keep')
    add('warm_sequential', cache='keep', fadvise='sequential')
    add('warm_willneed', cache='keep', fadvise='willneed')
    add('warm_noreuse', cache='keep', fadvise='noreuse')
    add('warm_dontneed_after', cache='keep', fadvise='dontneed_after')
    # Worker/buffer sweep at default 1 MiB tile.
    add('workers1_buffers1', workers=1, buffers=1)
    add('workers1_buffers2', workers=1, buffers=2)
    add('workers2_buffers1', workers=2, buffers=1)
    # Tile-size sweep at 2 workers / 2 buffers.
    add('tile_256k', tile=256 << 10)
    add('tile_512k', tile=512 << 10)
    add('tile_2m', tile=2 << 20)
    add('tile_4m', tile=4 << 20)
    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=str(REAL_MODEL))
    ap.add_argument('--build-dir', default=str(ROOT / 'build-v06'))
    ap.add_argument('--out', default=str(ROOT / 'results' /
                                         'v07-memory-benchmarks.json'))
    ap.add_argument('--work-dir', default=None)
    ap.add_argument('--child', action='store_true')
    # child-only args
    ap.add_argument('--label', default='run')
    ap.add_argument('--cache', default='keep')
    ap.add_argument('--fadvise', default='none', choices=FADVISE_MODES)
    ap.add_argument('--capacity', type=int, default=128)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--buffers', type=int, default=2)
    ap.add_argument('--tile', type=int, default=1 << 20)
    ap.add_argument('--chunk', type=int, default=16)
    ap.add_argument('--tokens', default='9707,11')
    args = ap.parse_args()
    if args.child:
        child_run(args)
        return

    if not Path(args.model).exists():
        raise SystemExit(f'missing model: {args.model}')
    out_path = Path(args.out)
    work = Path(args.work_dir) if args.work_dir else \
        (ROOT / 'results' / 'v07-memory-runs')
    work.mkdir(parents=True, exist_ok=True)

    # Host metadata.
    try:
        cpu_model = None
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    cpu_model = line.split(':', 1)[1].strip()
                    break
    except OSError:
        cpu_model = None

    cfgs = build_configs()
    runs = []
    t_start = time.time()
    for cfg in cfgs:
        label = cfg.pop('label')
        cache_mode = cfg.pop('cache_mode')
        child_out = work / f'{label}.json'
        cmd = [sys.executable, str(Path(__file__).resolve()), '--child',
               '--model', args.model, '--build-dir', args.build_dir,
               '--out', str(child_out), '--label', label,
               '--cache', cache_mode] + sum(
            ([f'--{k}', str(v)] for k, v in cfg.items()), [])
        print(f'RUN {label} ...', flush=True)
        cp = subprocess.run(cmd, capture_output=True, text=True)
        if cp.returncode != 0:
            print(cp.stdout)
            print(cp.stderr)
            raise SystemExit(f'child {label} failed rc={cp.returncode}')
        data = json.loads(child_out.read_text())
        data['config']['label'] = label
        runs.append(data)
        ev = data['eval']
        stor = data['storage']
        print(f"  wall={ev['measured_eval_ns']/1e9:.2f}s "
              f"phys={stor['physical_read_bytes_eval']/1e6:.1f}MB "
              f"hit_est={stor['cache_hit_ratio_estimate']:.2f} "
              f"rss={data['memory']['rss_hwm_kib']//1024}MiB "
              f"cg_peak={(data['memory']['cgroup_memory_peak_observed'] or 0)>>20}MB",
              flush=True)

    base = runs[0] if runs else None
    sha_set = {r['eval']['logits']['sha256_raw_le_f32'] for r in runs}
    argmax_set = {r['eval']['logits']['argmax_token'] for r in runs}
    # Compact comparison table + full runs.
    compact = []
    for r in runs:
        e = r['eval']
        s = r['storage']
        m = r['memory']
        cache = s['cache_residency_after']
        compact.append({
            'label': r['config']['label'],
            'cache_mode': r['config']['cache_mode'],
            'fadvise': r['config']['fadvise'],
            'workers': r['config']['workers'],
            'buffers': r['config']['buffers'],
            'tile_bytes': r['config']['tile_bytes'],
            'wall_s': round(e['measured_eval_ns'] / 1e9, 3),
            'io_s': round(e['io_ns'] / 1e9, 3),
            'io_wait_s': round(e['io_wait_ns'] / 1e9, 3),
            'compute_s': round(e['compute_ns'] / 1e9, 3),
            'logical_bytes': e['weights_bytes_read_logical'],
            'physical_read_bytes': s['physical_read_bytes_eval'],
            'rchar_bytes': s['logical_bytes_rchar_eval'],
            'cache_hit_ratio_estimate': s['cache_hit_ratio_estimate'],
            'major_faults_run': s['major_faults_run'],
            'minor_faults_run': s['minor_faults_run'],
            'psi_memory_some_delta_us': s['psi_memory_eval_delta_us'].get('some'),
            'psi_memory_full_delta_us': s['psi_memory_eval_delta_us'].get('full'),
            'budget_peak_bytes': m['budget_peak_total'],
            'rss_hwm_kib': m['rss_hwm_kib'],
            'cgroup_sampled_peak_bytes': m['cgroup_memory_sampled_peak'],
            'cgroup_peak_observed_bytes': m['cgroup_memory_peak_observed'],
            'cgroup_events_delta': m['cgroup_memory_events_delta'],
            'mem_available_min_kib': m['mem_available_min_kib'],
            'swap_pswpin_delta': s['swap_pswpin_delta'],
            'swap_pswpout_delta': s['swap_pswpout_delta'],
            'cache_resident_before': s['cache_residency_before'].get('resident_bytes'),
            'cache_resident_conditioned': s['cache_residency_conditioned'].get('resident_bytes'),
            'cache_resident_after': cache.get('resident_bytes'),
            'cache_resident_after_fraction': cache.get('resident_fraction'),
            'sha256': e['logits']['sha256_raw_le_f32'],
        })
    result = {
        'schema': 'micromaxxer-v07-memory-bench-v1',
        'generated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'elapsed_s': round(time.time() - t_start, 2),
        'host': {'platform': platform.platform(),
                 'machine': platform.machine(),
                 'cpu_model': cpu_model,
                 'cpu_count': os.cpu_count(),
                 'meminfo_before': _all_meminfo(),
                 'swap_before': swap_info(),
                 'psi_memory_before': psi_memory()},
        'method': {
            'child_per_run': True,
            'model_read_only': True,
            'cache_conditioning': 'POSIX_FADV_DONTNEED on model fd for drop; keep otherwise',
            'fadvise_env': 'MMX_V06_FADVISE (none/sequential/willneed/noreuse/dontneed_after)',
            'budget_limit_bytes': 256 << 20,
            'cgroup_note': 'runs executed under scripts/v06-safe-run.sh with MemorySwapMax=0; '
                           'cgroup_memory_peak_observed is the scope-wide monotonic '
                           'memory.peak value, cgroup_memory_sampled_peak is the '
                           'per-run sampled memory.current peak',
            'tokens': [9707, 11],
            'capacity': 128,
        },
        'all_logits_sha256_identical': len(sha_set) == 1,
        'all_argmax_identical': len(argmax_set) == 1,
        'argmax_tokens': sorted(argmax_set),
        'comparison': compact,
        'runs': runs,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + '\n')
    print(f'wrote {out_path} elapsed={result["elapsed_s"]}s '
          f'identical_logits={result["all_logits_sha256_identical"]}')


if __name__ == '__main__':
    main()
