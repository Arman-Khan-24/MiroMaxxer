#!/usr/bin/env python3
"""MicroMaxxer v0.9 Stage 2B2 hot/cold KV benchmark driver.

Tier A (KV attention microbenchmark, no model):
  Synthetic committed cold blocks; for every valid matrix config and every
  context 128/512/1024/2048/4096 builds a real coordinator (bounded hot INT8
  cache + Stage 2A cold store + batched cold attention) and compares all-six-
  layer attention against an all-resident v0.8 INT8 cache at the same logical
  context. Reports per-token decode (P=1) and per-chunk prefill (P=16, both
  total and amortized per token) latency, store bytes read, CRC/IO/arith time,
  exact C/K demotions, marker/record/file bytes, scratch/meta budget, VmRSS/
  VmHWM, cgroup memory and host memory. Warm passes and best-effort cold-disk
  passes (fsync + posix_fadvise DONTNEED on a separate fd, store file only)
  are separated. No full-model tok/s claim is made from Tier A.

Tier B (real-model session end-to-end, optional):
  Actual 2B model; resident v0.8 INT8 session vs opt-in v0.9 hot/cold session
  at the requested feasible contexts; measures logits difference, eval wall,
  tokens/s, budget/RSS/cgroup, cold store I/O/CRC, demotions, marker/record
  bytes. Only contexts actually completed are reported.

The valid matrix satisfies the hard rules checked below:
  H >= E + Pmax (Pmax = 16), E >= B, E % B == 0.
Invalid combinations are documented in the JSON and excluded (T7 covers
engine create rejection). Run under scripts/v06-safe-run.sh; disposable cold
files live in a unique subdirectory of WORK_DIR and are removed at exit.
"""
import argparse
import ctypes as c
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from v06_common import (  # noqa: E402
    EvalStats, F32P, MMX_OK, VOCAB,
)
from v08_common import KIND_INT8  # noqa: E402
from v09_common import (  # noqa: E402
    STORE_HEADER_BYTES, STORE_MARKER_HEADER_BYTES,
    STORE_PAYLOAD_BYTES_PER_TOKEN, STORE_RECORD_HEADER_BYTES,
)
from v09_session_common import (  # noqa: E402
    ExtStats, InternalShim, V09Harness, V09Info, align64,
)

PMAX = 16
CONTEXTS = (128, 512, 1024, 2048, 4096)
LAYERS = 6
HEADS = 8
HEAD_DIM = 256
WIDTH = 512
HIDDEN = HEADS * HEAD_DIM  # 2048
DESC_BYTES = 64
REC_HDR = STORE_RECORD_HEADER_BYTES  # 144
MKR_HDR = STORE_MARKER_HEADER_BYTES  # 64

# Valid benchmark matrix from the Stage 2B2 design (Phase 4).
VALID_MATRIX = (
    (16, 64, 256),    # small-block stress; highest marker overhead
    (64, 128, 256),   # tight hot window
    (64, 256, 512),   # default
    (64, 256, 1024),
    (64, 512, 1024),
    (256, 256, 512),
    (256, 512, 1024),
)

EXCLUDED_COMBOS = (
    (64, 256, 256, 'H < E + Pmax (256 < 272)'),
    (256, 256, 256, 'H < E + Pmax (256 < 272)'),
    (16, 256, 256, 'H < E + Pmax (256 < 272)'),
    (64, 512, 256, 'H < E + Pmax (256 < 528)'),
    (64, 512, 512, 'H < E + Pmax (512 < 528)'),
    (256, 1024, 1024, 'H < E + Pmax (1024 < 1040)'),
    (64, 96, 256, 'E % B != 0 (96 % 64 != 0)'),
    (64, 32, 256, 'E < B (32 < 64)'),
    (300, 300, 1024, 'B > 256'),
    (64, 256, 5000, 'H > context_capacity 4096'),
)


def is_valid_config(B, E, H, Pmax=PMAX, context_capacity=4096):
    return (1 <= B <= 256 and E >= B and E % B == 0 and
            H >= E + Pmax and H <= context_capacity)


def validate_matrix():
    for (B, E, H) in VALID_MATRIX:
        assert is_valid_config(B, E, H), (B, E, H)
    for (B, E, H, why) in EXCLUDED_COMBOS:
        assert not is_valid_config(B, E, H), (B, E, H, why)


def read_proc_status_kb(name):
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith(name + ':'):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def host_meminfo():
    out = {}
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, rest = line.split(':', 1)
            if key in ('MemTotal', 'MemFree', 'MemAvailable', 'SwapTotal',
                       'SwapFree', 'Dirty', 'Writeback', 'Cached'):
                out[key] = int(rest.split()[0])
    except OSError:
        pass
    return out


def cgroup_memory():
    out = {}
    try:
        lines = Path('/proc/self/cgroup').read_text().strip().splitlines()
        rel = ''
        for line in lines:
            parts = line.split(':')
            if len(parts) == 3 and parts[0] == '0':
                rel = parts[2]
                break
        base = Path('/sys/fs/cgroup') / rel.lstrip('/')
        for key, fname in (('current_bytes', 'memory.current'),
                           ('peak_bytes', 'memory.peak'),
                           ('max_bytes', 'memory.max'),
                           ('swap_current_bytes', 'memory.swap.current')):
            f = base / fname
            if f.exists():
                txt = f.read_text().strip()
                out[key] = txt if txt == 'max' else int(txt)
        stat = base / 'memory.stat'
        if stat.exists():
            for line in stat.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[0] in (
                        'anon', 'file', 'kernel', 'slab', 'shmem'):
                    out['stat_' + parts[0]] = int(parts[1])
        out['path'] = str(base)
    except OSError:
        pass
    return out


def memory_snapshot(label):
    return {
        'label': label,
        'proc_vm_rss_kb': read_proc_status_kb('VmRSS'),
        'proc_vm_hwm_kb': read_proc_status_kb('VmHWM'),
        'cgroup': cgroup_memory(),
        'host_meminfo_kb': host_meminfo(),
    }


def mount_info(path):
    out = {'path': str(path)}
    try:
        st = os.statvfs(str(path))
        out['f_bsize'] = st.f_bsize
        out['f_frsize'] = st.f_frsize
        out['f_blocks'] = st.f_blocks
        out['f_bavail'] = st.f_bavail
    except OSError:
        pass
    target = os.path.realpath(str(path))
    best = ('', '', '')
    try:
        for line in Path('/proc/mounts').read_text().splitlines():
            parts = line.split()
            if len(parts) < 3:
                continue
            dev, mnt, fstype = parts[0], parts[1].replace('\\040', ' '), parts[2]
            mp = os.path.realpath(mnt)
            if target == mp or target.startswith(mp.rstrip('/') + '/'):
                if len(mp) > len(best[0]):
                    best = (mp, dev, fstype)
        if best and best[0] != '':
            out['mount_point'], out['device'], out['fstype'] = best
            dev = Path(best[1]).name
            candidates = []
            if dev:
                candidates.append(f'/sys/block/{dev}/queue/rotational')
                try:
                    resolved = os.path.realpath(f'/sys/class/block/{dev}')
                    parent = Path(resolved).parent.name
                    if parent and parent != 'block':
                        candidates.append(
                            f'/sys/block/{parent}/queue/rotational')
                except OSError:
                    pass
            for cand in candidates:
                p = Path(cand)
                if p.exists():
                    out['rotational'] = p.read_text().strip()
                    out['rotational_sysfs'] = cand
                    break
    except OSError:
        pass
    try:
        out['findmnt'] = subprocess.check_output(
            ['findmnt', '-T', str(path), '-o',
             'TARGET,SOURCE,FSTYPE,OPTIONS', '-n'],
            text=True, timeout=5).strip()
    except Exception:
        pass
    return out


def ns_stats(samples):
    if not samples:
        return {}
    s = sorted(int(x) for x in samples)
    n = len(s)
    return {
        'count': n,
        'min': s[0],
        'median': statistics.median(s),
        'mean': sum(s) / n,
        'p95': s[min(n - 1, int(0.95 * (n - 1)))],
        'max': s[-1],
    }


def best_effort_cold(path):
    fd = os.open(str(path), os.O_RDWR)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def proc_io():
    out = {}
    try:
        for line in Path('/proc/self/io').read_text().splitlines():
            key, rest = line.split(':', 1)
            if key in ('rchar', 'wchar', 'read_bytes', 'write_bytes'):
                out[key] = int(rest.strip())
    except OSError:
        pass
    return out


def budget_dict(bs):
    return {
        'total_current': bs.total_current,
        'total_peak': bs.total_peak,
        'current': list(bs.current),
        'peak': list(bs.peak),
        'rejected_reservations': bs.rejected_reservations,
    }


def make_templates(P=PMAX):
    """Deterministic small float K/V rows reused for every synthetic chunk."""
    ks = []
    vs = []
    for l in range(LAYERS):
        ka = (c.c_float * (P * WIDTH))()
        va = (c.c_float * (P * WIDTH))()
        for i in range(P * WIDTH):
            ka[i] = 0.001 * (((i * 7 + l * 13) % 29) - 14)
            va[i] = 0.001 * (((i * 11 + l * 5) % 31) - 15)
        ks.append(ka)
        vs.append(va)
    q = (c.c_float * (P * HIDDEN))()
    for i in range(P * HIDDEN):
        q[i] = 0.001 * (((i * 5 + 3) % 23) - 11)
    out = (c.c_float * (P * HIDDEN))()
    return ks, vs, q, out


def track_io_before():
    return proc_io()


def io_delta(before):
    after = proc_io()
    return {k: after.get(k, 0) - before.get(k, 0) for k in after}


def hc_info(shim, handle, logical_length):
    st = V09Info()
    rc = shim.L.mmx_test_hc_info(handle, logical_length, 0, c.byref(st))
    if rc != MMX_OK:
        raise RuntimeError(f'mmx_test_hc_info rc={rc}')
    return st


def info_dict(st):
    out = {}
    for name in st._fields_:
        key = name[0]
        val = getattr(st, key)
        out[key] = val
    return out


def geometry_from_info(st):
    K = st.demotions
    B = st.block_tokens
    E = st.evict_tokens
    C = st.cold_tokens
    rec = st.cold_record_bytes
    mark = st.cold_marker_bytes
    exp_marker = 0
    if K:
        # D == E for the benchmark matrix (H multiple of B, need <= E).
        exp_marker = (K * MKR_HDR + DESC_BYTES * LAYERS * (E // B) *
                      (K * (K + 1) // 2))
    return {
        'C': C,
        'hot_tokens': st.hot_tokens,
        'logical_length': st.logical_length,
        'K_demotions': K,
        'demoted_tokens': st.demoted_tokens,
        'cold_blocks_per_layer': C // B if B else 0,
        'cold_committed_blocks': st.cold_committed_blocks,
        'cold_file_bytes': st.cold_file_bytes,
        'cold_record_bytes': rec,
        'cold_marker_bytes': mark,
        'cold_marker_bytes_formula': exp_marker,
        'cold_marker_formula_match': bool(mark == exp_marker),
        'marker_fraction_of_records': (mark / rec) if rec else 0.0,
        'cold_generation': st.cold_generation,
        'cold_committed_token_end': st.cold_committed_token_end,
        'hot_data_bytes': st.hot_data_bytes,
        'hot_metadata_bytes': st.hot_metadata_bytes,
        'hot_scratch_bytes': st.hot_scratch_bytes,
        'hot_capacity': st.hot_capacity,
        'cold_store_meta_bytes': st.cold_store_meta_bytes,
        'cold_store_scratch_bytes': st.cold_store_scratch_bytes,
        'cold_attention_meta_bytes': st.cold_attention_meta_bytes,
        'cold_attention_scratch_bytes': st.cold_attention_scratch_bytes,
        'coordinator_meta_bytes': st.coordinator_meta_bytes,
        'undo_records_max': st.undo_records_max,
        'undo_bytes_peak': st.undo_bytes_peak,
        'undo_bytes_last_eval': st.undo_bytes_last_eval,
        'savepoint_aborts': st.cold_savepoint_aborts,
        'resets': st.cold_resets,
    }


def measure_coord_pass(shim, handle, logical_length, ctx, P, ks, vs, q,
                       out, cold_path=None, cold=False):
    if cold and cold_path is not None:
        best_effort_cold(cold_path)
    before = hc_info(shim, handle, logical_length)
    io_before = track_io_before()
    t0 = time.perf_counter_ns()
    for l in range(LAYERS):
        rc = shim.hc_attention(handle, l, q, ctx, ks[l], vs[l], P, out)
        if rc != MMX_OK:
            raise RuntimeError(f'hc_attention layer={l} P={P} rc={rc}')
    wall_ns = time.perf_counter_ns() - t0
    after = hc_info(shim, handle, logical_length)
    io = io_delta(io_before)

    def d(name):
        return getattr(after, name) - getattr(before, name)

    return {
        'P': P,
        'layers': LAYERS,
        'wall_ns': wall_ns,
        'per_token_wall_ns': wall_ns / P,
        'cold_bytes_read': d('cold_bytes_read'),
        'cold_read_calls': d('cold_read_calls'),
        'cold_store_io_ns': d('cold_io_ns'),
        'cold_store_checksum_ns': d('cold_checksum_ns'),
        'cold_attn_bytes_read': d('cold_attention_bytes_read'),
        'cold_attn_io_ns': d('cold_attention_io_ns'),
        'cold_attn_read_io_ns': d('cold_attention_read_io_ns'),
        'cold_attn_checksum_ns': d('cold_attention_checksum_ns'),
        'cold_attn_attention_ns': d('cold_attention_ns'),
        'cold_attn_wrapper_ns': d('cold_attention_read_io_ns') +
                                d('cold_attention_checksum_ns'),
        'cold_blocks_read': d('cold_blocks_read'),
        'cold_attention_last_blocks': after.cold_attention_last_blocks,
        'cold_chunk_decode_calls': d('chunk_decode_calls'),
        'hot_attention_calls': d('hot_attention_calls'),
        'hot_attention_ns': d('hot_attention_ns'),
        'proc_io_rchar': io.get('rchar', 0),
        'proc_io_read_bytes': io.get('read_bytes', 0),
        'proc_io_wchar': io.get('wchar', 0),
        'proc_io_write_bytes': io.get('write_bytes', 0),
        'total_proc_io_delta': io,
    }


def measure_resident_pass(h, cache, ctx, P, ks, vs, q, out):
    before = h.inspect_cache(cache)[1]
    t0 = time.perf_counter_ns()
    for l in range(LAYERS):
        rc = h.kv_attention(cache, l, q, ctx, ks[l], vs[l], P, out)
        if rc != MMX_OK:
            raise RuntimeError(f'resident attention layer={l} P={P} rc={rc}')
    wall_ns = time.perf_counter_ns() - t0
    after = h.inspect_cache(cache)[1]
    return {
        'P': P,
        'layers': LAYERS,
        'wall_ns': wall_ns,
        'per_token_wall_ns': wall_ns / P,
        'hot_attention_ns': after.attention_ns - before.attention_ns,
        'hot_query_count': after.query_count - before.query_count,
    }


def summarize_passes(passes, extra_fields=()):
    out = {'passes': passes}
    common = ('wall_ns', 'per_token_wall_ns', 'cold_bytes_read',
              'cold_attn_bytes_read', 'cold_attn_io_ns',
              'cold_attn_read_io_ns', 'cold_attn_checksum_ns',
              'cold_attn_attention_ns', 'cold_attn_wrapper_ns',
              'cold_store_io_ns', 'cold_store_checksum_ns',
              'cold_blocks_read', 'proc_io_read_bytes',
              'proc_io_write_bytes', 'hot_attention_ns')
    fields = tuple(dict.fromkeys(common + tuple(extra_fields)))
    for f in fields:
        vals = [p[f] for p in passes if f in p]
        if vals:
            out[f] = ns_stats(vals)
    return out


def run_coord_suite(h, shim, handle, logical_length, ctx, ks, vs, q, out,
                    cold_path, runs):
    res = {}
    for P in (1, PMAX):
        # Warm up once unrecorded, then recorded warm passes.
        measure_coord_pass(shim, handle, logical_length, ctx, P, ks, vs, q,
                           out)
        warm = [measure_coord_pass(shim, handle, logical_length, ctx, P,
                                   ks, vs, q, out)
                for _ in range(runs)]
        # Best-effort cold pass for the cold store file (even at C=0 this is
        # cheap and measures zero disk reads honestly).
        cold = []
        for _ in range(runs):
            cold.append(measure_coord_pass(
                shim, handle, logical_length, ctx, P, ks, vs, q, out,
                cold_path=cold_path, cold=True))
        res[f'P{P}'] = {
            'warm': summarize_passes(warm),
            'best_effort_cold': summarize_passes(cold),
        }
    return res


def run_resident_suite(h, budget, ctx, ks, vs, q, out, runs):
    cap = ctx + PMAX
    rc, cache, err = h.kv_cache(budget, KIND_INT8, cap)
    if rc != MMX_OK:
        raise RuntimeError(f'resident kv_cache rc={rc} err={err}')
    try:
        L = 0
        while L < ctx:
            n = min(PMAX, ctx - L)
            rc = h.kv_append(cache, L, n, ks, vs)
            if rc != MMX_OK:
                raise RuntimeError(f'resident kv_append L={L} rc={rc}')
            L += n
        res = {}
        for P in (1, PMAX):
            measure_resident_pass(h, cache, ctx, P, ks, vs, q, out)
            warm = [measure_resident_pass(h, cache, ctx, P, ks, vs, q, out)
                    for _ in range(runs)]
            res[f'P{P}'] = {'warm': summarize_passes(warm)}
        insp = h.inspect_cache(cache)[1]
        return res, {
            'capacity': insp.capacity,
            'data_bytes': insp.data_bytes,
            'metadata_bytes': insp.metadata_bytes,
            'scratch_bytes': insp.scratch_bytes,
            'bytes_per_token': insp.bytes_per_token,
        }
    finally:
        h.lib.mmx_kv_cache_destroy(cache)


def tier_a(h, shim, args, result):
    validate_matrix()
    tmp_root = Path(tempfile.mkdtemp(prefix='mmx-v09-hotcold-tierA-',
                                     dir=str(args.work_dir)))
    result['tier_a'] = {
        'valid_matrix': [{'B': b, 'E': e, 'H': hm} for b, e, hm in
                         VALID_MATRIX],
        'excluded_combinations': [
            {'B': b, 'E': e, 'H': hm, 'reason': why}
            for b, e, hm, why in EXCLUDED_COMBOS],
        'matrix_rules': 'H >= E + 16; E >= B; E % B == 0; H <= capacity 4096',
        'contexts': list(args.contexts),
        'runs': args.runs,
        'work_dir': str(args.work_dir),
        'temp_dir_used': str(tmp_root),
        'backing': mount_info(tmp_root),
        'conditioning_note': (
            'Warm passes repeat immediately. Best-effort cold passes call '
            'fsync + posix_fadvise(POSIX_FADV_DONTNEED) on a separate fd for '
            'the cold store file only; no global page cache drop, no O_DIRECT, '
            'no io_uring. Advisory only; kernel readahead/reclaim and other '
            'processes may affect values. Tier A is synthetic-block attention '
            'only: no model weights, no tok/s claim.'),
        'results': {},
        'resident_baselines': {},
    }
    budget = h.budget(total=1 << 30, limits=[256 << 20] * 9)
    ks, vs, q, out = make_templates(PMAX)
    try:
        for ctx in args.contexts:
            # Resident all-in-RAM INT8 attention baseline at this context.
            t0 = time.perf_counter_ns()
            resident, resident_layout = run_resident_suite(
                h, budget, ctx, ks, vs, q, out, args.runs)
            resident_build_ns = time.perf_counter_ns() - t0
            result['tier_a']['resident_baselines'][f'ctx{ctx}'] = {
                'context_tokens': ctx,
                'layout': resident_layout,
                'build_and_measure_ns': resident_build_ns,
                **resident,
            }
            bstats = h.budget_stats(budget)
            if bstats.total_current != 0:
                raise RuntimeError(
                    f'budget leak after resident ctx={ctx}: '
                    f'{bstats.total_current}')

            for (B, E, H) in VALID_MATRIX:
                key = f'B{B}_E{E}_H{H}_ctx{ctx}'
                path = tmp_root / f'{key}.mmxcold'
                handle = c.c_void_p()
                cap_capacity = max(args.contexts)
                max_blocks = LAYERS * ((cap_capacity + B - 1) // B)
                mem_before = memory_snapshot('before_build')
                t_build0 = time.perf_counter_ns()
                rc = shim.L.mmx_test_hc_create(
                    budget, cap_capacity, H, B, E, PMAX, max_blocks,
                    os.fsencode(str(path)), c.byref(handle))
                if rc != MMX_OK:
                    raise RuntimeError(
                        f'hc_create {key} rc={rc}')
                L = 0
                while L < ctx:
                    n = min(PMAX, ctx - L)
                    rc = shim.L.mmx_test_hc_begin(handle, L)
                    if rc != MMX_OK:
                        raise RuntimeError(f'hc_begin {key} L={L} rc={rc}')
                    rc = shim.hc_append(handle, L, n, ks, vs)
                    if rc != MMX_OK:
                        raise RuntimeError(f'hc_append {key} L={L} rc={rc}')
                    rc = shim.L.mmx_test_hc_commit(handle)
                    if rc != MMX_OK:
                        raise RuntimeError(f'hc_commit {key} L={L} rc={rc}')
                    L += n
                build_ns = time.perf_counter_ns() - t_build0
                # Flush newly written cold data before timing passes.
                fd = os.open(str(path), os.O_RDWR)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
                st = hc_info(shim, handle, ctx)
                geom = geometry_from_info(st)
                mem_after = memory_snapshot('after_build')
                bstats = h.budget_stats(budget)
                rc, ext = shim.ext_stats(shim.L.mmx_test_hc_store(handle))
                if rc != MMX_OK:
                    raise RuntimeError(f'ext_stats {key} rc={rc}')
                suite = run_coord_suite(
                    h, shim, handle, ctx, ctx, ks, vs, q, out, path, args.runs)
                finfo = hc_info(shim, handle, ctx)
                rc, ext_final = shim.ext_stats(shim.L.mmx_test_hc_store(handle))
                res_entry = {
                    'config': {'B': B, 'E': E, 'H': H, 'Pmax': PMAX},
                    'context_tokens': ctx,
                    'geometry': geom,
                    'build_ns': build_ns,
                    'build_and_measure_ns': None,
                    'scratch_meta': {
                        'coordinator_meta_bytes': st.coordinator_meta_bytes,
                        'cold_store_meta_bytes': st.cold_store_meta_bytes,
                        'cold_store_scratch_bytes':
                            st.cold_store_scratch_bytes,
                        'cold_attention_meta_bytes':
                            st.cold_attention_meta_bytes,
                        'cold_attention_scratch_bytes':
                            st.cold_attention_scratch_bytes,
                        'undo_records_max': st.undo_records_max,
                        'undo_bytes_peak': st.undo_bytes_peak,
                    },
                    'hot_cold_bytes': {
                        'hot_data_bytes': st.hot_data_bytes,
                        'hot_length': st.hot_tokens,
                        'hot_capacity': st.hot_capacity,
                        'cold_file_bytes': st.cold_file_bytes,
                        'cold_record_bytes': st.cold_record_bytes,
                        'cold_marker_bytes': st.cold_marker_bytes,
                        'cold_tokens': st.cold_tokens,
                    },
                    'budget_after_build': budget_dict(bstats),
                    'memory_before_build': mem_before,
                    'memory_after_build': mem_after,
                    'store_ext_before': {n: getattr(ext, n)
                                         for n, _ in ExtStats._fields_},
                    'store_ext_final': {n: getattr(ext_final, n)
                                        for n, _ in ExtStats._fields_},
                    'attention': suite,
                    'resident_ref': f'ctx{ctx}',
                    'resident_comparison': {
                        f'P{P}': {
                            'hot_cold_warm_median_ns':
                                suite[f'P{P}']['warm']['wall_ns']['median'],
                            'resident_warm_median_ns':
                                resident[f'P{P}']['warm']['wall_ns']['median'],
                            'ratio_hot_cold_over_resident':
                                (suite[f'P{P}']['warm']['wall_ns']['median'] /
                                 resident[f'P{P}']['warm']['wall_ns']['median']),
                        } for P in (1, PMAX)},
                    'final_info': info_dict(finfo),
                }
                result['tier_a']['results'][key] = res_entry
                print(
                    f'[tierA] {key}: C={geom["C"]} K={geom["K_demotions"]} '
                    f'marker={geom["cold_marker_bytes"]}B '
                    f'rec={geom["cold_record_bytes"]}B '
                    f'P1 warm={suite["P1"]["warm"]["wall_ns"]["median"]/1e6:.3f}ms '
                    f'cold={suite["P1"]["best_effort_cold"]["wall_ns"]["median"]/1e6:.3f}ms '
                    f'P16/tok warm={suite["P16"]["warm"]["per_token_wall_ns"]["median"]/1e6:.3f}ms '
                    f'cold={suite["P16"]["best_effort_cold"]["per_token_wall_ns"]["median"]/1e6:.3f}ms',
                    flush=True)
                shim.L.mmx_test_hc_destroy(handle)
                try:
                    path.unlink()
                except OSError:
                    pass
                bstats2 = h.budget_stats(budget)
                if bstats2.total_current != 0:
                    raise RuntimeError(
                        f'budget leak after {key}: '
                        f'{bstats2.total_current}')
        result['tier_a']['memory_snapshots'] = {
            'start': memory_snapshot('tier_a_start'),
            'end': memory_snapshot('tier_a_end'),
        }
        result['tier_a']['budget_end'] = budget_dict(
            h.budget_stats(budget))
        h.budget_destroy(budget)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def metrics_vec(a, b):
    la = [float(x) for x in a]
    lb = [float(x) for x in b]
    diffs = [x - y for x, y in zip(la, lb)]
    max_abs = max(abs(d) for d in diffs) if diffs else 0.0
    rms = (sum(d * d for d in diffs) / len(diffs)) ** 0.5 if diffs else 0.0
    nb = (sum(y * y for y in lb)) ** 0.5
    return {'max_abs': max_abs, 'rms': rms,
            'rel_rms': rms / nb if nb else 0.0}


def tier_b(h, shim, args, result):
    ctxs = [int(x) for x in args.e2e_contexts.split(',') if x.strip()]
    max_ctx = max(ctxs)
    model_path = Path(args.model)
    info = {
        'model_path': str(model_path),
        'requested_contexts': ctxs,
        'runs': args.e2e_runs,
        'e2e_config': {'B': args.e2e_B, 'E': args.e2e_E,
                       'H': args.e2e_H, 'prefill_chunk': PMAX},
        'note': ('Real-model session end-to-end; only completed contexts are '
                 'reported. No extrapolation. Tier B eval runs with warm '
                 'page cache only (no fsync/fadvise conditioning); resident '
                 'and hot/cold passes run sequentially in that order, so '
                 'page-cache state and order are confounds. Tier A carries '
                 'the warm vs best-effort cold-disk comparison.'),
        'results': {},
    }
    result['tier_b'] = info
    if not model_path.exists():
        info['skipped'] = 'model file missing'
        return
    if not is_valid_config(args.e2e_B, args.e2e_E, args.e2e_H,
                           context_capacity=max_ctx + PMAX):
        raise SystemExit(
            f'invalid e2e config B={args.e2e_B} E={args.e2e_E} '
            f'H={args.e2e_H}; must satisfy H>=E+{PMAX}, E>=B, E%B==0, '
            f'H<=capacity {max_ctx + PMAX}')
    tmp_root = Path(tempfile.mkdtemp(prefix='mmx-v09-hotcold-tierB-',
                                     dir=str(args.work_dir)))
    budget = h.budget(total=1 << 30, limits=[256 << 20] * 9)
    tokens = [(100 + i * 37) % 20000 for i in range(max_ctx)]
    try:
        cap = max_ctx + PMAX
        rc, model, err = h.open_model(
            budget, path=str(model_path), capacity=cap)
        if rc != MMX_OK:
            info['error'] = f'open_model rc={rc} err={err}'
            return
        try:
            info['model_info'] = {
                n: getattr(h.info(model), n)
                for n, _ in h.info(model)._fields_
            }
            info['backing'] = mount_info(tmp_root)
            for ctx in ctxs:
                toks = tokens[:ctx]
                entry = {'context_tokens': ctx}
                # --- resident v0.8 INT8 session ---------------------------
                resident_passes = []
                for pi in range(args.e2e_runs):
                    rc, sess, err = h.create_session_v08(
                        model, budget, kind=KIND_INT8,
                        prefill_chunk=PMAX)
                    if rc != MMX_OK:
                        entry['resident_error'] = f'create rc={rc} err={err}'
                        break
                    try:
                        mem0 = memory_snapshot('resident_before')
                        io0 = track_io_before()
                        t0 = time.perf_counter_ns()
                        rc9, lg, st = h.eval(sess, toks)
                        wall = time.perf_counter_ns() - t0
                        io = io_delta(io0)
                        mem1 = memory_snapshot('resident_after')
                        if rc9 != MMX_OK:
                            entry['resident_error'] = (
                                f'eval rc={rc9} err={st.error}')
                            break
                        insp = h.inspect_v08(sess)[1]
                        resident_passes.append({
                            'pass': pi,
                            'wall_ns': wall,
                            'tokens_per_s': (ctx * 1e9 / wall) if wall else 0,
                            'eval_stats': {
                                n: getattr(st, n) for n, _ in
                                st._fields_},
                            'session_inspect': {
                                n: getattr(insp, n) for n, _ in
                                insp._fields_},
                            'memory_before': mem0,
                            'memory_after': mem1,
                            'proc_io_delta': io,
                            'logits_head_argmax':
                                max(range(VOCAB), key=lambda i: lg[i]),
                            'logits_sha_note': 'float array held in memory',
                            'logits_sample': [float(lg[i])
                                              for i in range(0, VOCAB,
                                                             max(1, VOCAB // 16))],
                        })
                        entry['resident_logits'] = [float(x) for x in lg]
                    finally:
                        h.destroy_session(sess)
                entry['resident'] = resident_passes
                # --- v0.9 hot/cold session --------------------------------
                hot_passes = []
                cold_path = tmp_root / f'e2e_ctx{ctx}.mmxcold'
                for pi in range(args.e2e_runs):
                    if cold_path.exists():
                        cold_path.unlink()
                    mem0 = memory_snapshot('hotcold_before')
                    try:
                        rc, sess, err = h.create_session_v09(
                            model, budget, cold_path, prefill_chunk=PMAX,
                            hot_capacity=args.e2e_H,
                            block_tokens=args.e2e_B,
                            evict_tokens=args.e2e_E)
                        if rc != MMX_OK:
                            entry['hot_cold_error'] = (
                                f'create rc={rc} err={err}')
                            break
                        try:
                            rc_i, cfg_info = h.info_v09(sess)
                            io0 = track_io_before()
                            t0 = time.perf_counter_ns()
                            rc9, lg, st = h.eval(sess, toks)
                            wall = time.perf_counter_ns() - t0
                            io = io_delta(io0)
                            mem1 = memory_snapshot('hotcold_after')
                            if rc9 != MMX_OK:
                                entry['hot_cold_error'] = (
                                    f'eval rc={rc9} err={st.error}')
                                break
                            rc_i, insp = h.info_v09(sess)
                            hot_ptr = h.session_hot_cache(sess)
                            hot_insp = (h.inspect_cache(hot_ptr)[1]
                                        if hot_ptr else None)
                            pass_rec = {
                                'pass': pi,
                                'wall_ns': wall,
                                'tokens_per_s': (ctx * 1e9 / wall)
                                                if wall else 0,
                                'eval_stats': {
                                    n: getattr(st, n) for n, _ in
                                    st._fields_},
                                'info': info_dict(insp),
                                'hot_cache_inspect': (
                                    {n: getattr(hot_insp, n)
                                     for n, _ in hot_insp._fields_}
                                    if hot_insp else None),
                                'geometry': geometry_from_info(insp),
                                'memory_before': mem0,
                                'memory_after': mem1,
                                'proc_io_delta': io,
                                'budget': budget_dict(
                                    h.budget_stats(budget)),
                                'cold_file_on_disk_bytes': (
                                    cold_path.stat().st_size
                                    if cold_path.exists() else 0),
                                'logits_head_argmax':
                                    max(range(VOCAB),
                                        key=lambda i: lg[i]),
                                'logits_sample': [float(lg[i])
                                                  for i in range(
                                                      0, VOCAB,
                                                      max(1, VOCAB // 16))],
                            }
                            if 'resident_logits' in entry:
                                pass_rec['vs_resident_logits'] = metrics_vec(
                                    lg, entry['resident_logits'])
                            hot_passes.append(pass_rec)
                        finally:
                            h.destroy_session(sess)
                    finally:
                        if cold_path.exists():
                            cold_path.unlink()
                entry['hot_cold'] = hot_passes
                info['results'][f'ctx{ctx}'] = entry
                if hot_passes:
                    hp = hot_passes[-1]
                    print(
                        f'[tierB] ctx={ctx} hotcold wall='
                        f'{hp["wall_ns"]/1e6:.1f}ms '
                        f'{hp["tokens_per_s"]:.2f} tok/s '
                        f'C={hp["geometry"]["C"]} '
                        f'K={hp["geometry"]["K_demotions"]} '
                        f'cold_file={hp["geometry"]["cold_file_bytes"]}B',
                        flush=True)
                if 'resident' in entry and entry['resident']:
                    rp = entry['resident'][-1]
                    print(
                        f'[tierB] ctx={ctx} resident wall='
                        f'{rp["wall_ns"]/1e6:.1f}ms '
                        f'{rp["tokens_per_s"]:.2f} tok/s',
                        flush=True)
        finally:
            h.close_model(model)
        info['memory_end'] = memory_snapshot('tier_b_end')
        info['budget_end'] = budget_dict(h.budget_stats(budget))
        h.budget_destroy(budget)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', default=str(ROOT / 'build-v09/libmmx-tensor.so'))
    ap.add_argument('--helper',
                    default=str(ROOT / 'build-v09/libmmx-test-v09.so'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--work-dir', default='/tmp/opencode')
    ap.add_argument('--tier', choices=('a', 'b', 'all'), default='a')
    ap.add_argument('--contexts', default=','.join(str(x) for x in CONTEXTS))
    ap.add_argument('--model', default='/home/aakaa/opt/local-2b/models/'
                    'Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf')
    ap.add_argument('--e2e-contexts', default='128')
    ap.add_argument('--e2e-runs', type=int, default=1)
    ap.add_argument('--e2e-B', type=int, default=16)
    ap.add_argument('--e2e-E', type=int, default=32)
    ap.add_argument('--e2e-H', type=int, default=48)
    args = ap.parse_args()
    args.contexts = [int(x) for x in args.contexts.split(',') if x.strip()]
    work_dir = Path(args.work_dir)
    if not work_dir.is_dir():
        raise SystemExit(f'work dir does not exist: {work_dir}')
    lib = Path(args.lib)
    build = lib.resolve().parent
    oracles = [build / n for n in (
        'libmmx-oracle-recurrent-v05.so',
        'libmmx-oracle-attention-v05.so',
        'libmmx-oracle-v06.so')]
    h = V09Harness(str(lib), *[str(p) for p in oracles])
    shim = InternalShim(args.helper)
    h._shim = shim
    h.fault_set(None)
    result = {
        'stage': 'v0.9-stage2b2',
        'library': str(lib),
        'helper': str(args.helper),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'cpu_count': os.cpu_count(),
        'invocation': sys.argv,
        'host_pressure_memory': (
            Path('/proc/pressure/memory').read_text().strip()
            if Path('/proc/pressure/memory').exists() else None),
        'memory_snapshots': {'start': memory_snapshot('start')},
    }
    if args.tier in ('a', 'all'):
        tier_a(h, shim, args, result)
    if args.tier in ('b', 'all'):
        tier_b(h, shim, args, result)
    result['memory_snapshots']['end'] = memory_snapshot('end')
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
