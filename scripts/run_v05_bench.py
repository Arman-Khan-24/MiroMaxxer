#!/usr/bin/env python3
"""MicroMaxxer v0.5 benchmark + memory report.

Measures MicroMaxxer-owned execution of the local Qwen3.5 2B GGUF blocks:
  chain      = generalized recurrent blocks 0 -> 1 -> 2 (Agent A)
  attention  = standalone block 3 + KV cache (Agent B)
  pipeline   = transactional blocks 0 -> 1 -> 2 -> 3 (Lead integration)

No llama.cpp inference, no model modification, no downloads, no privileged
cache-drop commands. Cold-ish uses advisory posix_fadvise(DONTNEED) only and
is not proof of eviction. Results are per-call latencies for a fixed number of
text positions, not full-model inference and not tokens/second.
"""
import ctypes as c
import json
import math
import os
import resource
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from mmx_gguf import GGUF  # noqa: E402
import recurrent_v05 as rv  # noqa: E402
import attention_v05 as av  # noqa: E402

LIB_PATH = ROOT / 'build-v05' / 'libmmx-tensor.so'
MODEL = Path('/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf')
RESULTS = ROOT / 'results'
TILE = 1 << 20
WORKERS = 2
BUFFERS = 2
CACHE_MODES = ['cold_ish', 'warm']
SAMPLE_INTERVAL = 0.01
MIN_MEM_AVAILABLE_KIB = 1024 * 1024
CGROUP_MEMORY_MAX = '128M'
CGROUP_SWAP_MAX = '0'
SENTINEL = 12345.0

CAT_NAMES = [
    'staging', 'reader_workspace', 'cache', 'scheduler_metadata',
    'kernel_workspace', 'activations', 'recurrent_conv_state',
    'attention_kv', 'hidden_io',
]
V04_PHASES = [
    'input_norm', 'projections', 'conv', 'gdn', 'out_proj',
    'residual_postnorm', 'ffn_proj', 'ffn_down',
]
ATTN_PHASES = [
    'small_loads_and_input_norm', 'qgk_proj_small', 'split_norm_rope',
    'causal_gqa_gate', 'output_projection', 'residual_postnorm',
    'ffn_gate_up_activation', 'ffn_down_residual',
]
STATE_FLOATS = rv.CONV_STATE_FLOATS + rv.REC_STATE_FLOATS


class PipelineParams(c.Structure):
    _fields_ = [('blocks', rv.BlockParams * 3), ('attention', av.AttentionParams)]


class PipelineInputs(c.Structure):
    _fields_ = [
        ('x', c.POINTER(c.c_float)),
        ('conv_state_init', c.POINTER(c.c_float) * 3),
        ('rec_state_init', c.POINTER(c.c_float) * 3),
        ('k_cache', c.POINTER(c.c_float)),
        ('v_cache', c.POINTER(c.c_float)),
    ]


class PipelineOutputs(c.Structure):
    _fields_ = [
        ('block_out', c.POINTER(c.c_float)),
        ('conv_state_out', c.POINTER(c.c_float) * 3),
        ('rec_state_out', c.POINTER(c.c_float) * 3),
        ('k_cache', c.POINTER(c.c_float)),
        ('v_cache', c.POINTER(c.c_float)),
        ('length_out', c.POINTER(c.c_uint64)),
    ]


class PipelineStats(c.Structure):
    _fields_ = [
        ('chain', rv.ChainStats), ('block3', rv.BlockStats),
        ('wall_ns', c.c_uint64),
        ('runtime_owned_staged_hidden_bytes', c.c_uint64),
        ('runtime_owned_staged_state_bytes', c.c_uint64),
        ('runtime_owned_staged_kv_bytes', c.c_uint64),
        ('runtime_total_peak_bytes', c.c_uint64),
        ('runtime_budget_rejected', c.c_uint64),
        ('caller_owned_input_bytes', c.c_uint64),
        ('caller_owned_output_bytes', c.c_uint64),
        ('caller_owned_initial_state_bytes', c.c_uint64),
        ('caller_owned_final_state_bytes', c.c_uint64),
        ('blocks_completed', c.c_uint32), ('error', c.c_int32),
    ]


def load_lib():
    lib = c.CDLL(str(LIB_PATH))
    lib.mmx_budget_v04_create.argtypes = [c.POINTER(rv.BudgetCfgV04)]
    lib.mmx_budget_v04_create.restype = c.c_void_p
    lib.mmx_budget_destroy.argtypes = [c.c_void_p]
    lib.mmx_budget_v04_get_stats.argtypes = [c.c_void_p, c.POINTER(rv.BudgetStatsV04)]
    lib.mmx_budget_v04_get_stats.restype = c.c_int
    lib.mmx_qwen35_recurrent_chain_run.argtypes = [
        c.POINTER(rv.ChainParams), c.POINTER(rv.ChainInputs),
        c.POINTER(rv.ChainOutputs), c.c_void_p, c.POINTER(rv.ChainStats)]
    lib.mmx_qwen35_recurrent_chain_run.restype = c.c_int
    lib.mmx_qwen35_attention_run.argtypes = [
        c.POINTER(av.AttentionParams), c.POINTER(av.AttentionInputs),
        c.POINTER(av.AttentionOutputs), c.POINTER(av.AttentionTrace),
        c.c_void_p, c.POINTER(av.BlockStats)]
    lib.mmx_qwen35_attention_run.restype = c.c_int
    lib.mmx_pipeline_v05_run.argtypes = [
        c.POINTER(PipelineParams), c.POINTER(PipelineInputs),
        c.POINTER(PipelineOutputs), c.c_void_p, c.POINTER(PipelineStats)]
    lib.mmx_pipeline_v05_run.restype = c.c_int
    return lib


def model_descs():
    with GGUF(MODEL) as g:
        rec = {i: rv.descs_for_block(g, i) for i in range(3)}
        att = av.descs_for_block3(g)
        names = []
        for i in range(3):
            names.append(['blk.%d.%s' % (i, n) for n in rv.TENSOR_NAMES])
        names.append(['blk.3.%s' % n for n in av.TENSOR_NAMES])
        tensors = {}
        for t in g.tensors:
            tensors[t['name']] = {
                'file_offset': t['absolute'], 'bytes': t['bytes'],
                'ne0': t['dims'][0],
                'ne1': t['dims'][1] if len(t['dims']) > 1 else 1,
                'type': t['type'],
            }
    used = [tensors[n] for blk in names for n in blk]
    return rec, att, used


def make_budget(lib, workers=WORKERS, buffers=BUFFERS, tile=TILE):
    limits = [
        workers * buffers * tile,  # staging
        1 << 20,                   # reader_workspace
        1 << 20,                   # cache
        1 << 20,                   # scheduler_metadata
        1 << 20,                   # kernel_workspace
        16 << 20,                  # activations
        16 << 20,                  # recurrent/conv state
        8 << 20,                   # attention kv
        1 << 20,                   # hidden_io
    ]
    total = 64 << 20
    cfg = rv.BudgetCfgV04(total, (c.c_uint64 * 9)(*limits))
    h = lib.mmx_budget_v04_create(c.byref(cfg))
    if not h:
        raise RuntimeError('budget create failed')
    return h, limits, total


def io_read_bytes():
    try:
        for line in Path('/proc/self/io').read_text().splitlines():
            if line.startswith('read_bytes:'):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def vmhwm_kib():
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def meminfo():
    out = {}
    with open('/proc/meminfo') as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                out[parts[0].rstrip(':')] = int(parts[1])
    return out


def cgroup_memory_peak():
    try:
        cg = None
        for line in Path('/proc/self/cgroup').read_text().splitlines():
            if line.startswith('0::'):
                cg = line[3:].strip()
                break
        if not cg:
            return None
        mount = None
        for line in Path('/proc/self/mountinfo').read_text().splitlines():
            parts = line.split()
            if len(parts) > 4 and parts[-3] == 'cgroup2':
                mount = parts[4]
                break
        if not mount:
            return None
        base = Path(mount) / cg.lstrip('/')
        out = {'path': str(base)}
        for key, fn in (('memory_peak_bytes', 'memory.peak'),
                        ('memory_max', 'memory.max'),
                        ('memory_swap_peak_bytes', 'memory.swap.peak'),
                        ('memory_swap_max', 'memory.swap.max'),
                        ('memory_swap_current_bytes', 'memory.swap.current')):
            p = base / fn
            if p.exists():
                raw = p.read_text().strip()
                out[key] = int(raw) if raw.isdigit() else raw
        return out
    except OSError:
        return None


def block_stats_dict(st):
    return {
        'wall_ns': st.wall_ns,
        'phase_ns': list(st.phase_ns),
        'io_ns': st.io_ns, 'io_wait_ns': st.io_wait_ns,
        'compute_ns': st.compute_ns, 'backpressure_ns': st.backpressure_ns,
        'stream_calls': st.stream_calls, 'matvec_calls': st.matvec_calls,
        'tiles': st.tiles, 'weight_bytes_read': st.weight_bytes_read,
        'matrix_bytes_read': st.matrix_bytes_read,
        'small_weight_bytes_read': st.small_weight_bytes_read,
        'rows_processed': st.rows_processed,
        'staging_slots_peak': st.staging_slots_peak,
        'staging_bytes_peak': st.staging_bytes_peak,
        'caller_owned': {
            'input_bytes': st.caller_owned_input_bytes,
            'output_bytes': st.caller_owned_output_bytes,
            'initial_state_bytes': st.caller_owned_initial_state_bytes,
            'final_state_bytes': st.caller_owned_final_state_bytes,
            'trace_bytes': st.caller_owned_trace_bytes,
        },
        'runtime_owned': {
            'activation_bytes': st.runtime_owned_activation_bytes,
            'state_bytes': st.runtime_owned_state_bytes,
            'small_weight_cache_bytes': st.runtime_owned_small_weight_cache_bytes,
        },
        'runtime_total_peak_bytes': st.runtime_total_peak_bytes,
        'runtime_budget_rejected': st.runtime_budget_rejected,
        'tile_size': st.tile_size, 'n_positions': st.n_positions,
        'workers': st.workers, 'buffer_count': st.buffer_count,
        'error': st.error,
    }


def chain_stats_dict(st):
    return {
        'wall_ns': st.wall_ns, 'blocks': [block_stats_dict(b) for b in st.blocks],
        'runtime_owned_hidden_bytes': st.runtime_owned_hidden_bytes,
        'runtime_owned_state_bytes': st.runtime_owned_state_bytes,
        'runtime_total_peak_bytes': st.runtime_total_peak_bytes,
        'runtime_budget_rejected': st.runtime_budget_rejected,
        'caller_owned': {
            'input_bytes': st.caller_owned_input_bytes,
            'output_bytes': st.caller_owned_output_bytes,
            'initial_state_bytes': st.caller_owned_initial_state_bytes,
            'final_state_bytes': st.caller_owned_final_state_bytes,
        },
        'blocks_completed': st.blocks_completed, 'error': st.error,
    }


def pipeline_stats_dict(st):
    return {
        'wall_ns': st.wall_ns, 'chain': chain_stats_dict(st.chain),
        'block3': block_stats_dict(st.block3),
        'runtime_owned_staged_hidden_bytes': st.runtime_owned_staged_hidden_bytes,
        'runtime_owned_staged_state_bytes': st.runtime_owned_staged_state_bytes,
        'runtime_owned_staged_kv_bytes': st.runtime_owned_staged_kv_bytes,
        'runtime_total_peak_bytes': st.runtime_total_peak_bytes,
        'runtime_budget_rejected': st.runtime_budget_rejected,
        'caller_owned': {
            'input_bytes': st.caller_owned_input_bytes,
            'output_bytes': st.caller_owned_output_bytes,
            'initial_state_bytes': st.caller_owned_initial_state_bytes,
            'final_state_bytes': st.caller_owned_final_state_bytes,
        },
        'blocks_completed': st.blocks_completed, 'error': st.error,
    }


def build_common(lib, rec_descs, att_descs, kind, P, past, cap):
    rng = math.sin
    x = [rng(0.013 * i + 0.7) * 0.5 for i in range(P * rv.HIDDEN)]
    xa = (c.c_float * len(x))(*x)
    conv = [0.01 * rng(0.011 * i + 0.3) for i in range(rv.CONV_STATE_FLOATS)]
    recs = [[0.002 * rng(0.007 * i + j + 0.5) for i in range(rv.REC_STATE_FLOATS)]
            for j in range(3)]
    convs = [[0.01 * rng(0.011 * i + j + 0.3) for i in range(rv.CONV_STATE_FLOATS)]
             for j in range(3)]
    ka = [0.1 * rng(0.017 * i + 0.9) for i in range(max(1, past) * av.KV)]
    va = [0.1 * rng(0.019 * i + 1.1) for i in range(max(1, past) * av.KV)]
    # warmup helper closure returns rc, stat wall, stats dict
    if kind == 'chain':
        cp = rv.ChainParams()
        for i in range(3):
            cp.blocks[i] = rv.make_params(MODEL, rec_descs[i], i, P,
                                          tile_size=TILE, buffer_count=BUFFERS,
                                          workers=WORKERS)
        cvb = [(c.c_float * rv.CONV_STATE_FLOATS)(*convs[i]) for i in range(3)]
        rcb = [(c.c_float * rv.REC_STATE_FLOATS)(*recs[i]) for i in range(3)]
        ci = rv.ChainInputs(xa,
                            (c.POINTER(c.c_float) * 3)(
                                *[c.cast(b, c.POINTER(c.c_float)) for b in cvb]),
                            (c.POINTER(c.c_float) * 3)(
                                *[c.cast(b, c.POINTER(c.c_float)) for b in rcb]))
        outb = (c.c_float * (P * rv.HIDDEN))()
        oc = [(c.c_float * rv.CONV_STATE_FLOATS)() for _ in range(3)]
        orr = [(c.c_float * rv.REC_STATE_FLOATS)() for _ in range(3)]
        co = rv.ChainOutputs(c.cast(outb, c.POINTER(c.c_float)),
                             (c.POINTER(c.c_float) * 3)(
                                 *[c.cast(b, c.POINTER(c.c_float)) for b in oc]),
                             (c.POINTER(c.c_float) * 3)(
                                 *[c.cast(b, c.POINTER(c.c_float)) for b in orr]))
        st = rv.ChainStats()
        inv = lambda h: (lib.mmx_qwen35_recurrent_chain_run(c.byref(cp), c.byref(ci),
                       c.byref(co), h, c.byref(st)), st)
        return inv, st, chain_stats_dict
    if kind == 'attention':
        ap = av.make_params(MODEL, att_descs, P, past, cache_capacity=cap,
                            tile_size=TILE, buffer_count=BUFFERS, workers=WORKERS)
        kb = (c.c_float * (past * av.KV))(*ka[:past * av.KV]) if past else None
        vb = (c.c_float * (past * av.KV))(*va[:past * av.KV]) if past else None
        inp = av.AttentionInputs(
            c.cast(xa, c.POINTER(c.c_float)),
            c.cast(kb, c.POINTER(c.c_float)) if kb else None,
            c.cast(vb, c.POINTER(c.c_float)) if vb else None)
        outb = (c.c_float * (P * av.H))()
        okb = (c.c_float * (cap * av.KV))()
        ovb = (c.c_float * (cap * av.KV))()
        length = c.c_uint64(0)
        outp = av.AttentionOutputs(
            c.cast(outb, c.POINTER(c.c_float)),
            c.cast(okb, c.POINTER(c.c_float)),
            c.cast(ovb, c.POINTER(c.c_float)), c.pointer(length))
        st = av.BlockStats()
        inv = lambda h: (lib.mmx_qwen35_attention_run(c.byref(ap), c.byref(inp),
                       c.byref(outp), None, h, c.byref(st)), st)
        return inv, st, block_stats_dict
    if kind == 'pipeline':
        pp = PipelineParams()
        for i in range(3):
            pp.blocks[i] = rv.make_params(MODEL, rec_descs[i], i, P,
                                          tile_size=TILE, buffer_count=BUFFERS,
                                          workers=WORKERS)
        pp.attention = av.make_params(MODEL, att_descs, P, past,
                                      cache_capacity=cap, tile_size=TILE,
                                      buffer_count=BUFFERS, workers=WORKERS)
        cvb = [(c.c_float * rv.CONV_STATE_FLOATS)(*convs[i]) for i in range(3)]
        rcb = [(c.c_float * rv.REC_STATE_FLOATS)(*recs[i]) for i in range(3)]
        kb = (c.c_float * max(1, past * av.KV))(
            *(ka[:past * av.KV] if past else [0.0])) if past else None
        vb = (c.c_float * max(1, past * av.KV))(
            *(va[:past * av.KV] if past else [0.0])) if past else None
        inp = PipelineInputs()
        inp.x = c.cast(xa, c.POINTER(c.c_float))
        for i in range(3):
            inp.conv_state_init[i] = c.cast(cvb[i], c.POINTER(c.c_float))
            inp.rec_state_init[i] = c.cast(rcb[i], c.POINTER(c.c_float))
        inp.k_cache = c.cast(kb, c.POINTER(c.c_float)) if kb else None
        inp.v_cache = c.cast(vb, c.POINTER(c.c_float)) if vb else None
        outb = (c.c_float * (P * av.H))()
        oc = [(c.c_float * rv.CONV_STATE_FLOATS)() for _ in range(3)]
        orr = [(c.c_float * rv.REC_STATE_FLOATS)() for _ in range(3)]
        okb = (c.c_float * (cap * av.KV))()
        ovb = (c.c_float * (cap * av.KV))()
        length = c.c_uint64(0)
        outp = PipelineOutputs()
        outp.block_out = c.cast(outb, c.POINTER(c.c_float))
        for i in range(3):
            outp.conv_state_out[i] = c.cast(oc[i], c.POINTER(c.c_float))
            outp.rec_state_out[i] = c.cast(orr[i], c.POINTER(c.c_float))
        outp.k_cache = c.cast(okb, c.POINTER(c.c_float))
        outp.v_cache = c.cast(ovb, c.POINTER(c.c_float))
        outp.length_out = c.pointer(length)
        st = PipelineStats()
        inv = lambda h: (lib.mmx_pipeline_v05_run(c.byref(pp), c.byref(inp),
                       c.byref(outp), h, c.byref(st)), st)
        return inv, st, pipeline_stats_dict
    raise ValueError(kind)


def single_run(args):
    kind = args['kind']
    P = int(args['P'])
    past = int(args.get('past', 0))
    cap = past + P if args.get('cap') is None else int(args['cap'])
    tile = int(args.get('tile', TILE))
    buffers = int(args.get('buffers', BUFFERS))
    workers = int(args.get('workers', WORKERS))
    mode = args['cache_mode']
    lib = load_lib()
    rec_descs, att_descs, used = model_descs()
    inv, st, conv = build_common(lib, rec_descs, att_descs, kind, P, past, cap)

    def invoke():
        h, limits, total = make_budget(lib, workers, buffers, tile)
        try:
            rc, stats = inv(h)
            bs = rv.BudgetStatsV04()
            lib.mmx_budget_v04_get_stats(h, c.byref(bs))
        finally:
            lib.mmx_budget_destroy(h)
        return rc, stats, bs, limits, total

    fadvise_rc = []
    if mode == 'warm':
        rc0, _, _, _, _ = invoke()
        if rc0 != 0:
            print(json.dumps({'error': 'warmup failed', 'rc': rc0}))
            return 1
    else:
        fd = os.open(str(MODEL), os.O_RDONLY | os.O_CLOEXEC)
        try:
            for t in used:
                fadvise_rc.append(os.posix_fadvise(
                    fd, t['file_offset'], t['bytes'], os.POSIX_FADV_DONTNEED))
        finally:
            os.close(fd)
    read_before = io_read_bytes()
    t0 = time.perf_counter_ns()
    rc, stats, bs, limits, total = invoke()
    parent_wall_ns = time.perf_counter_ns() - t0
    read_after = io_read_bytes()
    result = {
        'rc': rc, 'kind': kind, 'P': P, 'past_length': past,
        'cache_capacity': cap, 'tile_size': tile, 'buffer_count': buffers,
        'workers': workers, 'cache_mode': mode,
        'harness_call_ns': parent_wall_ns,
        'stats': conv(stats),
        'budget_peak': {
            **{name: bs.peak[i] for i, name in enumerate(CAT_NAMES)},
            'total': bs.total_peak, 'limit_total': bs.total_limit,
            'limit_categories': {name: limits[i] for i, name in enumerate(CAT_NAMES)},
            'current_after': bs.total_current,
            'rejected_reservations': bs.rejected_reservations,
        },
        'processor_read_bytes_delta': (read_after - read_before)
        if (read_after is not None and read_before is not None) else None,
        'rss_peak_kib': vmhwm_kib(),
        'ru_maxrss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'cold_ish_fadvise_dontneed_ranges': len(used),
        'fadvise_dontneed_rc': fadvise_rc if fadvise_rc else None,
        'fadvise_is_advisory_only': True,
        'trace_enabled': False,
        'phase_names': V04_PHASES if kind == 'chain' else
                       (ATTN_PHASES if kind == 'attention' else 'mixed'),
    }
    if args.get('isolated_cgroup'):
        result['cgroup'] = cgroup_memory_peak()
    print(json.dumps(result))
    return 0 if rc == 0 else 1


def run_child(args):
    avail = meminfo().get('MemAvailable')
    if avail is not None and avail < MIN_MEM_AVAILABLE_KIB:
        return {'error': 'low_memory', 'available_kib': avail}
    cmd = [sys.executable, str(Path(__file__).resolve()), '--single', json.dumps(args)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    min_avail = None
    max_rss = None
    t0 = time.perf_counter()
    while proc.poll() is None:
        try:
            for line in Path('/proc/%d/status' % proc.pid).read_text().splitlines():
                if line.startswith('VmRSS:'):
                    rss = int(line.split()[1])
                    max_rss = rss if max_rss is None else max(max_rss, rss)
                    break
        except OSError:
            pass
        a = meminfo().get('MemAvailable')
        if a is not None:
            min_avail = a if min_avail is None else min(min_avail, a)
        time.sleep(SAMPLE_INTERVAL)
    out, err = proc.communicate()
    parent_wall = int((time.perf_counter() - t0) * 1e9)
    if proc.returncode != 0 or not out.strip():
        return {'error': 'child failed', 'returncode': proc.returncode,
                'stdout': out[-2000:], 'stderr': err[-2000:]}
    rec = json.loads(out.strip().splitlines()[-1])
    rec['parent_wall_ns'] = parent_wall
    rec['parent_sampled_peak_rss_kib'] = max_rss
    rec['parent_min_mem_available_kib'] = min_avail
    return rec


def med_range(values, scale=1.0):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    scaled = [v / scale for v in vals]
    return {'median': statistics.median(scaled), 'min': min(scaled),
            'max': max(scaled), 'n': len(scaled)}


def stat_wall_ns(rec):
    s = rec['stats']
    if rec['kind'] == 'chain':
        return s['wall_ns']
    if rec['kind'] == 'attention':
        return s['wall_ns']
    return s['wall_ns']


def summarize(case, runs):
    walls_ms = [r['stats'].get('wall_ns', 0) / 1e6 for r in runs]
    harness_ms = [r['harness_call_ns'] / 1e6 for r in runs]
    reads = [r['processor_read_bytes_delta'] for r in runs
             if r.get('processor_read_bytes_delta') is not None]
    return {
        'case': case, 'repeats': len(runs),
        'medians': {
            'stats_wall_ms': med_range(walls_ms),
            'harness_call_ms': med_range(harness_ms),
            'parent_wall_ms': med_range([r['parent_wall_ns'] / 1e6 for r in runs]),
            'processor_read_bytes_delta': med_range(reads),
            'rss_peak_kib': med_range([r.get('rss_peak_kib') for r in runs]),
            'parent_sampled_peak_rss_kib': med_range(
                [r.get('parent_sampled_peak_rss_kib') for r in runs]),
            'budget_total_peak_bytes': med_range(
                [r['budget_peak']['total'] for r in runs]),
        },
        'runs': runs,
    }


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == '--single':
        return single_run(json.loads(sys.argv[2]))
    if not MODEL.exists() or not LIB_PATH.exists():
        print('model or library missing', file=sys.stderr)
        return 2
    rec_descs, att_descs, used = model_descs()
    results = {'schema': 'micromaxxer-v05-benchmarks-v1',
               'generated_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
               'model': str(MODEL), 'model_modified': False,
               'llama_cpp_inference_used': False,
               'scope': 'Qwen3.5 2B blocks 0..3 on the real local GGUF; fixed-position per-call latency, not full-model inference and not tokens/second',
               'owned_execution': 'libmmx-tensor.so (all four blocks MicroMaxxer-owned)',
               'model_weights': {'tensor_count': len(used),
                                 'total_bytes': sum(t['bytes'] for t in used)},
               'config': {'workers': WORKERS, 'buffer_count': BUFFERS,
                          'tile_size_bytes': TILE,
                          'cold_ish_method': 'posix_fadvise(DONTNEED) advisory on all used tensor ranges before the run',
                          'warm_method': 'one unmeasured full invoke on the same fresh child process before the measured invoke'},
               'cases': []}
    cases = [
        ('pipeline', 1, 0, 'warm', 5),
        ('pipeline', 2, 0, 'warm', 5),
        ('pipeline', 4, 0, 'warm', 5),
        ('pipeline', 4, 4, 'warm', 5),
        ('pipeline', 4, 0, 'cold_ish', 3),
        ('chain', 1, 0, 'warm', 3),
        ('chain', 2, 0, 'warm', 3),
        ('chain', 4, 0, 'warm', 5),
        ('attention', 4, 0, 'warm', 5),
        ('attention', 1, 4, 'warm', 5),
        ('attention', 4, 4, 'warm', 5),
    ]
    aborted = None
    for kind, P, past, mode, repeats in cases:
        args = {'kind': kind, 'P': P, 'past': past, 'cache_mode': mode,
                'tile': TILE, 'buffers': BUFFERS, 'workers': WORKERS}
        runs = []
        for rep in range(repeats):
            rec = run_child(args)
            if rec.get('error'):
                print('  failed:', rec, file=sys.stderr)
                break
            if rec.get('rc') != 0:
                print('  nonzero rc:', rec, file=sys.stderr)
                break
            runs.append(rec)
            print(f'{kind:9s} P={P} past={past} {mode:8s} rep={rep+1}/{repeats}: '
                  f'wall={rec["stats"].get("wall_ns",0)/1e6:.2f} ms '
                  f'rss={rec.get("rss_peak_kib")} KiB', flush=True)
        if not runs:
            aborted = f'no runs for {kind} P={P} past={past} {mode}'
            break
        case = {'kind': kind, 'P': P, 'past_length': past,
                'cache_capacity': past + P, 'cache_mode': mode,
                'tile_size': TILE, 'buffer_count': BUFFERS, 'workers': WORKERS}
        results['cases'].append(summarize(case, runs))
    results['aborted'] = aborted
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / 'v05-benchmarks.json').write_text(json.dumps(results, indent=2) + '\n')

    # Memory report from integrated pipeline P=4 past=0 warm runs plus one
    # cgroup-limited cold-ish run.
    mem = meminfo()
    pipe_case = next((c for c in results['cases']
                      if c['case']['kind'] == 'pipeline' and
                      c['case']['P'] == 4 and c['case']['past_length'] == 0 and
                      c['case']['cache_mode'] == 'warm'), None)
    all_pipe_runs = pipe_case['runs'] if pipe_case else []
    cgroup_run = None
    if shutil.which('systemd-run'):
        args = {'kind': 'pipeline', 'P': 4, 'past': 0, 'cache_mode': 'cold_ish',
                'tile': TILE, 'buffers': BUFFERS, 'workers': WORKERS,
                'isolated_cgroup': True}
        cmd = ['systemd-run', '--user', '--scope', '--quiet',
               '-p', f'MemoryMax={CGROUP_MEMORY_MAX}',
               '-p', f'MemorySwapMax={CGROUP_SWAP_MAX}',
               sys.executable, str(Path(__file__).resolve()), '--single',
               json.dumps(args)]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if p.returncode == 0 and p.stdout.strip():
                cgroup_run = json.loads(p.stdout.strip().splitlines()[-1])
            else:
                cgroup_run = {'error': 'systemd-run failed', 'returncode': p.returncode,
                              'stderr': p.stderr[-1000:]}
        except (OSError, subprocess.SubprocessError) as e:
            cgroup_run = {'error': str(e)}
    rep = None
    if all_pipe_runs:
        rep = max(all_pipe_runs, key=lambda r: r['budget_peak']['total'])
    mem_report = {
        'schema': 'micromaxxer-v05-memory-report-v1',
        'generated_at': results['generated_at'],
        'scope': 'integrated blocks 0 -> 1 -> 2 -> 3 pipeline, P=4, past=0, cache_capacity=4, on the real GGUF; not full-model memory',
        'config': {'workers': WORKERS, 'buffer_count': BUFFERS,
                   'tile_size_bytes': TILE, 'n_positions': 4,
                   'past_length': 0, 'cache_capacity': 4},
        'managed_memory': {
            'accounted_by': 'MemoryBudget v0.4 nine categories, enforced by pipeline/chain/block/attention',
            'measured_peak_bytes': {
                **({name: rep['budget_peak'][name] for name in CAT_NAMES} if rep else {}),
                'total': rep['budget_peak']['total'] if rep else None,
            },
            'category_limits_at_config': rep['budget_peak']['limit_categories'] if rep else None,
            'total_limit_bytes': rep['budget_peak']['limit_total'] if rep else None,
            'budget_enforced': bool(all_pipe_runs) and all(
                r['budget_peak']['rejected_reservations'] == 0 and
                r['budget_peak']['current_after'] == 0 and
                r['stats']['runtime_budget_rejected'] == 0 for r in all_pipe_runs),
            'runtime_owned_vs_caller_owned': ({
                'pipeline_staged_hidden_bytes': rep['stats']['runtime_owned_staged_hidden_bytes'],
                'pipeline_staged_state_bytes': rep['stats']['runtime_owned_staged_state_bytes'],
                'pipeline_staged_kv_bytes': rep['stats']['runtime_owned_staged_kv_bytes'],
                'pipeline_runtime_total_peak_bytes': rep['stats']['runtime_total_peak_bytes'],
                'chain_runtime_owned_hidden_bytes': rep['stats']['chain']['runtime_owned_hidden_bytes'],
                'chain_runtime_owned_state_bytes': rep['stats']['chain']['runtime_owned_state_bytes'],
                'block3_runtime_owned_activation_bytes': rep['stats']['block3']['runtime_owned']['activation_bytes'],
                'block3_runtime_owned_state_bytes': rep['stats']['block3']['runtime_owned']['state_bytes'],
                'block3_runtime_owned_small_weight_cache_bytes': rep['stats']['block3']['runtime_owned']['small_weight_cache_bytes'],
                'block1_recurrent_runtime_owned_state_bytes': rep['stats']['chain']['blocks'][0]['runtime_owned']['state_bytes'],
                'caller_owned_input_bytes': rep['stats']['caller_owned']['input_bytes'],
                'caller_owned_output_bytes': rep['stats']['caller_owned']['output_bytes'],
                'caller_owned_initial_state_bytes': rep['stats']['caller_owned']['initial_state_bytes'],
                'caller_owned_final_state_bytes': rep['stats']['caller_owned']['final_state_bytes'],
                'note': 'Caller-owned x, final hidden output, three initial/final recurrent state pairs, KV capacity and length slot are reported separately and excluded from MemoryBudget accounting.',
            } if rep else None),
        },
        'measured_process': {
            'method': 'fresh Python+ctypes child process per run; ru_maxrss/VmHWM of whole process, parent samples /proc/<pid>/status every ~10 ms',
            'rss_peak_kib': med_range([r['rss_peak_kib'] for r in all_pipe_runs]) if all_pipe_runs else None,
            'parent_sampled_peak_rss_kib': med_range([r.get('parent_sampled_peak_rss_kib') for r in all_pipe_runs]) if all_pipe_runs else None,
            'physical_read_bytes_delta': med_range([r.get('processor_read_bytes_delta') for r in all_pipe_runs]) if all_pipe_runs else None,
            'min_mem_available_kib_sampled': min([r.get('parent_min_mem_available_kib') for r in all_pipe_runs if r.get('parent_min_mem_available_kib') is not None], default=None),
            'cgroup_limited_run': cgroup_run,
            'cgroup_limited_run_note': (
                f'One representative pipeline run (P=4, past=0, cold-ish) in a nested systemd-run --user --scope with MemoryMax={CGROUP_MEMORY_MAX} and MemorySwapMax={CGROUP_SWAP_MAX}; cgroup memory.peak includes charged page cache and Python interpreter overhead.'),
        },
        'system_memory': {
            'mem_total_kib_at_end': mem.get('MemTotal'),
            'mem_available_kib_at_end': mem.get('MemAvailable'),
        },
        'caveats': [
            'Managed memory is the nine MemoryBudget categories only, not total process memory.',
            'Python interpreter, ctypes, thread stacks, libc allocator overhead, page cache and caller-owned buffers are outside the managed budget.',
            'posix_fadvise(DONTNEED) is advisory and cold-ish is not proven cache-cold.',
            'No privileged cache drop or llama.cpp inference was used.',
            'Block 3 KV staging/state is small for P=4, capacities tested here; memory grows with cache_capacity and was not extrapolated to full model contexts.',
        ],
    }
    (RESULTS / 'v05-memory-report.json').write_text(json.dumps(mem_report, indent=2) + '\n')
    print('summary:')
    for item in results['cases']:
        c = item['case']
        m = item['medians']
        print(f"  {c['kind']:9s} P={c['P']} past={c['past_length']} {c['cache_mode']:8s} "
              f"med={m['stats_wall_ms']['median']:8.2f} ms "
              f"rss={m['rss_peak_kib']['median']:.0f} KiB "
              f"budget={m['budget_total_peak_bytes']['median']:.0f} B")
    return 0


if __name__ == '__main__':
    sys.exit(main())
