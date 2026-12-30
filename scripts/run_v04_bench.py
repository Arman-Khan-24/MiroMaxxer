#!/usr/bin/env python3
"""MicroMaxxer v0.4 benchmark + memory report for one real Qwen3.5 block-0.

Owned code measured: libmmx-tensor.so mmx_qwen35_block_run executing all 14
real blk.0 tensors of the local 2B Q4_0 GGUF through TileStream and native
F32/Q4_0/Q4_1 kernels. No llama.cpp inference, no model modification, no
downloads, no privileged cache-drop commands. Cold-ish uses advisory
posix_fadvise(DONTNEED) only; it is not proof of eviction and is labeled so.
"""
import ctypes as c
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from mmx_gguf import GGUF  # noqa: E402

LIB_PATH = ROOT / 'build-codex' / 'libmmx-tensor.so'
MODEL = Path('/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf')
RESULTS = ROOT / 'results'
TILE_SIZES = [65536, 262144, 1048576]
WORKERS = [1, 2]
BUFFERS = [1, 2]
CACHE_MODES = ['cold_ish', 'warm']
REPEATS = 5
SAMPLE_INTERVAL = 0.01
MIN_MEM_AVAILABLE_KIB = 1024 * 1024          # keep 1 GiB desktop headroom
CGROUP_MEMORY_MAX = '128M'
CGROUP_SWAP_MAX = '0'

HIDDEN, CONV_CH, CONV_STATE_COLS = 2048, 6144, 3
HEADS, HEAD_DIM = 16, 128
CONV_STATE_FLOATS = CONV_STATE_COLS * CONV_CH
REC_STATE_FLOATS = HEADS * HEAD_DIM * HEAD_DIM

Q35_NAMES = [
    'attn_norm.weight', 'attn_qkv.weight', 'attn_gate.weight',
    'ssm_beta.weight', 'ssm_alpha.weight', 'ssm_conv1d.weight',
    'ssm_dt.bias', 'ssm_a', 'ssm_norm.weight', 'ssm_out.weight',
    'post_attention_norm.weight', 'ffn_gate.weight', 'ffn_up.weight',
    'ffn_down.weight',
]
CAT_NAMES = [
    'staging', 'reader_workspace', 'cache', 'scheduler_metadata',
    'kernel_workspace', 'activations', 'recurrent_conv_state',
    'attention_kv', 'hidden_io',
]
PHASE_NAMES = [
    'input_norm', 'projections', 'conv', 'gdn', 'out_proj',
    'residual_postnorm', 'ffn_proj', 'ffn_down',
]


# --- C ABI mirrors (must match include/mmx_tensor.h) ------------------------
class TensorDesc(c.Structure):
    _fields_ = [('file_offset', c.c_uint64), ('bytes', c.c_uint64),
                ('ne0', c.c_uint64), ('ne1', c.c_uint64),
                ('type', c.c_int32), ('reserved', c.c_int32)]


class BlockParams(c.Structure):
    _fields_ = [
        ('path', c.c_char_p), ('tensors', TensorDesc * 14),
        ('block_index', c.c_uint32), ('n_positions', c.c_uint32),
        ('tile_size', c.c_uint64), ('buffer_count', c.c_uint32),
        ('workers', c.c_uint32), ('rms_eps', c.c_float),
        ('cancel_flag', c.POINTER(c.c_int32)),
    ]


class Inputs(c.Structure):
    _fields_ = [('x', c.POINTER(c.c_float)),
                ('conv_state_init', c.POINTER(c.c_float)),
                ('rec_state_init', c.POINTER(c.c_float))]


class Outputs(c.Structure):
    _fields_ = [('block_out', c.POINTER(c.c_float)),
                ('conv_state_out', c.POINTER(c.c_float)),
                ('rec_state_out', c.POINTER(c.c_float))]


class Trace(c.Structure):
    _fields_ = [(n, c.POINTER(c.c_float)) for n in [
        'attn_norm', 'qkv', 'z', 'beta', 'gate', 'conv_out', 'q_norm',
        'k_norm', 'v', 'gdn_out', 'gated_norm', 'attn_out', 'residual1',
        'post_norm', 'ffn_gate', 'ffn_up', 'ffn_act', 'ffn_down', 'block_out']]


class BlockStats(c.Structure):
    _fields_ = [
        ('wall_ns', c.c_uint64), ('phase_ns', c.c_uint64 * 8),
        ('io_ns', c.c_uint64), ('io_wait_ns', c.c_uint64),
        ('compute_ns', c.c_uint64), ('backpressure_ns', c.c_uint64),
        ('stream_calls', c.c_uint64), ('matvec_calls', c.c_uint64),
        ('tiles', c.c_uint64), ('weight_bytes_read', c.c_uint64),
        ('matrix_bytes_read', c.c_uint64), ('small_weight_bytes_read', c.c_uint64),
        ('rows_processed', c.c_uint64), ('staging_slots_peak', c.c_uint64),
        ('staging_bytes_peak', c.c_uint64),
        ('caller_owned_input_bytes', c.c_uint64),
        ('caller_owned_output_bytes', c.c_uint64),
        ('caller_owned_initial_state_bytes', c.c_uint64),
        ('caller_owned_final_state_bytes', c.c_uint64),
        ('caller_owned_trace_bytes', c.c_uint64),
        ('runtime_owned_activation_bytes', c.c_uint64),
        ('runtime_owned_state_bytes', c.c_uint64),
        ('runtime_owned_small_weight_cache_bytes', c.c_uint64),
        ('runtime_total_peak_bytes', c.c_uint64),
        ('runtime_budget_rejected', c.c_uint64),
        ('tile_size', c.c_uint64), ('n_positions', c.c_uint32),
        ('workers', c.c_uint32), ('buffer_count', c.c_uint32),
        ('error', c.c_int32),
    ]


class BudgetCfgV04(c.Structure):
    _fields_ = [('total_limit', c.c_uint64), ('category_limit', c.c_uint64 * 9)]


class BudgetStatsV04(c.Structure):
    _fields_ = [('current', c.c_uint64 * 9), ('peak', c.c_uint64 * 9),
                ('total_current', c.c_uint64), ('total_peak', c.c_uint64),
                ('total_limit', c.c_uint64), ('rejected_reservations', c.c_uint64)]


def load_lib():
    lib = c.CDLL(str(LIB_PATH))
    lib.mmx_budget_v04_create.argtypes = [c.POINTER(BudgetCfgV04)]
    lib.mmx_budget_v04_create.restype = c.c_void_p
    lib.mmx_budget_destroy.argtypes = [c.c_void_p]
    lib.mmx_budget_v04_get_stats.argtypes = [c.c_void_p, c.POINTER(BudgetStatsV04)]
    lib.mmx_budget_v04_get_stats.restype = c.c_int
    lib.mmx_qwen35_block_run.argtypes = [
        c.POINTER(BlockParams), c.POINTER(Inputs), c.POINTER(Outputs),
        c.POINTER(Trace), c.c_void_p, c.POINTER(BlockStats)]
    lib.mmx_qwen35_block_run.restype = c.c_int
    return lib


def model_specs():
    g = GGUF(MODEL)
    try:
        eps = g.metadata['qwen35.attention.layer_norm_rms_epsilon']
        specs = []
        for name in Q35_NAMES:
            t = next(x for x in g.tensors if x['name'] == 'blk.0.' + name)
            dims = t['dims']
            ne0 = dims[0]
            ne1 = dims[1] if len(dims) > 1 else 1
            specs.append({
                'name': name, 'label': 'blk.0.' + name,
                'file_offset': t['absolute'], 'bytes': t['bytes'],
                'ne0': ne0, 'ne1': ne1, 'type': t['type'],
            })
    finally:
        g.close()
    return specs, eps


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


def make_budget(lib, workers, buffers, tile):
    # Limits cover exact expected runtime categories with headroom; total 64 MiB.
    limits = [
        workers * buffers * tile,  # staging
        1 << 20,                   # reader workspace
        1 << 20,                   # cache
        1 << 20,                   # scheduler metadata
        1 << 20,                   # kernel workspace
        8 << 20,                   # activations
        8 << 20,                   # recurrent/conv state
        1 << 20,                   # attention kv (unused block 0)
        1 << 20,                   # hidden io
    ]
    total = 64 << 20
    cfg = BudgetCfgV04(total, (c.c_uint64 * 9)(*limits))
    h = lib.mmx_budget_v04_create(c.byref(cfg))
    if not h:
        raise RuntimeError('budget create failed')
    return h, limits, total


def single_run(args):
    lib = load_lib()
    specs, eps = model_specs()
    path = args['path']
    tile = int(args['tile_size'])
    buffers = int(args['buffer_count'])
    workers = int(args['workers'])
    P = 4

    x_list = [math.sin(0.013 * i + 0.7) * 0.5 for i in range(P * HIDDEN)]
    conv_list = [0.01 * math.sin(0.011 * i + 0.3) for i in range(CONV_STATE_FLOATS)]
    rec_list = [0.002 * math.sin(0.007 * i + 0.5) for i in range(REC_STATE_FLOATS)]
    xa = (c.c_float * len(x_list))(*x_list)
    conv_in = (c.c_float * CONV_STATE_FLOATS)(*conv_list)
    rec_in = (c.c_float * REC_STATE_FLOATS)(*rec_list)
    out = (c.c_float * (P * HIDDEN))()
    conv_out = (c.c_float * CONV_STATE_FLOATS)()
    rec_out = (c.c_float * REC_STATE_FLOATS)()

    td = (TensorDesc * 14)()
    for i, s in enumerate(specs):
        td[i] = TensorDesc(s['file_offset'], s['bytes'], s['ne0'], s['ne1'],
                           s['type'], 0)
    params = BlockParams()
    params.path = str(path).encode()
    params.tensors = td
    params.block_index = 0
    params.n_positions = P
    params.tile_size = tile
    params.buffer_count = buffers
    params.workers = workers
    params.rms_eps = eps
    params.cancel_flag = None
    inp = Inputs(c.cast(xa, c.POINTER(c.c_float)),
                 c.cast(conv_in, c.POINTER(c.c_float)),
                 c.cast(rec_in, c.POINTER(c.c_float)))
    outp = Outputs(c.cast(out, c.POINTER(c.c_float)),
                   c.cast(conv_out, c.POINTER(c.c_float)),
                   c.cast(rec_out, c.POINTER(c.c_float)))
    # Trace pointers all NULL: benchmark measures the production block path,
    # not optional caller-owned intermediate copies.
    tr = Trace()

    def invoke():
        h, limits, total = make_budget(lib, workers, buffers, tile)
        st = BlockStats()
        try:
            rc = lib.mmx_qwen35_block_run(c.byref(params), c.byref(inp), c.byref(outp),
                                          c.byref(tr), h, c.byref(st))
            bs = BudgetStatsV04()
            lib.mmx_budget_v04_get_stats(h, c.byref(bs))
        finally:
            lib.mmx_budget_destroy(h)
        return rc, st, bs, limits, total

    fadvise_rc = []
    if args['cache_mode'] == 'warm':
        rc_warm, _, _, _, _ = invoke()
        if rc_warm != 0:
            print(json.dumps({'error': 'warmup failed', 'rc': rc_warm}))
            return 1
    else:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        try:
            for s in specs:
                fadvise_rc.append(os.posix_fadvise(
                    fd, s['file_offset'], s['bytes'], os.POSIX_FADV_DONTNEED))
        finally:
            os.close(fd)

    read_before = io_read_bytes()
    t0 = time.perf_counter_ns()
    rc, st, bs, limits, total = invoke()
    parent_wall_ns = time.perf_counter_ns() - t0
    read_after = io_read_bytes()

    import resource
    result = {
        'rc': rc,
        'error': st.error,
        'wall_ns': st.wall_ns,
        'harness_call_ns': parent_wall_ns,
        'phase_ns': {name: st.phase_ns[i] for i, name in enumerate(PHASE_NAMES)},
        'io_ns': st.io_ns,
        'io_wait_ns': st.io_wait_ns,
        'compute_ns': st.compute_ns,
        'backpressure_ns': st.backpressure_ns,
        'stream_calls': st.stream_calls,
        'matvec_calls': st.matvec_calls,
        'tiles': st.tiles,
        'weight_bytes_read': st.weight_bytes_read,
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
        'tile_size': st.tile_size,
        'n_positions': st.n_positions,
        'workers': st.workers,
        'buffer_count': st.buffer_count,
        'budget_peak': {
            **{name: bs.peak[i] for i, name in enumerate(CAT_NAMES)},
            'total': bs.total_peak,
            'limit_total': bs.total_limit,
            'limit_categories': {name: limits[i] for i, name in enumerate(CAT_NAMES)},
            'current_after': bs.total_current,
            'rejected_reservations': bs.rejected_reservations,
        },
        'processor_read_bytes_delta': (read_after - read_before)
        if (read_after is not None and read_before is not None) else None,
        'rss_peak_kib': vmhwm_kib(),
        'ru_maxrss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'cache_mode': args['cache_mode'],
        'trace_enabled': False,
        'fadvise_dontneed_rc': fadvise_rc if fadvise_rc else None,
        'fadvise_is_advisory_only': True,
    }
    if args.get('isolated_cgroup'):
        result['cgroup'] = cgroup_memory_peak()
    print(json.dumps(result))
    return 0 if rc == 0 else 1


def read_child_status(pid):
    rss = None
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                rss = int(line.split()[1])
                break
    except OSError:
        pass
    avail = meminfo().get('MemAvailable')
    return rss, avail


def run_child(args):
    check_headroom_or_raise()
    cmd = [sys.executable, str(Path(__file__).resolve()), '--single', json.dumps(args)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    min_avail = None
    max_rss = None
    t0 = time.perf_counter()
    while proc.poll() is None:
        rss, avail = read_child_status(proc.pid)
        if rss is not None and (max_rss is None or rss > max_rss):
            max_rss = rss
        if avail is not None and (min_avail is None or avail < min_avail):
            min_avail = avail
        time.sleep(SAMPLE_INTERVAL)
    out, err = proc.communicate()
    parent_wall_ns = int((time.perf_counter() - t0) * 1e9)
    if proc.returncode != 0 or not out.strip():
        return {'error': 'child failed', 'returncode': proc.returncode,
                'stdout': out[-2000:], 'stderr': err[-2000:]}
    rec = json.loads(out.strip().splitlines()[-1])
    rec['parent_wall_ns'] = parent_wall_ns
    rec['parent_sampled_peak_rss_kib'] = max_rss
    rec['parent_min_mem_available_kib'] = min_avail
    if rec.get('rc') != 0:
        rec['child_stderr'] = err[-2000:]
    return rec


class LowMemoryAbort(RuntimeError):
    pass


def check_headroom_or_raise():
    avail = meminfo().get('MemAvailable')
    if avail is not None and avail < MIN_MEM_AVAILABLE_KIB:
        raise LowMemoryAbort(
            f'MemAvailable={avail} KiB below headroom threshold '
            f'{MIN_MEM_AVAILABLE_KIB} KiB; aborting safely before launch')


def med_range(values, scale=1.0):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    scaled = [v / scale for v in vals]
    return {'median': statistics.median(scaled), 'min': min(scaled),
            'max': max(scaled), 'n': len(scaled)}


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == '--single':
        return single_run(json.loads(sys.argv[2]))
    if not MODEL.exists():
        print(f'model missing: {MODEL}', file=sys.stderr)
        return 2
    if not LIB_PATH.exists():
        print(f'library missing: {LIB_PATH}', file=sys.stderr)
        return 2
    specs, eps = model_specs()
    total_bytes = sum(s['bytes'] for s in specs)
    matrix_bytes = sum(s['bytes'] for s in specs if s['ne1'] > 1)
    small_bytes = total_bytes - matrix_bytes
    print(f'MicroMaxxer v0.4 benchmark: block 0, 14 tensors, P=4, '
          f'weight_bytes={total_bytes} (matrix={matrix_bytes} small={small_bytes})',
          flush=True)

    base_args = {'path': str(MODEL)}
    configs = []
    total_runs = 0
    aborted_low_memory = None
    try:
        for cache_mode in CACHE_MODES:
            for workers in WORKERS:
                for buffers in BUFFERS:
                    for tile in TILE_SIZES:
                        runs = []
                        for rep in range(REPEATS):
                            args = dict(base_args, tile_size=tile,
                                        buffer_count=buffers, workers=workers,
                                        cache_mode=cache_mode)
                            rec = run_child(args)
                            total_runs += 1
                            rec_err = rec.get('error')
                            if isinstance(rec_err, str) and (
                                    'child failed' in rec_err or 'warmup failed' in rec_err):
                                print('  run failed:', rec, file=sys.stderr)
                                continue
                            if rec.get('rc') != 0:
                                print('  non-zero rc:', rec.get('rc'), rec.get('error'),
                                      file=sys.stderr)
                                continue
                            runs.append(rec)
                            print(f'  cache={cache_mode} workers={workers} buffers={buffers} '
                                  f'tile={tile} rep={rep + 1}/{REPEATS}: wall='
                                  f'{rec["wall_ns"] / 1e6:.2f} ms '
                                  f'read_bytes={rec["processor_read_bytes_delta"]} '
                                  f'rss={rec["rss_peak_kib"]} KiB', flush=True)
                        if not runs:
                            continue
                        wall_ms = [r['wall_ns'] / 1e6 for r in runs]
                        throughput_mibs = [total_bytes / (1024 * 1024) /
                                           (r['wall_ns'] / 1e9) for r in runs]
                        cfg_out = {
                            'workers': workers, 'buffer_count': buffers,
                            'tile_size_bytes': tile, 'cache_mode': cache_mode,
                            'repeats': len(runs),
                            'range_bytes': total_bytes,
                            'matrix_bytes': matrix_bytes,
                            'small_bytes': small_bytes,
                            'metrics': {
                                'wall_ms': med_range([r['wall_ns'] for r in runs], 1e6),
                                'parent_wall_ms': med_range(
                                    [r['parent_wall_ns'] for r in runs], 1e6),
                                'read_throughput_mib_per_s': med_range(throughput_mibs),
                                'phase_ms': {
                                    p: med_range([r['phase_ns'][p] for r in runs], 1e6)
                                    for p in PHASE_NAMES
                                },
                                'kernel_compute_ms': med_range(
                                    [r['compute_ns'] for r in runs], 1e6),
                                'io_wait_ms': med_range([r['io_wait_ns'] for r in runs], 1e6),
                                'pread_io_ms': med_range([r['io_ns'] for r in runs], 1e6),
                                'backpressure_wait_ms': med_range(
                                    [r['backpressure_ns'] for r in runs], 1e6),
                                'read_bytes_physical_delta': med_range(
                                    [r['processor_read_bytes_delta'] for r in runs]),
                                'weight_bytes_read': med_range(
                                    [r['weight_bytes_read'] for r in runs]),
                                'matrix_bytes_read': med_range(
                                    [r['matrix_bytes_read'] for r in runs]),
                                'small_weight_bytes_read': med_range(
                                    [r['small_weight_bytes_read'] for r in runs]),
                                'rows_processed': med_range(
                                    [r['rows_processed'] for r in runs]),
                                'tiles': med_range([r['tiles'] for r in runs]),
                                'stream_calls': med_range(
                                    [r['stream_calls'] for r in runs]),
                                'matvec_calls': med_range(
                                    [r['matvec_calls'] for r in runs]),
                                'staging_slots_peak': med_range(
                                    [r['staging_slots_peak'] for r in runs]),
                                'staging_bytes_peak': med_range(
                                    [r['staging_bytes_peak'] for r in runs]),
                                'peak_rss_kib': med_range(
                                    [r['rss_peak_kib'] for r in runs]),
                                'parent_sampled_peak_rss_kib': med_range(
                                    [r['parent_sampled_peak_rss_kib'] for r in runs]),
                                'min_mem_available_kib': med_range(
                                    [r['parent_min_mem_available_kib'] for r in runs]),
                                'managed_budget_total_peak_bytes': med_range(
                                    [r['runtime_total_peak_bytes'] for r in runs]),
                            },
                            'runs': runs,
                        }
                        configs.append(cfg_out)
    except LowMemoryAbort as e:
        aborted_low_memory = str(e)
        print(f'ABORT: {aborted_low_memory}', file=sys.stderr)

    mem = meminfo()
    cgroup_run = None
    if not aborted_low_memory and shutil.which('systemd-run'):
        args = dict(base_args, tile_size=1048576, buffer_count=2, workers=2,
                    cache_mode='cold_ish', isolated_cgroup=True)
        cmd = ['systemd-run', '--user', '--scope', '--quiet',
               '-p', f'MemoryMax={CGROUP_MEMORY_MAX}',
               '-p', f'MemorySwapMax={CGROUP_SWAP_MAX}',
               sys.executable, str(Path(__file__).resolve()), '--single',
               json.dumps(args)]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if p.returncode == 0 and p.stdout.strip():
                cgroup_run = json.loads(p.stdout.strip().splitlines()[-1])
            else:
                cgroup_run = {'error': 'systemd-run failed', 'returncode': p.returncode,
                              'stderr': p.stderr[-1000:]}
        except (OSError, subprocess.SubprocessError) as e:
            cgroup_run = {'error': str(e)}
    elif not aborted_low_memory:
        cgroup_run = {'error': 'systemd-run not available'}

    stamp = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    bench = {
        'schema': 'micromaxxer-v04-benchmarks-v1',
        'generated_at': stamp,
        'model': str(MODEL),
        'model_modified': False,
        'llama_cpp_inference_used': False,
        'scope': 'one Qwen3.5 2B block-0 (block_index=0, n_positions=4) on the real GGUF; not full-model inference and not tokens/s',
        'block': {
            'block_index': 0,
            'n_positions': 4,
            'layer_kind': 'linear_attention_gated_delta_net + SwiGLU FFN',
            'tensor_count': len(specs),
            'weight_bytes': total_bytes,
            'matrix_bytes': matrix_bytes,
            'small_f32_cache_bytes': small_bytes,
            'matrix_rows': 24608,
            'tensors': specs,
        },
        'config': {
            'tile_sizes_bytes': TILE_SIZES, 'workers': WORKERS,
            'buffer_counts': BUFFERS, 'cache_modes': CACHE_MODES,
            'repeats': REPEATS, 'trace_enabled': False,
            'cold_ish_method': 'posix_fadvise(fd, offset, length, POSIX_FADV_DONTNEED) on all 14 tensor ranges per run; advisory only, not proof of eviction',
            'warm_method': 'one unmeasured full block run on the same process before the measured run',
            'does_not_run_llama_cpp': True,
        },
        'notes': [
            'All execution is MicroMaxxer-owned libmmx-tensor.so; no ggml/llama.cpp in the benchmark path.',
            'Each run is a fresh Python+ctypes subprocess; peak RSS includes interpreter/runtime overhead, not just MicroMaxxer-managed memory.',
            'kernel_compute_ms is the sum of per-worker kernel feed time; io_wait_ms and pread_io_ms are summed across stream consumers/producers and can overlap wall time.',
            'phase_ms values are wall-clock spans of sequential block phases; multiple matvecs and kernel work can overlap within a phase.',
            'physical read_bytes is /proc/self/io read_bytes delta for the measured subprocess only.',
            'MemAvailable sampled by parent every ~10 ms; parent RSS sampled on the same interval.',
            'Benchmark uses trace_enabled=false (all trace pointers NULL); tests validate the traced path and all intermediates.',
        ],
        'configs': configs,
        'failed_configs': 24 - len(configs),
        'run_count_total': total_runs,
        'aborted_low_memory': aborted_low_memory,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / 'v04-benchmarks.json').write_text(json.dumps(bench, indent=2))

    all_runs = [r for cfg in configs for r in cfg['runs']]
    if all_runs:
        max_budget = max(all_runs, key=lambda r: r['budget_peak']['total'])
        peak_by_cat = {name: max(r['budget_peak'][name] for r in all_runs)
                       for name in CAT_NAMES}
        rss_vals = [r['rss_peak_kib'] for r in all_runs if r.get('rss_peak_kib') is not None]
        sampled_rss_vals = [r['parent_sampled_peak_rss_kib'] for r in all_runs
                            if r.get('parent_sampled_peak_rss_kib') is not None]
        min_avail_vals = [r['parent_min_mem_available_kib'] for r in all_runs
                          if r.get('parent_min_mem_available_kib') is not None]
        read_vals = [r['processor_read_bytes_delta'] for r in all_runs
                     if r.get('processor_read_bytes_delta') is not None]
    else:
        max_budget = None
        peak_by_cat = {name: None for name in CAT_NAMES}
        rss_vals, sampled_rss_vals, min_avail_vals, read_vals = [], [], [], []

    mem_report = {
        'schema': 'micromaxxer-v04-memory-report-v1',
        'generated_at': stamp,
        'scope': 'one Qwen3.5 2B block-0 execution (P=4) on the real GGUF; not full-model memory',
        'managed_memory': {
            'accounted_by': 'MemoryBudget v0.4 (MicroMaxxer-owned, 9 categories)',
            'formula': {
                'staging': 'workers * buffer_count * tile_size (each worker owns its TileStream)',
                'scheduler_metadata': '4096 * workers (fixed bookkeeping reserve)',
                'kernel_workspace': '512 * workers (kernel carry/state reserve)',
                'reader_workspace': '0 (pread writes directly into staging slots)',
                'cache': 'small F32 weights cache 115,328 B, loaded via TileStream into runtime-owned memory',
                'activations': 'P * 55,328 floats = 885,248 B at P=4 (runtime-owned intermediate buffers)',
                'recurrent_conv_state': 'conv working copies 3*6144 floats + recurrent working copies 16*128*128 floats = 1,122,304 B (runtime-owned)',
                'attention_kv': '0 for block 0 (recurrent linear-attention layer; no KV cache)',
                'hidden_io': '0 (caller-owned x/output/state buffers are outside the budget)',
            },
            'measured_peak_bytes': {
                **peak_by_cat,
                'total': max_budget['budget_peak']['total'] if max_budget else None,
                'total_at_config': ({
                    'workers': max_budget['workers'],
                    'buffer_count': max_budget['buffer_count'],
                    'tile_size_bytes': max_budget['tile_size'],
                } if max_budget else None),
            },
            'category_limits_at_max_config': (
                max_budget['budget_peak']['limit_categories'] if max_budget else None),
            'total_limit_bytes': max_budget['budget_peak']['limit_total'] if max_budget else None,
            'budget_enforced': bool(all_runs) and all(
                r['runtime_budget_rejected'] == 0 and
                r['budget_peak']['rejected_reservations'] == 0 and
                r['budget_peak']['current_after'] == 0 for r in all_runs),
            'runtime_owned_vs_caller_owned': ({
                'runtime_owned_activation_bytes': max_budget['runtime_owned']['activation_bytes'],
                'runtime_owned_state_bytes': max_budget['runtime_owned']['state_bytes'],
                'runtime_owned_small_weight_cache_bytes': max_budget['runtime_owned']['small_weight_cache_bytes'],
                'caller_owned_input_bytes': max_budget['caller_owned']['input_bytes'],
                'caller_owned_output_bytes': max_budget['caller_owned']['output_bytes'],
                'caller_owned_initial_state_bytes': max_budget['caller_owned']['initial_state_bytes'],
                'caller_owned_final_state_bytes': max_budget['caller_owned']['final_state_bytes'],
                'caller_owned_trace_bytes': max_budget['caller_owned']['trace_bytes'],
                'note': 'Caller-owned input/output/state/trace buffers are deliberately excluded from MemoryBudget accounting and are reported separately by BlockStats.',
            } if max_budget else None),
        },
        'measured_process': {
            'method': 'fresh Python+ctypes subprocess per run; ru_maxrss/VmHWM of the whole process',
            'rss_peak_kib': med_range(rss_vals) if rss_vals else None,
            'rss_peak_mib': ({k: (v / 1024.0 if isinstance(v, float) else v)
                              for k, v in med_range(rss_vals).items()}
                             if rss_vals else None),
            'parent_sampled_peak_rss_kib': med_range(sampled_rss_vals) if sampled_rss_vals else None,
            'physical_read_bytes_delta': med_range(read_vals) if read_vals else None,
            'cgroup_limited_run': cgroup_run,
            'cgroup_limited_run_note': (
                f'One representative run (workers=2, buffers=2, tile=1 MiB, cold-ish) under '
                f'systemd-run --user --scope with MemoryMax={CGROUP_MEMORY_MAX} and '
                f'MemorySwapMax={CGROUP_SWAP_MAX}; cgroup memory.peak includes charged page cache and interpreter runtime.'
                if cgroup_run and not isinstance(cgroup_run.get('error'), str) else
                'cgroup measurement unavailable; see cgroup_limited_run error'),
        },
        'memory_safety': {
            'min_mem_available_headroom_kib': MIN_MEM_AVAILABLE_KIB,
            'headroom_checked_before_each_child': True,
            'aborted_low_memory': aborted_low_memory,
            'cgroup_memory_max': CGROUP_MEMORY_MAX,
            'cgroup_memory_swap_max': CGROUP_SWAP_MAX,
            'cgroup_supported': shutil.which('systemd-run') is not None,
        },
        'system_memory': {
            'mem_total_kib_at_end': mem.get('MemTotal'),
            'mem_available_kib_at_end': mem.get('MemAvailable'),
            'min_mem_available_kib_sampled': min(min_avail_vals) if min_avail_vals else None,
            'sampling_interval_ms': SAMPLE_INTERVAL * 1000,
            'note': 'Sampled from /proc/meminfo by the benchmark parent while each child ran.',
        },
        'caveats': [
            'Total process memory is NOT claimed bounded by staging buffers alone; managed budget covers the nine named categories only.',
            'Python interpreter, ctypes, page cache, thread stacks, libc allocator overhead and caller-owned buffers are outside the managed budget.',
            'posix_fadvise(DONTNEED) is advisory; cold-ish reads are not proven cache-cold.',
            'No privileged cache-drop commands or llama.cpp inference were used.',
            'Block-0 has no KV cache; attention_kv is accounted in the budget schema but remains zero for this layer.',
        ],
    }
    (RESULTS / 'v04-memory-report.json').write_text(json.dumps(mem_report, indent=2))

    print('\nSummary (median wall ms, median read MiB/s):')
    for cfg in configs:
        m = cfg['metrics']
        print(f"  cache={cfg['cache_mode']:9s} w={cfg['workers']} b={cfg['buffer_count']} "
              f"tile={cfg['tile_size_bytes']:7d}: wall={m['wall_ms']['median']:7.2f} ms "
              f"read={m['read_throughput_mib_per_s']['median']:6.1f} MiB/s "
              f"rss={m['peak_rss_kib']['median']:.0f} KiB "
              f"read_bytes={m['read_bytes_physical_delta']['median']:.0f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
