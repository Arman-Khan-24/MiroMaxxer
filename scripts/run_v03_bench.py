#!/usr/bin/env python3
"""MicroMaxxer v0.3 benchmark + memory report over the real 2B GGUF tensor.

Owned code measured: libmmx-tensor.so TileStream + native Q4_0 streamed matvec.
No llama.cpp inference, no model modification, no downloads, no privileged
cache-drop commands. Cold-ish uses advisory posix_fadvise(DONTNEED) only; it is
not proof of eviction and is labeled as such.
"""
import ctypes as c
import json
import math
import os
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
TENSOR_NAME = 'blk.0.attn_qkv.weight'
RESULTS = ROOT / 'results'
TILE_SIZES = [65536, 262144, 1048576]
WORKERS = [1, 2]
BUFFERS = [1, 2]
CACHE_MODES = ['cold_ish', 'warm']
REPEATS = 5
SAMPLE_INTERVAL = 0.01
CAT_STAGING, CAT_READER, CAT_CACHE, CAT_META, CAT_KERNEL = 0, 1, 2, 3, 4


class BudgetConfig(c.Structure):
    _fields_ = [('total_limit', c.c_uint64), ('category_limit', c.c_uint64 * 5)]


class BudgetStats(c.Structure):
    _fields_ = [
        ('current', c.c_uint64 * 5), ('peak', c.c_uint64 * 5),
        ('total_current', c.c_uint64), ('total_peak', c.c_uint64),
        ('total_limit', c.c_uint64), ('rejected_reservations', c.c_uint64),
    ]


class MatvecParams(c.Structure):
    _fields_ = [
        ('type', c.c_int), ('cols', c.c_uint64), ('rows', c.c_uint64),
        ('x', c.POINTER(c.c_float)), ('y', c.POINTER(c.c_float)),
        ('range_offset', c.c_uint64), ('range_length', c.c_uint64),
        ('tile_size', c.c_uint64), ('buffer_count', c.c_uint32), ('workers', c.c_uint32),
    ]


class ExecStats(c.Structure):
    _fields_ = [
        ('wall_ns', c.c_uint64), ('compute_ns', c.c_uint64), ('io_wait_ns', c.c_uint64),
        ('io_ns', c.c_uint64), ('backpressure_wait_ns', c.c_uint64),
        ('tiles', c.c_uint64), ('bytes_read', c.c_uint64), ('rows_processed', c.c_uint64),
        ('tile_size', c.c_uint64), ('workers', c.c_uint32), ('buffer_count', c.c_uint32),
        ('staging_slots_peak_sum', c.c_uint32), ('staging_bytes_peak_sum', c.c_uint64),
        ('error', c.c_int),
    ]


def load_lib():
    lib = c.CDLL(str(LIB_PATH))
    lib.mmx_budget_create.argtypes = [c.POINTER(BudgetConfig)]
    lib.mmx_budget_create.restype = c.c_void_p
    lib.mmx_budget_destroy.argtypes = [c.c_void_p]
    lib.mmx_budget_get_stats.argtypes = [c.c_void_p, c.POINTER(BudgetStats)]
    lib.mmx_budget_get_stats.restype = c.c_int
    lib.mmx_stream_matvec.argtypes = [c.c_char_p, c.c_uint64, c.c_uint64, c.c_void_p,
                                      c.POINTER(MatvecParams), c.POINTER(ExecStats)]
    lib.mmx_stream_matvec.restype = c.c_int
    return lib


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
        peak = base / 'memory.peak'
        maxv = base / 'memory.max'
        return {
            'path': str(base),
            'memory_peak_bytes': int(peak.read_text().strip()) if peak.exists() else None,
            'memory_max': maxv.read_text().strip() if maxv.exists() else None,
        }
    except OSError:
        return None


def make_budget(lib, total, staging, meta, kernel):
    cfg = BudgetConfig()
    cfg.total_limit = total
    vals = [staging, 0, 0, meta, kernel]
    for i, v in enumerate(vals):
        cfg.category_limit[i] = v
    h = lib.mmx_budget_create(c.byref(cfg))
    if not h:
        raise RuntimeError('budget create failed')
    return h


def single_run(args):
    lib = load_lib()
    path = args['path']
    cols, rows = int(args['cols']), int(args['rows'])
    tbytes = int(args['tensor_bytes'])
    tile, buffers, workers = int(args['tile_size']), int(args['buffer_count']), int(args['workers'])
    need_staging = workers * buffers * tile
    need_meta = workers * 4096
    need_kernel = workers * 512
    need_total = need_staging + need_meta + need_kernel
    xa = (c.c_float * cols)(*[((i % 13) - 6) / 8.0 for i in range(cols)])
    y = (c.c_float * rows)()
    params = MatvecParams()
    params.type = int(args['type'])
    params.cols = cols
    params.rows = rows
    params.x = xa
    params.y = y
    params.range_offset = 0
    params.range_length = tbytes
    params.tile_size = tile
    params.buffer_count = buffers
    params.workers = workers

    def invoke():
        h = make_budget(lib, need_total, need_staging, need_meta, need_kernel)
        st = ExecStats()
        rc = lib.mmx_stream_matvec(path.encode(), int(args['tensor_offset']), tbytes, h,
                                   c.byref(params), c.byref(st))
        bs = BudgetStats()
        lib.mmx_budget_get_stats(h, c.byref(bs))
        lib.mmx_budget_destroy(h)
        return rc, st, bs

    fadvise_rc = None
    if args['cache_mode'] == 'warm':
        rc_warm, _, _ = invoke()
        if rc_warm != 0:
            print(json.dumps({'error': 'warmup failed', 'rc': rc_warm}))
            return 1
    else:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        try:
            off = int(args['tensor_offset'])
            fadvise_rc = os.posix_fadvise(fd, off, tbytes, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)

    read_before = io_read_bytes()
    t0 = time.perf_counter_ns()
    rc, st, bs = invoke()
    parent_wall_ns = time.perf_counter_ns() - t0
    read_after = io_read_bytes()
    result = {
        'rc': rc,
        'error': st.error,
        'wall_ns': st.wall_ns,
        'harness_call_ns': parent_wall_ns,
        'compute_ns': st.compute_ns,
        'io_wait_ns': st.io_wait_ns,
        'io_ns': st.io_ns,
        'backpressure_wait_ns': st.backpressure_wait_ns,
        'tiles': st.tiles,
        'bytes_read': st.bytes_read,
        'rows_processed': st.rows_processed,
        'tile_size': st.tile_size,
        'workers': st.workers,
        'buffer_count': st.buffer_count,
        'staging_slots_peak_sum': st.staging_slots_peak_sum,
        'staging_bytes_peak_sum': st.staging_bytes_peak_sum,
        'budget_peak': {
            'staging': bs.peak[CAT_STAGING],
            'reader_workspace': bs.peak[CAT_READER],
            'cache': bs.peak[CAT_CACHE],
            'scheduler_metadata': bs.peak[CAT_META],
            'kernel_workspace': bs.peak[CAT_KERNEL],
            'total': bs.total_peak,
            'limit_total': bs.total_limit,
            'current_after': bs.total_current,
            'rejected_reservations': bs.rejected_reservations,
        },
        'processor_read_bytes_delta': (read_after - read_before)
        if (read_after is not None and read_before is not None) else None,
        'rss_peak_kib': vmhwm_kib(),
        'ru_maxrss_kib': None,
        'cache_mode': args['cache_mode'],
        'fadvise_dontneed_rc': fadvise_rc,
        'fadvise_is_advisory_only': True,
        'caller_owned_x_bytes': cols * 4,
        'caller_owned_y_bytes': rows * 4,
    }
    import resource
    result['ru_maxrss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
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


def med_range(values, scale=1.0):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    scaled = [v / scale for v in vals]
    return {'median': statistics.median(scaled), 'min': min(scaled), 'max': max(scaled),
            'n': len(scaled)}


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == '--single':
        return single_run(json.loads(sys.argv[2]))
    if not MODEL.exists():
        print(f'model missing: {MODEL}', file=sys.stderr)
        return 2
    if not LIB_PATH.exists():
        print(f'library missing: {LIB_PATH}', file=sys.stderr)
        return 2
    with GGUF(MODEL) as g:
        t = next(x for x in g.tensors if x['name'] == TENSOR_NAME)
    cols, rows = t['dims']
    tbytes = t['bytes']
    assert t['type'] == 2, 'expected Q4_0 tensor'
    element_count = cols * rows
    base_args = {
        'path': str(MODEL), 'tensor_offset': t['absolute'], 'tensor_bytes': tbytes,
        'type': t['type'], 'cols': cols, 'rows': rows,
    }
    print(f'MicroMaxxer v0.3 benchmark: tensor {TENSOR_NAME} cols={cols} rows={rows} '
          f'bytes={tbytes} offset={t["absolute"]}', flush=True)

    configs = []
    total_runs = 0
    for cache_mode in CACHE_MODES:
        for workers in WORKERS:
            for buffers in BUFFERS:
                for tile in TILE_SIZES:
                    cfg = {'workers': workers, 'buffer_count': buffers,
                           'tile_size': tile, 'cache_mode': cache_mode}
                    runs = []
                    for rep in range(REPEATS):
                        args = dict(base_args, tile_size=tile, buffer_count=buffers,
                                    workers=workers, cache_mode=cache_mode)
                        rec = run_child(args)
                        total_runs += 1
                        rec_err = rec.get('error')
                        if isinstance(rec_err, str) and ('child failed' in rec_err or 'warmup failed' in rec_err):
                            print('  run failed:', rec, file=sys.stderr)
                            continue
                        if rec.get('rc') != 0:
                            print('  non-zero rc:', rec.get('rc'), rec.get('error'), file=sys.stderr)
                            continue
                        runs.append(rec)
                        print(f'  cache={cache_mode} workers={workers} buffers={buffers} '
                              f'tile={tile} rep={rep + 1}/{REPEATS}: wall='
                              f'{rec["wall_ns"] / 1e6:.2f} ms read_bytes='
                              f'{rec["processor_read_bytes_delta"]} rss={rec["rss_peak_kib"]} KiB',
                              flush=True)
                    if not runs:
                        continue
                    wall_ms = [r['wall_ns'] / 1e6 for r in runs]
                    # Throughput per run then median/range.
                    read_mibs = [tbytes / (1024 * 1024) / (r['wall_ns'] / 1e9) for r in runs]
                    compute_melem = [element_count / (r['wall_ns'] / 1e9) / 1e6 for r in runs]
                    cfg_out = {
                        'workers': workers, 'buffer_count': buffers,
                        'tile_size_bytes': tile, 'cache_mode': cache_mode,
                        'repeats': len(runs), 'element_count': element_count,
                        'range_bytes': tbytes,
                        'metrics': {
                            'wall_ms': med_range([r['wall_ns'] for r in runs], 1e6),
                            'parent_wall_ms': med_range([r['parent_wall_ns'] for r in runs], 1e6),
                            'read_throughput_mib_per_s': med_range(read_mibs),
                            'compute_throughput_Melem_per_s': med_range(compute_melem),
                            'kernel_compute_ms_sum_workers': med_range([r['compute_ns'] for r in runs], 1e6),
                            'io_wait_ms_sum_workers': med_range([r['io_wait_ns'] for r in runs], 1e6),
                            'pread_io_ms_sum_workers': med_range([r['io_ns'] for r in runs], 1e6),
                            'backpressure_wait_ms_sum_workers': med_range(
                                [r['backpressure_wait_ns'] for r in runs], 1e6),
                            'read_bytes_physical_delta': med_range(
                                [r['processor_read_bytes_delta'] for r in runs]),
                            'peak_rss_kib': med_range([r['rss_peak_kib'] for r in runs]),
                            'min_mem_available_kib': med_range(
                                [r['parent_min_mem_available_kib'] for r in runs]),
                            'staging_slots_occupied_peak': med_range(
                                [r['staging_slots_peak_sum'] for r in runs]),
                            'staging_bytes_occupied_peak': med_range(
                                [r['staging_bytes_peak_sum'] for r in runs]),
                            'managed_budget_total_peak_bytes': med_range(
                                [r['budget_peak']['total'] for r in runs]),
                        },
                        'runs': runs,
                    }
                    configs.append(cfg_out)

    # Representative cgroup-limited single run for memory report.
    cgroup_run = None
    if shutil_which('systemd-run'):
        args = dict(base_args, tile_size=1048576, buffer_count=2, workers=2,
                    cache_mode='cold_ish', isolated_cgroup=True)
        cmd = ['systemd-run', '--user', '--scope', '--quiet',
               '-p', 'MemoryMax=64M', '-p', 'MemorySwapMax=0',
               sys.executable, str(Path(__file__).resolve()), '--single', json.dumps(args)]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if p.returncode == 0 and p.stdout.strip():
                cgroup_run = json.loads(p.stdout.strip().splitlines()[-1])
            else:
                cgroup_run = {'error': 'systemd-run failed', 'returncode': p.returncode,
                              'stderr': p.stderr[-1000:]}
        except (OSError, subprocess.SubprocessError) as e:
            cgroup_run = {'error': str(e)}
    else:
        cgroup_run = {'error': 'systemd-run not available'}

    stamp = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    mem = meminfo()
    bench = {
        'schema': 'micromaxxer-v03-benchmarks-v1',
        'generated_at': stamp,
        'model': str(MODEL),
        'model_modified': False,
        'llama_cpp_inference_used': False,
        'tensor': {'name': TENSOR_NAME, 'type': 'Q4_0', 'type_id': t['type'],
                   'cols': cols, 'rows': rows, 'bytes': tbytes, 'absolute': t['absolute']},
        'config': {
            'tile_sizes_bytes': TILE_SIZES, 'workers': WORKERS, 'buffer_counts': BUFFERS,
            'cache_modes': CACHE_MODES, 'repeats': REPEATS,
            'cold_ish_method': 'posix_fadvise(fd, tensor_offset, tensor_bytes, POSIX_FADV_DONTNEED) per run; advisory only, not proof of eviction',
            'warm_method': 'one unmeasured warm-up streamed matvec on the same range in the same fresh process',
            'does_not_run_llama_cpp': True,
        },
        'notes': [
            'All compute/streaming code is MicroMaxxer-owned libmmx-tensor.so; no ggml in benchmark path.',
            'Each run is a fresh Python+ctypes subprocess; peak RSS includes interpreter/runtime overhead, not just MicroMaxxer-managed memory.',
            'kernel_compute_ms/io_wait_ms/pread_io_ms are sums across workers; with 2 workers they can overlap in wall time.',
            'physical read_bytes is the /proc/self/io read_bytes delta for the measured subprocess only.',
            'MemAvailable sampled by the parent every ~10 ms; min is reported per run and across runs.',
        ],
        'configs': configs,
        'failed_configs': 24 - len(configs),
        'run_count_total': total_runs,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / 'v03-benchmarks.json').write_text(json.dumps(bench, indent=2))

    # Aggregate memory report from managed budget peaks and measured process data.
    all_runs = [r for cfg in configs for r in cfg['runs']]
    max_budget = max(all_runs, key=lambda r: r['budget_peak']['total'])
    max_staging = max(r['budget_peak']['staging'] for r in all_runs)
    max_meta = max(r['budget_peak']['scheduler_metadata'] for r in all_runs)
    max_kernel = max(r['budget_peak']['kernel_workspace'] for r in all_runs)
    rss_vals = [r['rss_peak_kib'] for r in all_runs if r.get('rss_peak_kib') is not None]
    min_avail_vals = [r['parent_min_mem_available_kib'] for r in all_runs
                      if r.get('parent_min_mem_available_kib') is not None]
    read_vals = [r['processor_read_bytes_delta'] for r in all_runs
                 if r.get('processor_read_bytes_delta') is not None]
    mem_report = {
        'schema': 'micromaxxer-v03-memory-report-v1',
        'generated_at': stamp,
        'managed_memory': {
            'accounted_by': 'MemoryBudget (MicroMaxxer-owned)',
            'formula': {
                'staging': 'workers * buffer_count * tile_size',
                'scheduler_metadata': '4096 * workers (fixed bookkeeping reserve)',
                'kernel_workspace': '512 * workers (carry + state reserve)',
                'reader_workspace': '0 (pread writes directly into staging)',
                'cache': '0 (no tensor cache in v0.3)',
            },
            'measured_peak_bytes': {
                'staging': max_staging,
                'scheduler_metadata': max_meta,
                'kernel_workspace': max_kernel,
                'reader_workspace': max(r['budget_peak']['reader_workspace'] for r in all_runs),
                'cache': max(r['budget_peak']['cache'] for r in all_runs),
                'total': max_budget['budget_peak']['total'],
                'total_at_config': {
                    'workers': max_budget['workers'],
                    'buffer_count': max_budget['buffer_count'],
                    'tile_size_bytes': max_budget['tile_size'],
                },
            },
            'budget_enforced': all(r['budget_peak']['rejected_reservations'] == 0 and
                                   r['budget_peak']['current_after'] == 0 for r in all_runs),
            'caller_owned_outside_budget': {
                'x_bytes': max_budget['caller_owned_x_bytes'],
                'y_bytes': max_budget['caller_owned_y_bytes'],
                'note': 'x/y activations/results are caller-owned and deliberately excluded from MemoryBudget accounting.',
            },
        },
        'measured_process': {
            'method': 'fresh Python+ctypes subprocess per run; ru_maxrss/VmHWM of the whole process',
            'rss_peak_kib': med_range(rss_vals) if rss_vals else None,
            'rss_peak_mib': ({k: (v / 1024.0 if isinstance(v, float) else v)
                              for k, v in med_range(rss_vals).items()}
                             if rss_vals else None),
            'physical_read_bytes_delta': med_range(read_vals) if read_vals else None,
            'cgroup_limited_run': cgroup_run,
            'cgroup_limited_run_note': (
                'One representative run (workers=2, buffers=2, tile=1 MiB, cold-ish) under '
                'systemd-run --user --scope with MemoryMax=64M and MemorySwapMax=0; '
                'cgroup memory.peak includes charged page cache and interpreter runtime.'
                if cgroup_run and not isinstance(cgroup_run.get('error'), str) else
                'cgroup measurement unavailable; see cgroup_limited_run error'),
        },
        'system_memory': {
            'mem_total_kib_at_end': mem.get('MemTotal'),
            'min_mem_available_kib_sampled': min(min_avail_vals) if min_avail_vals else None,
            'sampling_interval_ms': SAMPLE_INTERVAL * 1000,
            'note': 'Sampled from /proc/meminfo by the benchmark parent while each child ran.',
        },
        'caveats': [
            'Total process memory is NOT claimed bounded by staging buffers alone; managed budget covers staging + metadata + kernel workspace only.',
            'Python interpreter, ctypes, page cache, thread stacks, libc allocator overhead and caller-owned x/y are outside the managed budget.',
            'posix_fadvise(DONTNEED) is advisory; cold-ish reads are not proven cache-cold.',
            'No privileged cache-drop commands or llama.cpp inference were used.',
        ],
    }
    (RESULTS / 'v03-memory-report.json').write_text(json.dumps(mem_report, indent=2))

    print('\nSummary (median wall ms, median read MiB/s):')
    for cfg in configs:
        m = cfg['metrics']
        print(f"  cache={cfg['cache_mode']:9s} w={cfg['workers']} b={cfg['buffer_count']} "
              f"tile={cfg['tile_size_bytes']:7d}: wall={m['wall_ms']['median']:7.2f} ms "
              f"read={m['read_throughput_mib_per_s']['median']:6.1f} MiB/s "
              f"rss={m['peak_rss_kib']['median']:.0f} KiB "
              f"read_bytes={m['read_bytes_physical_delta']['median']:.0f}")
    return 0


def shutil_which(name):
    import shutil
    return shutil.which(name)


if __name__ == '__main__':
    sys.exit(main())
