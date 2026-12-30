#!/usr/bin/env python3
"""MicroMaxxer v0.6 Q6_K benchmark + bounded-memory report.

Measures:
  - kernel-only scalar/AVX2 block decode and row dot (synthetic + real rows)
  - bounded streamed matvec / embedding-row / tied-head on synthetic matrices
  - real selected-row validation timings from the local GGUF (read-only)
  - optional single full 248,320-row tied-head smoke run (--full-head only)

No full-model inference, no tokens/second claims, no full-head repeats, no
model modification, no privileged cache-drop. Cold-ish uses advisory
posix_fadvise(DONTNEED) and is not proof of eviction. Intended to be run inside
scripts/v06-safe-run.sh (cgroup v2 MemoryMax, MemorySwapMax=0, >=1 GiB free).
"""
import argparse
import ctypes as c
import datetime
import json
import math
import os
from pathlib import Path
import random
import statistics
import struct
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from mmx_gguf import GGUF  # noqa: E402

MODEL = Path('/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf')
BUILD_DIR = ROOT / 'build-v06'
RESULTS_DIR = ROOT / 'results'
Q6K_BLOCKS_PER_ROW = 8
Q6K_BLOCK_BYTES = 210
Q6K_ROW_BYTES = 1680
Q6K_COLS = 2048
Q6K_ROWS = 248320

MMX_OK = 0
SENTINEL = 12345.0


class BudgetConfig(c.Structure):
    _fields_ = [('total_limit', c.c_uint64), ('category_limit', c.c_uint64 * 9)]


class BudgetStats(c.Structure):
    _fields_ = [('current', c.c_uint64 * 9), ('peak', c.c_uint64 * 9),
                ('total_current', c.c_uint64), ('total_peak', c.c_uint64),
                ('total_limit', c.c_uint64), ('rejected', c.c_uint64)]


class MatvecParams(c.Structure):
    _fields_ = [('cols', c.c_uint64), ('rows', c.c_uint64),
                ('x', c.POINTER(c.c_float)), ('y', c.POINTER(c.c_float)),
                ('positions', c.c_uint32), ('range_offset', c.c_uint64),
                ('range_length', c.c_uint64), ('tile_size', c.c_uint64),
                ('buffer_count', c.c_uint32), ('workers', c.c_uint32),
                ('cancel_flag', c.POINTER(c.c_int32))]


class EmbedParams(c.Structure):
    _fields_ = [('cols', c.c_uint64), ('rows', c.c_uint64),
                ('tile_size', c.c_uint64), ('buffer_count', c.c_uint32),
                ('reserved', c.c_uint32), ('cancel_flag', c.POINTER(c.c_int32))]


class HeadParams(c.Structure):
    _fields_ = [('cols', c.c_uint64), ('rows', c.c_uint64),
                ('tile_size', c.c_uint64), ('buffer_count', c.c_uint32),
                ('workers', c.c_uint32), ('cancel_flag', c.POINTER(c.c_int32))]


STATS_FIELDS_U64 = (
    'wall_ns', 'compute_ns', 'io_wait_ns', 'io_ns', 'backpressure_wait_ns',
    'tiles', 'bytes_read', 'rows_processed', 'tile_size',
    'staging_bytes_peak_sum', 'caller_owned_input_bytes',
    'caller_owned_output_bytes', 'embedding_output_bytes',
    'logits_staging_bytes', 'budget_peak_staging',
    'budget_peak_reader_workspace', 'budget_peak_cache',
    'budget_peak_scheduler_metadata', 'budget_peak_kernel_workspace',
    'budget_peak_activations', 'budget_peak_hidden_io',
    'budget_total_peak_bytes', 'budget_rejected')


class Q6KStats(c.Structure):
    _fields_ = [(n, c.c_uint64) for n in STATS_FIELDS_U64]
    _fields_ += [(n, c.c_uint32) for n in
                 ('workers', 'buffer_count', 'staging_slots_peak_sum')]
    _fields_ += [('error', c.c_int32)]


CAT_NAMES = ['staging', 'reader_workspace', 'cache', 'scheduler_metadata',
             'kernel_workspace', 'activations', 'recurrent_conv_state',
             'attention_kv', 'hidden_io']


def stats_dict(st):
    return {n: getattr(st, n) for n in STATS_FIELDS_U64} | {
        'workers': st.workers, 'buffer_count': st.buffer_count,
        'staging_slots_peak_sum': st.staging_slots_peak_sum, 'error': st.error,
    }


def meminfo():
    out = {}
    try:
        with open('/proc/meminfo') as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    out[parts[0].rstrip(':')] = int(parts[1])
    except OSError:
        pass
    return out


def cpu_model():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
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


def cgroup_memory_info():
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


def load_libs(build_dir):
    lib = c.CDLL(str(build_dir / 'libmmx-tensor.so'))
    bench = c.CDLL(str(build_dir / 'libmmx-q6k-bench-v06.so'))
    U8P = c.POINTER(c.c_uint8)
    F32P = c.POINTER(c.c_float)
    lib.mmx_q6k_avx2_available.argtypes = []
    lib.mmx_q6k_avx2_available.restype = c.c_int
    lib.mmx_q6k_avx2_selected.argtypes = []
    lib.mmx_q6k_avx2_selected.restype = c.c_int
    lib.mmx_budget_v04_create.argtypes = [c.POINTER(BudgetConfig)]
    lib.mmx_budget_v04_create.restype = c.c_void_p
    lib.mmx_budget_destroy.argtypes = [c.c_void_p]
    lib.mmx_budget_v04_get_stats.argtypes = [c.c_void_p, c.POINTER(BudgetStats)]
    lib.mmx_budget_v04_get_stats.restype = c.c_int
    lib.mmx_q6k_stream_matvec.argtypes = [c.c_char_p, c.c_uint64, c.c_uint64,
                                          c.c_void_p, c.POINTER(MatvecParams),
                                          c.POINTER(Q6KStats)]
    lib.mmx_q6k_stream_matvec.restype = c.c_int
    lib.mmx_q6k_embed_row.argtypes = [c.c_char_p, c.c_uint64, c.c_uint64,
                                      c.c_void_p, c.POINTER(EmbedParams),
                                      c.c_uint64, F32P, c.POINTER(Q6KStats)]
    lib.mmx_q6k_embed_row.restype = c.c_int
    lib.mmx_q6k_tied_head.argtypes = [c.c_char_p, c.c_uint64, c.c_uint64,
                                      c.c_void_p, c.POINTER(HeadParams),
                                      F32P, F32P, c.POINTER(Q6KStats)]
    lib.mmx_q6k_tied_head.restype = c.c_int
    bench.bench_q6k_decode.argtypes = [U8P, c.c_uint64, F32P, c.c_int, c.c_int,
                                       c.POINTER(c.c_uint64)]
    bench.bench_q6k_decode.restype = c.c_int
    bench.bench_q6k_row_dot.argtypes = [U8P, c.c_uint64, c.c_uint64, F32P, c.c_int,
                                        c.c_int, c.POINTER(c.c_uint64),
                                        c.POINTER(c.c_double)]
    bench.bench_q6k_row_dot.restype = c.c_int
    return lib, bench


def encode_block(rng, d=0.125):
    ql = bytes(rng.randrange(256) for _ in range(128))
    qh = bytes(rng.randrange(256) for _ in range(64))
    sc = bytes(rng.randrange(256) for _ in range(16))
    return ql + qh + sc + struct.pack('<e', d)


def make_synthetic_bytes(cols, rows, seed=1234):
    rng = random.Random(seed)
    d_values = [0.0, 0.125, -0.25, 0.5, 1.0, -1.5, 2**-24]
    out = bytearray()
    for idx in range(rows * (cols // 256)):
        d = d_values[idx % len(d_values)]
        out.extend(encode_block(rng, d if d != 0.0 else 0.125))
    return bytes(out)


def fadvise_dontneed_range(path, offset, length):
    try:
        fd = os.open(str(path), os.O_RDONLY | os.O_CLOEXEC)
        try:
            return os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        return None


def median_range(values):
    return {'median': statistics.median(values), 'min': min(values),
            'max': max(values), 'n': len(values)}


def bench_decode(bench, raw, n_blocks, use_avx2, repeats, rounds=3):
    src = (c.c_uint8 * len(raw)).from_buffer_copy(raw)
    out = (c.c_float * (n_blocks * 256))()
    samples = []
    for _ in range(rounds):
        ns = c.c_uint64(0)
        rc = bench.bench_q6k_decode(src, n_blocks, out, int(use_avx2), repeats,
                                    c.byref(ns))
        assert rc == 0, rc
        samples.append(ns.value / (repeats * n_blocks))
    med = statistics.median(samples)
    return {
        'ns_per_block': med,
        'ns_per_block_range': median_range(samples),
        'blocks_per_s': n_blocks * 1e9 / (med * n_blocks),
        'elements_per_s': 256e9 / med,
        'packed_bytes_per_s': 210e9 / med,
        'rows_2048_per_s': 1e9 / (med * Q6K_BLOCKS_PER_ROW),
        'repeats_per_round': repeats, 'rounds': rounds,
    }


def bench_row_dot(bench, rows_bytes, n_rows, cols, x, use_avx2, repeats, rounds=3):
    src = (c.c_uint8 * len(rows_bytes)).from_buffer_copy(rows_bytes)
    xa = (c.c_float * len(x))(*x)
    row_bytes = (cols // 256) * 210
    samples = []
    checksum = 0.0
    for _ in range(rounds):
        ns = c.c_uint64(0)
        ck = c.c_double(0.0)
        rc = bench.bench_q6k_row_dot(src, n_rows, cols, xa, int(use_avx2),
                                     repeats, c.byref(ns), c.byref(ck))
        assert rc == 0, rc
        samples.append(ns.value / (repeats * n_rows))
        checksum = ck.value
    med = statistics.median(samples)
    return {
        'ns_per_row': med,
        'ns_per_row_range': median_range(samples),
        'rows_per_s': 1e9 / med,
        'packed_bytes_per_s': row_bytes * 1e9 / med,
        'elements_per_s': cols * 1e9 / med,
        'effective_gflops_2flop_per_elem': 2.0 * cols / med,
        'checksum': checksum,
        'repeats_per_round': repeats, 'rounds': rounds,
    }


class Runner:
    def __init__(self, lib, model_info):
        self.lib = lib
        self.model_info = model_info

    def make_budget(self, staging=16 << 20, hidden=8 << 20, activations=8 << 20,
                    kernel=1 << 20, total=64 << 20):
        limits = [staging, 1 << 20, 1 << 20, 1 << 20, kernel,
                  activations, 1 << 20, 1 << 20, hidden]
        cfg = BudgetConfig(total, (c.c_uint64 * 9)(*limits))
        h = self.lib.mmx_budget_v04_create(c.byref(cfg))
        if not h:
            raise RuntimeError('budget create failed')
        return h, limits

    def _finish(self, h, limits, st, rc, wall_ns, cold_range):
        bs = BudgetStats()
        assert self.lib.mmx_budget_v04_get_stats(h, c.byref(bs)) == 0
        assert bs.total_current == 0, bs.total_current
        self.lib.mmx_budget_destroy(h)
        s = stats_dict(st)
        return {
            'rc': rc, 'harness_wall_ns': wall_ns,
            'stats': s,
            'budget': {
                'peak': {name: bs.peak[i] for i, name in enumerate(CAT_NAMES)},
                'limits': {name: limits[i] for i, name in enumerate(CAT_NAMES)},
                'total_limit': int(bs.total_limit),
                'total_peak': int(bs.total_peak),
                'total_current_after': int(bs.total_current),
                'rejected_reservations': int(bs.rejected),
            },
            'fadvise_dontneed_rc': cold_range,
        }

    def stream_matvec(self, path, offset, tensor_bytes, cols, rows, x, positions,
                      scalar, tile, buffers, workers, range_offset=0,
                      range_length=None, cold=False):
        prev = os.environ.get('MMX_FORCE_SCALAR')
        os.environ['MMX_FORCE_SCALAR'] = '1' if scalar else '0'
        try:
            if range_length is None:
                range_length = tensor_bytes - range_offset
            h, limits = self.make_budget(
                staging=max(4 << 20, tile * buffers * workers * 2),
                hidden=8 << 20)
            xa = (c.c_float * len(x))(*x)
            ya = (c.c_float * (rows * positions))(*([SENTINEL] * (rows * positions)))
            flag = c.c_int32(0)
            p = MatvecParams(cols, rows, xa, ya, positions, range_offset,
                             range_length, tile, buffers, workers,
                             c.pointer(flag))
            st = Q6KStats()
            fadv = None
            if cold:
                fadv = fadvise_dontneed_range(path, offset + range_offset, range_length)
            t0 = time.perf_counter_ns()
            rc = self.lib.mmx_q6k_stream_matvec(
                os.fsencode(path), offset, tensor_bytes, h, c.byref(p), c.byref(st))
            wall = time.perf_counter_ns() - t0
            rec = self._finish(h, limits, st, rc, wall, fadv)
            rec['selected'] = (range_offset // ((cols // 256) * 210),
                               range_length // ((cols // 256) * 210))
        finally:
            if prev is None:
                os.environ.pop('MMX_FORCE_SCALAR', None)
            else:
                os.environ['MMX_FORCE_SCALAR'] = prev
        return rec, list(ya)

    def tied_head(self, path, offset, tensor_bytes, cols, rows, hidden, scalar,
                  tile, buffers, workers, cold=False):
        prev = os.environ.get('MMX_FORCE_SCALAR')
        os.environ['MMX_FORCE_SCALAR'] = '1' if scalar else '0'
        try:
            h, limits = self.make_budget(
                staging=max(4 << 20, tile * buffers * workers * 2),
                hidden=8 << 20)
            xa = (c.c_float * len(hidden))(*hidden)
            out = (c.c_float * rows)(*([SENTINEL] * rows))
            flag = c.c_int32(0)
            p = HeadParams(cols, rows, tile, buffers, workers, c.pointer(flag))
            st = Q6KStats()
            fadv = None
            if cold:
                fadv = fadvise_dontneed_range(path, offset, tensor_bytes)
            t0 = time.perf_counter_ns()
            rc = self.lib.mmx_q6k_tied_head(
                os.fsencode(path), offset, tensor_bytes, h, c.byref(p),
                xa, out, c.byref(st))
            wall = time.perf_counter_ns() - t0
            rec = self._finish(h, limits, st, rc, wall, fadv)
        finally:
            if prev is None:
                os.environ.pop('MMX_FORCE_SCALAR', None)
            else:
                os.environ['MMX_FORCE_SCALAR'] = prev
        return rec, list(out)

    def embed_row(self, path, offset, tensor_bytes, cols, rows, token_id, scalar,
                  tile, buffers, cold=False):
        prev = os.environ.get('MMX_FORCE_SCALAR')
        os.environ['MMX_FORCE_SCALAR'] = '1' if scalar else '0'
        try:
            h, limits = self.make_budget(staging=max(4 << 20, tile * buffers * 2),
                                         activations=8 << 20)
            out = (c.c_float * cols)(*([SENTINEL] * cols))
            flag = c.c_int32(0)
            p = EmbedParams(cols, rows, tile, buffers, 0, c.pointer(flag))
            st = Q6KStats()
            fadv = None
            if cold:
                fadv = fadvise_dontneed_range(path, offset + token_id * ((cols // 256) * 210),
                                              (cols // 256) * 210)
            t0 = time.perf_counter_ns()
            rc = self.lib.mmx_q6k_embed_row(
                os.fsencode(path), offset, tensor_bytes, h, c.byref(p),
                token_id, out, c.byref(st))
            wall = time.perf_counter_ns() - t0
            rec = self._finish(h, limits, st, rc, wall, fadv)
        finally:
            if prev is None:
                os.environ.pop('MMX_FORCE_SCALAR', None)
            else:
                os.environ['MMX_FORCE_SCALAR'] = prev
        return rec, list(out)


def stream_timing(runner, runs, **kw):
    samples = []
    last = None
    for _ in range(runs):
        rec, _ = runner.stream_matvec(**kw)
        assert rec['rc'] == MMX_OK, rec
        samples.append(rec)
        last = rec
    walls = [r['harness_wall_ns'] for r in samples]
    computes = [r['stats']['compute_ns'] for r in samples]
    rows_processed = last['stats']['rows_processed']
    bytes_read = last['stats']['bytes_read']
    wall_med = statistics.median(walls)
    comp_med = statistics.median(computes)
    return {
        'config': {
            'scalar_forced': kw['scalar'], 'tile_size': kw['tile'],
            'buffer_count': kw['buffers'], 'workers': kw['workers'],
            'positions': kw['positions'],
            'range_offset': kw.get('range_offset', 0),
            'range_length': kw.get('range_length', None), 'cold_ish': kw.get('cold', False),
        },
        'samples': runs,
        'wall_ns': median_range(walls) | {'median': wall_med},
        'compute_ns': median_range(computes) | {'median': comp_med},
        'rows_per_s_wall': rows_processed * 1e9 / wall_med,
        'rows_per_s_compute': rows_processed * 1e9 / comp_med if comp_med else None,
        'packed_bytes_per_s_wall': bytes_read * 1e9 / wall_med,
        'stats': last['stats'],
        'budget': last['budget'],
        'last_fadvise_rc': last['fadvise_dontneed_rc'],
        'selected': last.get('selected'),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build-dir', default=str(BUILD_DIR))
    ap.add_argument('--output', default=str(RESULTS_DIR / 'v06-q6k-benchmarks.json'))
    ap.add_argument('--full-head', action='store_true')
    ap.add_argument('--repeats', type=int, default=3)
    args = ap.parse_args()
    build_dir = Path(args.build_dir).resolve()

    start_mem = meminfo()
    lib, bench = load_libs(build_dir)
    avx2_available = lib.mmx_q6k_avx2_available()
    with GGUF(MODEL) as g:
        t = next(x for x in g.tensors if x['name'] == 'token_embd.weight')
        model_info = {'name': t['name'], 'offset': t['absolute'], 'bytes': t['bytes'],
                      'cols': t['dims'][0], 'rows': t['dims'][1], 'type': t['type']}
    assert model_info['cols'] == Q6K_COLS and model_info['rows'] == Q6K_ROWS
    assert model_info['bytes'] == model_info['rows'] * Q6K_ROW_BYTES
    assert model_info['type'] == 14
    runner = Runner(lib, model_info)
    report = {
        'meta': {
            'generated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'micro_maxxer': 'v0.6 Stage 1 Q6_K native decode + tensor ops',
            'host': {
                'cpu_model': cpu_model(), 'logical_cpus': os.cpu_count(),
                'mem_total_kib': start_mem.get('MemTotal'),
                'mem_available_start_kib': start_mem.get('MemAvailable'),
                'swap_total_kib': start_mem.get('SwapTotal'),
                'swap_free_kib': start_mem.get('SwapFree'),
            },
            'build_dir': str(build_dir),
            'model': str(MODEL), 'model_size_bytes': MODEL.stat().st_size,
            'tensor': model_info,
            'avx2_available': avx2_available,
            'avx2_selected': lib.mmx_q6k_avx2_selected(),
            'kernel_workspace_reserve_bytes': 512,
            'notes': [
                'Kernel-only timings are in-memory packed-byte microbenchmarks.',
                'Rows/s and packed bytes/s are wall-clock rates over streamed Q6_K rows.',
                'Cold-ish uses advisory posix_fadvise(DONTNEED) on the measured range only.',
                'No full-model inference, no tokenizer, no tokens/second claim.',
                'Kernel workspace is bounded by kKernelWorkspaceReserve=512 bytes per worker.',
            ],
        },
        'kernel_only': {},
        'streaming': {},
    }

    # ---------------- kernel-only benchmarks ----------------
    rng = random.Random(2026)
    syn_blocks = 64
    syn_raw = b''.join(encode_block(rng, [0.125, -0.5, 1.0, 2**-24][i % 4])
                       for i in range(syn_blocks))
    dec_syn = {'n_blocks': syn_blocks, 'repeats_per_round': 1000,
               'description': '64 synthetic Q6_K blocks held in memory'}
    for name, use in (('scalar', 0), ('avx2', 1)):
        if use and not avx2_available:
            dec_syn[name] = {'unsupported': True}
            continue
        dec_syn[name] = bench_decode(bench, syn_raw, syn_blocks, use, 1000)
    report['kernel_only']['block_decode_synthetic'] = dec_syn

    real_indices = [0, 1, 12345, 62080, 124160, 186240, 248046, 248319]
    real_rows = bytearray()
    with open(MODEL, 'rb') as f:
        for idx in real_indices:
            f.seek(model_info['offset'] + idx * Q6K_ROW_BYTES)
            data = f.read(Q6K_ROW_BYTES)
            assert len(data) == Q6K_ROW_BYTES
            real_rows.extend(data)
    real_rows = bytes(real_rows)
    dec_real = {'n_blocks': len(real_indices) * Q6K_BLOCKS_PER_ROW,
                'n_rows': len(real_indices), 'row_indices': real_indices,
                'repeats_per_round': 300,
                'description': '8 real token_embd.weight rows (64 blocks), packed in memory'}
    for name, use in (('scalar', 0), ('avx2', 1)):
        if use and not avx2_available:
            dec_real[name] = {'unsupported': True}
            continue
        dec_real[name] = bench_decode(bench, real_rows,
                                      len(real_indices) * Q6K_BLOCKS_PER_ROW, use, 300)
    report['kernel_only']['row_decode_real_2048'] = dec_real

    x_row = [c.c_float(rng.uniform(-1.0, 1.0)).value for _ in range(Q6K_COLS)]
    dot_syn = {
        'cols': Q6K_COLS, 'n_rows': 64, 'repeats_per_round': 200,
        'description': '64 synthetic 2048-element Q6_K rows, in-memory row dot',
        'scalar': bench_row_dot(bench, syn_raw, syn_blocks // Q6K_BLOCKS_PER_ROW,
                                Q6K_COLS, x_row, 0, 200),
    }
    if avx2_available:
        dot_syn['avx2'] = bench_row_dot(bench, syn_raw, syn_blocks // Q6K_BLOCKS_PER_ROW,
                                        Q6K_COLS, x_row, 1, 200)
    else:
        dot_syn['avx2'] = {'unsupported': True}
    report['kernel_only']['row_dot_synthetic_2048'] = dot_syn

    dot_real = {
        'cols': Q6K_COLS, 'n_rows': len(real_indices), 'row_indices': real_indices,
        'repeats_per_round': 300,
        'description': '8 real 2048-element token_embd.weight rows, in-memory row dot',
        'scalar': bench_row_dot(bench, real_rows, len(real_indices), Q6K_COLS,
                                x_row, 0, 300),
    }
    if avx2_available:
        dot_real['avx2'] = bench_row_dot(bench, real_rows, len(real_indices),
                                         Q6K_COLS, x_row, 1, 300)
        sc = abs(dot_real['scalar']['checksum'] - dot_real['avx2']['checksum'])
        dot_real['checksum_abs_diff_scalar_vs_avx2'] = sc
    else:
        dot_real['avx2'] = {'unsupported': True}
    report['kernel_only']['row_dot_real_2048'] = dot_real

    # ---------------- synthetic streaming benchmarks ----------------
    syn_rows = 512
    syn_cols = Q6K_COLS
    syn_mat = make_synthetic_bytes(syn_cols, syn_rows, seed=5678)
    syn_row_bytes = (syn_cols // 256) * 210
    x_vec = [c.c_float(rng.uniform(-1.0, 1.0)).value for _ in range(syn_cols)]
    with tempfile.TemporaryDirectory(prefix='mmx-v06-bench-') as td:
        syn_path = Path(td) / 'syn.q6k'
        syn_path.write_bytes(syn_mat)

        syn_results = []
        # primary worker/scalar matrix: tile 64 KiB, 2 buffers
        for scalar in (True, False):
            if not scalar and not avx2_available:
                continue
            for workers in (1, 2):
                syn_results.append(stream_timing(
                    runner, args.repeats, path=syn_path, offset=0,
                    tensor_bytes=len(syn_mat), cols=syn_cols, rows=syn_rows,
                    x=x_vec, positions=1, scalar=scalar, tile=65536, buffers=2,
                    workers=workers))
        # buffer sweep at workers=2
        syn_results.append(stream_timing(
            runner, args.repeats, path=syn_path, offset=0,
            tensor_bytes=len(syn_mat), cols=syn_cols, rows=syn_rows, x=x_vec,
            positions=1, scalar=not avx2_available, tile=65536, buffers=1,
            workers=2))
        # tile sweeps at workers=2, 2 buffers
        for tile in (4096, 262144):
            syn_results.append(stream_timing(
                runner, args.repeats, path=syn_path, offset=0,
                tensor_bytes=len(syn_mat), cols=syn_cols, rows=syn_rows,
                x=x_vec, positions=1, scalar=not avx2_available, tile=tile,
                buffers=2, workers=2))
        # batched positions check (4 positions) at baseline AVX2/2 workers
        syn_results.append(stream_timing(
            runner, args.repeats, path=syn_path, offset=0,
            tensor_bytes=len(syn_mat), cols=syn_cols, rows=syn_rows,
            x=x_vec * 4, positions=4, scalar=not avx2_available, tile=65536,
            buffers=2, workers=2))
        report['streaming']['synthetic_matvec'] = {
            'description': '512 x 2048 synthetic Q6_K matrix (860,160 B), page-cache resident',
            'tensor_bytes': len(syn_mat), 'cols': syn_cols, 'rows': syn_rows,
            'runs': syn_results,
        }

        # synthetic reduced tied-head: 256 x 2048
        head_rows = 256
        head_mat = make_synthetic_bytes(syn_cols, head_rows, seed=2468)
        head_path = Path(td) / 'head.q6k'
        head_path.write_bytes(head_mat)
        head_results = []
        for scalar in (True, False):
            if not scalar and not avx2_available:
                continue
            for workers in (1, 2):
                walls, computes = [], []
                last = None
                for _ in range(args.repeats):
                    rec, _ = runner.tied_head(
                        head_path, 0, len(head_mat), syn_cols, head_rows, x_vec,
                        scalar=scalar, tile=65536, buffers=2, workers=workers)
                    assert rec['rc'] == MMX_OK, rec
                    walls.append(rec['harness_wall_ns'])
                    computes.append(rec['stats']['compute_ns'])
                    last = rec
                wmed = statistics.median(walls)
                cmed = statistics.median(computes)
                head_results.append({
                    'config': {'scalar_forced': scalar, 'tile_size': 65536,
                               'buffer_count': 2, 'workers': workers},
                    'samples': args.repeats,
                    'wall_ns': median_range(walls) | {'median': wmed},
                    'compute_ns': median_range(computes) | {'median': cmed},
                    'rows_per_s_wall': head_rows * 1e9 / wmed,
                    'rows_per_s_compute': head_rows * 1e9 / cmed if cmed else None,
                    'packed_bytes_per_s_wall': len(head_mat) * 1e9 / wmed,
                    'stats': last['stats'], 'budget': last['budget'],
                })
        report['streaming']['synthetic_tied_head'] = {
            'description': '256 x 2048 synthetic Q6_K reduced-vocabulary tied head (430,080 B)',
            'tensor_bytes': len(head_mat), 'cols': syn_cols, 'rows': head_rows,
            'runs': head_results,
        }

        # ---------------- real selected-row streaming ----------------
        real_start_row = 124128
        real_count = 64
        real_range_offset = real_start_row * Q6K_ROW_BYTES
        real_range_bytes = real_count * Q6K_ROW_BYTES
        real_res = []
        for mode_cold in (False, True):
            for scalar in (True, False):
                if not scalar and not avx2_available:
                    continue
                for workers in (1, 2):
                    rec = stream_timing(
                        runner, args.repeats, path=MODEL,
                        offset=model_info['offset'], tensor_bytes=model_info['bytes'],
                        cols=Q6K_COLS, rows=Q6K_ROWS, x=x_vec, positions=1,
                        scalar=scalar, tile=4096, buffers=2, workers=workers,
                        range_offset=real_range_offset,
                        range_length=real_range_bytes, cold=mode_cold)
                    rec['start_row'] = real_start_row
                    rec['row_count'] = real_count
                    rec['cache_mode'] = 'cold_ish' if mode_cold else 'warm'
                    real_res.append(rec)
        report['streaming']['real_selected_rows_matvec'] = {
            'description': '64 contiguous real token_embd.weight rows '
                           f'[{real_start_row}, {real_start_row + real_count - 1}], '
                           'read via bounded TileStream; only this range is read',
            'start_row': real_start_row, 'row_count': real_count,
            'range_offset': real_range_offset, 'range_bytes': real_range_bytes,
            'runs': real_res,
        }

        # real embedding-row lookups
        real_tokens = [0, 124160, Q6K_ROWS - 1]
        embed_res = []
        for token in real_tokens:
            for mode_cold in (False, True):
                for scalar in (True, False):
                    if not scalar and not avx2_available:
                        continue
                    walls, computes, tiles = [], [], []
                    last = None
                    for _ in range(args.repeats):
                        rec, _ = runner.embed_row(
                            MODEL, model_info['offset'], model_info['bytes'],
                            Q6K_COLS, Q6K_ROWS, token, scalar=scalar,
                            tile=4096, buffers=2, cold=mode_cold)
                        assert rec['rc'] == MMX_OK, rec
                        walls.append(rec['harness_wall_ns'])
                        computes.append(rec['stats']['compute_ns'])
                        tiles.append(rec['stats']['tiles'])
                        last = rec
                    wmed = statistics.median(walls)
                    embed_res.append({
                        'token_id': token, 'cache_mode': 'cold_ish' if mode_cold else 'warm',
                        'config': {'scalar_forced': scalar, 'tile_size': 4096,
                                   'buffer_count': 2, 'workers': 1},
                        'wall_ns': median_range(walls) | {'median': wmed},
                        'compute_ns': median_range(computes) |
                                      {'median': statistics.median(computes)},
                        'bytes_read': last['stats']['bytes_read'],
                        'tiles': last['stats']['tiles'],
                        'rows_processed': last['stats']['rows_processed'],
                        'stats': last['stats'], 'budget': last['budget'],
                        'last_fadvise_rc': last['fadvise_dontneed_rc'],
                    })
        report['streaming']['real_embed_row'] = {
            'description': 'single real token_embd.weight row lookups (1680 B each)',
            'runs': embed_res,
        }

        # ---------------- optional full head smoke ----------------
        if not args.full_head:
            report['full_head'] = {
                'executed': False,
                'reason': 'requires explicit --full-head flag',
            }
        else:
            avail = meminfo().get('MemAvailable', 0)
            if avail < 1024 * 1024:
                report['full_head'] = {
                    'executed': False,
                    'reason': f'MemAvailable {avail} KiB < 1 GiB guard',
                }
            else:
                rec, logits = runner.tied_head(
                    MODEL, model_info['offset'], model_info['bytes'],
                    Q6K_COLS, Q6K_ROWS, x_vec, scalar=False, tile=4 << 20,
                    buffers=2, workers=2, cold=False)
                sample_idx = [0, 1, 12345, 124160, 248046, Q6K_ROWS - 1]
                checks = {str(i): logits[i] for i in sample_idx}
                report['full_head'] = {
                    'executed': True,
                    'description': 'single optional full 248,320-row tied-head smoke run; '
                                   'no repeats, not an inference/tokens-per-second result',
                    'rc': rec['rc'],
                    'wall_ns': rec['harness_wall_ns'],
                    'rows_per_s_wall': Q6K_ROWS * 1e9 / rec['harness_wall_ns'],
                    'packed_bytes_per_s_wall': model_info['bytes'] * 1e9 / rec['harness_wall_ns'],
                    'sampled_logits': checks,
                    'all_finite': all(math.isfinite(v) for v in logits),
                    'stats': rec['stats'], 'budget': rec['budget'],
                }

    end_mem = meminfo()
    report['memory_summary'] = {
        'process_vm_hwm_kib': vmhwm_kib(),
        'ru_maxrss_kib': __import__('resource').getrusage(
            __import__('resource').RUSAGE_SELF).ru_maxrss,
        'cgroup': cgroup_memory_info(),
        'mem_available_end_kib': end_mem.get('MemAvailable'),
        'mem_free_end_kib': end_mem.get('MemFree'),
        'swap_free_end_kib': end_mem.get('SwapFree'),
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({
        'output': str(out),
        'avx2_available': avx2_available,
        'kernel_decode_syn_scalar_ns_block':
            report['kernel_only']['block_decode_synthetic']['scalar']['ns_per_block'],
        'kernel_decode_syn_avx2_ns_block':
            report['kernel_only']['block_decode_synthetic']['avx2'].get('ns_per_block'),
        'kernel_dot_real_scalar_ns_row':
            report['kernel_only']['row_dot_real_2048']['scalar']['ns_per_row'],
        'kernel_dot_real_avx2_ns_row':
            report['kernel_only']['row_dot_real_2048']['avx2'].get('ns_per_row'),
        'full_head': report['full_head'].get('executed', False),
        'vmhwm_kib': report['memory_summary']['process_vm_hwm_kib'],
    }, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
