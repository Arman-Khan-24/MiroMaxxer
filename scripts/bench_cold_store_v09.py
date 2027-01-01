#!/usr/bin/env python3
"""MicroMaxxer v0.9 Stage 2A cold-block INT8 storage microbenchmarks.

Measures synchronous pwrite/pread via the Stage 2A cold-store API across
block_tokens = 16/32/64/128 for a fixed committed dataset (6 layers x 4096
tokens/layer). Reports per-block latency, sequential throughput, bytes
written/read, record/marker/checksum overhead, bounded scratch/metadata
accounting, MemoryBudget state, resident-INT8-cache accounting (same token
capacity), process RSS, cgroup memory and host memory availability separately.

Two read passes are recorded:
  * "post_fadvise" pass immediately after reopen + best-effort
    posix_fadvise(POSIX_FADV_DONTNEED) (with a benchmark-only fsync on a
    separate fd to make pages clean first); labelled best-effort because /tmp
    is tmpfs on this host and OS-wide cache eviction is not available without
    root.
  * "warm" passes read the same blocks immediately after the first pass.

This script does not integrate cold blocks into attention and does not claim
tokens/sec improvements.
"""
import ctypes as c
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
from v09_common import (  # noqa: E402
    ColdStoreHarness, MMX_OK, STORE_LAYERS, STORE_PAYLOAD_BYTES_PER_TOKEN,
    STORE_RECORD_HEADER_BYTES, STORE_MARKER_HEADER_BYTES,
    STORE_DESCRIPTOR_BYTES, STORE_HEADER_BYTES, STORE_WIDTH,
    make_block_codearrays,
)

LIB_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'build-v06' / 'libmmx-tensor.so'
OUT_JSON = Path(sys.argv[2]) if len(sys.argv) > 2 else None
RUNS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
BLOCK_SIZES = (16, 32, 64, 128)
TOKENS_PER_LAYER = 4096
MAX_BLOCKS = 2048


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
        cg = Path('/proc/self/cgroup').read_text().strip().splitlines()
        rel = ''
        for line in cg:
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
        out['path'] = str(base)
    except OSError:
        pass
    return out


def psi_memory():
    try:
        return Path('/proc/pressure/memory').read_text().strip()
    except OSError:
        return None


def memory_snapshot(label):
    return {
        'label': label,
        'proc_vm_rss_kb': read_proc_status_kb('VmRSS'),
        'proc_vm_hwm_kb': read_proc_status_kb('VmHWM'),
        'cgroup': cgroup_memory(),
        'host_meminfo_kb': host_meminfo(),
    }


def ns_stats(samples):
    if not samples:
        return {}
    s = sorted(samples)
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
    """Flush file data (benchmark-only) then ask kernel to drop its cache."""
    fd = os.open(str(path), os.O_RDWR)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def timed_read_pass(h, store, bs, blocks, bufs):
    kc, vc, ks, vs = bufs
    lat = []
    for layer, start in blocks:
        t0 = time.perf_counter_ns()
        rc = h.read_into(store, layer, start, bs, kc, vc, ks, vs)
        lat.append(time.perf_counter_ns() - t0)
        if rc != MMX_OK:
            raise RuntimeError(f'read_block failed rc={rc} layer={layer} start={start}')
    return lat


def bytes_per_block(bs):
    return STORE_RECORD_HEADER_BYTES + bs * STORE_PAYLOAD_BYTES_PER_TOKEN


def main():
    h = ColdStoreHarness(LIB_PATH)
    h.fault_set(None)
    os.makedirs('/tmp', exist_ok=True)
    result = {
        'stage': 'v0.9-stage2a',
        'library': str(LIB_PATH),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'cpu_count': os.cpu_count(),
        'tmp_is_tmpfs_note': 'disposable benchmark files live under /tmp; '
                             'on this host /tmp is tmpfs (see df), so '
                             'post_fadvise is best-effort not a raw HDD cold read',
        'dataset': {
            'tokens_per_layer': TOKENS_PER_LAYER,
            'layers': STORE_LAYERS,
            'total_tokens_all_layers': TOKENS_PER_LAYER * STORE_LAYERS,
            'payload_bytes_total':
                TOKENS_PER_LAYER * STORE_LAYERS * STORE_PAYLOAD_BYTES_PER_TOKEN,
            'runs': RUNS,
            'block_sizes': list(BLOCK_SIZES),
        },
        'memory_snapshots': {'start': memory_snapshot('start')},
        'host_pressure_memory': psi_memory(),
    }

    # Resident INT8 cache accounting for the same per-layer token capacity,
    # kept in a separate budget so the storage-only budget peak below is clean.
    budget_cache = h.budget(total=1 << 30, limits=[256 << 20] * 9)
    rc, cache, _ = h.kv_create_int8(budget_cache, TOKENS_PER_LAYER)
    if rc != MMX_OK:
        raise RuntimeError(f'kv_create_int8 failed {rc}')
    ci = h.kv_inspect(cache)
    bstats_cache = h.stats(budget_cache)
    result['resident_int8_cache_same_capacity'] = {
        'capacity_per_layer': TOKENS_PER_LAYER,
        'persistent_bytes': ci.persistent_bytes,
        'data_bytes': ci.data_bytes,
        'metadata_bytes': ci.metadata_bytes,
        'scratch_bytes': ci.scratch_bytes,
        'bytes_per_token_inspect': ci.bytes_per_token,
        'expected_data_bytes_6_layers_x_6240_x_capacity':
            TOKENS_PER_LAYER * 6240,
        'budget_current_after_create': list(bstats_cache.current),
        'note': 'allocated/accounted INT8 resident cache capacity; not touched '
                'token-by-token in this storage-only benchmark (correctness '
                'byte-exactness is tested separately)',
    }
    h.L.mmx_kv_cache_destroy(cache)
    assert h.stats(budget_cache).total_current == 0
    h.L.mmx_budget_destroy(budget_cache)
    budget = h.budget(total=1 << 30, limits=[256 << 20] * 9)

    per_size = {}
    for bs in BLOCK_SIZES:
        template = make_block_codearrays(bs, seed=100 + bs, layer=0, start=0)
        blocks = []
        for layer in range(STORE_LAYERS):
            for start in range(0, TOKENS_PER_LAYER, bs):
                blocks.append((layer, start))
        kc = (c.c_int8 * (bs * STORE_WIDTH))()
        vc = (c.c_int8 * (bs * STORE_WIDTH))()
        ks = (c.c_float * (bs * 2))()
        vs = (c.c_float * (bs * 2))()
        bufs = (kc, vc, ks, vs)
        runs_out = []
        tmp_root = tempfile.mkdtemp(prefix='mmx-v09-stage2a-bench-')
        try:
            for run in range(RUNS):
                path = Path(tmp_root) / f'cold_bs{bs}_r{run}.bin'
                t0 = time.perf_counter_ns()
                rc, store, err = h.create(budget, path, block_tokens=bs,
                                          max_blocks=MAX_BLOCKS)
                create_ns = time.perf_counter_ns() - t0
                if rc != MMX_OK:
                    raise RuntimeError(f'create bs={bs} rc={rc} err={err}')
                info_created = h.inspect(store)
                bstats_created = h.stats(budget)
                wbase = info_created.bytes_written

                write_t0 = time.perf_counter_ns()
                rc = h.begin(store)
                if rc != MMX_OK:
                    raise RuntimeError(f'begin rc={rc}')
                append_lat = []
                for layer, start in blocks:
                    t = time.perf_counter_ns()
                    rc = h.append(store, layer, start, bs,
                                  template[0], template[1],
                                  template[2], template[3])
                    append_lat.append(time.perf_counter_ns() - t)
                    if rc != MMX_OK:
                        raise RuntimeError(
                            f'append bs={bs} layer={layer} start={start} rc={rc}')
                t = time.perf_counter_ns()
                rc = h.commit(store)
                commit_ns = time.perf_counter_ns() - t
                if rc != MMX_OK:
                    raise RuntimeError(f'commit rc={rc}')
                write_total_ns = time.perf_counter_ns() - write_t0
                info_written = h.inspect(store)
                bstats_written = h.stats(budget)
                snap_after_write = memory_snapshot(f'bs{bs}_r{run}_write')

                t = time.perf_counter_ns()
                rc = h.close(store)
                close_ns = time.perf_counter_ns() - t
                if rc != MMX_OK:
                    raise RuntimeError(f'close rc={rc}')

                t = time.perf_counter_ns()
                rc, store2, err = h.open(budget, path, max_blocks=MAX_BLOCKS)
                open_ns = time.perf_counter_ns() - t
                if rc != MMX_OK:
                    raise RuntimeError(f'open bs={bs} rc={rc} err={err}')
                info_opened = h.inspect(store2)

                # Best-effort cold pass after reopen + fadvise DONTNEED.
                best_effort_cold(path)
                base_cold = h.inspect(store2)
                cold_t0 = time.perf_counter_ns()
                cold_lat = timed_read_pass(h, store2, bs, blocks, bufs)
                cold_total_ns = time.perf_counter_ns() - cold_t0
                after_cold = h.inspect(store2)
                cold_bytes = after_cold.bytes_read - base_cold.bytes_read
                cold_calls = after_cold.read_calls - base_cold.read_calls
                cold_checksum_ns = after_cold.checksum_ns - base_cold.checksum_ns
                cold_io_ns = after_cold.io_ns - base_cold.io_ns
                snap_after_cold = memory_snapshot(f'bs{bs}_r{run}_cold_read')

                # Warm pass 1 (prime) and warm pass 2 (steady) immediately after.
                base_w1 = after_cold
                warm1_t0 = time.perf_counter_ns()
                timed_read_pass(h, store2, bs, blocks, bufs)
                warm1_ns = time.perf_counter_ns() - warm1_t0
                after_w1 = h.inspect(store2)
                base_w2 = after_w1
                warm2_t0 = time.perf_counter_ns()
                warm_lat = timed_read_pass(h, store2, bs, blocks, bufs)
                warm2_ns = time.perf_counter_ns() - warm2_t0
                after_w2 = h.inspect(store2)
                warm_bytes = after_w2.bytes_read - base_w2.bytes_read
                warm_calls = after_w2.read_calls - base_w2.read_calls
                warm_checksum_ns = after_w2.checksum_ns - base_w2.checksum_ns
                warm_io_ns = after_w2.io_ns - base_w2.io_ns

                t = time.perf_counter_ns()
                rc = h.close(store2)
                close2_ns = time.perf_counter_ns() - t
                if rc != MMX_OK:
                    raise RuntimeError(f'close2 rc={rc}')
                snap_after_read = memory_snapshot(f'bs{bs}_r{run}_after_read')

                payload_total = len(blocks) * bs * STORE_PAYLOAD_BYTES_PER_TOKEN
                wire_overhead = info_written.file_bytes - STORE_HEADER_BYTES - payload_total
                run_rec = {
                    'run': run,
                    'block_tokens': bs,
                    'blocks': len(blocks),
                    'record_bytes_per_block': bytes_per_block(bs),
                    'payload_bytes_per_block': bs * STORE_PAYLOAD_BYTES_PER_TOKEN,
                    'file_bytes': info_written.file_bytes,
                    'committed_record_bytes': info_written.committed_record_bytes,
                    'payload_bytes_total': payload_total,
                    'wire_overhead_bytes': wire_overhead,
                    'wire_overhead_percent': 100.0 * wire_overhead / info_written.file_bytes,
                    'scratch_bytes': info_written.scratch_bytes,
                    'metadata_bytes': info_written.metadata_bytes,
                    'create_ns': create_ns,
                    'close_ns': close_ns,
                    'open_ns': open_ns,
                    'close2_ns': close2_ns,
                    'begin_ns': None,
                    'append_latency_ns': ns_stats(append_lat),
                    'commit_ns': commit_ns,
                    'write_total_ns': write_total_ns,
                    'write_bytes_delta': info_written.bytes_written - wbase,
                    'write_throughput_mb_s': (
                        (info_written.bytes_written - wbase) /
                        (write_total_ns / 1e9) / (1024 * 1024)),
                    'write_calls_delta': info_written.write_calls - info_created.write_calls,
                    'post_fadvise_read': {
                        'label': 'best-effort cold after reopen+fsync+fadvise(DONTNEED)',
                        'latency_ns': ns_stats(cold_lat),
                        'total_ns': cold_total_ns,
                        'bytes_read_delta': cold_bytes,
                        'read_calls_delta': cold_calls,
                        'checksum_ns_delta': cold_checksum_ns,
                        'io_ns_delta': cold_io_ns,
                        'checksum_fraction_of_block_time': (
                            cold_checksum_ns / cold_total_ns if cold_total_ns else None),
                        'throughput_mb_s': (
                            cold_bytes / (cold_total_ns / 1e9) / (1024 * 1024)),
                    },
                    'warm_read': {
                        'label': 'warm page cache (second immediate pass)',
                        'warm1_total_ns': warm1_ns,
                        'latency_ns': ns_stats(warm_lat),
                        'total_ns': warm2_ns,
                        'bytes_read_delta': warm_bytes,
                        'read_calls_delta': warm_calls,
                        'checksum_ns_delta': warm_checksum_ns,
                        'io_ns_delta': warm_io_ns,
                        'checksum_fraction_of_block_time': (
                            warm_checksum_ns / warm2_ns if warm2_ns else None),
                        'throughput_mb_s': (
                            warm_bytes / (warm2_ns / 1e9) / (1024 * 1024)),
                    },
                    'budget': {
                        'total_limit': bstats_written.total_limit,
                        'total_current_after_write': bstats_written.total_current,
                        'total_peak_after_write': bstats_written.total_peak,
                        'category_current_after_write': list(bstats_written.current),
                        'category_peak_after_write': list(bstats_written.peak),
                        'category_current_after_create': list(bstats_created.current),
                    },
                    'memory': {
                        'after_write': snap_after_write,
                        'after_cold_read': snap_after_cold,
                        'after_read': snap_after_read,
                    },
                }
                runs_out.append(run_rec)
                try:
                    path.unlink()
                except OSError:
                    pass
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

        def med(path):
            vals = []
            for r in runs_out:
                cur = r
                for key in path:
                    cur = cur[key]
                vals.append(cur)
            return statistics.median(vals) if vals else None

        per_size[str(bs)] = {
            'block_tokens': bs,
            'blocks': len(blocks),
            'runs': runs_out,
            'aggregate_median_over_runs': {
                'file_bytes': med(['file_bytes']),
                'wire_overhead_bytes': med(['wire_overhead_bytes']),
                'wire_overhead_percent': med(['wire_overhead_percent']),
                'scratch_bytes': med(['scratch_bytes']),
                'metadata_bytes': med(['metadata_bytes']),
                'create_ns': med(['create_ns']),
                'open_ns': med(['open_ns']),
                'commit_ns': med(['commit_ns']),
                'append_latency_median_ns':
                    med(['append_latency_ns', 'median']),
                'append_latency_p95_ns': med(['append_latency_ns', 'p95']),
                'write_total_ns': med(['write_total_ns']),
                'write_bytes_delta': med(['write_bytes_delta']),
                'write_throughput_mb_s': med(['write_throughput_mb_s']),
                'post_fadvise_read_median_ns':
                    med(['post_fadvise_read', 'latency_ns', 'median']),
                'post_fadvise_read_p95_ns':
                    med(['post_fadvise_read', 'latency_ns', 'p95']),
                'post_fadvise_total_ns': med(['post_fadvise_read', 'total_ns']),
                'post_fadvise_throughput_mb_s':
                    med(['post_fadvise_read', 'throughput_mb_s']),
                'post_fadvise_checksum_fraction':
                    med(['post_fadvise_read',
                         'checksum_fraction_of_block_time']),
                'warm_read_median_ns':
                    med(['warm_read', 'latency_ns', 'median']),
                'warm_read_p95_ns': med(['warm_read', 'latency_ns', 'p95']),
                'warm_total_ns': med(['warm_read', 'total_ns']),
                'warm_throughput_mb_s':
                    med(['warm_read', 'throughput_mb_s']),
                'warm_checksum_fraction':
                    med(['warm_read', 'checksum_fraction_of_block_time']),
            },
        }
        print(f'block_tokens={bs}: blocks={len(blocks)} '
              f'write_MBps={per_size[str(bs)]["aggregate_median_over_runs"]["write_throughput_mb_s"]:.1f} '
              f'cold_med_us={per_size[str(bs)]["aggregate_median_over_runs"]["post_fadvise_read_median_ns"]/1000:.1f} '
              f'warm_med_us={per_size[str(bs)]["aggregate_median_over_runs"]["warm_read_median_ns"]/1000:.1f}')

    result['block_sizes'] = per_size
    result['memory_snapshots']['end'] = memory_snapshot('end')
    result['budget_final_stats'] = {
        'total_limit': h.stats(budget).total_limit,
        'total_current': h.stats(budget).total_current,
        'total_peak': h.stats(budget).total_peak,
        'rejected_reservations': h.stats(budget).rejected_reservations,
    }
    h.L.mmx_budget_destroy(budget)
    if OUT_JSON:
        OUT_JSON.write_text(json.dumps(result, indent=2) + '\n')
        print(f'wrote {OUT_JSON}')
    else:
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
