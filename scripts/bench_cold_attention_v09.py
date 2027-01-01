#!/usr/bin/env python3
"""MicroMaxxer v0.9 Stage 2B1 streaming cold-block INT8 attention benchmarks.

Measures single-token decode latency for an all-cold causal history at
contexts 128 / 512 / 1024 / 2048 / 4096 tokens, across block_tokens settings.
For each decode the script reports:
  * cold blocks and cold-store block read calls
  * record bytes requested (header + payload)
  * CRC time (store checksum_ns delta)
  * pread time (store io_ns delta) and the attention wrapper's read_io_ns
  * attention arithmetic time (decode total minus read_block wall time)
  * total attention latency (mmx_cold_attention_decode wall time)
  * bounded context scratch/metadata accounting from inspect()
  * warm passes and best-effort cold passes (per-file fsync + fadvise DONTNEED
    on a separate fd; file-local and best-effort, never a global cache drop).

No tokens/sec claim is made: the benchmark times one layer's attention only,
with synthetic INT8 blocks, and does not include the rest of a model pass.
Run under scripts/v06-safe-run.sh. Disposable files are created in WORK_DIR
(a unique temp subdirectory removed at the end) so the caller can choose a
tmpfs directory or a real HDD directory and compare the backing filesystem.
"""
import ctypes as c
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from v09_common import (  # noqa: E402
    ColdStoreHarness, MMX_OK, STORE_LAYERS, STORE_PAYLOAD_BYTES_PER_TOKEN,
    STORE_RECORD_HEADER_BYTES, STORE_WIDTH, make_block_codearrays,
)

CONTEXTS = (128, 512, 1024, 2048, 4096)
BLOCK_SIZES = (16, 64, 256)
DEFAULT_RUNS = 5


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
    """Best-effort filesystem/device/rotational info for a path."""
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
            # Resolve partition to whole disk for rotational flag.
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
    """Flush file data (benchmark-only) then ask kernel to drop its cache."""
    fd = os.open(str(path), os.O_RDWR)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def warmup_and_measure(h, ctx, store, layer, cold, qarr, lk, lv, out,
                       warm_runs, cold_runs, path):
    """Run warm passes then best-effort cold passes, returning per-pass
    metric lists."""
    def decode_once():
        info0 = h.cold_attention_inspect(ctx)
        s0 = h.inspect(store)
        t0 = time.perf_counter_ns()
        rc = h.L.mmx_cold_attention_decode(
            ctx, store, layer, cold, c.cast(qarr, c.c_void_p),
            None, 0, c.cast(lk, c.c_void_p), c.cast(lv, c.c_void_p),
            c.cast(out, c.c_void_p), None)
        wall = time.perf_counter_ns() - t0
        if rc != MMX_OK:
            raise RuntimeError(f'cold_attention_decode rc={rc}')
        info1 = h.cold_attention_inspect(ctx)
        s1 = h.inspect(store)
        blocks = info1.blocks_read - info0.blocks_read
        reads = info1.block_read_calls - info0.block_read_calls
        b_read = info1.bytes_read - info0.bytes_read
        read_io_ns = info1.read_io_ns - info0.read_io_ns
        checksum_ns = info1.checksum_ns - info0.checksum_ns
        store_io_ns = info1.store_io_ns - info0.store_io_ns
        store_bytes = s1.bytes_read - s0.bytes_read
        store_calls = s1.read_calls - s0.read_calls
        total_ns = info1.last_decode_ns
        return {
            'wall_ns': wall,
            'total_ns': total_ns,
            'read_io_ns': read_io_ns,
            'checksum_ns': checksum_ns,
            'store_io_ns': store_io_ns,
            'arithmetic_ns': max(0, total_ns - read_io_ns),
            'blocks': blocks,
            'block_read_calls': reads,
            'bytes_read': b_read,
            'store_bytes_read': store_bytes,
            'store_read_calls': store_calls,
        }

    # Warm up once (not recorded) so the first warm pass is conditioned.
    decode_once()
    warm_passes = [decode_once() for _ in range(warm_runs)]
    cold_passes = []
    for _ in range(cold_runs):
        best_effort_cold(path)
        cold_passes.append(decode_once())
    return warm_passes, cold_passes


def summarize(passes):
    fields = ('wall_ns', 'total_ns', 'read_io_ns', 'checksum_ns',
              'store_io_ns', 'arithmetic_ns', 'blocks', 'block_read_calls',
              'bytes_read', 'store_bytes_read', 'store_read_calls')
    out = {'passes': passes}
    for f in fields:
        out[f] = ns_stats([p[f] for p in passes])
    return out


def main():
    if len(sys.argv) < 5:
        print('usage: bench_cold_attention_v09.py LIB OUT_JSON RUNS '
              'WORK_DIR [BLOCK_SIZES]', file=sys.stderr)
        return 2
    lib = Path(sys.argv[1])
    out_json = Path(sys.argv[2])
    runs = int(sys.argv[3])
    work_dir = Path(sys.argv[4])
    block_sizes = ((tuple(int(x) for x in sys.argv[5].split(','))
                    if len(sys.argv) > 5 else BLOCK_SIZES))
    if not work_dir.is_dir():
        raise SystemExit(f'work dir does not exist: {work_dir}')

    h = ColdStoreHarness(lib)
    h.fault_set(None)
    tmp_root = Path(tempfile.mkdtemp(prefix='mmx-v09-coldattn-bench-',
                                     dir=str(work_dir)))
    result = {
        'stage': 'v0.9-stage2b1',
        'library': str(lib),
        'python': platform.python_version(),
        'platform': platform.platform(),
        'cpu_count': os.cpu_count(),
        'work_dir': str(work_dir),
        'temp_dir_used': str(tmp_root),
        'backing': mount_info(tmp_root),
        'conditioning_note': (
            'cold passes call fsync + posix_fadvise(POSIX_FADV_DONTNEED) on a '
            'separate fd for the store file only; no global page-cache drop, '
            'no O_DIRECT, no io_uring. This is best-effort: fadvise is '
            'file-local and advisory, dirty pages cannot be dropped until '
            'writeback completes, and kernel readahead/other processes may '
            'affect measurements. Warm passes repeat immediately without '
            'fadvise. Times are single-layer single-token decode only; no '
            'tokens/sec improvement is claimed.'),
        'contexts': list(CONTEXTS),
        'block_sizes': list(block_sizes),
        'runs': runs,
        'memory_snapshots': {'start': memory_snapshot('start')},
        'host_pressure_memory': (
            Path('/proc/pressure/memory').read_text().strip()
            if Path('/proc/pressure/memory').exists() else None),
        'results': {},
    }
    try:
        budget = h.budget(total=1 << 30, limits=[256 << 20] * 9)
        for bt in block_sizes:
            template = make_block_codearrays(bt, seed=900 + bt, layer=0, start=0)
            for ctx_tokens in CONTEXTS:
                key = f'bt{bt}_ctx{ctx_tokens}'
                path = tmp_root / f'{key}.mmxcold'
                block_ranges = [(s, min(bt, ctx_tokens - s))
                                for s in range(0, ctx_tokens, bt)]
                n_blocks = len(block_ranges)
                t0 = time.perf_counter_ns()
                rc, store, err = h.create(
                    budget, path, block_tokens=bt,
                    max_blocks=n_blocks + 8)
                if rc != MMX_OK:
                    raise RuntimeError(f'create {key} rc={rc} err={err}')
                rc = h.begin(store)
                if rc != MMX_OK:
                    raise RuntimeError(f'begin {key} rc={rc}')
                write_t0 = time.perf_counter_ns()
                for start, count in block_ranges:
                    rc = h.append(store, 0, start, count, template[0],
                                  template[1], template[2], template[3])
                    if rc != MMX_OK:
                        raise RuntimeError(
                            f'append {key} start={start} count={count} '
                            f'rc={rc}')
                rc = h.commit(store)
                if rc != MMX_OK:
                    raise RuntimeError(f'commit {key} rc={rc}')
                write_ns = time.perf_counter_ns() - write_t0
                # Flush the store's newly written data before timing passes.
                fd = os.open(str(path), os.O_RDWR)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)

                rc, ctx, err = h.cold_attention_create(budget, bt)
                if rc != MMX_OK:
                    raise RuntimeError(f'ctx create {key} rc={rc} err={err}')
                cinfo = h.cold_attention_inspect(ctx)

                # Deterministic small float inputs (attention arithmetic cost
                # is independent of values for the selected dot kernels).
                q = (c.c_float * 2048)()
                lk = (c.c_float * 512)()
                lv = (c.c_float * 512)()
                for i in range(2048):
                    q[i] = 0.001 * ((i % 17) - 8)
                for i in range(512):
                    lk[i] = 0.001 * ((i % 13) - 6)
                    lv[i] = 0.001 * ((i % 11) - 5)
                out = (c.c_float * 2048)()

                warm, cold = warmup_and_measure(
                    h, ctx, store, 0, ctx_tokens, q, lk, lv, out,
                    runs, runs, path)
                finfo = h.cold_attention_inspect(ctx)
                result['results'][key] = {
                    'block_tokens': bt,
                    'context_tokens': ctx_tokens,
                    'cold_blocks': n_blocks,
                    'expected_block_reads_per_decode': n_blocks,
                    'expected_bytes_read_per_decode': sum(
                        STORE_RECORD_HEADER_BYTES +
                        count * STORE_PAYLOAD_BYTES_PER_TOKEN
                        for _, count in block_ranges),
                    'store_file_bytes': h.inspect(store).file_bytes,
                    'write_ns': write_ns,
                    'create_ns': write_t0 - t0,
                    'scratch': {
                        'metadata_bytes': cinfo.metadata_bytes,
                        'scratch_bytes': cinfo.scratch_bytes,
                        'block_buffer_bytes': cinfo.block_buffer_bytes,
                        'state_bytes': cinfo.state_bytes,
                        'output_bytes': cinfo.output_bytes,
                        'block_tokens': cinfo.block_tokens,
                        'constant_in_context': True,
                    },
                    'decode_calls_total': finfo.decode_calls,
                    'warm': summarize(warm),
                    'best_effort_cold': summarize(cold),
                }
                print(f'{key}: blocks={n_blocks} '
                      f'warm_med={result["results"][key]["warm"]["total_ns"]["median"]/1e6:.3f}ms '
                      f'cold_med={result["results"][key]["best_effort_cold"]["total_ns"]["median"]/1e6:.3f}ms '
                      f'arith_med={result["results"][key]["warm"]["arithmetic_ns"]["median"]/1e6:.3f}ms '
                      f'scratch={cinfo.scratch_bytes}B', flush=True)
                h.cold_attention_destroy(ctx)
                h.close(store)
                try:
                    path.unlink()
                except OSError:
                    pass
        result['memory_snapshots']['end'] = memory_snapshot('end')
        st = h.stats(budget)
        result['budget_end'] = {
            'total_current': st.total_current,
            'total_peak': st.total_peak,
            'current': list(st.current),
            'peak': list(st.peak),
            'rejected_reservations': st.rejected_reservations,
        }
        assert st.total_current == 0, f'budget leak {st.total_current}'
        h.L.mmx_budget_destroy(budget)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        print(f'wrote {out_json}')
        return 0
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == '__main__':
    raise SystemExit(main())
