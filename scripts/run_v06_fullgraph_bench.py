#!/usr/bin/env python3
"""MicroMaxxer v0.6 Stage 2 single-run full-graph benchmark.

Performs one controlled native full-model evaluation (1-2 token positions,
context capacity <= 128) under scripts/v06-safe-run.sh and records wall time,
per-block / recurrent-vs-attention / embedding / final-norm / tied-head
breakdown, logical bytes and tiles, budget peak, native process RSS/VmHWM,
cgroup memory peak, minimum MemAvailable, and file page-cache residency
(mincore) before and after. No tokens/second claim is emitted because no
generation loop exists in Stage 2. The model file is opened read-only and
never modified.
"""
import argparse
import ctypes as c
import datetime
import json
import mmap
import os
import platform
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from v06_common import (  # noqa: E402
    BudgetStatsV04, EvalStats, F32P, LOGITS_BYTES, ProfileV06, REAL_MODEL,
    V06Harness, VOCAB,
)

MODEL = REAL_MODEL
CAT_NAMES = ['staging', 'reader_workspace', 'cache', 'scheduler_metadata',
             'kernel_workspace', 'activations', 'recurrent_conv_state',
             'attention_kv', 'hidden_io']
PAGE = 4096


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
        return int(p.read_text().strip())
    except (OSError, ValueError):
        return None


def cache_residency(path):
    """Resident pages of the model file via mincore (no payload reads)."""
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
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if addr is None or addr == c.c_void_p(-1).value:
            return dict(error=os.strerror(c.get_errno()))
        try:
            vec = (c.c_ubyte * pages)()
            rc = libc.mincore(addr, size, vec)
            if rc != 0:
                return dict(error=os.strerror(c.get_errno()))
            resident = 0
            for b in vec:
                resident += b & 1
            return dict(resident_pages=resident, total_pages=pages,
                        resident_bytes=resident * PAGE, file_bytes=size,
                        resident_fraction=round(resident / pages, 4))
        finally:
            libc.munmap(addr, size)
    finally:
        os.close(fd)


class Sampler(threading.Thread):
    def __init__(self, interval=0.02):
        super().__init__(daemon=True)
        self.interval = interval
        self.stop_evt = threading.Event()
        self.samples = 0
        self.peak_rss_kib = 0
        self.peak_cgroup_bytes = 0
        self.min_mem_available_kib = None
        self.peak_meta = None

    def run(self):
        while not self.stop_evt.is_set():
            st = proc_status()
            rss = st.get('VmRSS', 0)
            if rss > self.peak_rss_kib:
                self.peak_rss_kib = rss
            cg = cgroup_read('memory.current')
            if cg is not None and cg > self.peak_cgroup_bytes:
                self.peak_cgroup_bytes = cg
            mi = meminfo()
            ma = mi.get('MemAvailable')
            if ma is not None and (self.min_mem_available_kib is None or
                                   ma < self.min_mem_available_kib):
                self.min_mem_available_kib = ma
            self.samples += 1
            self.stop_evt.wait(self.interval)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=str(MODEL))
    ap.add_argument('--build-dir', default=str(ROOT / 'build-v06'))
    ap.add_argument('--tokens', default='9707,11')
    ap.add_argument('--capacity', type=int, default=128)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--buffers', type=int, default=2)
    ap.add_argument('--tile', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=16)
    ap.add_argument('--out', default=str(ROOT / 'results' /
                                         'v06-fullgraph-benchmarks.json'))
    args = ap.parse_args()

    model_path = Path(args.model)
    tokens = [int(x) for x in args.tokens.split(',') if x.strip()]
    if not 1 <= len(tokens) <= 2:
        raise SystemExit('benchmark expects 1-2 token positions')
    if not 1 <= args.capacity <= 128:
        raise SystemExit('benchmark context capacity must be 1..128')
    build = Path(args.build_dir)
    libs = [build / 'libmmx-tensor.so',
            build / 'libmmx-oracle-recurrent-v05.so',
            build / 'libmmx-oracle-attention-v05.so',
            build / 'libmmx-oracle-v06.so']
    for lib in libs:
        if not lib.exists():
            raise SystemExit(f'missing library: {lib} (build first)')

    mem_before = meminfo()
    if mem_before.get('MemAvailable', 0) < 1024 * 1024:
        raise SystemExit('MemAvailable below 1 GiB; refusing full-graph run')

    cache_before = cache_residency(model_path)
    h = V06Harness(*libs)
    budget = h.budget(total=256 << 20)
    sampler = Sampler()
    result = {
        'schema': 'micromaxxer-v06-stage2-fullgraph-bench-v1',
        'generated_utc': datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        'host': {
            'platform': platform.platform(),
            'machine': platform.machine(),
            'cpu_model': None,
            'cpu_count': os.cpu_count(),
        },
        'model': {
            'path': str(model_path),
            'file_bytes': model_path.stat().st_size,
            'read_only': True,
        },
        'config': {
            'tokens': tokens,
            'capacity': args.capacity,
            'workers': args.workers,
            'buffers': args.buffers,
            'tile_size_param': args.tile,
            'prefill_chunk': args.chunk,
            'single_controlled_run': True,
            'context_limit': 128,
        },
        'cache_condition': {
            'regime': 'warm-ish single run without cache drop',
            'before': cache_before,
        },
        'notes': [
            'One full-model eval call; Stage 2 has no generation loop, so no '
            'tokens/second claim is made.',
            'Per-block timings are wall-clock measured inside the session '
            'eval; recurrent and attention totals partition the 24 blocks.',
            'bytes/tiles are logical kernel counters; weights remain '
            'file-backed and read-only.',
        ],
    }
    try:
        with open('/proc/cpuinfo') as f:
            for line in f:
                if line.startswith('model name'):
                    result['host']['cpu_model'] = line.split(':', 1)[1].strip()
                    break
    except OSError:
        pass

    try:
        rc, model, err = h.open_model(
            budget, path=model_path, capacity=args.capacity,
            workers=args.workers, buffers=args.buffers, tile=args.tile)
        if rc != 0:
            raise SystemExit(f'model open failed rc={rc} err={err}')
        info = h.info(model)
        result['model_info'] = {
            'block_count': info.block_count,
            'recurrent_count': info.recurrent_count,
            'attention_count': info.attention_count,
            'vocab_size': info.vocab_size,
            'embedding_length': info.embedding_length,
            'tensor_count': info.tensor_count,
            'tensor_storage_bytes': info.tensor_storage_bytes,
            'tied_lm_head': info.tied_lm_head,
        }
        budget_before_eval = h.budget_stats(budget)
        rc, sess, err = h.create_session(model, budget, prefill_chunk=args.chunk)
        if rc != 0:
            raise SystemExit(f'session create failed rc={rc} err={err}')
        budget_after_session = h.budget_stats(budget)

        tarr = (c.c_int32 * len(tokens))(*tokens)
        logits = (c.c_float * VOCAB)()
        st = EvalStats()
        sampler.start()
        t0 = time.perf_counter_ns()
        rc = h.lib.mmx_session_v06_eval(sess, tarr, len(tokens), logits, VOCAB,
                                        c.byref(st))
        t1 = time.perf_counter_ns()
        sampler.stop_evt.set()
        sampler.join()
        if rc != 0:
            raise SystemExit(f'eval failed rc={rc} err={st.error}')

        prof = ProfileV06()
        prc = h.lib.mmx_session_v06_last_profile(sess, c.byref(prof))
        if prc != 0:
            raise SystemExit(f'profile read failed rc={prc}')

        budget_after_eval = h.budget_stats(budget)
        rss_after = proc_status()
        cgroup_peak = cgroup_read('memory.peak')
        cache_after = cache_residency(model_path)

        blocks = []
        rec_ns = attn_ns = rec_bytes = attn_bytes = 0
        rec_tiles = attn_tiles = 0
        for b in range(24):
            is_attn = (b % 4) == 3
            ns = int(prof.block_ns[b])
            by = int(prof.block_bytes[b])
            tiles = int(prof.block_tiles[b])
            blocks.append({
                'block': b,
                'kind': 'attention' if is_attn else 'recurrent',
                'wall_ns': ns,
                'wall_ms': round(ns / 1e6, 3),
                'bytes_read': by,
                'tiles': tiles,
            })
            if is_attn:
                attn_ns += ns
                attn_bytes += by
                attn_tiles += tiles
            else:
                rec_ns += ns
                rec_bytes += by
                rec_tiles += tiles

        import math
        finite = True
        argmax_i = 0
        argmax_v = logits[0]
        for i in range(VOCAB):
            v = logits[i]
            if not math.isfinite(v):
                finite = False
                break
            if v > argmax_v:
                argmax_v = v
                argmax_i = i
        block_sum_ns = rec_ns + attn_ns
        wall_measured_ns = t1 - t0
        result['eval'] = {
            'rc': rc,
            'error': int(st.error),
            'returned_keys': ['MMX_OK'],
            'wall_ns': int(st.wall_ns),
            'measured_host_wall_ns': wall_measured_ns,
            'tokenizer_ns': int(st.tokenizer_ns),
            'io_ns': int(st.io_ns),
            'io_wait_ns': int(st.io_wait_ns),
            'compute_ns': int(st.compute_ns),
            'weights_bytes_read': int(st.weights_bytes_read),
            'tokens_evaluated': int(st.tokens_evaluated),
            'prefill_chunks': int(st.prefill_chunks),
            'context_length_after': int(st.context_length_after),
            'budget_peak_bytes': int(st.budget_peak_bytes),
            'budget_rejected': int(st.budget_rejected),
            'tokens_per_second_claimed': False,
            'logits': {
                'vocab_size': VOCAB,
                'logits_bytes': LOGITS_BYTES,
                'all_finite': finite,
                'argmax_token': argmax_i,
                'argmax_logit': round(float(argmax_v), 6),
                'first_5': [round(float(logits[i]), 6) for i in range(5)],
            },
        }
        result['breakdown'] = {
            'embedding': {
                'wall_ns': int(prof.embed_ns),
                'wall_ms': round(prof.embed_ns / 1e6, 3),
                'bytes_read': int(prof.embed_bytes),
                'tiles': int(prof.embed_tiles),
            },
            'blocks': blocks,
            'block_sum': {
                'wall_ns': block_sum_ns,
                'wall_ms': round(block_sum_ns / 1e6, 3),
            },
            'recurrent': {
                'layer_count': 18,
                'layer_indices': [b for b in range(24) if b % 4 != 3],
                'wall_ns': rec_ns,
                'wall_ms': round(rec_ns / 1e6, 3),
                'bytes_read': rec_bytes,
                'tiles': rec_tiles,
            },
            'attention': {
                'layer_count': 6,
                'layer_indices': [b for b in range(24) if b % 4 == 3],
                'wall_ns': attn_ns,
                'wall_ms': round(attn_ns / 1e6, 3),
                'bytes_read': attn_bytes,
                'tiles': attn_tiles,
            },
            'final_norm': {
                'wall_ns': int(prof.final_norm_ns),
                'wall_ms': round(prof.final_norm_ns / 1e6, 3),
                'bytes_read': int(prof.final_norm_bytes),
            },
            'tied_head': {
                'wall_ns': int(prof.tied_head_ns),
                'wall_ms': round(prof.tied_head_ns / 1e6, 3),
                'bytes_read': int(prof.tied_head_bytes),
                'tiles': int(prof.tied_head_tiles),
            },
            'profile_chunks': int(prof.chunks),
            'profile_tokens': int(prof.tokens),
            'bytes_identity': {
                'sum_components': int(
                    prof.embed_bytes + rec_bytes + attn_bytes +
                    prof.final_norm_bytes + prof.tied_head_bytes),
                'eval_weights_bytes_read': int(st.weights_bytes_read),
                'matches': int(prof.embed_bytes + rec_bytes + attn_bytes +
                               prof.final_norm_bytes + prof.tied_head_bytes) ==
                           int(st.weights_bytes_read),
            },
        }
        result['memory'] = {
            'budget_total_limit': int(budget_before_eval.total_limit),
            'budget_peak_total': int(budget_after_eval.total_peak),
            'budget_peak_by_category': {
                CAT_NAMES[i]: int(budget_after_eval.peak[i])
                for i in range(len(CAT_NAMES))
            },
            'budget_current_after_eval': int(budget_after_eval.total_current),
            'eval_budget_peak_bytes': int(st.budget_peak_bytes),
            'session_budget_current': int(budget_after_session.total_current),
            'rss_peak_kib': int(max(sampler.peak_rss_kib,
                                    rss_after.get('VmHWM', 0))),
            'rss_hwm_kib': int(rss_after.get('VmHWM', 0)),
            'rss_after_kib': int(rss_after.get('VmRSS', 0)),
            'cgroup_path': cgroup_path(),
            'cgroup_memory_peak_bytes': cgroup_peak,
            'cgroup_sampled_peak_bytes': int(sampler.peak_cgroup_bytes),
            'mem_available_before_kib': int(mem_before.get('MemAvailable', 0)),
            'mem_available_min_kib': int(sampler.min_mem_available_kib or 0),
            'mem_available_after_kib': int(
                meminfo().get('MemAvailable', 0)),
            'sampler_samples': int(sampler.samples),
            'swap_note': 'run under MemorySwapMax=0 via v06-safe-run.sh',
        }
        result['cache_condition']['after'] = cache_after

        h.destroy_session(sess)
        result['memory']['budget_current_after_session_destroy'] = int(
            h.budget_stats(budget).total_current)
        h.close_model(model)
        result['memory']['budget_current_after_model_close'] = int(
            h.budget_stats(budget).total_current)
    finally:
        if sampler.is_alive():
            sampler.stop_evt.set()
            sampler.join()
        h.budget_destroy(budget)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(f'wrote {out}')
    ev = result['eval']
    bd = result['breakdown']
    mem = result['memory']
    print(f"eval rc={ev['rc']} tokens={ev['tokens_evaluated']} "
          f"wall={ev['wall_ns']/1e9:.2f}s io={ev['io_ns']/1e9:.2f}s "
          f"compute={ev['compute_ns']/1e9:.2f}s "
          f"bytes={ev['weights_bytes_read']}")
    print(f"breakdown embed={bd['embedding']['wall_ms']:.1f}ms "
          f"recurrent={bd['recurrent']['wall_ms']:.1f}ms "
          f"attention={bd['attention']['wall_ms']:.1f}ms "
          f"norm={bd['final_norm']['wall_ms']:.1f}ms "
          f"head={bd['tied_head']['wall_ms']:.1f}ms")
    print(f"memory rss_hwm={mem['rss_hwm_kib']//1024}MiB "
          f"cgroup_peak={(mem['cgroup_memory_peak_bytes'] or 0)/1048576:.1f}MiB "
          f"min_memavail={mem['mem_available_min_kib']//1024}MiB "
          f"budget_peak={mem['budget_peak_total']}")


if __name__ == '__main__':
    main()
