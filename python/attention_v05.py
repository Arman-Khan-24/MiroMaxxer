#!/usr/bin/env python3
"""Shared v0.5 block-3 harness: descriptors, ctypes ABI, independent oracle."""
import ctypes as c
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from mmx_gguf import GGUF  # noqa: E402

H = 2048
D = 256
KV = 512
FF = 6144
HEADS = 8
KV_HEADS = 2
ROPE_DIM = 64
RMS_EPS = 1e-6
ROPE_FREQ_BASE = 1e7

TENSOR_NAMES = [
    'attn_norm.weight', 'attn_q.weight', 'attn_k.weight', 'attn_v.weight',
    'attn_q_norm.weight', 'attn_k_norm.weight', 'attn_output.weight',
    'post_attention_norm.weight', 'ffn_gate.weight', 'ffn_up.weight',
    'ffn_down.weight',
]
TRACE_FIELDS = [
    'attn_norm', 'q_gate', 'q', 'gate', 'k', 'v', 'q_norm', 'k_norm',
    'q_rope', 'k_rope', 'scores', 'probabilities', 'attn_context',
    'gate_sigmoid', 'attn_gated', 'attn_out', 'residual1', 'post_norm',
    'ffn_gate', 'ffn_up', 'ffn_act', 'ffn_down', 'block_out',
]
TRACE_WIDTH = {n: H for n in TRACE_FIELDS}
for _n in ('q_gate', 'ffn_gate', 'ffn_up', 'ffn_act'):
    TRACE_WIDTH[_n] = FF if _n.startswith('ffn') else 4096
for _n in ('k', 'v', 'k_norm', 'k_rope'):
    TRACE_WIDTH[_n] = KV


class TensorDesc(c.Structure):
    _fields_ = [('file_offset', c.c_uint64), ('bytes', c.c_uint64),
                ('ne0', c.c_uint64), ('ne1', c.c_uint64),
                ('type', c.c_int32), ('reserved', c.c_int32)]


class AttentionParams(c.Structure):
    _fields_ = [
        ('path', c.c_char_p), ('tensors', TensorDesc * 11),
        ('block_index', c.c_uint32), ('n_positions', c.c_uint32),
        ('tile_size', c.c_uint64), ('buffer_count', c.c_uint32),
        ('workers', c.c_uint32), ('rms_eps', c.c_float),
        ('rope_freq_base', c.c_float), ('rope_dimensions', c.c_uint32),
        ('cache_capacity', c.c_uint64), ('past_length', c.c_uint64),
        ('cancel_flag', c.POINTER(c.c_int32)),
    ]


class AttentionInputs(c.Structure):
    _fields_ = [('x', c.POINTER(c.c_float)),
                ('k_cache', c.POINTER(c.c_float)),
                ('v_cache', c.POINTER(c.c_float))]


class AttentionOutputs(c.Structure):
    _fields_ = [('block_out', c.POINTER(c.c_float)),
                ('k_cache', c.POINTER(c.c_float)),
                ('v_cache', c.POINTER(c.c_float)),
                ('length_out', c.POINTER(c.c_uint64))]


class AttentionTrace(c.Structure):
    _fields_ = [(n, c.POINTER(c.c_float)) for n in TRACE_FIELDS]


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


class OracleParams(c.Structure):
    _fields_ = [('path', c.c_char_p), ('tensors', TensorDesc * 11),
                ('n_positions', c.c_uint32), ('past_length', c.c_uint32),
                ('rms_eps', c.c_float)]


class OracleIo(c.Structure):
    _fields_ = [('x', c.POINTER(c.c_float)),
                ('k_cache_in', c.POINTER(c.c_float)),
                ('v_cache_in', c.POINTER(c.c_float)),
                ('k_cache_out', c.POINTER(c.c_float)),
                ('v_cache_out', c.POINTER(c.c_float))] + \
               [(n, c.POINTER(c.c_float)) for n in TRACE_FIELDS]


def descs_for_block3(gguf):
    prefix = 'blk.3.'
    exact = {t['name'][len(prefix):]: t for t in gguf.tensors
             if t['name'].startswith(prefix)}
    descs = (TensorDesc * 11)()
    for i, name in enumerate(TENSOR_NAMES):
        t = exact.get(name)
        if t is None:
            raise ValueError(f'missing tensor {prefix}{name}')
        dims = t['dims']
        descs[i] = TensorDesc(t['absolute'], t['bytes'], dims[0],
                              dims[1] if len(dims) > 1 else 1, t['type'], 0)
    return descs


def make_params(path, descs, n_positions, past_length=0, cache_capacity=None,
                tile_size=1 << 20, buffer_count=2, workers=1, cancel=None,
                block_index=3, rms_eps=RMS_EPS, rope_freq_base=ROPE_FREQ_BASE,
                rope_dimensions=ROPE_DIM):
    if cache_capacity is None:
        cache_capacity = max(1, past_length + n_positions)
    return AttentionParams(os.fsencode(path), descs, block_index, n_positions,
                           tile_size, buffer_count, workers, rms_eps,
                           rope_freq_base, rope_dimensions, cache_capacity,
                           past_length, cancel)


class AttentionEngine:
    def __init__(self, lib_path, oracle_path):
        self.lib = c.CDLL(str(lib_path))
        self.oracle = c.CDLL(str(oracle_path))
        L = self.lib
        L.mmx_budget_v04_create.argtypes = [c.POINTER(BudgetCfgV04)]
        L.mmx_budget_v04_create.restype = c.c_void_p
        L.mmx_budget_destroy.argtypes = [c.c_void_p]
        L.mmx_budget_v04_get_stats.argtypes = [c.c_void_p, c.POINTER(BudgetStatsV04)]
        L.mmx_budget_v04_get_stats.restype = c.c_int
        L.mmx_qwen35_attention_run.argtypes = [
            c.POINTER(AttentionParams), c.POINTER(AttentionInputs),
            c.POINTER(AttentionOutputs), c.POINTER(AttentionTrace),
            c.c_void_p, c.POINTER(BlockStats)]
        L.mmx_qwen35_attention_run.restype = c.c_int
        self.oracle.oracle_qwen35_attention.argtypes = [
            c.POINTER(OracleParams), c.POINTER(OracleIo)]
        self.oracle.oracle_qwen35_attention.restype = c.c_int

    def budget(self, total=64 * 1024 * 1024, limits=None):
        if limits is None:
            limits = [total] * 9
        cfg = BudgetCfgV04(total, (c.c_uint64 * 9)(*limits))
        return self.lib.mmx_budget_v04_create(c.byref(cfg))

    def budget_stats(self, handle):
        s = BudgetStatsV04()
        assert self.lib.mmx_budget_v04_get_stats(handle, c.byref(s)) == 0
        return s

    def run(self, params, x, k_in=None, v_in=None, trace=False, budget=None,
            sentinel=12345.0, alias=None, x_is_list=False):
        P = params.n_positions
        cap = params.cache_capacity
        xb = (c.c_float * (P * H))(*x)
        if alias in ('inplace', 'all'):
            kbuf = (c.c_float * (cap * KV))()
            vbuf = (c.c_float * (cap * KV))()
            plen = params.past_length * KV
            if k_in is not None:
                for i, value in enumerate(k_in[:plen]):
                    kbuf[i] = value
            if v_in is not None:
                for i, value in enumerate(v_in[:plen]):
                    vbuf[i] = value
            kin = c.cast(kbuf, c.POINTER(c.c_float))
            vin = c.cast(vbuf, c.POINTER(c.c_float))
            outb = xb if alias == 'all' else (c.c_float * (P * H))(*([sentinel] * (P * H)))
            kout = kbuf
            vout = vbuf
        else:
            kbuf = (c.c_float * max(1, params.past_length * KV))(*k_in) if k_in is not None else None
            vbuf = (c.c_float * max(1, params.past_length * KV))(*v_in) if v_in is not None else None
            kin = c.cast(kbuf, c.POINTER(c.c_float)) if kbuf is not None else None
            vin = c.cast(vbuf, c.POINTER(c.c_float)) if vbuf is not None else None
            outb = (c.c_float * (P * H))(*([sentinel] * (P * H)))
            kout = (c.c_float * (cap * KV))(*([sentinel] * (cap * KV)))
            vout = (c.c_float * (cap * KV))(*([sentinel] * (cap * KV)))
        length = c.c_uint64(0xDEADBEEF)
        inp = AttentionInputs(xb, kin, vin)
        outp = AttentionOutputs(outb, kout, vout, c.pointer(length))
        tr = None
        trbuf = {}
        if trace:
            tr = AttentionTrace()
            N = params.past_length + P
            for name in TRACE_FIELDS:
                n = P * 8 * N if name in ('scores', 'probabilities') else P * TRACE_WIDTH[name]
                b = (c.c_float * n)(*([sentinel] * n))
                trbuf[name] = b
                setattr(tr, name, c.cast(b, c.POINTER(c.c_float)))
        b = budget or self.budget()
        own = budget is None
        st = BlockStats()
        try:
            rc = self.lib.mmx_qwen35_attention_run(
                c.byref(params), c.byref(inp), c.byref(outp),
                c.byref(tr) if tr else None, b, c.byref(st))
        finally:
            if own:
                self.lib.mmx_budget_destroy(b)
        return dict(
            rc=rc, length=length.value,
            block_out=([xb[i] for i in range(P * H)] if alias == 'all'
                       else list(outb)),
            k_cache=list(kout), v_cache=list(vout), stats=st,
            trace={k: list(v) for k, v in trbuf.items()} if trace else None)

    def run_oracle(self, params, x, k_in=None, v_in=None):
        P = params.n_positions
        past = params.past_length
        xb = (c.c_float * (P * H))(*x)
        kbuf = (c.c_float * max(1, past * KV))(*k_in) if k_in is not None else None
        vbuf = (c.c_float * max(1, past * KV))(*v_in) if v_in is not None else None
        kin = c.cast(kbuf, c.POINTER(c.c_float)) if kbuf is not None else None
        vin = c.cast(vbuf, c.POINTER(c.c_float)) if vbuf is not None else None
        N = past + P
        kout = (c.c_float * (N * KV))()
        vout = (c.c_float * (N * KV))()
        io = OracleIo(xb, kin, vin, kout, vout)
        trbuf = {}
        for name in TRACE_FIELDS:
            n = P * 8 * N if name in ('scores', 'probabilities') else P * TRACE_WIDTH[name]
            b = (c.c_float * n)()
            trbuf[name] = b
            setattr(io, name, c.cast(b, c.POINTER(c.c_float)))
        op = OracleParams(os.fsencode(params.path.decode()), params.tensors,
                          P, past, params.rms_eps)
        rc = self.oracle.oracle_qwen35_attention(c.byref(op), c.byref(io))
        return dict(rc=rc, length=N, block_out=list(trbuf['block_out']),
                    k_cache=list(kout), v_cache=list(vout),
                    trace={k: list(v) for k, v in trbuf.items()})
