#!/usr/bin/env python3
"""Shared v0.5 recurrent-block harness: GGUF descriptors, ctypes ABI, oracle.

Used by tests/test_recurrent_v05.py and tests/test_pipeline_v05.py. All
execution stays in MicroMaxxer-owned libmmx-tensor or the independent
double-precision test oracle.
"""
import ctypes as c
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from mmx_gguf import GGUF  # noqa: E402

HIDDEN, FFN, HEADS, HEAD_DIM, CONV_CH = 2048, 6144, 16, 128, 6144
CONV_STATE_FLOATS = 3 * CONV_CH
REC_STATE_FLOATS = HEADS * HEAD_DIM * HEAD_DIM
STATE_BYTES = (CONV_STATE_FLOATS + REC_STATE_FLOATS) * 4

TRACE_FIELDS = [
    'attn_norm', 'qkv', 'z', 'beta', 'gate', 'conv_out', 'q_norm', 'k_norm',
    'v', 'gdn_out', 'gated_norm', 'attn_out', 'residual1', 'post_norm',
    'ffn_gate', 'ffn_up', 'ffn_act', 'ffn_down', 'block_out',
]
TRACE_WIDTH = {n: 2048 for n in TRACE_FIELDS}
for _n in ('qkv', 'conv_out', 'ffn_gate', 'ffn_up', 'ffn_act'):
    TRACE_WIDTH[_n] = 6144
for _n in ('beta', 'gate'):
    TRACE_WIDTH[_n] = 16

TENSOR_NAMES = [
    'attn_norm.weight', 'attn_qkv.weight', 'attn_gate.weight',
    'ssm_beta.weight', 'ssm_alpha.weight', 'ssm_conv1d.weight',
    'ssm_dt.bias', 'ssm_a', 'ssm_norm.weight', 'ssm_out.weight',
    'post_attention_norm.weight', 'ffn_gate.weight', 'ffn_up.weight',
    'ffn_down.weight',
]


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


class ChainParams(c.Structure):
    _fields_ = [('blocks', BlockParams * 3)]


class ChainInputs(c.Structure):
    _fields_ = [('x', c.POINTER(c.c_float)),
                ('conv_state_init', c.POINTER(c.c_float) * 3),
                ('rec_state_init', c.POINTER(c.c_float) * 3)]


class ChainOutputs(c.Structure):
    _fields_ = [('block_out', c.POINTER(c.c_float)),
                ('conv_state_out', c.POINTER(c.c_float) * 3),
                ('rec_state_out', c.POINTER(c.c_float) * 3)]


class ChainStats(c.Structure):
    _fields_ = [
        ('blocks', BlockStats * 3), ('wall_ns', c.c_uint64),
        ('runtime_owned_hidden_bytes', c.c_uint64),
        ('runtime_owned_state_bytes', c.c_uint64),
        ('runtime_total_peak_bytes', c.c_uint64),
        ('runtime_budget_rejected', c.c_uint64),
        ('caller_owned_input_bytes', c.c_uint64),
        ('caller_owned_output_bytes', c.c_uint64),
        ('caller_owned_initial_state_bytes', c.c_uint64),
        ('caller_owned_final_state_bytes', c.c_uint64),
        ('blocks_completed', c.c_uint32), ('error', c.c_int32),
    ]


class BudgetCfgV04(c.Structure):
    _fields_ = [('total_limit', c.c_uint64), ('category_limit', c.c_uint64 * 9)]


class BudgetStatsV04(c.Structure):
    _fields_ = [('current', c.c_uint64 * 9), ('peak', c.c_uint64 * 9),
                ('total_current', c.c_uint64), ('total_peak', c.c_uint64),
                ('total_limit', c.c_uint64), ('rejected_reservations', c.c_uint64)]


class OracleParams(c.Structure):
    _fields_ = [('path', c.c_char_p), ('tensors', TensorDesc * 14),
                ('n_positions', c.c_uint32), ('rms_eps', c.c_float)]


class OracleIo(c.Structure):
    _fields_ = [('x', c.POINTER(c.c_float)),
                ('conv_in', c.POINTER(c.c_float)),
                ('rec_in', c.POINTER(c.c_float)),
                ('conv_out_state', c.POINTER(c.c_float)),
                ('rec_out_state', c.POINTER(c.c_float))] + \
               [(n, c.POINTER(c.c_float)) for n in TRACE_FIELDS]


def descs_for_block(gguf, block_index):
    """Build v04-ordered descriptor array for blk.<block_index>."""
    exact = {}
    prefix = f'blk.{block_index}.'
    for t in gguf.tensors:
        if t['name'].startswith(prefix):
            exact[t['name'][len(prefix):]] = t
    descs = (TensorDesc * 14)()
    for i, name in enumerate(TENSOR_NAMES):
        t = exact.get(name)
        if t is None:
            raise ValueError(f'missing tensor {prefix}{name}')
        dims = t['dims']
        descs[i] = TensorDesc(t['absolute'], t['bytes'], dims[0],
                              dims[1] if len(dims) > 1 else 1,
                              t['type'], 0)
    return descs


def make_params(path, descs, block_index, n_positions, tile_size=1 << 20,
                buffer_count=2, workers=1, rms_eps=1e-6, cancel=None):
    return BlockParams(os.fsencode(path), descs, block_index, n_positions,
                       tile_size, buffer_count, workers, rms_eps, cancel)


def make_oracle_params(path, descs, n_positions, rms_eps=1e-6):
    return OracleParams(os.fsencode(path), descs, n_positions, rms_eps)


class RecurrentEngine:
    """ctypes bindings for recurrent + independent oracle + budget."""

    def __init__(self, lib_path, oracle_path):
        self.lib = c.CDLL(str(lib_path))
        self.oracle = c.CDLL(str(oracle_path))
        L = self.lib
        L.mmx_budget_v04_create.argtypes = [c.POINTER(BudgetCfgV04)]
        L.mmx_budget_v04_create.restype = c.c_void_p
        L.mmx_budget_destroy.argtypes = [c.c_void_p]
        L.mmx_budget_v04_get_stats.argtypes = [c.c_void_p, c.POINTER(BudgetStatsV04)]
        L.mmx_budget_v04_get_stats.restype = c.c_int
        L.mmx_qwen35_recurrent_run.argtypes = [
            c.POINTER(BlockParams), c.POINTER(Inputs), c.POINTER(Outputs),
            c.POINTER(Trace), c.c_void_p, c.POINTER(BlockStats)]
        L.mmx_qwen35_recurrent_run.restype = c.c_int
        L.mmx_qwen35_recurrent_chain_run.argtypes = [
            c.POINTER(ChainParams), c.POINTER(ChainInputs), c.POINTER(ChainOutputs),
            c.c_void_p, c.POINTER(ChainStats)]
        L.mmx_qwen35_recurrent_chain_run.restype = c.c_int
        self.oracle.oracle_qwen35_recurrent.argtypes = [
            c.POINTER(OracleParams), c.POINTER(OracleIo)]
        self.oracle.oracle_qwen35_recurrent.restype = c.c_int

    def budget(self, total=64 * 1024 * 1024, limits=None):
        if limits is None:
            limits = [total] * 9
        cfg = BudgetCfgV04(total, (c.c_uint64 * 9)(*limits))
        return self.lib.mmx_budget_v04_create(c.byref(cfg))

    def budget_stats(self, handle):
        s = BudgetStatsV04()
        assert self.lib.mmx_budget_v04_get_stats(handle, c.byref(s)) == 0
        return s

    def run_block(self, params, x, conv_in=None, rec_in=None, trace=False,
                  budget=None, size_hint=1):
        P = params.n_positions
        xb = (c.c_float * (P * HIDDEN))(*x)
        conv0 = (c.c_float * CONV_STATE_FLOATS)(*conv_in) if conv_in is not None else None
        rec0 = (c.c_float * REC_STATE_FLOATS)(*rec_in) if rec_in is not None else None
        outb = (c.c_float * (P * HIDDEN))(*([12345.0] * (P * HIDDEN)))
        convo = (c.c_float * CONV_STATE_FLOATS)(*([12345.0] * CONV_STATE_FLOATS))
        reco = (c.c_float * REC_STATE_FLOATS)(*([12345.0] * REC_STATE_FLOATS))
        inp = Inputs(xb, c.cast(conv0, c.POINTER(c.c_float)) if conv0 is not None else None,
                     c.cast(rec0, c.POINTER(c.c_float)) if rec0 is not None else None)
        outp = Outputs(outb, convo, reco)
        tr = None
        trbuf = {}
        if trace:
            tr = Trace()
            for name in TRACE_FIELDS:
                n = P * TRACE_WIDTH[name]
                b = (c.c_float * n)(*([12345.0] * n))
                trbuf[name] = b
                setattr(tr, name, c.cast(b, c.POINTER(c.c_float)))
        b = budget or self.budget()
        own_budget = budget is None
        stats = BlockStats()
        try:
            rc = self.lib.mmx_qwen35_recurrent_run(
                c.byref(params), c.byref(inp), c.byref(outp),
                c.byref(tr) if tr else None, b, c.byref(stats))
        finally:
            if own_budget:
                self.lib.mmx_budget_destroy(b)
        res = dict(rc=rc, x=list(x), block_out=list(outb),
                   conv_out=list(convo), rec_out=list(reco),
                   stats=stats,
                   trace={k: list(v) for k, v in trbuf.items()} if trace else None)
        return res

    def run_oracle(self, params, x, conv_in=None, rec_in=None):
        P = params.n_positions
        xb = (c.c_float * (P * HIDDEN))(*x)
        conv0 = (c.c_float * CONV_STATE_FLOATS)(*conv_in) if conv_in is not None else None
        rec0 = (c.c_float * REC_STATE_FLOATS)(*rec_in) if rec_in is not None else None
        convo = (c.c_float * CONV_STATE_FLOATS)()
        reco = (c.c_float * REC_STATE_FLOATS)()
        io = OracleIo(xb, c.cast(conv0, c.POINTER(c.c_float)) if conv0 is not None else None,
                      c.cast(rec0, c.POINTER(c.c_float)) if rec0 is not None else None,
                      convo, reco)
        trbuf = {}
        for name in TRACE_FIELDS:
            n = P * TRACE_WIDTH[name]
            b = (c.c_float * n)()
            trbuf[name] = b
            setattr(io, name, c.cast(b, c.POINTER(c.c_float)))
        op = OracleParams(os.fsencode(os.fsdecode(params.path)),
                          params.tensors, P, params.rms_eps)
        rc = self.oracle.oracle_qwen35_recurrent(c.byref(op), c.byref(io))
        # block_out was redirected to trbuf['block_out'] when the trace struct
        # was populated; outb is just an unused allocation.
        return dict(rc=rc, block_out=list(trbuf['block_out']), conv_out=list(convo),
                    rec_out=list(reco),
                    trace={k: list(v) for k, v in trbuf.items()})

    def run_chain(self, params_blocks, x, conv_in=None, rec_in=None, budget=None):
        assert len(params_blocks) == 3
        P = params_blocks[0].n_positions
        xb = (c.c_float * (P * HIDDEN))(*x)
        cp = ChainParams()
        for i in range(3):
            cp.blocks[i] = params_blocks[i]
        cin = ChainInputs()
        cin.x = xb
        outs_conv, outs_rec = [], []
        conv0s, rec0s = [], []
        for i in range(3):
            if conv_in and conv_in[i] is not None:
                a = (c.c_float * CONV_STATE_FLOATS)(*conv_in[i])
                cin.conv_state_init[i] = c.cast(a, c.POINTER(c.c_float))
                conv0s.append(a)
            if rec_in and rec_in[i] is not None:
                a = (c.c_float * REC_STATE_FLOATS)(*rec_in[i])
                cin.rec_state_init[i] = c.cast(a, c.POINTER(c.c_float))
                rec0s.append(a)
        outb = (c.c_float * (P * HIDDEN))(*([12345.0] * (P * HIDDEN)))
        coutp = ChainOutputs()
        coutp.block_out = outb
        for i in range(3):
            cb = (c.c_float * CONV_STATE_FLOATS)(*([12345.0] * CONV_STATE_FLOATS))
            rb = (c.c_float * REC_STATE_FLOATS)(*([12345.0] * REC_STATE_FLOATS))
            coutp.conv_state_out[i] = cb
            coutp.rec_state_out[i] = rb
            outs_conv.append(cb)
            outs_rec.append(rb)
        b = budget or self.budget()
        own_budget = budget is None
        st = ChainStats()
        try:
            rc = self.lib.mmx_qwen35_recurrent_chain_run(c.byref(cp), c.byref(cin),
                                                         c.byref(coutp), b, c.byref(st))
        finally:
            if own_budget:
                self.lib.mmx_budget_destroy(b)
        return dict(rc=rc, block_out=list(outb),
                    conv_out=[list(v) for v in outs_conv],
                    rec_out=[list(v) for v in outs_rec], stats=st)


def max_abs_rel(a, b):
    ma = 0.0
    mr = 0.0
    for x, y in zip(a, b):
        d = abs(x - y)
        ma = max(ma, d)
        denom = max(abs(x), abs(y), 1e-30)
        mr = max(mr, d / denom)
    return ma, mr
