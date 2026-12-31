#!/usr/bin/env python3
"""Shared MicroMaxxer v0.6 Stage 2 test harness: ctypes ABI bindings for the
model/session/layer APIs, GGUF descriptor extraction, budget helpers, and an
independent reference path that composes the double-precision block oracles
with the independent v0.6 embed/norm/LM-head oracle. No engine code is used
for oracle values."""
import ctypes as c
import math
import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from mmx_gguf import GGUF  # noqa: E402
import recurrent_v05 as rv  # noqa: E402
import attention_v05 as av  # noqa: E402

REAL_MODEL = Path(os.environ.get(
    'MMX_MODEL_PATH',
    '/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf'))

MMX_OK = 0
MMX_E_INVALID = -1
MMX_E_RANGE = -2
MMX_E_BUDGET = -3
MMX_E_IO = -4
MMX_E_EOF = -5
MMX_E_CANCELLED = -6
MMX_E_UNSUPPORTED = -9
MMX_E_SHORT = -10
MMX_E_BUSY = -11
MMX_E_STATE = -12
MMX_E_TOKENIZER = -13

HIDDEN = 2048
FFN = 6144
VOCAB = 248320
HEADS = 8
KV_HEADS = 2
KV_WIDTH = 512
HEAD_DIM = 256
BLOCK_COUNT = 24
RECURRENT_BLOCKS = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22)
ATTENTION_BLOCKS = (3, 7, 11, 15, 19, 23)
CONV_STATE_FLOATS = rv.CONV_STATE_FLOATS
REC_STATE_FLOATS = rv.REC_STATE_FLOATS
STATE_FLOATS = CONV_STATE_FLOATS + REC_STATE_FLOATS
REC_STATE_BYTES_TOTAL = 18 * STATE_FLOATS * 4
KV_BYTES_PER_TOKEN = 6 * 2 * KV_WIDTH * 4
LOGITS_BYTES = VOCAB * 4
SENTINEL = 12345.0

REC_TENSOR_NAMES = rv.TENSOR_NAMES
ATTN_TENSOR_NAMES = av.TENSOR_NAMES


class ModelParams(c.Structure):
    _fields_ = [
        ('gguf_path', c.c_char_p), ('workers', c.c_uint32),
        ('buffer_count', c.c_uint32), ('tile_size', c.c_uint64),
        ('context_capacity', c.c_uint64),
        ('cancel_flag', c.POINTER(c.c_int32)),
    ]


class ModelInfo(c.Structure):
    _fields_ = [
        ('block_count', c.c_uint32), ('recurrent_count', c.c_uint32),
        ('attention_count', c.c_uint32), ('vocab_size', c.c_uint32),
        ('embedding_length', c.c_uint32), ('feed_forward_length', c.c_uint32),
        ('context_capacity', c.c_uint64), ('weight_file_bytes', c.c_uint64),
        ('tensor_storage_bytes', c.c_uint64), ('tensor_count', c.c_uint32),
        ('tied_lm_head', c.c_int), ('has_tokenizer', c.c_int),
    ]


class SessionConfig(c.Structure):
    _fields_ = [
        ('prefill_chunk', c.c_uint32),
        ('cancel_flag', c.POINTER(c.c_int32)),
        ('flags', c.c_uint32),
    ]


class EvalStats(c.Structure):
    _fields_ = [(n, c.c_uint64) for n in (
        'wall_ns', 'tokenizer_ns', 'io_ns', 'io_wait_ns', 'compute_ns',
        'weights_bytes_read', 'tokens_evaluated', 'prefill_chunks',
        'context_length_after', 'budget_peak_bytes', 'budget_rejected')] + \
        [('error', c.c_int32)]


class ProfileV06(c.Structure):
    _fields_ = [
        ('embed_ns', c.c_uint64), ('embed_bytes', c.c_uint64),
        ('embed_tiles', c.c_uint64),
        ('block_ns', c.c_uint64 * 24), ('block_bytes', c.c_uint64 * 24),
        ('block_tiles', c.c_uint64 * 24),
        ('final_norm_ns', c.c_uint64), ('final_norm_bytes', c.c_uint64),
        ('tied_head_ns', c.c_uint64), ('tied_head_bytes', c.c_uint64),
        ('tied_head_tiles', c.c_uint64),
        ('chunks', c.c_uint64), ('tokens', c.c_uint64),
    ]


class BudgetCfgV04(c.Structure):
    _fields_ = [('total_limit', c.c_uint64), ('category_limit', c.c_uint64 * 9)]


class BudgetStatsV04(c.Structure):
    _fields_ = [('current', c.c_uint64 * 9), ('peak', c.c_uint64 * 9),
                ('total_current', c.c_uint64), ('total_peak', c.c_uint64),
                ('total_limit', c.c_uint64), ('rejected_reservations', c.c_uint64)]


class Q6KStats(c.Structure):
    _fields_ = [(n, c.c_uint64) for n in (
        'wall_ns', 'compute_ns', 'io_wait_ns', 'io_ns', 'backpressure_wait_ns',
        'tiles', 'bytes_read', 'rows_processed', 'tile_size',
        'staging_bytes_peak_sum', 'caller_owned_input_bytes',
        'caller_owned_output_bytes', 'embedding_output_bytes',
        'logits_staging_bytes', 'budget_peak_staging',
        'budget_peak_reader_workspace', 'budget_peak_cache',
        'budget_peak_scheduler_metadata', 'budget_peak_kernel_workspace',
        'budget_peak_activations', 'budget_peak_hidden_io',
        'budget_total_peak_bytes', 'budget_rejected')]
    _fields_ += [(n, c.c_uint32) for n in
                 ('workers', 'buffer_count', 'staging_slots_peak_sum')]
    _fields_ += [('error', c.c_int32)]


F32P = c.POINTER(c.c_float)


def parse_paths():
    defaults = [
        ROOT / 'build-v06' / 'libmmx-tensor.so',
        ROOT / 'build-v06' / 'libmmx-oracle-recurrent-v05.so',
        ROOT / 'build-v06' / 'libmmx-oracle-attention-v05.so',
        ROOT / 'build-v06' / 'libmmx-oracle-v06.so',
    ]
    given = sys.argv[1:]
    out = [Path(given[i]) if i < len(given) else d
           for i, d in enumerate(defaults)]
    del sys.argv[1:]
    return out


def tensor_descs(gguf, names, block_index, desc_cls):
    """Build ctypes descriptor array in names order for blk.<index> fields."""
    prefix = f'blk.{block_index}.'
    candidates = {prefix + n for n in names}
    pool = {}
    for t in gguf.tensors:
        if t['name'] in candidates:
            pool[t['name']] = t
    arr = (desc_cls * len(names))()
    missing = []
    for i, name in enumerate(names):
        key = prefix + name
        t = pool.get(key)
        if t is None:
            missing.append(key)
        else:
            dims = t['dims']
            arr[i] = desc_cls(t['absolute'], t['bytes'], dims[0],
                              dims[1] if len(dims) > 1 else 1,
                              t['type'], 0)
    return arr, missing


def rec_descs_for_block(gguf, block_index):
    arr, missing = tensor_descs(gguf, REC_TENSOR_NAMES, block_index,
                                rv.TensorDesc)
    if missing:
        raise ValueError(f'missing tensors: {missing}')
    return arr


def attn_descs_for_block(gguf, block_index):
    arr, missing = tensor_descs(gguf, ATTN_TENSOR_NAMES, block_index,
                                av.TensorDesc)
    if missing:
        raise ValueError(f'missing tensors: {missing}')
    return arr


def assert_close(test, actual, expected, label, atol=3e-5, rtol=1e-3):
    test.assertEqual(len(actual), len(expected), label)
    worst = 0.0
    for i in range(len(actual)):
        a = actual[i]
        b = expected[i]
        if math.isnan(a) or math.isnan(b):
            test.fail(f'{label}[{i}] NaN got={a!r} ref={b!r}')
        if math.isinf(a) or math.isinf(b):
            test.assertEqual(a, b, f'{label}[{i}] inf mismatch got={a!r} ref={b!r}')
            continue
        d = abs(a - b)
        if d > worst:
            worst = d
        thr = atol + rtol * abs(b)
        if d > thr:
            test.fail(f'{label}[{i}]: got={a!r} ref={b!r} abs={d:.3e} thr={thr:.3e}')
    return worst


def assert_constant(test, arr, value, label):
    for i in range(len(arr)):
        if arr[i] != value:
            test.fail(f'{label}[{i}] = {arr[i]!r}, expected {value!r}')
            return


def sentinel_f32(n, value=SENTINEL):
    arr = (c.c_float * n)()
    for i in range(n):
        arr[i] = value
    return arr


def f32_from(values):
    arr = (c.c_float * len(values))()
    for i, v in enumerate(values):
        arr[i] = v
    return arr


def random_f32(rng, n, lo=-1.0, hi=1.0):
    arr = (c.c_float * n)()
    for i in range(n):
        arr[i] = rng.uniform(lo, hi)
    return arr


def _f32_arg(arg):
    if arg is None:
        return None, None
    if isinstance(arg, c.Array):
        return arg, c.cast(arg, F32P)
    arr = f32_from(arg)
    return arr, c.cast(arr, F32P)


class V06Harness:
    """Loads the production library and independent oracle libraries."""

    def __init__(self, tensor_path, oracle_rec_path, oracle_attn_path,
                 oracle_v06_path):
        self.lib = c.CDLL(str(tensor_path))
        self.oracle_rec = c.CDLL(str(oracle_rec_path))
        self.oracle_attn = c.CDLL(str(oracle_attn_path))
        self.oracle_v06 = c.CDLL(str(oracle_v06_path))
        L = self.lib
        L.mmx_budget_v04_create.argtypes = [c.POINTER(BudgetCfgV04)]
        L.mmx_budget_v04_create.restype = c.c_void_p
        L.mmx_budget_destroy.argtypes = [c.c_void_p]
        L.mmx_budget_v04_get_stats.argtypes = [c.c_void_p, c.POINTER(BudgetStatsV04)]
        L.mmx_budget_v04_get_stats.restype = c.c_int
        L.mmx_model_v06_open.argtypes = [
            c.POINTER(ModelParams), c.c_void_p, c.POINTER(c.c_void_p),
            c.POINTER(c.c_int)]
        L.mmx_model_v06_open.restype = c.c_int
        L.mmx_model_v06_close.argtypes = [c.c_void_p]
        L.mmx_model_v06_info_get.argtypes = [c.c_void_p, c.POINTER(ModelInfo)]
        L.mmx_model_v06_info_get.restype = c.c_int
        L.mmx_session_v06_create.argtypes = [
            c.c_void_p, c.c_void_p, c.POINTER(SessionConfig),
            c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
        L.mmx_session_v06_create.restype = c.c_int
        L.mmx_session_v06_destroy.argtypes = [c.c_void_p]
        L.mmx_session_v06_reset.argtypes = [c.c_void_p]
        L.mmx_session_v06_reset.restype = c.c_int
        L.mmx_session_v06_destroy.restype = None
        L.mmx_model_v06_close.restype = None
        L.mmx_session_v06_eval.argtypes = [
            c.c_void_p, c.POINTER(c.c_int32), c.c_size_t, F32P,
            c.c_size_t, c.POINTER(EvalStats)]
        L.mmx_session_v06_eval.restype = c.c_int
        L.mmx_session_v06_last_profile.argtypes = [
            c.c_void_p, c.POINTER(ProfileV06)]
        L.mmx_session_v06_last_profile.restype = c.c_int
        L.mmx_qwen35_recurrent_v06_run.argtypes = [
            c.POINTER(rv.BlockParams), c.POINTER(rv.Inputs),
            c.POINTER(rv.Outputs), c.POINTER(rv.Trace), c.c_void_p,
            c.POINTER(rv.BlockStats)]
        L.mmx_qwen35_recurrent_v06_run.restype = c.c_int
        L.mmx_qwen35_attention_v06_run.argtypes = [
            c.POINTER(av.AttentionParams), c.POINTER(av.AttentionInputs),
            c.POINTER(av.AttentionOutputs), c.POINTER(av.AttentionTrace),
            c.c_void_p, c.POINTER(av.BlockStats)]
        L.mmx_qwen35_attention_v06_run.restype = c.c_int
        L.mmx_fault_reset.argtypes = []
        L.mmx_fault_set_io.argtypes = [c.c_int, c.c_int, c.c_int]
        L.mmx_fault_set_thread_fail.argtypes = [c.c_int, c.c_int]
        for name in ('mmx_q6k_avx2_available', 'mmx_q6k_avx2_selected'):
            fn = getattr(L, name)
            fn.argtypes = []
            fn.restype = c.c_int

        R = self.oracle_rec
        R.oracle_qwen35_recurrent.argtypes = [
            c.POINTER(rv.OracleParams), c.POINTER(rv.OracleIo)]
        R.oracle_qwen35_recurrent.restype = c.c_int
        A = self.oracle_attn
        A.oracle_qwen35_attention.argtypes = [
            c.POINTER(av.OracleParams), c.POINTER(av.OracleIo)]
        A.oracle_qwen35_attention.restype = c.c_int
        O = self.oracle_v06
        O.oracle_v06_embed_row.argtypes = [
            c.c_char_p, c.c_uint64, c.c_uint64, c.c_uint64, c.c_uint64,
            c.c_uint64, F32P]
        O.oracle_v06_embed_row.restype = c.c_int
        O.oracle_v06_final_norm.argtypes = [
            F32P, F32P, c.c_uint64, c.c_float, F32P]
        O.oracle_v06_final_norm.restype = c.c_int
        O.oracle_v06_lm_head.argtypes = [
            c.c_char_p, c.c_uint64, c.c_uint64, c.c_uint64, c.c_uint64,
            F32P, F32P]
        O.oracle_v06_lm_head.restype = c.c_int

        self._descs_loaded = False
        self.rec_descs = {}
        self.attn_descs = {}
        self.token_embd = None
        self.output_norm = None
        self.norm_weight = None

    def load_descs(self, model_path=REAL_MODEL):
        if self._descs_loaded:
            return
        with GGUF(model_path) as g:
            for b in RECURRENT_BLOCKS:
                self.rec_descs[b] = rec_descs_for_block(g, b)
            for b in ATTENTION_BLOCKS:
                self.attn_descs[b] = attn_descs_for_block(g, b)
            for t in g.tensors:
                if t['name'] == 'token_embd.weight':
                    d = t['dims']
                    self.token_embd = dict(offset=t['absolute'], bytes=t['bytes'],
                                           cols=d[0], rows=d[1])
                elif t['name'] == 'output_norm.weight':
                    d = t['dims']
                    self.output_norm = dict(offset=t['absolute'], bytes=t['bytes'],
                                            cols=d[0])
        with open(model_path, 'rb') as f:
            f.seek(self.output_norm['offset'])
            raw = f.read(self.output_norm['bytes'])
        self.norm_weight = struct.unpack(f'<{self.output_norm["cols"]}f', raw)
        self._descs_loaded = True

    # ---- budget -------------------------------------------------------
    def budget(self, total=256 << 20, limits=None):
        if limits is None:
            limits = [64 << 20, 8 << 20, 8 << 20, 4 << 20, 4 << 20,
                      32 << 20, 64 << 20, 16 << 20, 32 << 20]
        cfg = BudgetCfgV04(total, (c.c_uint64 * 9)(*limits))
        h = self.lib.mmx_budget_v04_create(c.byref(cfg))
        if not h:
            raise RuntimeError('budget create failed')
        return h

    def budget_stats(self, handle):
        s = BudgetStatsV04()
        assert self.lib.mmx_budget_v04_get_stats(handle, c.byref(s)) == 0
        return s

    def check_budget_clean(self, handle):
        s = self.budget_stats(handle)
        assert s.total_current == 0, f'budget leaked: {s.total_current}'
        assert all(v == 0 for v in s.current), f'category leak: {list(s.current)}'
        return s

    def budget_destroy(self, handle):
        self.lib.mmx_budget_destroy(handle)

    # ---- model / session ---------------------------------------------
    def open_model(self, budget, path=REAL_MODEL, capacity=128, workers=2,
                   buffers=2, tile=0, cancel=None):
        p = ModelParams(os.fsencode(str(path)), workers, buffers, tile,
                        capacity, cancel)
        m = c.c_void_p()
        err = c.c_int(-999)
        rc = self.lib.mmx_model_v06_open(c.byref(p), budget, c.byref(m),
                                         c.byref(err))
        return rc, m, err.value

    def info(self, model):
        info = ModelInfo()
        rc = self.lib.mmx_model_v06_info_get(model, c.byref(info))
        assert rc == MMX_OK
        return info

    def close_model(self, model):
        if model:
            self.lib.mmx_model_v06_close(model)

    def create_session(self, model, budget, prefill_chunk=16, cancel=None,
                       flags=0):
        cfg = SessionConfig(prefill_chunk, cancel, flags)
        s = c.c_void_p()
        err = c.c_int(-999)
        rc = self.lib.mmx_session_v06_create(model, budget, c.byref(cfg),
                                             c.byref(s), c.byref(err))
        return rc, s, err.value

    def destroy_session(self, session):
        if session:
            self.lib.mmx_session_v06_destroy(session)

    def reset_session(self, session):
        return self.lib.mmx_session_v06_reset(session)

    def eval(self, session, tokens, with_logits=True, logits_len=None):
        n = len(tokens)
        tarr = (c.c_int32 * n)(*tokens)
        if with_logits:
            ln = VOCAB if logits_len is None else logits_len
            logits = (c.c_float * max(ln, 1))()
            ptr = c.cast(logits, F32P)
            cap = ln
        else:
            logits = None
            ptr = None
            cap = 0
        st = EvalStats()
        rc = self.lib.mmx_session_v06_eval(session, tarr, n, ptr, cap,
                                           c.byref(st))
        return rc, logits, st

    # ---- layer production wrappers -----------------------------------
    def run_recurrent_layer(self, budget, block, P, x, conv_in=None, rec_in=None,
                            trace=False, cancel=None, tile=1 << 20, buffers=2,
                            workers=1, sentinel=SENTINEL):
        self.load_descs()
        params = rv.BlockParams(os.fsencode(str(REAL_MODEL)),
                                self.rec_descs[block], block, P, tile,
                                buffers, workers, 1e-6, cancel)
        xa, xp = _f32_arg(x)
        c0, cp = _f32_arg(conv_in)
        r0, rp = _f32_arg(rec_in)
        outb = sentinel_f32(P * HIDDEN, sentinel)
        convo = sentinel_f32(CONV_STATE_FLOATS, sentinel)
        reco = sentinel_f32(REC_STATE_FLOATS, sentinel)
        inp = rv.Inputs(xp, cp, rp)
        outp = rv.Outputs(outb, convo, reco)
        tr = None
        trbuf = {}
        if trace:
            tr = rv.Trace()
            for name in rv.TRACE_FIELDS:
                n = P * rv.TRACE_WIDTH[name]
                b = sentinel_f32(n, sentinel)
                trbuf[name] = b
                setattr(tr, name, c.cast(b, F32P))
        st = rv.BlockStats()
        rc = self.lib.mmx_qwen35_recurrent_v06_run(
            c.byref(params), c.byref(inp), c.byref(outp),
            c.byref(tr) if tr is not None else None, budget, c.byref(st))
        return dict(rc=rc, block_out=outb, conv_out=convo,
                    rec_out=reco, stats=st, trace=trbuf)

    def run_attention_layer(self, budget, block, P, x, past=0, k_in=None,
                            v_in=None, cap=None, trace=False, cancel=None,
                            tile=1 << 20, buffers=2, workers=1,
                            alias=False, sentinel=SENTINEL):
        self.load_descs()
        if cap is None:
            cap = max(1, past + P)
        params = av.AttentionParams(os.fsencode(str(REAL_MODEL)),
                                    self.attn_descs[block], block, P, tile,
                                    buffers, workers, 1e-6, 1e7, 64, cap,
                                    past, cancel)
        xa, xp = _f32_arg(x)
        if alias:
            kbuf = sentinel_f32(cap * KV_WIDTH, sentinel)
            vbuf = sentinel_f32(cap * KV_WIDTH, sentinel)
            if k_in is not None:
                for i in range(past * KV_WIDTH):
                    kbuf[i] = k_in[i]
            if v_in is not None:
                for i in range(past * KV_WIDTH):
                    vbuf[i] = v_in[i]
            kin = c.cast(kbuf, F32P) if past else None
            vin = c.cast(vbuf, F32P) if past else None
            kb, vb = kbuf, vbuf
        else:
            if past:
                kbuf = sentinel_f32(past * KV_WIDTH, sentinel)
                vbuf = sentinel_f32(past * KV_WIDTH, sentinel)
                if k_in is not None:
                    for i in range(past * KV_WIDTH):
                        kbuf[i] = k_in[i]
                if v_in is not None:
                    for i in range(past * KV_WIDTH):
                        vbuf[i] = v_in[i]
                kin = c.cast(kbuf, F32P)
                vin = c.cast(vbuf, F32P)
            else:
                kbuf = vbuf = None
                kin = vin = None
            kb = sentinel_f32(cap * KV_WIDTH, sentinel)
            vb = sentinel_f32(cap * KV_WIDTH, sentinel)
        outb = sentinel_f32(P * HIDDEN, sentinel)
        length = c.c_uint64(0xDEADBEEF)
        inp = av.AttentionInputs(xp, kin, vin)
        outp = av.AttentionOutputs(outb, kb, vb, c.pointer(length))
        tr = None
        trbuf = {}
        if trace:
            tr = av.AttentionTrace()
            N = past + P
            for name in av.TRACE_FIELDS:
                n = (P * 8 * N if name in ('scores', 'probabilities')
                     else P * av.TRACE_WIDTH[name])
                b = sentinel_f32(n, sentinel)
                trbuf[name] = b
                setattr(tr, name, c.cast(b, F32P))
        st = av.BlockStats()
        rc = self.lib.mmx_qwen35_attention_v06_run(
            c.byref(params), c.byref(inp), c.byref(outp),
            c.byref(tr) if tr is not None else None, budget, c.byref(st))
        N = past + P
        nvalid = N * KV_WIDTH
        return dict(rc=rc, block_out=outb, length=length.value,
                    k_cache=list(kb[:nvalid]), v_cache=list(vb[:nvalid]),
                    k_full=kb, v_full=vb, stats=st, trace=trbuf)

    # ---- independent oracle path -------------------------------------
    def run_oracle_recurrent(self, block, P, x, conv_in=None, rec_in=None,
                             trace=False):
        self.load_descs()
        op = rv.OracleParams(os.fsencode(str(REAL_MODEL)),
                             self.rec_descs[block], P, 1e-6)
        xa, xp = _f32_arg(x)
        c0, cp = _f32_arg(conv_in)
        r0, rp = _f32_arg(rec_in)
        convo = (c.c_float * CONV_STATE_FLOATS)()
        reco = (c.c_float * REC_STATE_FLOATS)()
        outb = (c.c_float * (P * HIDDEN))()
        io = rv.OracleIo()
        io.x = xp
        io.conv_in = cp
        io.rec_in = rp
        io.conv_out_state = convo
        io.rec_out_state = reco
        io.block_out = outb
        trbuf = {}
        if trace:
            for name in rv.TRACE_FIELDS:
                n = P * rv.TRACE_WIDTH[name]
                b = (c.c_float * n)()
                trbuf[name] = b
                setattr(io, name, c.cast(b, F32P))
        rc = self.oracle_rec.oracle_qwen35_recurrent(c.byref(op), c.byref(io))
        # Oracle trace mode redirects io.block_out to the trace buffer.
        bout = trbuf['block_out'] if trace else outb
        return dict(rc=rc, block_out=bout, conv_out=convo, rec_out=reco,
                    trace=trbuf)

    def run_oracle_attention(self, block, P, x, past=0, k_in=None, v_in=None,
                             trace=False):
        self.load_descs()
        op = av.OracleParams(os.fsencode(str(REAL_MODEL)),
                             self.attn_descs[block], P, past, 1e-6)
        xa, xp = _f32_arg(x)
        if past:
            kb = (c.c_float * (past * KV_WIDTH))()
            vb = (c.c_float * (past * KV_WIDTH))()
            if k_in is not None:
                for i in range(past * KV_WIDTH):
                    kb[i] = k_in[i]
            if v_in is not None:
                for i in range(past * KV_WIDTH):
                    vb[i] = v_in[i]
        else:
            kb = vb = None
        N = past + P
        ko = (c.c_float * (N * KV_WIDTH))()
        vo = (c.c_float * (N * KV_WIDTH))()
        outb = (c.c_float * (P * HIDDEN))()
        io = av.OracleIo()
        io.x = xp
        io.k_cache_in = c.cast(kb, F32P) if kb is not None else None
        io.v_cache_in = c.cast(vb, F32P) if vb is not None else None
        io.k_cache_out = ko
        io.v_cache_out = vo
        io.block_out = outb
        trbuf = {}
        if trace:
            for name in av.TRACE_FIELDS:
                n = (P * 8 * N if name in ('scores', 'probabilities')
                     else P * av.TRACE_WIDTH[name])
                b = (c.c_float * n)()
                trbuf[name] = b
                setattr(io, name, c.cast(b, F32P))
        rc = self.oracle_attn.oracle_qwen35_attention(c.byref(op), c.byref(io))
        bout = trbuf['block_out'] if trace else outb
        return dict(rc=rc, block_out=bout, k_cache=list(ko),
                    v_cache=list(vo), trace=trbuf)

    def oracle_embed_row(self, token_id):
        out = (c.c_float * self.token_embd['cols'])()
        rc = self.oracle_v06.oracle_v06_embed_row(
            os.fsencode(str(REAL_MODEL)), self.token_embd['offset'],
            self.token_embd['bytes'], self.token_embd['cols'],
            self.token_embd['rows'], token_id, out)
        return rc, out

    def oracle_final_norm(self, hidden):
        n = len(hidden)
        x, xp = _f32_arg(hidden)
        w = (c.c_float * n)(*self.norm_weight)
        out = (c.c_float * n)()
        rc = self.oracle_v06.oracle_v06_final_norm(xp, w, n, 1e-6, out)
        return rc, out

    def oracle_lm_head(self, hidden):
        x, xp = _f32_arg(hidden)
        out = (c.c_float * VOCAB)()
        rc = self.oracle_v06.oracle_v06_lm_head(
            os.fsencode(str(REAL_MODEL)), self.token_embd['offset'],
            self.token_embd['bytes'], self.token_embd['cols'],
            self.token_embd['rows'], xp, out)
        return rc, out

    def oracle_full_logits(self, token_ids, progress=None):
        """Independent reference path: oracle embed + 24 block oracles with
        persistent states + oracle final norm + oracle tied LM head."""
        self.load_descs()
        path_b = os.fsencode(str(REAL_MODEL))
        rec_params = {}
        for b in RECURRENT_BLOCKS:
            rec_params[b] = rv.OracleParams(path_b, self.rec_descs[b], 1, 1e-6)
        rec_state = {b: ((c.c_float * CONV_STATE_FLOATS)(),
                         (c.c_float * REC_STATE_FLOATS)()) for b in RECURRENT_BLOCKS}
        kv_state = {b: (None, None) for b in ATTENTION_BLOCKS}  # (k array, v array)
        cur = None
        for pos, token_id in enumerate(token_ids):
            erc, hidden = self.oracle_embed_row(token_id)
            assert erc == 0, erc
            cur = (c.c_float * HIDDEN)(*hidden)
            for b in range(BLOCK_COUNT):
                out = (c.c_float * HIDDEN)()
                if b in RECURRENT_BLOCKS:
                    conv, rec = rec_state[b]
                    nconv = (c.c_float * CONV_STATE_FLOATS)()
                    nrec = (c.c_float * REC_STATE_FLOATS)()
                    io = rv.OracleIo()
                    io.x = cur
                    io.conv_in = conv
                    io.rec_in = rec
                    io.conv_out_state = nconv
                    io.rec_out_state = nrec
                    io.block_out = out
                    rc = self.oracle_rec.oracle_qwen35_recurrent(
                        c.byref(rec_params[b]), c.byref(io))
                    assert rc == 0, (b, pos, rc)
                    rec_state[b] = (nconv, nrec)
                else:
                    kprev, vprev = kv_state[b]
                    nlen = pos + 1
                    nk = (c.c_float * (nlen * KV_WIDTH))()
                    nv = (c.c_float * (nlen * KV_WIDTH))()
                    p = av.OracleParams(path_b, self.attn_descs[b], 1, pos, 1e-6)
                    io = av.OracleIo()
                    io.x = cur
                    io.k_cache_in = kprev
                    io.v_cache_in = vprev
                    io.k_cache_out = nk
                    io.v_cache_out = nv
                    io.block_out = out
                    rc = self.oracle_attn.oracle_qwen35_attention(
                        c.byref(p), c.byref(io))
                    assert rc == 0, (b, pos, rc)
                    kv_state[b] = (nk, nv)
                cur = out
            if progress:
                progress(pos)
        rc, normed = self.oracle_final_norm(cur)
        assert rc == 0, rc
        rc, logits = self.oracle_lm_head(normed)
        assert rc == 0, rc
        return logits
