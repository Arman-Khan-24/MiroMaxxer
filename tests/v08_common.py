#!/usr/bin/env python3
"""Shared MicroMaxxer v0.8 ctypes bindings: KV-cache configs/inspection,
v0.8 session create/inspect/rollback/capture and codec training, layered on the
existing v0.6/v0.7 harness (no engine code used for oracle values)."""
import ctypes as c
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    EvalStats, F32P, MMX_OK, SessionConfig, V06Harness,
)

KIND_EXACT = 0
KIND_INT8 = 1
KIND_INT4 = 2
KIND_SHARED = 3


class KVConfig(c.Structure):
    _fields_ = [
        ('kind', c.c_uint32), ('flags', c.c_uint32),
        ('int4_group', c.c_uint32), ('reserved', c.c_uint32),
        ('recent_window', c.c_uint64), ('sinks', c.c_uint64),
        ('codec_path', c.c_char_p),
    ]


class KVInspect(c.Structure):
    _fields_ = [(n, c.c_uint64) for n in (
        'persistent_bytes', 'data_bytes', 'metadata_bytes', 'scratch_bytes',
        'bytes_per_token', 'capacity', 'length', 'quantize_ns',
        'attention_ns', 'encode_ops', 'attention_ops', 'query_count',
        'append_count', 'scratch_peak', 'codec_bytes', 'scratch_used_peak')]


class SessionV08Config(c.Structure):
    _fields_ = [
        ('prefill_chunk', c.c_uint32),
        ('cancel_flag', c.POINTER(c.c_int32)),
        ('kv', KVConfig),
    ]


class CodecStats(c.Structure):
    _fields_ = [
        ('tokens', c.c_uint64), ('codec_bytes', c.c_uint64),
        ('pca_iters', c.c_uint64), ('relative_error', c.c_double),
        ('baseline_error', c.c_double), ('m_vars', c.c_uint32),
        ('levels', c.c_uint32), ('status', c.c_int32),
    ]


class V08Harness(V06Harness):
    def __init__(self, *paths):
        super().__init__(*paths)
        L = self.lib
        L.mmx_session_v08_create.argtypes = [
            c.c_void_p, c.c_void_p, c.POINTER(SessionV08Config),
            c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
        L.mmx_session_v08_create.restype = c.c_int
        L.mmx_session_v08_inspect.argtypes = [c.c_void_p, c.POINTER(KVInspect)]
        L.mmx_session_v08_inspect.restype = c.c_int
        L.mmx_session_v08_rollback.argtypes = [c.c_void_p, c.c_uint64]
        L.mmx_session_v08_rollback.restype = c.c_int
        L.mmx_session_v08_capture_kv.argtypes = [
            c.c_void_p, c.c_void_p, c.POINTER(c.c_int32), c.c_size_t,
            F32P, F32P, c.POINTER(EvalStats)]
        L.mmx_session_v08_capture_kv.restype = c.c_int
        L.mmx_kv_codec_train.argtypes = [
            F32P, F32P, c.c_uint64, c.c_uint32, c.c_uint32, c.c_uint32,
            c.c_uint32, c.c_char_p, c.POINTER(CodecStats)]
        L.mmx_kv_codec_train.restype = c.c_int
        L.mmx_kv_cache_create.argtypes = [
            c.c_void_p, c.POINTER(KVConfig), c.c_uint64,
            c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
        L.mmx_kv_cache_create.restype = c.c_int
        L.mmx_kv_cache_destroy.argtypes = [c.c_void_p]
        L.mmx_kv_cache_destroy.restype = None
        L.mmx_kv_cache_inspect.argtypes = [c.c_void_p, c.POINTER(KVInspect)]
        L.mmx_kv_cache_inspect.restype = c.c_int

    def create_session_v08(self, model, budget, kind=KIND_EXACT,
                           prefill_chunk=16, cancel=None, int4_group=0,
                           recent_window=0, sinks=0, codec_path=None,
                           flags=0):
        self._keep = getattr(self, '_keep', [])
        cp = codec_path.encode() if isinstance(codec_path, str) else codec_path
        cfg = SessionV08Config(
            prefill_chunk=prefill_chunk,
            cancel_flag=c.cast(cancel, c.POINTER(c.c_int32)) if cancel is not None else None,
            kv=KVConfig(kind=kind, flags=flags, int4_group=int4_group,
                        reserved=0, recent_window=recent_window, sinks=sinks,
                        codec_path=cp))
        self._keep.append(cp)
        sess = c.c_void_p()
        err = c.c_int(-999)
        rc = self.lib.mmx_session_v08_create(model, budget, c.byref(cfg),
                                             c.byref(sess), c.byref(err))
        return rc, sess, err.value

    def inspect_v08(self, session):
        st = KVInspect()
        rc = self.lib.mmx_session_v08_inspect(session, c.byref(st))
        return rc, st

    def inspect_cache(self, cache):
        st = KVInspect()
        rc = self.lib.mmx_kv_cache_inspect(cache, c.byref(st))
        return rc, st

    def rollback_v08(self, session, new_length):
        return self.lib.mmx_session_v08_rollback(session, new_length)

    def capture_kv(self, model, budget, tokens):
        n = len(tokens)
        tarr = (c.c_int32 * n)(*tokens)
        k = (c.c_float * (6 * n * 512))()
        v = (c.c_float * (6 * n * 512))()
        st = EvalStats()
        rc = self.lib.mmx_session_v08_capture_kv(
            model, budget, tarr, n, c.cast(k, F32P), c.cast(v, F32P),
            c.byref(st))
        return rc, k, v, st

    def train_codec(self, k, v, n_tokens, m_vars, levels, pca_iters, seed,
                    path):
        assert len(k) == 6 * n_tokens * 512
        assert len(v) == 6 * n_tokens * 512
        kf = (c.c_float * len(k))(*k)
        vf = (c.c_float * len(v))(*v)
        st = CodecStats()
        rc = self.lib.mmx_kv_codec_train(
            c.cast(kf, F32P), c.cast(vf, F32P), n_tokens, m_vars, levels,
            pca_iters, seed, os.fsencode(str(path)), c.byref(st))
        return rc, st

    def kv_cache(self, budget, kind, capacity, int4_group=0, recent_window=0,
                 sinks=0, codec_path=None):
        cp = codec_path.encode() if isinstance(codec_path, str) else codec_path
        self._keep = getattr(self, '_keep', [])
        self._keep.append(cp)
        cfg = KVConfig(kind=kind, flags=0, int4_group=int4_group, reserved=0,
                       recent_window=recent_window, sinks=sinks,
                       codec_path=cp)
        cache = c.c_void_p()
        err = c.c_int(-999)
        rc = self.lib.mmx_kv_cache_create(budget, c.byref(cfg), capacity,
                                          c.byref(cache), c.byref(err))
        return rc, cache, err.value


def parse_v08_paths():
    root = Path(__file__).resolve().parents[1]
    build = Path(os.environ.get('MMX_BUILD_DIR', str(root / 'build-v06')))
    lib = str(build / 'libmmx-tensor.so')
    args = []
    while len(sys.argv) > 1 and (
            sys.argv[1].endswith('.so') or os.path.sep in sys.argv[1]):
        args.append(sys.argv.pop(1))
    if args:
        lib, extra = args[0], args[1:]
    else:
        extra = [str(build / n) for n in (
            'libmmx-oracle-recurrent-v05.so',
            'libmmx-oracle-attention-v05.so',
            'libmmx-oracle-v06.so')]
    return [lib] + extra
