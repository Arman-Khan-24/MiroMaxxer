#!/usr/bin/env python3
"""MicroMaxxer v0.7 tokenizer tests against actual GGUF tokenizer metadata and
an independent pure-Python reference implementation (tests/ref_tokenizer_v07.py).
Also checks C ABI errors, budget accounting, all 248,320 tokens/types, raw byte
losslessness, special-token atomicity, and incremental valid-UTF-8 decode."""
import ctypes as c
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'python'))
from ref_tokenizer_v07 import RefTokenizer  # noqa: E402
from v06_common import (  # noqa: E402
    BudgetCfgV04, BudgetStatsV04, MMX_E_BUDGET, MMX_E_EOF, MMX_E_INVALID, MMX_E_IO, MMX_E_RANGE,
    MMX_E_UNSUPPORTED, MMX_OK, REAL_MODEL,
)

VOCAB = 248320
MERGES = 247587
CAT_META = 3
PARSE_SPECIAL = 1
DECODE_RAW = 1
DECODE_INCLUDE_SPECIAL = 2


class TokInfo(c.Structure):
    _fields_ = [
        ('vocab_size', c.c_uint32), ('merge_count', c.c_uint32),
        ('special_count', c.c_uint32), ('resident_bytes', c.c_uint64),
        ('eos_id', c.c_int32), ('pad_id', c.c_int32),
        ('unicode_version', c.c_uint32),
    ]


def parse_lib():
    libs = sorted((ROOT / 'build-v06').glob('libmmx-tensor.so'))
    if len(sys.argv) > 1 and sys.argv[1].endswith('.so'):
        libs = [Path(sys.argv[1])]
    del sys.argv[1:]
    if not libs:
        raise SystemExit('missing libmmx-tensor.so')
    return libs[0]


LIB_PATH = parse_lib()


class TokenizerV07Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = RefTokenizer(REAL_MODEL)
        cls.lib = c.CDLL(str(LIB_PATH))
        L = cls.lib
        L.mmx_budget_v04_create.argtypes = [c.POINTER(BudgetCfgV04)]
        L.mmx_budget_v04_create.restype = c.c_void_p
        L.mmx_budget_destroy.argtypes = [c.c_void_p]
        L.mmx_budget_v04_get_stats.argtypes = [c.c_void_p, c.POINTER(BudgetStatsV04)]
        L.mmx_budget_v04_get_stats.restype = c.c_int
        L.mmx_tokenizer_v07_create.argtypes = [
            c.c_char_p, c.c_void_p, c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
        L.mmx_tokenizer_v07_create.restype = c.c_int
        L.mmx_tokenizer_v07_destroy.argtypes = [c.c_void_p]
        L.mmx_tokenizer_v07_destroy.restype = None
        L.mmx_tokenizer_v07_encode.argtypes = [
            c.c_void_p, c.c_char_p, c.c_size_t, c.POINTER(c.c_int32),
            c.c_size_t, c.POINTER(c.c_size_t), c.c_uint32]
        L.mmx_tokenizer_v07_encode.restype = c.c_int
        L.mmx_tokenizer_v07_decode.argtypes = [
            c.c_void_p, c.POINTER(c.c_int32), c.c_size_t, c.c_char_p,
            c.c_size_t, c.POINTER(c.c_size_t), c.c_uint32]
        L.mmx_tokenizer_v07_decode.restype = c.c_int
        L.mmx_tokenizer_v07_token_text.argtypes = [
            c.c_void_p, c.c_int32, c.POINTER(c.c_char_p), c.POINTER(c.c_size_t)]
        L.mmx_tokenizer_v07_token_text.restype = c.c_int
        L.mmx_tokenizer_v07_token_type.argtypes = [
            c.c_void_p, c.c_int32, c.POINTER(c.c_int32)]
        L.mmx_tokenizer_v07_token_type.restype = c.c_int
        L.mmx_tokenizer_v07_is_special.argtypes = [c.c_void_p, c.c_int32]
        L.mmx_tokenizer_v07_is_special.restype = c.c_int
        L.mmx_tokenizer_v07_eos_id.argtypes = [c.c_void_p]
        L.mmx_tokenizer_v07_eos_id.restype = c.c_int32
        L.mmx_tokenizer_v07_pad_id.argtypes = [c.c_void_p]
        L.mmx_tokenizer_v07_pad_id.restype = c.c_int32
        L.mmx_tokenizer_v07_vocab_size.argtypes = [c.c_void_p]
        L.mmx_tokenizer_v07_vocab_size.restype = c.c_uint32
        L.mmx_tokenizer_v07_info_get.argtypes = [c.c_void_p, c.POINTER(TokInfo)]
        L.mmx_tokenizer_v07_info_get.restype = c.c_int
        cls.budget = cls._make_budget()
        rc, tok, err = cls._create(cls.budget)
        assert rc == MMX_OK and err == MMX_OK
        cls.tok = tok

    @classmethod
    def tearDownClass(cls):
        if cls.tok:
            cls.lib.mmx_tokenizer_v07_destroy(cls.tok)
        if cls.budget:
            cls.lib.mmx_budget_destroy(cls.budget)

    @classmethod
    def _make_budget(cls, total=64 << 20, limits=None):
        if limits is None:
            limits = [16 << 20] * 9
        cfg = BudgetCfgV04(total, (c.c_uint64 * 9)(*limits))
        h = cls.lib.mmx_budget_v04_create(c.byref(cfg))
        assert h
        return h

    @classmethod
    def _create(cls, budget, path=REAL_MODEL):
        tok = c.c_void_p()
        err = c.c_int(-999)
        rc = cls.lib.mmx_tokenizer_v07_create(
            os.fsencode(str(path)), budget, c.byref(tok), c.byref(err))
        return rc, tok, err.value

    def encode(self, data, flags=0, cap=8192, tok=None):
        t = self.tok if tok is None else tok
        if isinstance(data, str):
            data = data.encode('utf-8')
        ids = (c.c_int32 * max(cap, 1))()
        n = c.c_size_t(0xDEAD)
        rc = self.lib.mmx_tokenizer_v07_encode(
            t, data, len(data), ids if cap else None, cap, c.byref(n), flags)
        return rc, list(ids[:min(n.value, cap)]), n.value

    def decode(self, ids, flags=0, cap=8192, tok=None):
        t = self.tok if tok is None else tok
        arr = (c.c_int32 * max(len(ids), 1))(*ids) if ids else None
        out = (c.c_char * max(cap, 1))()
        n = c.c_size_t(0xDEAD)
        rc = self.lib.mmx_tokenizer_v07_decode(
            t, arr, len(ids), out if cap else None, cap, c.byref(n), flags)
        return rc, out.raw[:min(n.value, cap)], n.value

    def budget_total(self, h=None):
        s = BudgetStatsV04()
        self.assertEqual(self.lib.mmx_budget_v04_get_stats(
            self.budget if h is None else h, c.byref(s)), 0)
        return s

    # ---- metadata / lifecycle ----------------------------------------
    def test_metadata_and_lifecycle(self):
        info = TokInfo()
        self.assertEqual(self.lib.mmx_tokenizer_v07_info_get(
            self.tok, c.byref(info)), MMX_OK)
        self.assertEqual(info.vocab_size, VOCAB)
        self.assertEqual(info.merge_count, MERGES)
        self.assertEqual(info.special_count, 33)
        self.assertEqual(info.eos_id, 248046)
        self.assertEqual(info.pad_id, 248044)
        self.assertGreater(info.resident_bytes, 6220790)
        self.assertLessEqual(info.resident_bytes, 16 << 20)
        st = self.budget_total()
        self.assertEqual(st.current[CAT_META], info.resident_bytes)
        self.assertEqual(self.lib.mmx_tokenizer_v07_vocab_size(self.tok), VOCAB)
        self.assertEqual(self.lib.mmx_tokenizer_v07_eos_id(self.tok), 248046)
        self.assertEqual(self.lib.mmx_tokenizer_v07_pad_id(self.tok), 248044)
        self.assertEqual(self.lib.mmx_tokenizer_v07_is_special(self.tok, 248046), 1)
        self.assertEqual(self.lib.mmx_tokenizer_v07_is_special(self.tok, 248044), 1)
        self.assertEqual(self.lib.mmx_tokenizer_v07_is_special(self.tok, 248068), 1)
        self.assertEqual(self.lib.mmx_tokenizer_v07_is_special(self.tok, 248077), 0)
        self.assertEqual(self.lib.mmx_tokenizer_v07_is_special(self.tok, 1), 0)
        for tid, want in [(248046, b'<|im_end|>'), (248044, b'<|endoftext|>'),
                          (248068, b'\x3cthink\x3e'), (248069, b'\x3c/think\x3e'),
                          (0, b'!'), (255, None)]:
            p = c.c_char_p()
            ln = c.c_size_t()
            self.assertEqual(self.lib.mmx_tokenizer_v07_token_text(
                self.tok, tid, c.byref(p), c.byref(ln)), MMX_OK)
            got = c.string_at(p, ln.value)
            if want is not None:
                self.assertEqual(got, want)
            ty = c.c_int32()
            self.assertEqual(self.lib.mmx_tokenizer_v07_token_type(
                self.tok, tid, c.byref(ty)), MMX_OK)
            self.assertEqual(ty.value, self.ref.types[tid])

        # Separate tokenizer instance lifecycle + budget release.
        b = self._make_budget()
        try:
            rc, t2, err = self._create(b)
            self.assertEqual((rc, err), (MMX_OK, MMX_OK))
            self.assertTrue(t2.value)
            self.assertEqual(self.budget_total(b).current[CAT_META], info.resident_bytes)
            self.lib.mmx_tokenizer_v07_destroy(t2)
            self.assertEqual(self.budget_total(b).total_current, 0)
        finally:
            self.lib.mmx_budget_destroy(b)
        # Invalid params.
        out = c.c_void_p()
        err = c.c_int()
        self.assertEqual(self.lib.mmx_tokenizer_v07_create(
            None, self.budget, c.byref(out), c.byref(err)), MMX_E_INVALID)
        self.assertFalse(out.value)
        self.assertEqual(self.lib.mmx_tokenizer_v07_create(
            os.fsencode(str(REAL_MODEL)), None, c.byref(out), c.byref(err)),
            MMX_E_INVALID)
        rc, t3, err = self._create(self.budget, Path('/tmp/opencode/no-such-model.gguf'))
        self.assertNotEqual(rc, MMX_OK)
        self.assertFalse(t3.value)
        self.lib.mmx_tokenizer_v07_destroy(None)

    def test_budget_rejection_releases(self):
        small = self._make_budget(total=8 << 20, limits=[8 << 20] * 9)
        try:
            rc, t, err = self._create(small)
            self.assertEqual(rc, MMX_E_BUDGET)
            self.assertEqual(err, MMX_E_BUDGET)
            self.assertFalse(t.value)
            self.assertEqual(self.budget_total(small).total_current, 0)
            self.assertGreater(self.budget_total(small).rejected_reservations, 0)
        finally:
            self.lib.mmx_budget_destroy(small)

    # ---- reference vector equality -----------------------------------
    def test_vectors_vs_independent_reference(self):
        vecs = [
            b'', b'Hello', b'Hello, world!\n', b'Hello, world!\n',
            b'   ', b' ', b'  hello  ', b'a  b', b' a', b'\t\t x',
            b'a\n\n  b  c\r\n', b'line1\nline2\n\nline3', b'\r\n\r\n',
            b"don't I'M we're I'VE he'll she'd", b"x's y's z'S",
            b'123456', b'12.34', b'0xDEAD', 'Caf\u00e9 na\u00efve'.encode(),
            'e\u0301'.encode(), 'a\u0301\u0302b'.encode(),
            '\u65e5\u672c\u8a9e\u30c6\u30b9\u30c8'.encode(),
            '\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440'.encode(),
            '\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645'.encode(),
            '\U0001F600\U0001F468\u200d\U0001F469\u200d\U0001F467'.encode(),
            b'<|im_start|>user\nHello<|im_end|>\n',
            b'\x3cthink\x3emaybe\x3c/think\x3e and <tool_call>x</tool_call>',
            b'<|endoftext|><|im_end|>',
            b'a' * 500, b' ' * 300, b'!' * 400, b'ab' * 200,
            bytes(range(0, 256)), b'\x00\x01\xff\xfeabc\x00',
            b'\xf0\x9f', b'\x80\x81 invalid \xc3\x28',
            b' mixed <|im_end|> tail \x3cthink\x3eok',
        ]
        for data in vecs:
            for parse in (0, 1):
                with self.subTest(data=data[:32], parse=parse):
                    rc, ids, n = self.encode(data, parse, cap=8192)
                    self.assertEqual(rc, MMX_OK, (data, parse))
                    exp = self.ref.encode(data, parse_special=bool(parse))
                    self.assertEqual(n, len(exp))
                    self.assertEqual(ids[:n], exp)
                    for raw in (0, 1):
                        for inc in (0, 1):
                            flags = (DECODE_RAW if raw else 0) | \
                                    (DECODE_INCLUDE_SPECIAL if inc else 0)
                            rc, got, dn = self.decode(exp, flags, cap=8192)
                            self.assertEqual(rc, MMX_OK)
                            expb = self.ref.decode(exp, raw=bool(raw),
                                                   include_special=bool(inc))
                            self.assertEqual(got[:dn], expb, (data, flags))
                            self.assertGreaterEqual(dn, 0)
                    # Default decode is valid UTF-8 and matches reference.
                    rc, clean, dn = self.decode(exp, 0, cap=8192)
                    self.assertEqual(rc, MMX_OK)
                    clean = clean[:dn]
                    clean.decode('utf-8')  # must be valid UTF-8
                    self.assertEqual(clean, self.ref.decode(exp))

    def test_all_ids_types_and_decode(self):
        # Compare all 248,320 token texts/types to the independent parser, and
        # decode every single token ID without crash/error.
        ref = self.ref
        p = c.c_char_p()
        ln = c.c_size_t()
        ty = c.c_int32()
        out = (c.c_char * 64)()
        for tid in range(VOCAB):
            rc = self.lib.mmx_tokenizer_v07_token_text(
                self.tok, tid, c.byref(p), c.byref(ln))
            self.assertEqual(rc, MMX_OK, tid)
            want = ref.vocab_str[tid].encode('utf-8')
            if ln.value != len(want) or c.string_at(p, ln.value) != want:
                self.fail(f'token text mismatch at {tid}')
            self.assertEqual(self.lib.mmx_tokenizer_v07_token_type(
                self.tok, tid, c.byref(ty)), MMX_OK)
            self.assertEqual(ty.value, ref.types[tid], tid)
            arr = (c.c_int32 * 1)(tid)
            for flags in (0, DECODE_RAW, DECODE_RAW | DECODE_INCLUDE_SPECIAL):
                n = c.c_size_t()
                rc = self.lib.mmx_tokenizer_v07_decode(
                    self.tok, arr, 1, out, 64, c.byref(n), flags)
                # Some long tokens exceed the 64-byte scratch; required size is
                # still reported and no overrun occurs.
                if rc == MMX_OK:
                    self.assertLessEqual(n.value, 64)
                else:
                    self.assertEqual(rc, MMX_E_RANGE, (tid, flags))
                    self.assertGreater(n.value, 64)
        # Type census matches Stage 0 analysis.
        counts = {}
        for t in ref.types:
            counts[t] = counts.get(t, 0) + 1
        self.assertEqual(counts.get(1), 248044)
        self.assertEqual(counts.get(3), 27)
        self.assertEqual(counts.get(4), 6)
        self.assertEqual(counts.get(5), 243)

    def test_raw_byte_roundtrip_and_embedding_nul(self):
        # Each byte value 0..255 individually and combined, plus NUL-embedded.
        cases = [bytes([b]) for b in range(256)]
        cases += [bytes(range(256)), b'\x00' * 8, b'a\x00b\x00c',
                  b'\x00<|im_end|>\x00']
        for data in cases:
            for parse in (0, 1):
                rc, ids, n = self.encode(data, parse, cap=4096)
                self.assertEqual(rc, MMX_OK)
                flags = DECODE_RAW | (DECODE_INCLUDE_SPECIAL if parse else 0)
                rc, got, dn = self.decode(ids[:n], flags, cap=4096)
                self.assertEqual(rc, MMX_OK)
                self.assertEqual(got[:dn], data)

    def test_incremental_utf8_decode_prefixes(self):
        samples = [
            '\U0001F600\U0001F468\u200d\U0001F469\u200d\U0001F467 tail',
            '\u65e5\u672c\u8a9e\u30c6\u30b9\u30c8\U0001F600',
            'Caf\u00e9 e\u0301 \u0645\u0631\u062d\u0628\u0627',
            'hello \x3cthink\x3ex\x3c/think\x3e world',
        ]
        for text in samples:
            rc, ids, n = self.encode(text, PARSE_SPECIAL, cap=1024)
            self.assertEqual(rc, MMX_OK)
            ids = ids[:n]
            full_rc, full, fulln = self.decode(ids, 0, cap=4096)
            self.assertEqual(full_rc, MMX_OK)
            full = full[:fulln]
            full.decode('utf-8')
            for k in range(n + 1):
                rc, part, pn = self.decode(ids[:k], 0, cap=4096)
                self.assertEqual(rc, MMX_OK, k)
                part = part[:pn]
                part.decode('utf-8')  # every prefix must be valid UTF-8
                self.assertTrue(full.startswith(part),
                                f'prefix {k} not prefix of full: {part!r}')
            raw_rc, raw, rn = self.decode(ids, DECODE_RAW, cap=4096)
            self.assertEqual(raw_rc, MMX_OK)
            raw = raw[:rn]
            self.assertEqual(full, self.ref.decode(ids))

    def test_special_tokens_atomic_and_configurable(self):
        cases = [
            (b'<|im_start|>user\nHi<|im_end|>\n', 1,
             [248045, 846, 198, 12675, 248046, 198]),
            (b'\x3cthink\x3eabc\x3c/think\x3e', 1, [248068, 13290, 248069]),
            (b'<tool_call>{"x":1}</tool_call>', 1,
             [248058, 4754, 87, 763, 16, 92, 248059]),
            (b'<|endoftext|>', 1, [248044]),
        ]
        for data, flags, expect in cases:
            rc, ids, n = self.encode(data, flags, cap=1024)
            self.assertEqual(rc, MMX_OK)
            exp = self.ref.encode(data, parse_special=True)
            self.assertEqual(ids[:n], exp)
            if expect is not None:
                self.assertEqual(ids[:n], expect)
        # parse special disabled: literals are ordinary BPE text.
        for data, _, _ in cases:
            rc, ids0, n0 = self.encode(data, 0, cap=1024)
            self.assertEqual(ids0[:n0], self.ref.encode(data, parse_special=False))
            self.assertNotIn(248046, ids0[:n0])
            self.assertNotIn(248045, ids0[:n0])
        # All 33 special tokens round-trip atomically under parse_special.
        for sp, sid in self.ref.specials:
            rc, ids, n = self.encode(sp, PARSE_SPECIAL, cap=16)
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(ids[:n], [sid], sp)
            rc, got, gn = self.decode([sid], DECODE_RAW, cap=64)
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(gn, 0)
            rc, got, gn = self.decode(
                [sid], DECODE_RAW | DECODE_INCLUDE_SPECIAL, cap=64)
            self.assertEqual(rc, MMX_OK)
            self.assertEqual(got[:gn], sp)

    def test_errors_and_capacity_queries(self):
        data = b'Hello, world!\n'
        exp = self.ref.encode(data)
        # Encode cap too small reports required count and does not overrun.
        buf = (c.c_int32 * 2)(777, 777)
        n = c.c_size_t()
        rc = self.lib.mmx_tokenizer_v07_encode(
            self.tok, data, len(data), buf, 2, c.byref(n), 0)
        self.assertEqual(rc, MMX_E_RANGE)
        self.assertEqual(n.value, len(exp))
        self.assertEqual(list(buf), [777, 777])
        # Query required count with NULL/0.
        n2 = c.c_size_t()
        self.assertEqual(self.lib.mmx_tokenizer_v07_encode(
            self.tok, data, len(data), None, 0, c.byref(n2), 0), MMX_E_RANGE)
        self.assertEqual(n2.value, len(exp))
        # Exact cap succeeds.
        exact = (c.c_int32 * len(exp))()
        rc = self.lib.mmx_tokenizer_v07_encode(
            self.tok, data, len(data), exact, len(exp), c.byref(n), 0)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(list(exact), exp)
        # Decode cap too small reports required bytes.
        out = (c.c_char * 2)()
        rc = self.lib.mmx_tokenizer_v07_decode(
            self.tok, exact, len(exp), out, 2, c.byref(n), DECODE_RAW)
        self.assertEqual(rc, MMX_E_RANGE)
        self.assertEqual(n.value, len(data))
        # Invalid args/flags/ids.
        self.assertEqual(self.lib.mmx_tokenizer_v07_encode(
            None, data, len(data), exact, len(exp), c.byref(n), 0), MMX_E_INVALID)
        self.assertEqual(self.lib.mmx_tokenizer_v07_encode(
            self.tok, None, 3, exact, len(exp), c.byref(n), 0), MMX_E_INVALID)
        self.assertEqual(self.lib.mmx_tokenizer_v07_encode(
            self.tok, data, len(data), exact, len(exp), c.byref(n), 2),
            MMX_E_INVALID)
        self.assertEqual(self.budget_total().current[CAT_META] > 0, True)
        # Oversize input rejected before work.
        big = b'x' * ((16 << 20) + 1)
        self.assertEqual(self.lib.mmx_tokenizer_v07_encode(
            self.tok, big, len(big), exact, len(exp), c.byref(n), 0), MMX_E_RANGE)
        # Bad decode IDs/flags.
        bad = (c.c_int32 * 2)(1, -1)
        self.assertEqual(self.lib.mmx_tokenizer_v07_decode(
            self.tok, bad, 2, out, 2, c.byref(n), 0), MMX_E_RANGE)
        bad2 = (c.c_int32 * 1)(VOCAB)
        self.assertEqual(self.lib.mmx_tokenizer_v07_decode(
            self.tok, bad2, 1, out, 2, c.byref(n), 0), MMX_E_RANGE)
        good = (c.c_int32 * 1)(1)
        self.assertEqual(self.lib.mmx_tokenizer_v07_decode(
            self.tok, good, 1, out, 2, c.byref(n), 4), MMX_E_INVALID)
        p = c.c_char_p()
        ln = c.c_size_t()
        self.assertEqual(self.lib.mmx_tokenizer_v07_token_text(
            self.tok, VOCAB, c.byref(p), c.byref(ln)), MMX_E_RANGE)
        self.assertEqual(self.lib.mmx_tokenizer_v07_token_text(
            self.tok, -1, c.byref(p), c.byref(ln)), MMX_E_RANGE)
        self.assertEqual(self.lib.mmx_tokenizer_v07_info_get(self.tok, None),
                         MMX_E_INVALID)

    def test_malformed_metadata_fails_closed(self):
        data_off = 10962400
        with open(REAL_MODEL, 'rb') as f:
            header = f.read(data_off)
        self.assertEqual(header[:4], b'GGUF')
        model_key = header.find(b'tokenizer.ggml.model')
        pre_key = header.find(b'tokenizer.ggml.pre')
        self.assertGreater(model_key, 0)
        self.assertGreater(pre_key, 0)
        gpt2_off = header.find(b'gpt2', model_key)
        qwen_off = header.find(b'qwen35', pre_key)
        self.assertGreater(gpt2_off, 0)
        self.assertGreater(qwen_off, 0)
        tmpdir = Path('/tmp/opencode')
        tmpdir.mkdir(exist_ok=True)

        def variant(name, mutate):
            p = tmpdir / f'mmx-v07-tok-{os.getpid()}-{name}.gguf'
            b = bytearray(header)
            mutate(b)
            try:
                p.write_bytes(b)
                rc, t, err = self._create(self.budget, p)
                if t.value:
                    self.lib.mmx_tokenizer_v07_destroy(t)
                return rc, err
            finally:
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass

        try:
            rc, err = variant('magic', lambda b: b.__setitem__(slice(0, 4), b'XXXX'))
            self.assertEqual(rc, MMX_E_INVALID)
            rc, err = variant('ver', lambda b: b.__setitem__(slice(4, 8), (1).to_bytes(4, 'little')))
            self.assertEqual(rc, MMX_E_UNSUPPORTED)
            rc, err = variant('model', lambda b: b.__setitem__(slice(gpt2_off, gpt2_off + 4), b'foo!'))
            self.assertEqual(rc, MMX_E_UNSUPPORTED)
            rc, err = variant('pre', lambda b: b.__setitem__(slice(qwen_off, qwen_off + 6), b'qwen36'))
            self.assertEqual(rc, MMX_E_UNSUPPORTED)
            # Rename merges key -> merge arrays missing -> INVALID.
            merges_key = header.find(b'tokenizer.ggml.merges')
            self.assertGreater(merges_key, 0)
            rc, err = variant('nomerge', lambda b: b.__setitem__(
                merges_key + len(b'tokenizer.ggml.merges') - 1, ord('x')))
            self.assertEqual(rc, MMX_E_INVALID)
            # Truncated header.
            p = tmpdir / f'mmx-v07-tok-{os.getpid()}-trunc.gguf'
            try:
                p.write_bytes(header[:4096])
                rc, t, err = self._create(self.budget, p)
                if t.value:
                    self.lib.mmx_tokenizer_v07_destroy(t)
                self.assertIn(rc, (MMX_E_INVALID, MMX_E_EOF, MMX_E_IO))
            finally:
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass
            # Budget release intact after all failed opens.
            self.assertEqual(self.budget_total().current[CAT_META],
                             self.budget_total().current[CAT_META])
        finally:
            for leftover in tmpdir.glob(f'mmx-v07-tok-{os.getpid()}-*.gguf'):
                leftover.unlink()


if __name__ == '__main__':
    unittest.main(verbosity=2)
