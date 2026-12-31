#!/usr/bin/env python3
"""MicroMaxxer v0.6 Stage 2 model-open tests: real GGUF metadata/plan via
mmx_model_v06_open + info_get, budget metadata hold/release, invalid params,
pre-cancel, and fail-closed validation of malformed synthetic GGUFs."""
import ctypes as c
import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v06_common import (  # noqa: E402
    MMX_E_BUDGET, MMX_E_CANCELLED, MMX_E_INVALID, MMX_E_IO, MMX_E_UNSUPPORTED,
    MMX_OK, ModelParams, REAL_MODEL, V06Harness, parse_paths,
)
from mmx_gguf import GGUF  # noqa: E402


def scan_header(blob):
    """Locate metadata value offsets and tensor descriptor field offsets."""
    pos = 0

    def rd(fmt):
        nonlocal pos
        v = struct.unpack_from('<' + fmt, blob, pos)[0]
        pos += struct.calcsize('<' + fmt)
        return v

    def rstr():
        nonlocal pos
        n = rd('Q')
        s = blob[pos:pos + n]
        pos += n
        return bytes(s)

    assert blob[:4] == b'GGUF'
    pos = 4
    version = rd('I')
    nt = rd('Q')
    nm = rd('Q')
    meta = {}
    for _ in range(nm):
        key = rstr().decode()
        typ_off = pos
        t = rd('I')
        val_off = pos
        count_off = None
        if t == 8:
            rstr()
        elif t == 9:
            count_off = pos + 4
            sub = rd('I')
            cnt = rd('Q')
            for _ in range(cnt):
                if sub == 8:
                    rstr()
                else:
                    fmt = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i',
                           6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}[sub]
                    rd(fmt)
        else:
            fmt = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i',
                   6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}[t]
            rd(fmt)
        meta[key] = dict(type=t, val_off=val_off, count_off=count_off)
    tensors = {}
    for _ in range(nt):
        name = rstr().decode()
        nd = rd('I')
        dims_off = pos
        dims = [rd('Q') for _ in range(nd)]
        type_off = pos
        typ = rd('I')
        off_off = pos
        off = rd('Q')
        tensors[name] = dict(dims_off=dims_off, nd=nd, dims=dims,
                             type_off=type_off, off_off=off_off, offset=off)
    return dict(version=version, data_offset=pos, meta=meta, tensors=tensors)


PATHS = parse_paths()

class ModelV06Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = V06Harness(*PATHS)
        cls.real_size = REAL_MODEL.stat().st_size
        with GGUF(REAL_MODEL) as g:
            cls.data_offset = g.data_offset
            cls.metadata = dict(g.metadata)
        with open(REAL_MODEL, 'rb') as f:
            cls.header = f.read(cls.data_offset)
        cls.scan = scan_header(cls.header)
        cls.tmpdir = Path(tempfile.mkdtemp(prefix='mmx-v06-model-',
                                           dir='/tmp/opencode'))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def _variant(self, name, patches, size_delta=0):
        data = bytearray(self.header)
        for off, raw in patches:
            data[off:off + len(raw)] = raw
        path = self.tmpdir / f'{name}.gguf'
        with open(path, 'wb') as f:
            f.write(data)
        os.truncate(path, self.real_size + size_delta)
        return path

    def _expect_open_failure(self, path, want_rc, capacity=128):
        budget = self.h.budget()
        try:
            rc, m, err = self.h.open_model(budget, path=path,
                                           capacity=capacity)
            self.assertEqual(rc, want_rc, f'{path.name}: got {rc} err={err}')
            self.assertEqual(err, want_rc)
            self.assertFalse(m.value)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)
            # Variants live on tmpfs; free the ~11 MB header copy now instead
            # of holding every case until class teardown.
            try:
                path.unlink()
            except FileNotFoundError:
                pass

    # ---- real model ---------------------------------------------------
    def test_open_real_gguf_info_and_budget_hold(self):
        budget = self.h.budget()
        try:
            rc, model, err = self.h.open_model(budget, capacity=77)
            self.assertEqual(rc, MMX_OK, err)
            self.assertEqual(err, MMX_OK)
            self.assertTrue(model.value)
            info = self.h.info(model)
            self.assertEqual(info.block_count, 24)
            self.assertEqual(info.recurrent_count, 18)
            self.assertEqual(info.attention_count, 6)
            self.assertEqual(info.vocab_size, 248320)
            self.assertEqual(info.embedding_length, 2048)
            self.assertEqual(info.feed_forward_length, 6144)
            self.assertEqual(info.context_capacity, 77)
            self.assertEqual(info.weight_file_bytes, self.real_size)
            self.assertEqual(info.tensor_storage_bytes, 1193884928)
            self.assertEqual(info.tensor_count, 320)
            self.assertEqual(info.tied_lm_head, 1)
            self.assertEqual(info.has_tokenizer, 1)
            self.assertEqual(self.h.budget_stats(budget).total_current, 65536)
            self.h.close_model(model)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
            self.assertEqual(
                self.h.lib.mmx_model_v06_info_get(None, c.byref(info)),
                MMX_E_INVALID)
            self.h.lib.mmx_model_v06_close(None)
        finally:
            self.h.budget_destroy(budget)

    def test_open_defaults_and_metadata(self):
        for cap in (1, 128, 4096):
            with self.subTest(cap=cap):
                budget = self.h.budget()
                try:
                    rc, model, err = self.h.open_model(
                        budget, capacity=cap, workers=0, buffers=0, tile=0)
                    self.assertEqual(rc, MMX_OK, err)
                    info = self.h.info(model)
                    self.assertEqual(info.context_capacity, cap)
                    self.h.close_model(model)
                    self.assertEqual(self.h.budget_stats(budget).total_current, 0)
                finally:
                    self.h.budget_destroy(budget)

    def test_invalid_params(self):
        budget = self.h.budget()
        try:
            good = dict(path=REAL_MODEL, capacity=64, workers=2, buffers=2,
                        tile=0, cancel=None)
            cases = [
                ('empty_path', dict(good, path=''), MMX_E_INVALID),
                ('cap0', dict(good, capacity=0), MMX_E_INVALID),
                ('cap4097', dict(good, capacity=4097), MMX_E_INVALID),
                ('workers3', dict(good, workers=3), MMX_E_INVALID),
                ('buffers3', dict(good, buffers=3), MMX_E_INVALID),
                ('missing', dict(good, path=self.tmpdir / 'nope.gguf'),
                 MMX_E_IO),
            ]
            for label, kw, want in cases:
                with self.subTest(case=label):
                    rc, m, err = self.h.open_model(budget, **kw)
                    self.assertEqual(rc, want, label)
                    self.assertEqual(err, want)
                    self.assertFalse(m.value)
            rc = self.h.lib.mmx_model_v06_open(None, budget, None, None)
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)

    def test_unaligned_and_precancelled_cancel_flags(self):
        budget = self.h.budget()
        try:
            # Unaligned cancel pointer rejected.
            arr = (c.c_int32 * 2)(0, 0)
            unaligned = c.cast(c.byref(arr, 1), c.POINTER(c.c_int32))
            rc, m, err = self.h.open_model(budget, cancel=unaligned, capacity=64)
            self.assertEqual(rc, MMX_E_INVALID)
            self.assertFalse(m.value)
            # Pre-cancelled open returns MMX_E_CANCELLED and releases hold.
            flag = c.c_int32(1)
            rc, m, err = self.h.open_model(budget, cancel=c.pointer(flag),
                                           capacity=64)
            self.assertEqual(rc, MMX_E_CANCELLED)
            self.assertEqual(err, MMX_E_CANCELLED)
            self.assertFalse(m.value)
            self.assertEqual(self.h.budget_stats(budget).total_current, 0)
        finally:
            self.h.budget_destroy(budget)

    def test_budget_rejection_releases_hold(self):
        tiny = self.h.budget(total=1024, limits=[128] * 9)
        try:
            rc, m, err = self.h.open_model(tiny, capacity=64)
            self.assertEqual(rc, MMX_E_BUDGET)
            self.assertEqual(err, MMX_E_BUDGET)
            self.assertFalse(m.value)
            self.assertEqual(self.h.budget_stats(tiny).total_current, 0)
            self.assertGreater(
                self.h.budget_stats(tiny).rejected_reservations, 0)
        finally:
            self.h.budget_destroy(tiny)

    # ---- fail-closed synthetic GGUFs -----------------------------------
    def test_fail_closed_magic_version_and_counts(self):
        s = self.scan
        self._expect_open_failure(
            self._variant('magic', [(0, b'GGUX')]), MMX_E_INVALID)
        self._expect_open_failure(
            self._variant('version4', [(4, struct.pack('<I', 4))]),
            MMX_E_UNSUPPORTED)
        self._expect_open_failure(
            self._variant('version1', [(4, struct.pack('<I', 1))]),
            MMX_E_UNSUPPORTED)
        self._expect_open_failure(
            self._variant('tensor_count', [(8, struct.pack('<Q', 319))]),
            MMX_E_INVALID)
        self._expect_open_failure(
            self._variant('meta_count', [(16, struct.pack('<Q', 52))]),
            MMX_E_INVALID)
        self._expect_open_failure(
            self._variant('truncated', [], size_delta=-1), MMX_E_INVALID)
        self._expect_open_failure(
            self._variant('shorter_header', [(0, b'GGUF')], size_delta=-64),
            MMX_E_INVALID)
        self.assertGreater(s['data_offset'], 0)

    def test_fail_closed_metadata_constants(self):
        m = self.scan['meta']
        # String values start with a u64 length prefix; patch the bytes.
        arch_off = m['general.architecture']['val_off'] + 8
        blk_off = m['qwen35.block_count']['val_off']
        heads_off = m['qwen35.attention.head_count']['val_off']
        sec_off = m['qwen35.rope.dimension_sections']['val_off']
        tok_model_off = m['tokenizer.ggml.model']['val_off'] + 8
        tok_tokens_count_off = m['tokenizer.ggml.tokens']['count_off']
        merges_off = m['tokenizer.ggml.merges']['count_off']
        self._expect_open_failure(
            self._variant('arch', [(arch_off, b'qwen36')]),
            MMX_E_UNSUPPORTED)
        self._expect_open_failure(
            self._variant('block_count', [(blk_off, struct.pack('<Q', 25))]),
            MMX_E_INVALID)
        self._expect_open_failure(
            self._variant('heads', [(heads_off, struct.pack('<Q', 4))]),
            MMX_E_INVALID)
        # rope sections are int32 [11,11,10,0]: change second to 12.
        self._expect_open_failure(
            self._variant('sections', [(sec_off + 4, struct.pack('<i', 12))]),
            MMX_E_INVALID)
        self._expect_open_failure(
            self._variant('tok_model', [(tok_model_off, b'gpt3')]),
            MMX_E_INVALID)
        self._expect_open_failure(
            self._variant('tok_count',
                          [(tok_tokens_count_off, struct.pack('<Q', 248319))]),
            MMX_E_INVALID)
        self._expect_open_failure(
            self._variant('merges_count',
                          [(merges_off, struct.pack('<Q', 247586))]),
            MMX_E_INVALID)

    def test_fail_closed_tensor_table(self):
        t = self.scan['tensors']
        tok = t['token_embd.weight']
        down0 = t['blk.0.ffn_down.weight']
        norm = t['output_norm.weight']
        # Unsupported stored tensor type (15 = Q8_K).
        self._expect_open_failure(
            self._variant('tok_type', [(tok['type_off'],
                                        struct.pack('<I', 15))]),
            MMX_E_UNSUPPORTED)
        # Wrong dim for embedding rows.
        self._expect_open_failure(
            self._variant('tok_rows', [(tok['dims_off'] + 8,
                                        struct.pack('<Q', 248319))]),
            MMX_E_INVALID)
        # Misaligned tensor data offset.
        self._expect_open_failure(
            self._variant('misaligned', [(norm['off_off'],
                                          struct.pack('<Q', 1))]),
            MMX_E_INVALID)
        # Non-contiguous / overlapping layout: shift token_embd offset by 32.
        self._expect_open_failure(
            self._variant('overlap', [(tok['off_off'],
                                       struct.pack('<Q', tok['offset'] + 32))]),
            MMX_E_INVALID)
        # Swap block 0 ffn_down Q4_1 -> Q4_0 (wrong per-block format).
        self._expect_open_failure(
            self._variant('ffn0_type', [(down0['type_off'],
                                         struct.pack('<I', 2))]),
            MMX_E_INVALID)
        # Rename a required tensor to break exact name set.
        # "output_norm.weight" first char at start of tensor descriptor is
        # right before dims; locate by searching unique name in header.
        name_pos = self.header.find(b'output_norm.weight')
        self.assertGreater(name_pos, 0)
        self._expect_open_failure(
            self._variant('rename', [(name_pos, b'x')]), MMX_E_INVALID)


if __name__ == '__main__':
    unittest.main(verbosity=2)
