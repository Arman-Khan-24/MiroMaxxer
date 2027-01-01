#!/usr/bin/env python3
"""MicroMaxxer v0.9 Stage 2A cold-block INT8 storage tests: portable format,
in-memory INT8 byte-exact readback, transaction visibility/rollback/commit,
deterministic I/O faults/short I/O/EINTR/cancel, corruption/truncation,
exclusive writer lock, MemoryBudget accounting and bounded scratch."""
import ctypes as c
import os
import random
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v09_common import (  # noqa: E402
    ColdStoreHarness, Int8Dump, IO_FAULT_MODE_EINTR, IO_FAULT_MODE_ERROR,
    IO_FAULT_MODE_SHORT, IO_FAULT_MODE_SHORT_SET_CANCEL,
    IO_FAULT_MODE_SHORT_THEN_ERROR, IO_FAULT_OP_PREAD, IO_FAULT_OP_PWRITE,
    MMX_E_BUDGET, MMX_E_BUSY, MMX_E_CANCELLED, MMX_E_INVALID, MMX_E_IO,
    MMX_E_RANGE, MMX_E_STATE, MMX_E_UNSUPPORTED, MMX_OK,
    STORE_AUX_BYTES, STORE_CODES_BYTES_PER_TOKEN, STORE_DESCRIPTOR_BYTES,
    STORE_FORMAT_VERSION, STORE_HEADER_BYTES, STORE_LAYERS,
    STORE_MARKER_HEADER_BYTES, STORE_PAYLOAD_BYTES_PER_TOKEN,
    STORE_RECORD_HEADER_BYTES, STORE_SCALES_BYTES_PER_TOKEN, STORE_WIDTH,
    crc64, crc64_final, crc64_update, CRC_INIT, ctypes_bytes, get_u32,
    get_u64, make_block_codearrays, put_u32, put_u64,
    recompute_superblock_crc,
)

DEFAULT_LIB = ROOT / 'build-v06' / 'libmmx-tensor.so'
DEFAULT_DUMP = ROOT / 'build-v06' / 'libmmx-int8-dump-v09.so'
LIB_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_LIB
DUMP_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_DUMP
if len(sys.argv) > 1:
    del sys.argv[1:3]


def align64(x):
    return (x + 63) & ~63


def expected_scratch(block_tokens):
    return (align64(STORE_RECORD_HEADER_BYTES +
                    block_tokens * STORE_PAYLOAD_BYTES_PER_TOKEN) +
            align64(STORE_AUX_BYTES))


def block_bytes(block):
    kc, vc, ks, vs = block
    return (ctypes_bytes(kc), ctypes_bytes(vc), ctypes_bytes(ks),
            ctypes_bytes(vs))


def assert_block_equal(tc, read_result, block, label=''):
    rc_, kc, vc, ks, vs = read_result
    tc.assertEqual(rc_, MMX_OK, f'{label} read rc={rc_}')
    ekc, evc, eks, evs = block_bytes(block)
    tc.assertEqual(kc, ekc, f'{label} k codes byte mismatch')
    tc.assertEqual(vc, evc, f'{label} v codes byte mismatch')
    tc.assertEqual(ks, eks, f'{label} k scales byte mismatch')
    tc.assertEqual(vs, evs, f'{label} v scales byte mismatch')


class ColdStoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = ColdStoreHarness(LIB_PATH)
        cls.dump = Int8Dump(DUMP_PATH)

    def setUp(self):
        self.td = tempfile.TemporaryDirectory(prefix='mmx-cold-')
        self.dir = Path(self.td.name)
        self.budget = self.h.budget()

    def tearDown(self):
        self.h.fault_set(None)
        try:
            st = self.h.stats(self.budget)
            self.assertEqual(st.total_current, 0,
                             f'budget leak {st.total_current}')
        finally:
            self.h.L.mmx_budget_destroy(self.budget)
            self.td.cleanup()

    def _commit_blocks(self, store, blocks):
        self.assertEqual(self.h.begin(store), MMX_OK)
        for layer, start, count, b in blocks:
            rc = self.h.append(store, layer, start, count, *b)
            self.assertEqual(rc, MMX_OK,
                             f'append layer={layer} start={start} rc={rc}')
        self.assertEqual(self.h.commit(store), MMX_OK)

    # ------------------------------------------------------------------
    def test_create_open_int8_byte_exact_and_budget(self):
        h = self.h
        rng = random.Random(9091)
        n_tokens, cap = 48, 48
        k_layers, v_layers = [], []
        for _ in range(STORE_LAYERS):
            kl = [rng.gauss(0.0, 1.0) for _ in range(n_tokens * STORE_WIDTH)]
            vl = [rng.gauss(0.0, 1.0) for _ in range(n_tokens * STORE_WIDTH)]
            k_layers.append(kl)
            v_layers.append(vl)
        rc, cache, _ = h.kv_create_int8(self.budget, cap)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(h.kv_append(cache, 0, k_layers, v_layers), MMX_OK)
        cache_stats = h.stats(self.budget)

        path = self.dir / 'int8.mmxcold'
        rc, store, _ = h.create(self.budget, path, block_tokens=16,
                                max_blocks=128)
        self.assertEqual(rc, MMX_OK)
        info0 = h.inspect(store)
        self.assertEqual(info0.scratch_bytes, expected_scratch(16))
        self.assertEqual(info0.format_version, STORE_FORMAT_VERSION)
        self.assertEqual(info0.block_tokens, 16)
        self.assertEqual((info0.layers, info0.heads, info0.head_dim,
                          info0.width), (6, 2, 256, 512))
        st = h.stats(self.budget)
        self.assertEqual(st.current[2] - cache_stats.current[2],
                         info0.scratch_bytes)
        self.assertEqual(st.current[3] - cache_stats.current[3],
                         info0.metadata_bytes)

        # Dump actual resident INT8 backend blocks and append them layer-major.
        blocks = {}
        for layer in range(STORE_LAYERS):
            for blk in range(3):
                start = blk * 16
                drc, kc, vc, ks, vs = self.dump.dump(cache, layer, start, 16)
                self.assertEqual(drc, 0)
                blocks[(layer, start, 16)] = (kc, vc, ks, vs)
        self.assertEqual(h.begin(store), MMX_OK)
        for layer in range(STORE_LAYERS):
            for blk in range(3):
                start = blk * 16
                b = blocks[(layer, start, 16)]
                self.assertEqual(
                    h.append(store, layer, start, 16, *b), MMX_OK)
        # Pending blocks are not visible through normal reads.
        self.assertEqual(h.read(store, 0, 0, 16)[0], MMX_E_STATE)
        mid = h.inspect(store)
        self.assertEqual((mid.pending_blocks, mid.committed_blocks,
                          mid.tx_active), (18, 0, 1))
        self.assertEqual(h.commit(store), MMX_OK)
        info1 = h.inspect(store)
        self.assertEqual(info1.committed_blocks, 18)
        self.assertEqual(info1.pending_blocks, 0)
        self.assertEqual(info1.generation, 1)
        self.assertEqual(info1.committed_token_end, 48)
        self.assertGreater(info1.bytes_written, 0)
        self.assertEqual(info1.file_bytes, os.stat(path).st_size)

        # Byte-for-byte comparison with the actual in-memory INT8 backend.
        for (layer, start, count), b in blocks.items():
            assert_block_equal(self, h.read(store, layer, start, count), b,
                               f'live layer={layer} start={start}')

        # Invalid args / identity / uncommitted probes.
        self.assertEqual(h.read(store, 6, 0, 16)[0], MMX_E_INVALID)
        self.assertEqual(h.read(store, 0, 0, 8)[0], MMX_E_STATE)
        self.assertEqual(h.read(store, 0, 48, 16)[0], MMX_E_STATE)
        self.assertEqual(h.read(store, 0, 0, 0)[0], MMX_E_RANGE)

        # Reopen reconstructs committed state and reads identically.
        self.assertEqual(h.close(store), MMX_OK)
        st2 = h.stats(self.budget)
        self.assertEqual(st2.total_current, cache_stats.total_current)
        rc, store2, _ = h.open(self.budget, path, max_blocks=128)
        self.assertEqual(rc, MMX_OK)
        info2 = h.inspect(store2)
        self.assertEqual(info2.committed_blocks, 18)
        self.assertEqual(info2.generation, 1)
        self.assertEqual(info2.committed_token_end, 48)
        self.assertEqual(info2.scratch_bytes, info0.scratch_bytes)
        self.assertEqual(info2.metadata_bytes, info0.metadata_bytes)
        self.assertEqual(info2.file_bytes, info1.file_bytes)
        for (layer, start, count), b in blocks.items():
            assert_block_equal(self, h.read(store2, layer, start, count), b,
                               f'reopen layer={layer} start={start}')
        self.assertEqual(h.close(store2), MMX_OK)
        h.L.mmx_kv_cache_destroy(cache)
        self.assertEqual(h.stats(self.budget).total_current, 0)

    # ------------------------------------------------------------------
    def test_file_format_fields_layout_and_marker(self):
        h = self.h
        path = self.dir / 'format.mmxcold'
        rc, store, _ = h.create(self.budget, path, block_tokens=16,
                                max_blocks=32)
        self.assertEqual(rc, MMX_OK)
        blocks = []
        for layer in range(2):
            for blk in range(2):
                start = blk * 16
                blocks.append((layer, start, 16,
                               make_block_codearrays(16, 3, layer, start)))
        self._commit_blocks(store, blocks)
        self.assertEqual(h.close(store), MMX_OK)
        data = bytearray(path.read_bytes())
        self.assertEqual(len(data), os.stat(path).st_size)

        # Superblock explicit fields.
        sb = bytes(data[:STORE_HEADER_BYTES])
        self.assertEqual(sb[:8], b'MMXCOLD1')
        self.assertEqual(get_u32(sb, 8), STORE_FORMAT_VERSION)
        self.assertEqual(get_u32(sb, 12), STORE_HEADER_BYTES)
        self.assertEqual(get_u32(sb, 16), 1)   # backend INT8
        self.assertEqual(get_u32(sb, 20), 1)   # per-head symmetric INT8
        self.assertEqual(get_u32(sb, 24), 6)
        self.assertEqual(get_u32(sb, 28), 2)
        self.assertEqual(get_u32(sb, 32), 256)
        self.assertEqual(get_u32(sb, 36), 512)
        self.assertEqual(get_u32(sb, 40), 16)
        self.assertEqual(get_u32(sb, 44), 4)   # scales per token
        self.assertEqual(get_u32(sb, 48), 1)   # f32 little-endian
        self.assertEqual(get_u32(sb, 52), 0)
        self.assertEqual(get_u64(sb, 56), 0)
        self.assertEqual(get_u64(sb, 64),
                         get_u64(recompute_superblock_crc(sb), 64))

        # Walk contiguous data records, verify every explicit field/checksum.
        pos = STORE_HEADER_BYTES
        parsed = []
        for idx, (layer, start, count, b) in enumerate(blocks):
            self.assertEqual(data[pos:pos + 8], b'MMXREC01')
            hdr = bytes(data[pos:pos + STORE_RECORD_HEADER_BYTES])
            hdrsize = get_u32(hdr, 8)
            self.assertEqual(hdrsize, STORE_RECORD_HEADER_BYTES)
            self.assertEqual(get_u32(hdr, 12), STORE_FORMAT_VERSION)
            self.assertEqual(get_u32(hdr, 16), 1)
            self.assertEqual(get_u32(hdr, 20), layer)
            self.assertEqual(get_u32(hdr, 24), 1)
            self.assertEqual(get_u32(hdr, 28), 1)
            self.assertEqual(get_u64(hdr, 32), start)
            self.assertEqual(get_u64(hdr, 40), count)
            self.assertEqual(get_u32(hdr, 48), 512)
            self.assertEqual(get_u32(hdr, 52), 512)
            self.assertEqual(get_u32(hdr, 56), 2)
            self.assertEqual(get_u32(hdr, 60), 256)
            self.assertEqual(get_u32(hdr, 64), 4)
            self.assertEqual(get_u32(hdr, 68), 1)
            kbytes = count * 512
            sbytes = count * 2 * 4
            self.assertEqual(get_u64(hdr, 72), kbytes)
            self.assertEqual(get_u64(hdr, 80), kbytes)
            self.assertEqual(get_u64(hdr, 88), sbytes)
            self.assertEqual(get_u64(hdr, 96), sbytes)
            payload = count * STORE_PAYLOAD_BYTES_PER_TOKEN
            self.assertEqual(get_u64(hdr, 104), payload)
            self.assertEqual(get_u64(hdr, 112), idx + 1)
            rec_len = STORE_RECORD_HEADER_BYTES + payload
            self.assertEqual(get_u64(hdr, 120), rec_len)
            self.assertEqual(get_u64(hdr, 136), 0)
            payload_bytes = bytes(data[pos + hdrsize:pos + rec_len])
            zero_hdr = bytearray(hdr)
            put_u64(zero_hdr, 128, 0)
            checksum = crc64_final(crc64_update(
                crc64_update(CRC_INIT, bytes(zero_hdr)), payload_bytes))
            self.assertEqual(get_u64(hdr, 128), checksum)
            self.assertEqual(len(payload_bytes), payload)
            kc, vc, ks, vs = block_bytes(b)
            self.assertEqual(payload_bytes[:kbytes], kc)
            self.assertEqual(payload_bytes[kbytes:2 * kbytes], vc)
            self.assertEqual(payload_bytes[2 * kbytes:2 * kbytes + sbytes], ks)
            self.assertEqual(payload_bytes[2 * kbytes + sbytes:], vs)
            parsed.append((pos, rec_len, get_u64(hdr, 112), payload,
                           checksum, layer, start, count))
            pos += rec_len

        # Marker at end with full descriptor snapshot + CRC-64.
        marker_off = pos
        self.assertEqual(data[marker_off:marker_off + 8], b'MMXCMT01')
        mh = bytes(data[marker_off:marker_off + STORE_MARKER_HEADER_BYTES])
        self.assertEqual(get_u32(mh, 8), STORE_MARKER_HEADER_BYTES)
        self.assertEqual(get_u32(mh, 12), STORE_FORMAT_VERSION)
        self.assertEqual(get_u64(mh, 16), 1)  # generation
        self.assertEqual(get_u64(mh, 24), 32)
        self.assertEqual(get_u32(mh, 32), len(blocks))
        self.assertEqual(get_u32(mh, 36), STORE_DESCRIPTOR_BYTES)
        self.assertEqual(get_u64(mh, 40), len(blocks) * STORE_DESCRIPTOR_BYTES)
        self.assertEqual(get_u64(mh, 48), 0)
        desc_bytes = bytes(data[marker_off + STORE_MARKER_HEADER_BYTES:])
        self.assertEqual(len(desc_bytes), len(blocks) * STORE_DESCRIPTOR_BYTES)
        mzero = bytearray(mh)
        put_u64(mzero, 56, 0)
        msum = crc64_final(crc64_update(crc64_update(
            CRC_INIT, bytes(mzero)), desc_bytes))
        self.assertEqual(get_u64(mh, 56), msum)
        self.assertEqual(marker_off + STORE_MARKER_HEADER_BYTES +
                         len(desc_bytes), len(data))
        for i, (rec_off, rec_len, rid, payload, checksum, layer, start,
                count) in enumerate(parsed):
            d = desc_bytes[i * STORE_DESCRIPTOR_BYTES:
                           (i + 1) * STORE_DESCRIPTOR_BYTES]
            self.assertEqual(get_u64(d, 0), rec_off)
            self.assertEqual(get_u64(d, 8), rec_len)
            self.assertEqual(get_u64(d, 16), rid)
            self.assertEqual(get_u64(d, 24), payload)
            self.assertEqual(get_u64(d, 32), checksum)
            self.assertEqual(get_u64(d, 40), start)
            self.assertEqual(get_u32(d, 48), count)
            self.assertEqual(get_u32(d, 52), layer)
            self.assertEqual(get_u64(d, 56), 0)
        # Records are contiguous and layed out layer-major for the fixture.
        self.assertEqual([p[5] for p in parsed], [0, 0, 1, 1])

        # Open original works; then corruption/truncation variants.
        rc, s2, _ = h.open(self.budget, path, max_blocks=32)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(h.close(s2), MMX_OK)

        def variant(name, buf):
            p = self.dir / name
            p.write_bytes(bytes(buf))
            return p

        def expect_open(name, buf, want):
            buf = bytearray(buf)
            if callable(buf):
                buf = buf(data)
            rc_, s_, _ = h.open(self.budget, variant(name, buf),
                                max_blocks=32)
            self.assertEqual(rc_, want, f'{name} open rc={rc_} want={want}')
            if rc_ == MMX_OK:
                self.assertEqual(h.close(s_), MMX_OK)

        # invalid magic
        expect_open('bad_magic', data[:1] + b'X' + data[2:], MMX_E_INVALID)
        # unsupported version (version checked before checksum)
        v = bytearray(data)
        put_u32(v, 8, 2)
        expect_open('bad_version', v, MMX_E_UNSUPPORTED)
        # corrupt superblock checksum (flip padding byte)
        v = bytearray(data)
        v[100] ^= 0x5A
        expect_open('bad_sb_crc', v, MMX_E_INVALID)
        # wrong dimensions with valid recomputed superblock checksum
        v = bytearray(data)
        put_u32(v, 36, 256)
        v[:STORE_HEADER_BYTES] = recompute_superblock_crc(v[:STORE_HEADER_BYTES])
        expect_open('bad_width', v, MMX_E_INVALID)
        v = bytearray(data)
        put_u32(v, 32, 128)
        v[:STORE_HEADER_BYTES] = recompute_superblock_crc(v[:STORE_HEADER_BYTES])
        expect_open('bad_head_dim', v, MMX_E_INVALID)
        # truncated below superblock size
        expect_open('trunc_short', data[:100], MMX_E_INVALID)
        # corrupt marker checksum (marker fits file -> hard corruption)
        v = bytearray(data)
        v[marker_off + 56] ^= 0x01
        expect_open('bad_marker_crc', v, MMX_E_INVALID)
        # corrupt marker descriptor byte
        v = bytearray(data)
        v[marker_off + STORE_MARKER_HEADER_BYTES + 5] ^= 0x01
        expect_open('bad_marker_desc', v, MMX_E_INVALID)
        # invalid layer in marker descriptor (with valid marker checksum)
        v = bytearray(data)
        desc = bytearray(v[marker_off + 64:marker_off + 128])
        put_u32(desc, 52, 99)
        v[marker_off + 64:marker_off + 128] = desc
        v[marker_off + 64:] = desc + v[marker_off + 128:]
        mzero = bytearray(v[marker_off:marker_off + 64])
        put_u64(mzero, 56, 0)
        msum2 = crc64_final(crc64_update(crc64_update(
            CRC_INIT, bytes(mzero)),
            bytes(v[marker_off + 64:])))
        put_u64(v, marker_off + 56, msum2)
        expect_open('bad_desc_layer', v, MMX_E_INVALID)

        # Corrupt payload byte: open succeeds, committed read detects checksum.
        p = variant('bad_payload', data)
        v = bytearray(data)
        v[STORE_HEADER_BYTES + STORE_RECORD_HEADER_BYTES + 10] ^= 0x01
        p.write_bytes(bytes(v))
        rc, s3, _ = h.open(self.budget, p, max_blocks=32)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(h.read(s3, 0, 0, 16)[0], MMX_E_INVALID)
        # Other committed blocks remain readable and descriptors intact.
        self.assertEqual(h.read(s3, 0, 16, 16)[0], MMX_OK)
        self.assertEqual(h.close(s3), MMX_OK)

        # Wrong record dimensions with recomputed record + descriptor + marker
        # checksums: open validates marker, read rejects header dimensions.
        v = bytearray(data)
        rec_off = parsed[0][0]
        put_u32(v, rec_off + 48, 256)  # k_dim wrong
        rec_len = parsed[0][1]
        hdr0 = bytearray(v[rec_off:rec_off + STORE_RECORD_HEADER_BYTES])
        put_u64(hdr0, 128, 0)
        payload0 = bytes(v[rec_off + STORE_RECORD_HEADER_BYTES:rec_off + rec_len])
        crc0 = crc64_final(crc64_update(
            crc64_update(CRC_INIT, bytes(hdr0)), payload0))
        put_u64(v, rec_off + 128, crc0)
        put_u64(v, marker_off + STORE_MARKER_HEADER_BYTES + 32, crc0)
        mzero = bytearray(v[marker_off:marker_off + 64])
        put_u64(mzero, 56, 0)
        descs = bytes(v[marker_off + 64:])
        msum3 = crc64_final(crc64_update(
            crc64_update(CRC_INIT, bytes(mzero)), descs))
        put_u64(v, marker_off + 56, msum3)
        p = variant('bad_rec_dims', v)
        rc, s4, _ = h.open(self.budget, p, max_blocks=32)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(h.read(s4, 0, 0, 16)[0], MMX_E_INVALID)
        self.assertEqual(h.read(s4, 0, 16, 16)[0], MMX_OK)
        self.assertEqual(h.close(s4), MMX_OK)

        # External truncation after open: read detects EOF/truncation.
        p = variant('ext_trunc', data)
        rc, s5, _ = h.open(self.budget, p, max_blocks=32)
        self.assertEqual(rc, MMX_OK)
        os.truncate(p, STORE_HEADER_BYTES + 50)
        rc_read = h.read(s5, 0, 0, 16)[0]
        self.assertNotEqual(rc_read, MMX_OK)
        self.assertEqual(rc_read, MMX_E_IO)
        self.assertEqual(h.close(s5), MMX_OK)

    # ------------------------------------------------------------------
    def test_transaction_visibility_rollback_commit_reopen_unreachable(self):
        h = self.h
        path = self.dir / 'tx.mmxcold'
        rc, store, _ = h.create(self.budget, path, block_tokens=8,
                                max_blocks=64)
        self.assertEqual(rc, MMX_OK)
        b00 = (0, 0, 8, make_block_codearrays(8, 11, 0, 0))
        b10 = (1, 0, 8, make_block_codearrays(8, 11, 1, 0))
        self._commit_blocks(store, [b00, b10])
        info1 = h.inspect(store)
        bs0 = h.stats(self.budget)
        budget0 = (list(bs0.current), list(bs0.peak), bs0.total_current,
                   bs0.total_peak, bs0.rejected_reservations)
        file_after_commit1 = info1.file_bytes

        # Tentative writes are invisible; rollback drops descriptors and
        # leaves committed data and file bytes untouched (no truncation).
        self.assertEqual(h.begin(store), MMX_OK)
        b01 = (0, 8, 8, make_block_codearrays(8, 12, 0, 8))
        b11 = (1, 8, 8, make_block_codearrays(8, 12, 1, 8))
        for blk in (b01, b11):
            self.assertEqual(h.append(store, blk[0], blk[1], blk[2], *blk[3]), MMX_OK)
        self.assertEqual(h.read(store, 0, 8, 8)[0], MMX_E_STATE)
        self.assertEqual(h.read(store, 1, 8, 8)[0], MMX_E_STATE)
        assert_block_equal(self, h.read(store, 0, 0, 8), b00[3], 'committed')
        info_pending = h.inspect(store)
        self.assertEqual((info_pending.pending_blocks,
                          info_pending.committed_blocks,
                          info_pending.tx_active), (2, 2, 1))
        self.assertGreater(info_pending.file_bytes, file_after_commit1)
        self.assertEqual(h.rollback(store), MMX_OK)
        info_rb = h.inspect(store)
        self.assertEqual((info_rb.pending_blocks, info_rb.committed_blocks,
                          info_rb.tx_active, info_rb.generation),
                         (0, 2, 0, 1))
        self.assertEqual(info_rb.file_bytes, info_pending.file_bytes)
        self.assertEqual(h.rollback(store), MMX_E_STATE)
        self.assertEqual(h.commit(store), MMX_E_STATE)
        self.assertEqual(h.read(store, 0, 8, 8)[0], MMX_E_STATE)
        assert_block_equal(self, h.read(store, 0, 0, 8), b00[3], 'after rb')
        assert_block_equal(self, h.read(store, 1, 0, 8), b10[3], 'after rb')
        bs1 = h.stats(self.budget)
        self.assertEqual(
            (list(bs1.current), list(bs1.peak), bs1.total_current,
             bs1.total_peak, bs1.rejected_reservations), budget0)

        # Reopen with unreachable tentative records: committed state only.
        self.assertEqual(h.close(store), MMX_OK)
        rc, store2, _ = h.open(self.budget, path, max_blocks=64)
        self.assertEqual(rc, MMX_OK)
        info_o = h.inspect(store2)
        self.assertEqual((info_o.committed_blocks, info_o.generation,
                          info_o.pending_blocks, info_o.tx_active),
                         (2, 1, 0, 0))
        self.assertEqual(info_o.file_bytes, info_pending.file_bytes)
        assert_block_equal(self, h.read(store2, 0, 0, 8), b00[3], 'reopen')
        assert_block_equal(self, h.read(store2, 1, 0, 8), b10[3], 'reopen')
        self.assertEqual(h.read(store2, 0, 8, 8)[0], MMX_E_STATE)

        # Next transaction on reopened store commits new bytes cleanly and
        # produces the next generation; old unreachable bytes stay ignored.
        b01n = (0, 8, 8, make_block_codearrays(8, 13, 0, 8))
        b11n = (1, 8, 8, make_block_codearrays(8, 13, 1, 8))
        self._commit_blocks(store2, [b01n, b11n])
        info2 = h.inspect(store2)
        self.assertEqual((info2.committed_blocks, info2.generation,
                          info2.committed_token_end), (4, 2, 16))
        self.assertEqual(h.close(store2), MMX_OK)
        rc, store3, _ = h.open(self.budget, path, max_blocks=64)
        self.assertEqual(rc, MMX_OK)
        info3 = h.inspect(store3)
        self.assertEqual((info3.committed_blocks, info3.generation),
                         (4, 2))
        for blk in (b00, b10, b01n, b11n):
            assert_block_equal(self, h.read(store3, blk[0], blk[1], blk[2]),
                               blk[3], 'reopen gen2')
        self.assertEqual(h.read(store3, 0, 8, 8)[0], MMX_OK)
        self.assertEqual(h.close(store3), MMX_OK)

        # Commit marker write failure: committed state unchanged, pending
        # remains active, retry publishes cleanly, budget unchanged.
        path2 = self.dir / 'commitfail.mmxcold'
        rc, sf, _ = h.create(self.budget, path2, block_tokens=8,
                             max_blocks=64)
        self.assertEqual(rc, MMX_OK)
        self._commit_blocks(sf, [b00])
        self.assertEqual(h.begin(sf), MMX_OK)
        self.assertEqual(h.append(sf, b01[0], b01[1], b01[2], *b01[3]), MMX_OK)
        info_pre = h.inspect(sf)
        bstats = h.stats(self.budget)
        snap = (list(bstats.current), list(bstats.peak),
                bstats.total_current, bstats.total_peak,
                bstats.rejected_reservations)
        self.assertEqual(h.fault_set(
            IO_FAULT_OP_PWRITE, IO_FAULT_MODE_SHORT_THEN_ERROR, err_no=5,
            skip=0, repeat=0, short_bytes=16), MMX_OK)
        rc_commit = h.commit(sf)
        h.fault_set(None)
        self.assertEqual(rc_commit, MMX_E_IO)
        info_fail = h.inspect(sf)
        self.assertEqual((info_fail.committed_blocks, info_fail.pending_blocks,
                          info_fail.generation, info_fail.tx_active),
                         (1, 1, 1, 1))
        self.assertEqual(h.read(sf, 0, 8, 8)[0], MMX_E_STATE)
        assert_block_equal(self, h.read(sf, 0, 0, 8), b00[3], 'pre-fail')
        self.assertGreater(info_fail.file_bytes, info_pre.file_bytes)
        bstats2 = h.stats(self.budget)
        self.assertEqual(
            (list(bstats2.current), list(bstats2.peak),
             bstats2.total_current, bstats2.total_peak,
             bstats2.rejected_reservations), snap)
        # Retry commit after clearing fault succeeds.
        self.assertEqual(h.commit(sf), MMX_OK)
        info_ok = h.inspect(sf)
        self.assertEqual((info_ok.committed_blocks, info_ok.pending_blocks,
                          info_ok.generation, info_ok.tx_active),
                         (2, 0, 2, 0))
        assert_block_equal(self, h.read(sf, 0, 8, 8), b01[3], 'retry commit')
        # Rollback after a failed commit in a later tx, then reopen.
        self.assertEqual(h.begin(sf), MMX_OK)
        self.assertEqual(h.append(sf, b00[0], b00[1], b00[2], *b00[3]), MMX_E_STATE)  # overlap
        b_new = (0, 16, 8, make_block_codearrays(8, 14, 0, 16))
        self.assertEqual(h.append(sf, b_new[0], b_new[1], b_new[2], *b_new[3]), MMX_OK)
        self.assertEqual(h.fault_set(
            IO_FAULT_OP_PWRITE, IO_FAULT_MODE_SHORT_THEN_ERROR, err_no=5,
            skip=0, repeat=0, short_bytes=8), MMX_OK)
        self.assertEqual(h.commit(sf), MMX_E_IO)
        h.fault_set(None)
        self.assertEqual(h.rollback(sf), MMX_OK)
        self.assertEqual(h.read(sf, 0, 16, 8)[0], MMX_E_STATE)
        self.assertEqual(h.inspect(sf).committed_blocks, 2)
        self.assertEqual(h.close(sf), MMX_OK)
        rc, sr, _ = h.open(self.budget, path2, max_blocks=64)
        self.assertEqual(rc, MMX_OK)
        inv = h.inspect(sr)
        self.assertEqual((inv.committed_blocks, inv.generation), (2, 2))
        assert_block_equal(self, h.read(sr, 0, 0, 8), b00[3], 'reopen fail')
        assert_block_equal(self, h.read(sr, 0, 8, 8), b01[3], 'reopen fail')
        self.assertEqual(h.read(sr, 0, 16, 8)[0], MMX_E_STATE)
        self.assertEqual(h.close(sr), MMX_OK)

        # Close mid-transaction after failed marker write: reopen sees the
        # previous commit and ignores torn/partial marker bytes.
        path3 = self.dir / 'tornmarker.mmxcold'
        rc, st, _ = h.create(self.budget, path3, block_tokens=8,
                             max_blocks=64)
        self.assertEqual(rc, MMX_OK)
        self._commit_blocks(st, [b00])
        self.assertEqual(h.begin(st), MMX_OK)
        self.assertEqual(h.append(st, b10[0], b10[1], b10[2], *b10[3]), MMX_OK)
        self.assertEqual(h.fault_set(
            IO_FAULT_OP_PWRITE, IO_FAULT_MODE_SHORT_THEN_ERROR, err_no=5,
            skip=0, repeat=0, short_bytes=32), MMX_OK)
        self.assertEqual(h.commit(st), MMX_E_IO)
        h.fault_set(None)
        self.assertEqual(h.close(st), MMX_OK)
        rc, st2, _ = h.open(self.budget, path3, max_blocks=64)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(h.inspect(st2).committed_blocks, 1)
        self.assertEqual(h.inspect(st2).generation, 1)
        self.assertEqual(h.read(st2, 1, 0, 8)[0], MMX_E_STATE)
        assert_block_equal(self, h.read(st2, 0, 0, 8), b00[3], 'torn')
        self.assertEqual(h.close(st2), MMX_OK)

    # ------------------------------------------------------------------
    def test_invalid_args_overflow_budget_and_exclusive_writer(self):
        h = self.h
        path = self.dir / 'args.mmxcold'
        empty = (c.c_int8 * 1)()
        fempty = (c.c_float * 1)()
        # create validation
        cfg_errs = [
            (0, 64), (16, 0), (16, 0xFFFFFFFF), (257, 64), (0, 0),
            (1, 0xFFFFFFFF),
        ]
        for bt, mb in cfg_errs:
            rc, s, _ = h.create(self.budget, self.dir / f'bad{bt}_{mb}',
                                block_tokens=bt, max_blocks=mb)
            self.assertNotEqual(rc, MMX_OK)
            self.assertFalse(s.value)
            self.assertEqual(h.stats(self.budget).total_current, 0)
        rc, _, _ = h.create(self.budget, path, block_tokens=16,
                            max_blocks=2, flags=1)
        self.assertEqual(rc, MMX_E_INVALID)
        rc, _, _ = h.create(self.budget, path, block_tokens=16,
                            max_blocks=2, reserved=1)
        self.assertEqual(rc, MMX_E_INVALID)
        self.assertEqual(h.stats(self.budget).total_current, 0)
        # reject null path/budget/out
        self.assertEqual(h.L.mmx_cold_store_create(
            None, self.budget, None, None, None), MMX_E_INVALID)
        rc, s, _ = h.create(self.budget, path, block_tokens=16, max_blocks=2)
        self.assertEqual(rc, MMX_OK)
        # create existing path rejected, no budget change
        rc, sdup, _ = h.create(self.budget, path, block_tokens=16,
                               max_blocks=2)
        self.assertEqual(rc, MMX_E_STATE)
        self.assertFalse(sdup.value)

        # create a modest budget failure and metadata-category failure.
        for total, limits in ((512, None),
                              (1 << 20, [1 << 20] * 2 + [0] * 7)):
            b = h.budget(total=total, limits=limits)
            rc, sb, _ = h.create(b, self.dir / 'nobudget.mmxcold',
                                 block_tokens=16, max_blocks=2)
            self.assertEqual(rc, MMX_E_BUDGET)
            self.assertFalse(sb.value)
            self.assertEqual(h.stats(b).total_current, 0)
            h.L.mmx_budget_destroy(b)

        # transaction / append argument validation
        a = make_block_codearrays(16, 21, 0, 0)
        self.assertEqual(h.append(s, 0, 0, 16, *a), MMX_E_STATE)
        self.assertEqual(h.rollback(s), MMX_E_STATE)
        self.assertEqual(h.commit(s), MMX_E_STATE)
        self.assertEqual(h.begin(s), MMX_OK)
        self.assertEqual(h.begin(s), MMX_E_STATE)
        self.assertEqual(h.append(s, 6, 0, 16, *a), MMX_E_INVALID)
        self.assertEqual(h.append(s, 0, 0, 0, *a), MMX_E_RANGE)
        self.assertEqual(h.append(s, 0, 0, 17, *a), MMX_E_RANGE)
        self.assertEqual(h.append(s, 0, (1 << 64) - 1, 16, *a), MMX_E_RANGE)
        self.assertEqual(h.append(s, 0, 0, 16, None, *a[1:]), MMX_E_INVALID)
        self.assertEqual(h.append(s, 0, 0, 16, *a), MMX_OK)
        a2 = make_block_codearrays(16, 22, 0, 0)
        self.assertEqual(h.append(s, 0, 8, 16, *a2), MMX_E_STATE)
        a2 = make_block_codearrays(16, 22, 0, 16)
        self.assertEqual(h.append(s, 0, 16, 16, *a2), MMX_OK)
        # descriptor cap reached (max_blocks=2)
        a3 = make_block_codearrays(16, 23, 1, 0)
        self.assertEqual(h.append(s, 1, 0, 16, *a3), MMX_E_RANGE)
        self.assertEqual(h.commit(s), MMX_OK)
        self.assertEqual(h.inspect(s).committed_blocks, 2)
        self.assertEqual(h.begin(s), MMX_OK)
        self.assertEqual(h.append(s, 1, 0, 16, *a3), MMX_E_RANGE)
        self.assertEqual(h.rollback(s), MMX_OK)

        # read argument / size validation
        sent = (c.c_int8 * (16 * STORE_WIDTH))()
        sks = (c.c_float * 32)()
        self.assertEqual(h.read(s, 6, 0, 16)[0], MMX_E_INVALID)
        self.assertEqual(h.read(s, 0, 0, 0)[0], MMX_E_RANGE)
        self.assertEqual(h.read(s, 0, 0, 17)[0], MMX_E_RANGE)
        self.assertEqual(h.read(s, 0, (1 << 64) - 1, 16)[0], MMX_E_RANGE)
        self.assertEqual(h.read(s, 0, 32, 16)[0], MMX_E_STATE)
        self.assertEqual(h.read_into(s, 0, 0, 16, sent, sent, sks, sks,
                                     kc_bytes=16 * STORE_WIDTH - 1), MMX_E_INVALID)
        self.assertEqual(h.read_into(s, 0, 0, 16, None, sent, sks, sks),
                         MMX_E_INVALID)
        self.assertEqual(h.inspect(s).committed_blocks, 2)

        # Open failure restores budget: missing path, small max_blocks, small
        # budget, exclusive writer lock.
        rc, so, _ = h.open(self.budget, self.dir / 'missing.mmxcold',
                           max_blocks=8)
        self.assertEqual(rc, MMX_E_IO)
        self.assertFalse(so.value)
        self.assertEqual(h.stats(self.budget).current[3],
                         h.inspect(s).metadata_bytes)
        h.close(s)
        self.assertEqual(h.stats(self.budget).total_current, 0)

        rc, so, _ = h.open(self.budget, path, max_blocks=1)
        self.assertEqual(rc, MMX_E_RANGE)
        self.assertFalse(so.value)
        self.assertEqual(h.stats(self.budget).total_current, 0)
        b = h.budget(total=512)
        rc, so, _ = h.open(b, path, max_blocks=8)
        self.assertEqual(rc, MMX_E_BUDGET)
        self.assertFalse(so.value)
        self.assertEqual(h.stats(b).total_current, 0)
        h.L.mmx_budget_destroy(b)

        rc, s1, _ = h.open(self.budget, path, max_blocks=8)
        self.assertEqual(rc, MMX_OK)
        rc, s2, _ = h.open(self.budget, path, max_blocks=8)
        self.assertEqual(rc, MMX_E_BUSY)
        self.assertFalse(s2.value)
        # second open failure must not leak its budget reservation
        self.assertEqual(h.stats(self.budget).current[3],
                         h.inspect(s1).metadata_bytes)
        self.assertEqual(h.close(s1), MMX_OK)
        self.assertEqual(h.stats(self.budget).total_current, 0)
        rc, s3, _ = h.open(self.budget, path, max_blocks=8)
        self.assertEqual(rc, MMX_OK)
        self.assertEqual(h.read(s3, 0, 0, 16)[0], MMX_OK)
        self.assertEqual(h.close(s3), MMX_OK)
        self.assertEqual(h.close(None), MMX_E_INVALID)

    # ------------------------------------------------------------------
    def test_io_faults_short_eintr_error_and_cancel(self):
        h = self.h
        path = self.dir / 'iofault.mmxcold'
        rc, s, _ = h.create(self.budget, path, block_tokens=16,
                            max_blocks=128)
        self.assertEqual(rc, MMX_OK)
        A = make_block_codearrays(16, 31, 0, 0)
        B = make_block_codearrays(16, 32, 1, 0)
        C = make_block_codearrays(16, 33, 2, 0)
        D = make_block_codearrays(16, 34, 3, 0)
        E = make_block_codearrays(16, 35, 4, 0)
        budget_after_create = h.stats(self.budget)
        b0 = (list(budget_after_create.current),
              list(budget_after_create.peak),
              budget_after_create.total_current,
              budget_after_create.rejected_reservations)
        self.assertEqual(h.begin(s), MMX_OK)

        # PWRITE error on first call: append fails, nothing queued.
        self.assertEqual(h.fault_set(
            IO_FAULT_OP_PWRITE, IO_FAULT_MODE_ERROR, err_no=5), MMX_OK)
        self.assertEqual(h.append(s, 0, 0, 16, *A), MMX_E_IO)
        h.fault_set(None)
        self.assertEqual(h.inspect(s).pending_blocks, 0)
        self.assertEqual(h.inspect(s).file_bytes, STORE_HEADER_BYTES)
        self.assertEqual(h.append(s, 0, 0, 16, *A), MMX_OK)

        # Short writes on every pwrite syscall: loop completes the record.
        self.assertEqual(h.fault_set(
            IO_FAULT_OP_PWRITE, IO_FAULT_MODE_SHORT, short_bytes=100,
            repeat=0), MMX_OK)
        self.assertEqual(h.append(s, 1, 0, 16, *B), MMX_OK)
        h.fault_set(None)
        self.assertEqual(h.inspect(s).pending_blocks, 2)

        # EINTR on first two pwrite attempts, then success.
        self.assertEqual(h.fault_set(
            IO_FAULT_OP_PWRITE, IO_FAULT_MODE_EINTR, repeat=2), MMX_OK)
        self.assertEqual(h.append(s, 2, 0, 16, *C), MMX_OK)
        h.fault_set(None)
        self.assertEqual(h.inspect(s).pending_blocks, 3)
        self.assertEqual(h.commit(s), MMX_OK)
        self.assertEqual(h.inspect(s).committed_blocks, 3)
        for l, blk in ((0, A), (1, B), (2, C)):
            assert_block_equal(self, h.read(s, l, 0, 16), blk, f'fault {l}')

        # Read short I/O, EINTR, error, short-then-error.
        self.assertEqual(h.fault_set(
            IO_FAULT_OP_PREAD, IO_FAULT_MODE_SHORT, short_bytes=257,
            repeat=0), MMX_OK)
        assert_block_equal(self, h.read(s, 0, 0, 16), A, 'short read')
        h.fault_set(None)
        self.assertEqual(h.fault_set(
            IO_FAULT_OP_PREAD, IO_FAULT_MODE_EINTR, repeat=3), MMX_OK)
        assert_block_equal(self, h.read(s, 1, 0, 16), B, 'eintr read')
        h.fault_set(None)
        kc = (c.c_int8 * (16 * STORE_WIDTH))(*([0x5A] * (16 * STORE_WIDTH)))
        vc = (c.c_int8 * (16 * STORE_WIDTH))(*([0x33] * (16 * STORE_WIDTH)))
        ks = (c.c_float * 32)(*([99.0] * 32))
        vs = (c.c_float * 32)(*([77.0] * 32))
        sent_kc, sent_vc = ctypes_bytes(kc), ctypes_bytes(vc)
        sent_ks, sent_vs = ctypes_bytes(ks), ctypes_bytes(vs)
        self.assertEqual(h.fault_set(
            IO_FAULT_OP_PREAD, IO_FAULT_MODE_ERROR, err_no=5), MMX_OK)
        self.assertEqual(h.read_into(s, 0, 0, 16, kc, vc, ks, vs), MMX_E_IO)
        h.fault_set(None)
        self.assertEqual((ctypes_bytes(kc), ctypes_bytes(vc),
                          ctypes_bytes(ks), ctypes_bytes(vs)),
                         (sent_kc, sent_vc, sent_ks, sent_vs))
        self.assertEqual(h.fault_set(
            IO_FAULT_OP_PREAD, IO_FAULT_MODE_SHORT_THEN_ERROR, err_no=5,
            short_bytes=64, repeat=0), MMX_OK)
        self.assertEqual(h.read_into(s, 0, 0, 16, kc, vc, ks, vs), MMX_E_IO)
        h.fault_set(None)
        self.assertEqual((ctypes_bytes(kc), ctypes_bytes(vc),
                          ctypes_bytes(ks), ctypes_bytes(vs)),
                         (sent_kc, sent_vc, sent_ks, sent_vs))
        assert_block_equal(self, h.read(s, 0, 0, 16), A, 'after read errors')

        # Partial write then error during append: no pending descriptor,
        # partial bytes unreachable; next valid append + commit/reopen works.
        self.assertEqual(h.begin(s), MMX_OK)
        pre_size = h.inspect(s).file_bytes
        self.assertEqual(h.fault_set(
            IO_FAULT_OP_PWRITE, IO_FAULT_MODE_SHORT_THEN_ERROR, err_no=5,
            short_bytes=64, repeat=0), MMX_OK)
        self.assertEqual(h.append(s, 3, 0, 16, *D), MMX_E_IO)
        h.fault_set(None)
        self.assertEqual(h.inspect(s).pending_blocks, 0)
        self.assertGreater(h.inspect(s).file_bytes, pre_size)
        self.assertEqual(h.append(s, 3, 0, 16, *D), MMX_OK)
        self.assertEqual(h.commit(s), MMX_OK)
        assert_block_equal(self, h.read(s, 3, 0, 16), D, 'partial append')

        # Cancel before append: rejected before any bytes are written.
        self.assertEqual(h.begin(s), MMX_OK)
        cancel = c.c_int32(1)
        size_before = h.inspect(s).file_bytes
        self.assertEqual(h.append(s, 4, 0, 16, *E, cancel=cancel),
                         MMX_E_CANCELLED)
        self.assertEqual(h.inspect(s).pending_blocks, 0)
        self.assertEqual(h.inspect(s).file_bytes, size_before)
        cancel.value = 0

        # Cancel during append: deterministic short write + flag set mid-write.
        self.assertEqual(h.fault_set(
            IO_FAULT_OP_PWRITE, IO_FAULT_MODE_SHORT_SET_CANCEL,
            skip=0, repeat=0, short_bytes=64, cancel_flag=cancel), MMX_OK)
        self.assertEqual(h.append(s, 4, 0, 16, *E, cancel=cancel),
                         MMX_E_CANCELLED)
        h.fault_set(None)
        self.assertEqual(cancel.value, 1)
        self.assertEqual(h.inspect(s).pending_blocks, 0)
        self.assertEqual(h.inspect(s).file_bytes, size_before + 64)
        self.assertEqual(h.inspect(s).committed_blocks, 4)
        self.assertEqual(h.rollback(s), MMX_OK)
        cancel.value = 0
        self.assertEqual(h.stats(self.budget).total_current,
                         budget_after_create.total_current)
        # Next valid transaction works and reopen sees committed + new only.
        self.assertEqual(h.append(s, 4, 0, 16, *E), MMX_E_STATE)
        self.assertEqual(h.begin(s), MMX_OK)
        self.assertEqual(h.append(s, 4, 0, 16, *E), MMX_OK)
        self.assertEqual(h.commit(s), MMX_OK)
        self.assertEqual(h.close(s), MMX_OK)
        rc, sr, _ = h.open(self.budget, path, max_blocks=128)
        self.assertEqual(rc, MMX_OK)
        inv = h.inspect(sr)
        self.assertEqual(inv.committed_blocks, 5)
        self.assertEqual(inv.generation, 3)
        for l, blk in ((0, A), (1, B), (2, C), (3, D), (4, E)):
            assert_block_equal(self, h.read(sr, l, 0, 16), blk, f'reopen {l}')
        self.assertEqual(h.close(sr), MMX_OK)

    # ------------------------------------------------------------------
    def test_bounded_scratch_metadata_and_block_sizes(self):
        h = self.h
        metadata_by_size = {}
        for bt in (16, 32, 64, 128):
            path = self.dir / f'bs{bt}.mmxcold'
            rc, s, _ = h.create(self.budget, path, block_tokens=bt,
                                max_blocks=64)
            self.assertEqual(rc, MMX_OK)
            info = h.inspect(s)
            self.assertEqual(info.block_tokens, bt)
            self.assertEqual(info.scratch_bytes, expected_scratch(bt))
            metadata_by_size[bt] = info.metadata_bytes
            st = h.stats(self.budget)
            self.assertEqual(st.current[2], info.scratch_bytes)
            self.assertEqual(st.current[3], info.metadata_bytes)
            blk = (0, 0, bt, make_block_codearrays(bt, 40 + bt, 0, 0))
            self._commit_blocks(s, [blk])
            info2 = h.inspect(s)
            expected_file = (STORE_HEADER_BYTES +
                             STORE_RECORD_HEADER_BYTES +
                             bt * STORE_PAYLOAD_BYTES_PER_TOKEN +
                             STORE_MARKER_HEADER_BYTES + STORE_DESCRIPTOR_BYTES)
            self.assertEqual(info2.file_bytes, expected_file)
            self.assertEqual(info2.scratch_bytes, info.scratch_bytes)
            self.assertEqual(info2.metadata_bytes, info.metadata_bytes)
            assert_block_equal(self, h.read(s, 0, 0, bt), blk[3],
                               f'block size {bt}')
            self.assertEqual(h.close(s), MMX_OK)
            self.assertEqual(h.stats(self.budget).total_current, 0)
        self.assertEqual(len(set(metadata_by_size.values())), 1)

        # Scratch and metadata stay constant as committed context grows;
        # file bytes grow with committed records + commit marker overhead.
        path = self.dir / 'bounded.mmxcold'
        rc, s, _ = h.create(self.budget, path, block_tokens=64,
                            max_blocks=256)
        self.assertEqual(rc, MMX_OK)
        info0 = h.inspect(s)
        budget_after = h.stats(self.budget)
        snap = (budget_after.current[2], budget_after.current[3],
                budget_after.total_current)
        for i in range(1, 17):
            start = ((i // 6) + 1) * 64
            blk = (i % 6, start, 64,
                   make_block_codearrays(64, 50 + i, i % 6, start))
            self._commit_blocks(s, [blk])
            info = h.inspect(s)
            self.assertEqual(info.scratch_bytes, info0.scratch_bytes)
            self.assertEqual(info.metadata_bytes, info0.metadata_bytes)
            self.assertEqual(info.committed_blocks, i)
            self.assertEqual(info.committed_record_bytes,
                             i * (STORE_RECORD_HEADER_BYTES +
                                  64 * STORE_PAYLOAD_BYTES_PER_TOKEN))
            self.assertGreater(info.file_bytes, info.committed_record_bytes)
            st = h.stats(self.budget)
            self.assertEqual((st.current[2], st.current[3],
                              st.total_current), snap)

        # Partial last block (count < block_tokens) is accepted and exact.
        pblk = (0, 256, 5, make_block_codearrays(5, 77, 0, 256))
        self._commit_blocks(s, [pblk])
        assert_block_equal(self, h.read(s, 0, 256, 5), pblk[3], 'partial')
        self.assertEqual(h.read(s, 0, 256, 6)[0], MMX_E_STATE)
        self.assertEqual(h.close(s), MMX_OK)
        self.assertEqual(h.stats(self.budget).total_current, 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
