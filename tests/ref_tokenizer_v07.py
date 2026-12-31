#!/usr/bin/env python3
"""Independent pure-Python reference for the v0.7 tokenizer.

Reads tokenizer arrays directly from the GGUF metadata (separate parser from
the engine and from mmx_gguf.py's array skipping), implements the GPT-2
byte-level BPE and the qwen35 pre-tokenizer from the written specification,
and serves golden/equality vectors to tests/test_tokenizer_v07.py. This file
is test-only and never linked into the engine.
"""
import struct
import sys
import unicodedata
from pathlib import Path

L, M, N, WS, CR, LF = 1, 2, 4, 8, 16, 32
_WHITESPACE = set(
    [0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20, 0x85, 0xA0, 0x1680,
     0x2028, 0x2029, 0x202F, 0x205F, 0x3000] + list(range(0x2000, 0x200B))
)


def cclass(cp):
    if cp == 10:
        return LF | WS
    if cp == 13:
        return CR | WS
    if cp in _WHITESPACE:
        return WS
    cat = unicodedata.category(chr(cp))[0]
    if cat == 'L':
        return L
    if cat == 'M':
        return M
    if cat == 'N':
        return N
    return 0


def build_byte_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_to_char = {b: chr(c) for b, c in zip(bs, cs)}
    char_to_byte = {c: b for b, c in byte_to_char.items()}
    return byte_to_char, char_to_byte


class _Reader:
    def __init__(self, path):
        self.f = open(path, 'rb')
        self.size = Path(path).stat().st_size

    def close(self):
        self.f.close()

    def read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError('truncated GGUF metadata')
        return b

    def num(self, fmt):
        return struct.unpack('<' + fmt, self.read(struct.calcsize('<' + fmt)))[0]

    def string_raw(self):
        n = self.num('Q')
        if n > (1 << 20):
            raise ValueError('string too long')
        return self.read(n)

    def skip_value(self, t):
        fmts = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f',
                7: '?', 10: 'Q', 11: 'q', 12: 'd'}
        if t in fmts:
            self.read(struct.calcsize('<' + fmts[t]))
        elif t == 8:
            self.string_raw()
        elif t == 9:
            sub, n = self.num('I'), self.num('Q')
            if sub == 9:
                raise ValueError('nested array')
            for _ in range(n):
                self.skip_value(sub)
        else:
            raise ValueError('bad metadata type')


class RefTokenizer:
    def __init__(self, path):
        self.byte_to_char, self.char_to_byte = build_byte_unicode()
        self.vocab_str = []
        self.vocab_id = {}
        types = []
        merges_raw = []
        r = _Reader(path)
        try:
            if r.read(4) != b'GGUF':
                raise ValueError('bad magic')
            ver = r.num('I')
            if ver not in (2, 3):
                raise ValueError('bad version')
            nt, nm = r.num('Q'), r.num('Q')
            meta = {}
            for _ in range(nm):
                key = r.string_raw().decode('utf-8')
                typ = r.num('I')
                if key == 'tokenizer.ggml.tokens':
                    if typ != 9:
                        raise ValueError('tokens type')
                    sub, n = r.num('I'), r.num('Q')
                    if sub != 8:
                        raise ValueError('tokens subtype')
                    for _ in range(n):
                        self.vocab_str.append(r.string_raw().decode('utf-8'))
                elif key == 'tokenizer.ggml.token_type':
                    if typ != 9:
                        raise ValueError('types type')
                    sub, n = r.num('I'), r.num('Q')
                    if sub not in (4, 5):
                        raise ValueError('types subtype')
                    fmt = '<' + ('i' if sub == 5 else 'I')
                    sz = struct.calcsize(fmt)
                    raw = r.read(sz * n)
                    types = list(struct.unpack('<' + ('i' if sub == 5 else 'I') * n, raw))
                elif key == 'tokenizer.ggml.merges':
                    if typ != 9:
                        raise ValueError('merges type')
                    sub, n = r.num('I'), r.num('Q')
                    if sub != 8:
                        raise ValueError('merges subtype')
                    for _ in range(n):
                        merges_raw.append(r.string_raw())
                elif key in ('tokenizer.ggml.model', 'tokenizer.ggml.pre'):
                    if typ != 8:
                        raise ValueError('str type')
                    meta[key] = r.string_raw().decode('utf-8')
                elif key in ('tokenizer.ggml.eos_token_id', 'tokenizer.ggml.padding_token_id'):
                    fmt = {4: 'I', 5: 'i', 10: 'Q', 11: 'q'}.get(typ)
                    if not fmt:
                        raise ValueError('id type')
                    meta[key] = r.num(fmt)
                else:
                    r.skip_value(typ)
        finally:
            r.close()
        assert meta.get('tokenizer.ggml.model') == 'gpt2'
        assert meta.get('tokenizer.ggml.pre') == 'qwen35'
        assert len(self.vocab_str) == 248320
        assert len(types) == 248320
        assert len(merges_raw) == 247587
        self.types = types
        self.eos_id = int(meta['tokenizer.ggml.eos_token_id'])
        self.pad_id = int(meta['tokenizer.ggml.padding_token_id'])
        for i, s in enumerate(self.vocab_str):
            if s in self.vocab_id:
                raise ValueError('duplicate vocab')
            self.vocab_id[s] = i
        self.base_id = {}
        for b in range(256):
            self.base_id[b] = self.vocab_id[self.byte_to_char[b]]
        # Packed (a<<32|b) -> (rank, merged_id)
        self.merges = {}
        for rank, raw in enumerate(merges_raw):
            s = raw.decode('utf-8')
            parts = s.split(' ')
            if len(parts) != 2:
                raise ValueError('malformed merge')
            a = self.vocab_id[parts[0]]
            b = self.vocab_id[parts[1]]
            merged = self.vocab_id[parts[0] + parts[1]]
            self.merges[(a << 32) | b] = (rank, merged)
        self.specials = []
        for i, ty in enumerate(types):
            if ty in (3, 4):
                self.specials.append((self.vocab_str[i].encode('utf-8'), i))
        self.specials.sort(key=lambda x: (-len(x[0]), x[1]))

    # -- pre-tokenizer -------------------------------------------------
    def _cps(self, data):
        """Return list of (cp, off, blen, cls) with surrogateescape for bad bytes."""
        s = data.decode('utf-8', 'surrogateescape')
        out = []
        off = 0
        for ch in s:
            cp = ord(ch)
            if 0xDC80 <= cp <= 0xDCFF:
                # Invalid source byte; treat as non-classified other.
                out.append((0x200000 + (cp - 0xDC00), off, 1, 0))
                off += 1
            else:
                bl = len(ch.encode('utf-8'))
                out.append((cp, off, bl, cclass(cp)))
                off += bl
        assert off == len(data)
        return out

    def _pretok_spans(self, cps, s, e):
        def is_lm(k):
            return cps[k][3] & (L | M)
        def is_n(k):
            return cps[k][3] & N
        def is_ws(k):
            return cps[k][3] & WS
        def is_crlf(k):
            return cps[k][3] & (CR | LF)
        def is_punct(k):
            return (cps[k][3] & (WS | L | M | N)) == 0
        spans = []
        i = s
        while i < e:
            cp = cps[i][0]
            # Rule 1: contractions
            if cp == 0x27:
                matched = False
                for pat in ('s', 't', 're', 've', 'm', 'll', 'd'):
                    if i + 1 + len(pat) > e:
                        continue
                    ok = True
                    for k, ch in enumerate(pat):
                        c = cps[i + 1 + k][0]
                        if 0x41 <= c <= 0x5A:
                            c += 32
                        if c != ord(ch):
                            ok = False
                            break
                    if ok:
                        j = i + 1 + len(pat)
                        spans.append((cps[i][1], cps[j - 1][1] + cps[j - 1][2]))
                        i = j
                        matched = True
                        break
                if matched:
                    continue
            # Rule 2
            if is_lm(i):
                j = i + 1
                while j < e and is_lm(j):
                    j += 1
                spans.append((cps[i][1], cps[j - 1][1] + cps[j - 1][2]))
                i = j
                continue
            c0 = cps[i][3]
            if (c0 & (CR | LF | L | N)) == 0 and i + 1 < e and is_lm(i + 1):
                j = i + 2
                while j < e and is_lm(j):
                    j += 1
                spans.append((cps[i][1], cps[j - 1][1] + cps[j - 1][2]))
                i = j
                continue
            # Rule 3
            if is_n(i):
                spans.append((cps[i][1], cps[i][1] + cps[i][2]))
                i += 1
                continue
            # Rule 4
            run = None
            if cps[i][0] == 0x20 and i + 1 < e and is_punct(i + 1):
                run = i + 1
            elif is_punct(i):
                run = i
            if run is not None:
                j = run + 1
                while j < e and is_punct(j):
                    j += 1
                while j < e and is_crlf(j):
                    j += 1
                spans.append((cps[i][1], cps[j - 1][1] + cps[j - 1][2]))
                i = j
                continue
            # Rule 5
            if is_ws(i):
                j = i + 1
                while j < e and is_ws(j):
                    j += 1
                last_nl = None
                for k in range(j - 1, i - 1, -1):
                    if is_crlf(k):
                        last_nl = k
                        break
                if last_nl is not None:
                    end = last_nl + 1
                    spans.append((cps[i][1], cps[end - 1][1] + cps[end - 1][2]))
                    i = end
                    continue
                # Rule 6
                take = j - i
                if j < e:
                    take = take - 1 if take >= 2 else 0
                if take > 0:
                    end = i + take
                    spans.append((cps[i][1], cps[end - 1][1] + cps[end - 1][2]))
                    i = end
                    continue
                spans.append((cps[i][1], cps[j - 1][1] + cps[j - 1][2]))
                i = j
                continue
            spans.append((cps[i][1], cps[i][1] + cps[i][2]))
            i += 1
        return spans

    def _bpe_span(self, data, start, end):
        syms = [self.base_id[b] for b in data[start:end]]
        while len(syms) >= 2:
            best_rank = None
            best_pair = None
            best_val = None
            for k in range(len(syms) - 1):
                val = self.merges.get((syms[k] << 32) | syms[k + 1])
                if val is not None and (best_rank is None or val[0] < best_rank):
                    best_rank = val[0]
                    best_pair = (syms[k], syms[k + 1])
                    best_val = val
            if best_val is None:
                break
            a, b = best_pair
            merged = best_val[1]
            nxt = []
            k = 0
            while k < len(syms):
                if k + 1 < len(syms) and syms[k] == a and syms[k + 1] == b:
                    nxt.append(merged)
                    k += 2
                else:
                    nxt.append(syms[k])
                    k += 1
            syms = nxt
        return syms

    def encode(self, data, parse_special=True):
        if isinstance(data, str):
            data = data.encode('utf-8')
        cps = self._cps(data)
        out = []
        n = len(cps)
        spans = []
        seg_start = 0
        ci = 0
        while ci < n:
            sid = None
            adv = 0
            if parse_special:
                off = cps[ci][1]
                for sp, spid in self.specials:
                    if off + len(sp) > len(data):
                        continue
                    if data[off:off + len(sp)] == sp:
                        k = ci + 1
                        while k < n and cps[k][1] < off + len(sp):
                            k += 1
                        boundary = (k == n and off + len(sp) == len(data)) or \
                                   (k < n and cps[k][1] == off + len(sp))
                        if boundary:
                            sid = spid
                            adv = k - ci
                            break
            if sid is not None:
                if ci > seg_start:
                    for bs, be in self._pretok_spans(cps, seg_start, ci):
                        out.extend(self._bpe_span(data, bs, be))
                out.append(sid)
                ci += adv
                seg_start = ci
            else:
                ci += 1
        if seg_start < n:
            for bs, be in self._pretok_spans(cps, seg_start, n):
                out.extend(self._bpe_span(data, bs, be))
        return out

    def decode_raw(self, ids, include_special=False):
        raw = bytearray()
        for i in ids:
            if i < 0 or i >= len(self.vocab_str):
                raise ValueError(f'bad id {i}')
            if self.types[i] == 1:
                for ch in self.vocab_str[i]:
                    if ch not in self.char_to_byte:
                        raise ValueError(f'token {i} has non-symbol char')
                    raw.append(self.char_to_byte[ch])
            elif include_special:
                raw.extend(self.vocab_str[i].encode('utf-8'))
        return bytes(raw)

    def decode(self, ids, raw=False, include_special=False):
        b = self.decode_raw(ids, include_special)
        if raw:
            return b
        out = bytearray()
        p = 0
        while p < len(b):
            b0 = b[p]
            if b0 < 0x80:
                need = 1
            elif 0xC2 <= b0 <= 0xDF:
                need = 2
            elif 0xE0 <= b0 <= 0xEF:
                need = 3
            elif 0xF0 <= b0 <= 0xF4:
                need = 4
            else:
                out.extend('\ufffd'.encode('utf-8'))
                p += 1
                continue
            if p + need > len(b):
                break
            try:
                ch = b[p:p + need].decode('utf-8')
            except UnicodeDecodeError:
                out.extend('\ufffd'.encode('utf-8'))
                p += 1
                continue
            out.extend(ch.encode('utf-8'))
            p += need
        return bytes(out)


if __name__ == '__main__':
    model = sys.argv[1] if len(sys.argv) > 1 else \
        '/home/aakaa/opt/local-2b/models/Huihui-Qwen3.5-2B-abliterated.i1-Q4_0.gguf'
    t = RefTokenizer(model)
    print(f'vocab={len(t.vocab_str)} merges={len(t.merges)} specials={len(t.specials)}')
    for text in ['Hello, world!\n', 'The capital of France is', "don't I'M"]:
        ids = t.encode(text)
        print(repr(text), ids[:20], '...' if len(ids) > 20 else '',
              repr(t.decode(ids)))
