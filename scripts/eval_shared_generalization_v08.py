#!/usr/bin/env python3
"""MicroMaxxer v0.8 shared-codec generalization audit (real model, CPU only).

Evaluates a shared cross-layer codec beyond the original 36-token fit:
multiple prompt categories/lengths, long positions, repetition, retrieval and
multi-token greedy continuation. Optionally captures a diverse frozen-weight
K/V corpus, fits a new codec, and evaluates that codec on held-out prompts.
No model weights are modified. Intended for scripts/v06-safe-run.sh with
MMX_TEST_MEMORY_MAX=1280M.
"""
import argparse
import ctypes as c
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from v06_common import EvalStats, F32P, MMX_OK, REAL_MODEL, VOCAB  # noqa: E402
from v08_common import (  # noqa: E402
    KIND_EXACT, KIND_SHARED, V08Harness, parse_v08_paths,
)

ENC_CB = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p, c.c_size_t,
                     c.POINTER(c.c_int32), c.c_size_t, c.POINTER(c.c_size_t),
                     c.c_uint32)
DEC_CB = c.CFUNCTYPE(c.c_int, c.c_void_p, c.POINTER(c.c_int32), c.c_size_t,
                     c.c_void_p, c.c_size_t, c.POINTER(c.c_size_t), c.c_uint32)


class TokenizerCallbacks(c.Structure):
    _fields_ = [('ctx', c.c_void_p), ('encode', ENC_CB), ('decode', DEC_CB),
                ('eos_id', c.c_int32), ('vocab_size', c.c_uint32)]


def bind_tokenizer(L):
    L.mmx_tokenizer_v07_create.argtypes = [
        c.c_char_p, c.c_void_p, c.POINTER(c.c_void_p), c.POINTER(c.c_int)]
    L.mmx_tokenizer_v07_create.restype = c.c_int
    L.mmx_tokenizer_v07_destroy.argtypes = [c.c_void_p]
    L.mmx_tokenizer_v07_destroy.restype = None
    L.mmx_tokenizer_v07_fill_callbacks.argtypes = [
        c.c_void_p, c.POINTER(TokenizerCallbacks)]
    L.mmx_tokenizer_v07_fill_callbacks.restype = None
    L.mmx_tokenizer_v07_encode.argtypes = [
        c.c_void_p, c.c_char_p, c.c_size_t, c.POINTER(c.c_int32),
        c.c_size_t, c.POINTER(c.c_size_t), c.c_uint32]
    L.mmx_tokenizer_v07_encode.restype = c.c_int


def encode_text(L, tok, text):
    data = text.encode('utf-8') if isinstance(text, str) else text
    cap = len(data) + 64
    ids = (c.c_int32 * cap)()
    n = c.c_size_t(0)
    rc = L.mmx_tokenizer_v07_encode(tok, data, len(data), ids, cap,
                                    c.byref(n), 0)
    if rc != MMX_OK:
        raise RuntimeError(f'tokenizer encode rc={rc}')
    return list(ids[:n.value])


def ravel(x):
    return x.tolist() if hasattr(x, 'tolist') else list(x)


def rel_rms(a, b):
    num = sum((x - y) ** 2 for x, y in zip(a, b))
    den = sum(y * y for y in b)
    return math.sqrt(num / max(den, 1e-30))


def max_abs(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def argmax(x):
    return max(range(len(x)), key=lambda i: x[i])


def eval_session(h, sess, tokens, with_logits=True):
    n = len(tokens)
    arr = (c.c_int32 * n)(*tokens)
    if with_logits:
        logits = (c.c_float * VOCAB)()
        ptr = c.cast(logits, F32P)
        cap = VOCAB
    else:
        logits, ptr, cap = None, None, 0
    st = EvalStats()
    rc = h.lib.mmx_session_v06_eval(sess, arr, n, ptr, cap, c.byref(st))
    if rc != MMX_OK:
        raise RuntimeError(f'eval rc={rc} err={st.error}')
    return ravel(logits) if with_logits else None, st


def eval_codec(h, budget, model, codec_path, prompts, capacity,
               recent_window=16, sinks=4, prefill_chunk=16):
    out = []
    for name, item in prompts.items():
        prompt = item['tokens']
        decode_tokens = item['decode_tokens']
        rc, sex, err = h.create_session_v08(
            model, budget, kind=KIND_EXACT, prefill_chunk=prefill_chunk)
        if rc != MMX_OK:
            raise RuntimeError(f'exact create err={err}')
        l_ex_pre, _ = eval_session(h, sex, prompt)
        t_ex = argmax(l_ex_pre)
        ex_steps = []
        ex_tokens = [t_ex]
        tok = t_ex
        for _ in range(decode_tokens):
            l, _ = eval_session(h, sex, [tok])
            ex_steps.append(l)
            tok = argmax(l)
            ex_tokens.append(tok)
        h.destroy_session(sex)
        rc, ssh, err = h.create_session_v08(
            model, budget, kind=KIND_SHARED, prefill_chunk=prefill_chunk,
            recent_window=recent_window, sinks=sinks, codec_path=codec_path)
        if rc != MMX_OK:
            raise RuntimeError(f'shared create err={err}')
        l_sh_pre, _ = eval_session(h, ssh, prompt)
        sh_tokens = [argmax(l_sh_pre)]
        sh_steps = []
        tok = sh_tokens[0]
        for _ in range(decode_tokens):
            l, _ = eval_session(h, ssh, [tok])
            sh_steps.append(l)
            tok = argmax(l)
            sh_tokens.append(tok)
        rc, ins = h.inspect_v08(ssh)
        h.destroy_session(ssh)
        prem = dict(
            rel_rms=rel_rms(l_sh_pre, l_ex_pre),
            max_abs=max_abs(l_sh_pre, l_ex_pre),
            exact_greedy=argmax(l_ex_pre),
            shared_greedy=argmax(l_sh_pre),
            greedy_match=(argmax(l_sh_pre) == argmax(l_ex_pre)))
        steps = []
        matching_prefix = 0
        still_matching = True
        for i in range(decode_tokens):
            m = dict(
                step=i + 1,
                exact_token=ex_tokens[i + 1],
                shared_token=sh_tokens[i + 1],
                rel_rms=rel_rms(sh_steps[i], ex_steps[i]),
                max_abs=max_abs(sh_steps[i], ex_steps[i]),
                greedy_match=(sh_tokens[i + 1] == ex_tokens[i + 1]))
            steps.append(m)
            if still_matching and m['greedy_match']:
                matching_prefix += 1
            else:
                still_matching = False
        out.append(dict(
            name=name,
            category=item['category'],
            prompt_tokens=len(prompt),
            decode_tokens=decode_tokens,
            prefill=prem,
            steps=steps,
            greedy_prefix_match=matching_prefix,
            exact_generated=ex_tokens,
            shared_generated=sh_tokens,
            shared_cache=dict(
                data_bytes=ins.data_bytes,
                metadata_bytes=ins.metadata_bytes,
                scratch_bytes=ins.scratch_bytes,
                persistent_bytes=ins.persistent_bytes,
                bytes_per_token=ins.bytes_per_token,
                codec_bytes=ins.codec_bytes,
                length=ins.length)))
    prompt_matches = sum(1 for x in out if x['prefill']['greedy_match'])
    total_steps = sum(len(x['steps']) for x in out)
    step_matches = sum(1 for x in out for s in x['steps']
                       if s['greedy_match'])
    all_rel = [x['prefill']['rel_rms'] for x in out] + [
        s['rel_rms'] for x in out for s in x['steps']]
    all_max = [x['prefill']['max_abs'] for x in out] + [
        s['max_abs'] for x in out for s in x['steps']]
    return dict(
        codec_path=str(codec_path),
        recent_window=recent_window,
        sinks=sinks,
        prefill_chunk=prefill_chunk,
        results=out,
        summary=dict(
            prompts=len(out),
            prompt_greedy_matches=prompt_matches,
            decode_step_greedy_matches=step_matches,
            decode_steps=total_steps,
            logit_rel_rms_mean=sum(all_rel) / len(all_rel),
            logit_rel_rms_max=max(all_rel),
            logit_max_abs_max=max(all_max),
            greedy_prefix_total=sum(x['greedy_prefix_match'] for x in out),
        ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--codec', required=True,
                    help='existing codec artifact to evaluate')
    ap.add_argument('--train-output', default=None,
                    help='if set, capture a diverse corpus and train a second codec')
    ap.add_argument('--train-tokens', type=int, default=128)
    ap.add_argument('--m', type=int, default=64)
    ap.add_argument('--levels', type=int, default=16)
    ap.add_argument('--iters', type=int, default=2)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lib', default=None)
    args = ap.parse_args()
    if args.lib:
        sys.argv = [sys.argv[0], args.lib]
    paths = parse_v08_paths()
    h = V08Harness(*paths)
    bind_tokenizer(h.lib)

    eval_texts = {
        'factual_short': ('factual', 'The capital of France is', 5),
        'math': ('math', 'Question: What is 17 times 23?\nAnswer:', 4),
        'code': ('code', 'Write a Python function:\ndef add(a, b):\n    return a + b\n', 4),
        'repetition': ('repetition',
                       'one two three four five six ' * 4, 4),
        'retrieval_needle': (
            'retrieval',
            'Weather notes for the valley. Rain fell on Monday and the river rose. '
            'The hidden code is 4821. Keep this fact in mind. More notes follow: '
            'Tuesday was cloudy and the wind came from the west. '
            'Question: What is the hidden code? Answer:', 4),
        'long_continuation': (
            'long_continuation',
            'In a small laboratory near the river, a student measured the '
            'temperature of water every minute. The readings rose slowly from '
            'twenty degrees to thirty degrees. She wrote each value in a '
            'notebook and drew a simple graph titled:', 6),
    }
    train_text = (
        'The old lighthouse stood on the northern cliff. Every evening the '
        'keeper climbed the stairs and lit the lamp. Ships passed safely '
        'through the narrow channel while gulls circled overhead. '
        'def square(x):\n    return x * x\nprint(square(9))\n'
        'Three plus four equals seven. Ten minus six equals four. Two times '
        'eight equals sixteen. Nine divided by three equals three. '
        'red blue green yellow red blue green yellow red blue green yellow '
        'Rain fell across the valley for three days. The river swelled and '
        'carried leaves past the wooden bridge. Farmers watched the clouds '
        'and waited for the morning sun. '
        'The library opened early and students filled the reading room. '
        'A train crossed the bridge at noon and disappeared into the tunnel. '
    )
    budget = h.budget(total=1 << 30, limits=[
        64 << 20, 8 << 20, 32 << 20, 16 << 20, 64 << 20, 64 << 20,
        128 << 20, 128 << 20, 64 << 20])
    capacity = 192
    result = dict(mode='shared_codec_generalization', capacity=capacity)
    try:
        rc, model, err = h.open_model(budget, capacity=capacity)
        assert rc == MMX_OK, f'open err={err}'
        model_hold = h.budget_stats(budget).total_current
        tok = c.c_void_p()
        terr = c.c_int()
        rc = h.lib.mmx_tokenizer_v07_create(
            os.fsencode(str(REAL_MODEL)), budget, c.byref(tok), c.byref(terr))
        assert rc == MMX_OK, f'tokenizer create err={terr.value}'
        cb = TokenizerCallbacks()
        h.lib.mmx_tokenizer_v07_fill_callbacks(tok, c.byref(cb))
        prompts = {}
        for name, (cat, text, decode_tokens) in eval_texts.items():
            ids = encode_text(h.lib, tok, text)
            assert len(ids) + decode_tokens <= capacity, (name, len(ids))
            prompts[name] = dict(category=cat, tokens=ids,
                                 decode_tokens=decode_tokens)
        result['prompts'] = {
            k: dict(category=v['category'], token_count=len(v['tokens']),
                    decode_tokens=v['decode_tokens'])
            for k, v in prompts.items()}
        result['existing'] = eval_codec(
            h, budget, model, args.codec, prompts, capacity)
        stress_names = ('factual_short', 'math', 'repetition')
        stress_prompts = {
            k: dict(v, decode_tokens=2) for k, v in prompts.items()
            if k in stress_names}
        result['existing_stress'] = eval_codec(
            h, budget, model, args.codec, stress_prompts, capacity,
            recent_window=4, sinks=2)
        if args.train_output:
            train_all = encode_text(h.lib, tok, train_text)
            while len(train_all) < args.train_tokens:
                train_all = train_all + train_all
            train_ids = train_all[:args.train_tokens]
            rc, k, v, st = h.capture_kv(model, budget, train_ids)
            assert rc == MMX_OK, f'capture err={st.error}'
            rc, cst = h.train_codec(k, v, len(train_ids), args.m, args.levels,
                                    args.iters, args.seed, args.train_output)
            assert rc == MMX_OK, f'train rc={rc} status={cst.status}'
            result['trained'] = dict(
                path=args.train_output,
                tokens=len(train_ids),
                m=args.m,
                levels=args.levels,
                iters=args.iters,
                seed=args.seed,
                codec_bytes=cst.codec_bytes,
                relative_error=cst.relative_error,
                baseline_error=cst.baseline_error,
                file_bytes=os.path.getsize(args.train_output),
                eval=eval_codec(h, budget, model, args.train_output, prompts,
                                capacity),
                stress=eval_codec(h, budget, model, args.train_output,
                                  stress_prompts, capacity,
                                  recent_window=4, sinks=2))
        h.lib.mmx_tokenizer_v07_destroy(tok)
        h.close_model(model)
        assert h.budget_stats(budget).total_current == 0
    finally:
        h.budget_destroy(budget)
    text = json.dumps(result, indent=2)
    Path(args.out).write_text(text)
    print(text)


if __name__ == '__main__':
    main()
