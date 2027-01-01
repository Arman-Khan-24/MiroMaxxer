#!/usr/bin/env python3
"""MicroMaxxer v0.8 codec training pipeline (model-specific, CPU-only).
Captures post-RoPE K/V from the frozen real 2B model for a fixed token
sequence, then fits the native shared cross-layer int4 codec (RoPE key means,
block scales, PCA subspace, greedy int4 codes, least-squares decoder) and
writes the codec file used by the SHARED KV backend. Original model weights
are never modified. Intended for scripts/v06-safe-run.sh with
MMX_TEST_MEMORY_MAX=1280M."""
import argparse
import ctypes as c
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from v06_common import MMX_OK  # noqa: E402
from v08_common import V08Harness, parse_v08_paths  # noqa: E402

# Prompt prefix + continuation tokens ("The capital of France is" ->
# " Paris.\n...") repeated to give the PCA/greedy fit several positions;
# real model activations are what the codec compresses.
BASE_TOKENS = [760, 6511, 314, 9338, 369, 11751, 13, 198, 760, 6511, 314, 9338,
               369, 11751]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--tokens', type=int, default=36)
    ap.add_argument('--m', type=int, default=64)
    ap.add_argument('--levels', type=int, default=16)
    ap.add_argument('--iters', type=int, default=2)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--lib', default=None)
    ap.add_argument('--capacity', type=int, default=None)
    args = ap.parse_args()
    if args.lib:
        sys.argv = [sys.argv[0], args.lib]
    seq = (BASE_TOKENS * ((args.tokens + len(BASE_TOKENS) - 1) //
                          len(BASE_TOKENS)))[:args.tokens]
    paths = parse_v08_paths()
    h = V08Harness(*paths)
    cap = args.capacity or max(16, len(seq))
    budget = h.budget(total=1 << 30, limits=[
        64 << 20, 8 << 20, 32 << 20, 16 << 20, 64 << 20, 64 << 20,
        128 << 20, 128 << 20, 64 << 20])
    try:
        rc, model, err = h.open_model(budget, capacity=cap)
        assert rc == MMX_OK, f'open err={err}'
        rc, k, v, st = h.capture_kv(model, budget, seq)
        assert rc == MMX_OK, f'capture err={st.error}'
        rc, cst = h.train_codec(k, v, len(seq), args.m, args.levels,
                                args.iters, args.seed, args.out)
        result = dict(out=args.out, tokens=len(seq), m=args.m,
                      levels=args.levels, iters=args.iters, seed=args.seed,
                      status=rc,
                      codec_bytes=cst.codec_bytes,
                      relative_error=cst.relative_error,
                      baseline_error=cst.baseline_error,
                      file_bytes=os.path.getsize(args.out) if rc == 0 else 0)
        print(json.dumps(result, indent=2))
        h.close_model(model)
        assert h.budget_stats(budget).total_current == 0
    finally:
        h.budget_destroy(budget)


if __name__ == '__main__':
    main()
