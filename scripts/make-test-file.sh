#!/usr/bin/env bash
set -euo pipefail
python3 - "${1:-$HOME/.cache/micromaxxer-test-512m.bin}" "${2:-512}" "${3:-20261230}" <<'PYGEN'
import sys, random, os, hashlib
from pathlib import Path
out=Path(sys.argv[1]); size=int(sys.argv[2]); seed=int(sys.argv[3])
if not 1 <= size <= 4096: raise SystemExit('size-MiB must be 1..4096')
out.parent.mkdir(parents=True, exist_ok=True)
rng=random.Random(seed); digest=hashlib.sha256(); nonzero=positive=negative=0
with out.open('xb') as f:
    for _ in range(size):
        data=rng.randbytes(1024*1024)
        f.write(data); digest.update(data)
        nonzero += len(data)-data.count(0)
        positive += sum(data.count(i) for i in range(1,128))
        negative += sum(data.count(i) for i in range(128,256))
    f.flush(); os.fsync(f.fileno())
assert out.stat().st_size == size*1024*1024
assert nonzero > size*1024*1024*0.99 and positive and negative
print(f'Created: {out}; bytes={out.stat().st_size}; seed={seed}; nonzero={nonzero}; positive={positive}; negative={negative}; SHA256={digest.hexdigest()}')
PYGEN
