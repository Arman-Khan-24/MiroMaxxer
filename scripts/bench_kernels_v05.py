#!/usr/bin/env python3
"""Repeated synthetic scalar/auto comparison. Run only in a lead-granted slot.

Measures native compute_ns separately from end-to-end wall_ns. Warm synthetic
files only; not model inference, cold-storage throughput, or tokens/second.
"""
import argparse
import json
from pathlib import Path
import statistics
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from test_kernels_v05 import Engine, fixture, check_close


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library', type=Path)
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--rows', type=int, default=64)
    parser.add_argument('--cols', type=int, default=2048)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 3 or not 1 <= args.rows <= 256 or args.cols not in (2048, 6144):
        parser.error('repeats >=3, rows 1..256, cols 2048 or 6144 required')
    engine = Engine(args.library)
    report = {'schema': 'mmx-kernels-v05-v1', 'scope': 'synthetic warm streamed matvec',
              'avx2_available': bool(engine.lib.mmx_kernel_avx2_available_v05()),
              'baseline': 'original v04 scalar via MMX_FORCE_SCALAR=1', 'cases': []}
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'weights.bin'
        for kind in (0, 2, 3):
            for positions in (1, 2, 4):
                raw, x, expected = fixture(kind, args.cols, args.rows, positions)
                path.write_bytes(b'pad' + raw)
                samples = {'scalar': [], 'auto': []}
                for repeat in range(-1, args.repeats):
                    # One unrecorded warmup pair; alternate order to reduce drift bias.
                    for scalar in ((True, False) if repeat % 2 else (False, True)):
                        rc, y, stats, selected = engine.run(path, len(raw), kind, args.cols,
                            args.rows, positions, x, scalar, tile=65536, workers=1)
                        if rc:
                            raise RuntimeError(f'matvec failed: {rc}')
                        check_close(y, expected)
                        if repeat >= 0:
                            samples['scalar' if scalar else 'auto'].append({
                                'wall_ns': stats.wall_ns, 'compute_ns': stats.compute_ns,
                                'avx2_selected': bool(selected)})
                medians = {mode: {key: statistics.median(s[key] for s in values)
                           for key in ('wall_ns', 'compute_ns')} for mode, values in samples.items()}
                report['cases'].append({'type': kind, 'cols': args.cols, 'rows': args.rows,
                    'positions': positions, 'samples': samples, 'median': medians,
                    'speedup': {key: medians['scalar'][key] / max(1, medians['auto'][key])
                                for key in ('wall_ns', 'compute_ns')}})
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
