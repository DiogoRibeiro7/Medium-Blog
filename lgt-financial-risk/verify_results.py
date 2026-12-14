"""Compare regenerated benchmark rows against pinned evidence."""
from __future__ import annotations

import csv
import math
from pathlib import Path
import sys

from experiment import METRICS

NUMERIC=set(METRICS)
# The v1 table was produced with NumPy's AVX-512 kernels and OpenBLAS's SkylakeX kernels. On a runner without
# AVX-512 the same code drifts by up to 2.1e-5 (December 2026), with an identical printed summary, which the
# workflow also compares exactly. The tolerance covers that drift with a margin.
TOLERANCE=5e-5


def verify(expected: Path,actual: Path) -> None:
    """Require matching schema, identities, discrete choices and numeric results."""
    with expected.open(newline='',encoding='utf-8') as a, actual.open(newline='',encoding='utf-8') as b:
        ar,br=csv.DictReader(a),csv.DictReader(b)
        if ar.fieldnames!=br.fieldnames: raise ValueError('Different schemas')
        x,y=list(ar),list(br)
    if len(x)!=80 or len(y)!=len(x): raise ValueError('Expected 80 matching result rows')
    for i,(u,v) in enumerate(zip(x,y)):
        for k in u:
            if k in NUMERIC:
                if not math.isclose(float(u[k]),float(v[k]),rel_tol=0.,abs_tol=TOLERANCE): raise ValueError(f'Row {i}, {k}: {u[k]} != {v[k]}')
            elif u[k]!=v[k]: raise ValueError(f'Row {i}, {k}: {u[k]} != {v[k]}')
    print(f'Verified {len(x)} result rows')


if __name__=='__main__':
    if len(sys.argv)!=3: raise SystemExit('Usage: python verify_results.py expected.csv results.csv')
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
