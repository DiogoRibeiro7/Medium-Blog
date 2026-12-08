"""Compare regenerated benchmark/chain diagnostics against pinned evidence."""
from __future__ import annotations
import csv
import math
from pathlib import Path
import sys

from experiment import METRICS


def verify(expected: Path,actual: Path,rows: int,numeric: set[str]) -> None:
    """Require matching schema, identities, discrete choices and numeric results."""
    with expected.open(newline='',encoding='utf-8') as a, actual.open(newline='',encoding='utf-8') as b:
        ar,br=csv.DictReader(a),csv.DictReader(b)
        if ar.fieldnames!=br.fieldnames: raise ValueError('Different schemas')
        x,y=list(ar),list(br)
    if len(x)!=rows or len(y)!=len(x): raise ValueError(f'Expected {rows} matching result rows')
    for i,(u,v) in enumerate(zip(x,y)):
        for k in u:
            if k in numeric:
                if not math.isclose(float(u[k]),float(v[k]),rel_tol=0.,abs_tol=5e-6): raise ValueError(f'Row {i}, {k}: {u[k]} != {v[k]}')
            elif u[k]!=v[k]: raise ValueError(f'Row {i}, {k}: {u[k]} != {v[k]}')
    print(f'Verified {len(x)} rows: {actual.name}')


if __name__=='__main__':
    if len(sys.argv)!=5: raise SystemExit('Usage: python verify_results.py expected.csv results.csv expected-mcmc.csv mcmc-diagnostics.csv')
    verify(Path(sys.argv[1]),Path(sys.argv[2]),105,set(METRICS))
    verify(Path(sys.argv[3]),Path(sys.argv[4]),5,{'accept','jump_accept','rhat1','rhat2','mode_min','mode_max','mode_train'})
