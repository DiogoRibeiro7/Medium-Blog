"""Compare deterministic experiment rows against the pinned reference."""
from __future__ import annotations

import csv
import math
from pathlib import Path
import sys


def verify(expected: Path, actual: Path) -> None:
    """Require exact row order/settings and finite numerical agreement."""
    with expected.open(newline='',encoding='utf-8') as f:
        a=list(csv.DictReader(f))
    with actual.open(newline='',encoding='utf-8') as f:
        b=list(csv.DictReader(f))
    if len(a)!=100 or len(b)!=100:
        raise ValueError(f'Expected 100 rows, got {len(a)}, {len(b)}')
    for i,(x,y) in enumerate(zip(a,b),1):
        if x.keys()!=y.keys():
            raise ValueError(f'Column mismatch at row {i}')
        for k,v in x.items():
            if k in ('process','seed','model','selected'):
                ok=v==y[k]
            else:
                r,s=float(v),float(y[k])
                ok=math.isfinite(r) and math.isfinite(s) and math.isclose(r,s,rel_tol=1e-6,abs_tol=5e-6)
            if not ok:
                raise ValueError(f'Row {i} {k}: {v} != {y[k]}')
    print('Verified 100 deterministic result rows.')


if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('Usage: python verify_results.py expected.csv results.csv')
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
