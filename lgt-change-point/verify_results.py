"""Compare regenerated benchmark results to the committed reference."""
from __future__ import annotations

import csv
import math
from pathlib import Path
import sys

EXACT = ('rho','scenario','method','n','early','eligible','alarms')
NUMERIC = ('threshold','rate','lo','hi','restricted','conditional_median')


def verify(expected: Path, actual: Path) -> None:
    """Require matching schema, identifiers, counts and numerical results."""
    with expected.open(newline='',encoding='utf-8') as f, actual.open(newline='',encoding='utf-8') as g:
        a,b = csv.DictReader(f),csv.DictReader(g)
        if a.fieldnames != b.fieldnames or set(a.fieldnames or []) != set(EXACT+NUMERIC):
            raise ValueError('Result schema differs')
        x,y = list(a),list(b)
    if len(x)!=72 or len(y)!=len(x):
        raise ValueError(f'Expected 72 rows, got {len(x)} and {len(y)}')
    for i,(r,s) in enumerate(zip(x,y)):
        for key in EXACT:
            if r[key]!=s[key]:
                raise ValueError(f'Row {i} {key}: {r[key]} != {s[key]}')
        for key in NUMERIC:
            u,v=float(r[key]),float(s[key])
            if math.isnan(u) and math.isnan(v) and key=='conditional_median':
                continue
            if not math.isclose(u,v,rel_tol=0,abs_tol=5e-6):
                raise ValueError(f'Row {i} {key}: {u} != {v}')
    print(f'Verified {len(x)} result rows')


if __name__=='__main__':
    if len(sys.argv)!=3:
        raise SystemExit('Usage: python verify_results.py EXPECTED ACTUAL')
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
