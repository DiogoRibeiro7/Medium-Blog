"""Check all deterministic rows and calibrated operating counts."""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

IDENTIFIERS = ('process','seed','scenario','method')
COUNTS = ('n_null','n_alt','fp','tp')


def load(path: Path) -> dict[tuple[str,...],dict[str,str]]:
    """Read unique model/seed/scenario rows with explicit expected count."""
    with path.open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=440:
        raise ValueError(f'{path}: expected 440 rows, got {len(rows)}')
    result={tuple(r[k] for k in IDENTIFIERS):r for r in rows}
    if len(result)!=len(rows):
        raise ValueError(f'{path}: duplicate identifiers')
    return result


def verify(expected: Path, actual: Path) -> None:
    """Require exact identifiers and counts; tolerate small floating-point drift."""
    a,b=load(expected),load(actual)
    if a.keys()!=b.keys():
        raise ValueError('Different row identifiers')
    for key in a:
        if a[key].keys()!=b[key].keys():
            raise ValueError(f'{key}: different columns')
        for col,x in a[key].items():
            y=b[key][col]
            if col in IDENTIFIERS or col in COUNTS:
                if x!=y: raise ValueError(f'{key}, {col}: {x} != {y}')
            else:
                v,w=float(x),float(y)
                if math.isnan(v) and math.isnan(w) and col=='precision05': continue
                if not math.isclose(v,w,rel_tol=1e-7,abs_tol=5e-6):
                    raise ValueError(f'{key}, {col}: {x} != {y}')
    print(f'Verified {len(a)} rows, exact operating counts and numerical scores.')


if __name__=='__main__':
    if len(sys.argv)!=3: raise SystemExit('Usage: python verify_results.py expected.csv results.csv')
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
