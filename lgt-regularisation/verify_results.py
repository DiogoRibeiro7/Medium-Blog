"""Verify all deterministic evidence, exact configuration identifiers and choices."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from math import isclose, isfinite


IDENTIFIERS = {'process','dimension','n_train','seed','family','rank','ridge','width',
               'attempts','accepted','backtracks','policy','requested_family','contrast'}


def compare(expected: Path, actual: Path, count: int) -> None:
    """Check schema, row count, exact identifiers, and finite numeric agreement."""
    with expected.open(newline='',encoding='utf-8') as f, actual.open(newline='',encoding='utf-8') as g:
        a,b=csv.DictReader(f),csv.DictReader(g)
        if a.fieldnames!=b.fieldnames or a.fieldnames is None:
            raise ValueError(f'Schema mismatch: {actual}')
        rows_a,rows_b=list(a),list(b)
        if len(rows_a)!=count or len(rows_b)!=count:
            raise ValueError(f'Expected {count} rows: {actual}')
        for i,(r,s) in enumerate(zip(rows_a,rows_b),start=2):
            for k in a.fieldnames:
                if k in IDENTIFIERS:
                    if r[k]!=s[k]:
                        raise ValueError(f'{actual}:{i} identifier {k}: {r[k]} != {s[k]}')
                else:
                    x,y=float(r[k]),float(s[k])
                    if not (isfinite(x) and isfinite(y) and isclose(x,y,abs_tol=5e-6,rel_tol=1e-6)):
                        raise ValueError(f'{actual}:{i} value {k}: {r[k]} != {s[k]}')
        print(f'{actual}: {count} rows verified')


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('expected',type=Path,help='directory containing reference CSVs')
    parser.add_argument('actual',type=Path,help='directory containing reproduced CSVs')
    args=parser.parse_args()
    for name,count in [('results.csv',1600),('selected.csv',160),('effects.csv',840)]:
        compare(args.expected/name,args.actual/name,count)


if __name__=='__main__':
    main()
