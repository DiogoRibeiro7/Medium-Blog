"""Verify deterministic evidence identifiers and floating-point reproducibility."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import math


FILES: dict[str, tuple[int, tuple[str,...]]] = {
    'results.csv': (680, ('process','dimension','seed','method','setting','attempts','accepted','candidate_evaluations')),
    'selected.csv': (220, ('requested','process','dimension','seed','method','setting','attempts','accepted','candidate_evaluations')),
    'steps.csv': (2400, ('process','dimension','seed','method','attempt','width','candidates','accepted','tau','backtracks')),
    'initial.csv': (100, ('process','dimension','seed','width')),
}


def verify(expected: Path, actual: Path) -> None:
    """Require exact row identity and numerical agreement in all four artifacts."""
    for name,(n,keys) in FILES.items():
        with (expected/name).open(newline='',encoding='utf-8') as f, (actual/name).open(newline='',encoding='utf-8') as g:
            a,b=csv.DictReader(f),csv.DictReader(g)
            if a.fieldnames!=b.fieldnames or a.fieldnames is None:
                raise ValueError(f'{name}: mismatched columns')
            ar,br=list(a),list(b)
            if len(ar)!=n or len(br)!=n:
                raise ValueError(f'{name}: expected {n} rows, got {len(ar)}/{len(br)}')
            for i,(x,y) in enumerate(zip(ar,br),2):
                for key in a.fieldnames:
                    if key in keys:
                        if x[key]!=y[key]:
                            raise ValueError(f'{name}:{i}:{key}: {x[key]} != {y[key]}')
                    elif not math.isclose(float(x[key]),float(y[key]),rel_tol=1e-6,abs_tol=5e-6):
                        raise ValueError(f'{name}:{i}:{key}: {x[key]} != {y[key]}')
        print(f'{name}: {n} rows verified')


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('expected',type=Path);parser.add_argument('actual',type=Path)
    args=parser.parse_args();verify(args.expected,args.actual)


if __name__=='__main__': main()
