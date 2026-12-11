"""Compare regenerated real-data result tables (tab-separated) with the committed references.

Usage: python verify_real.py EXPECTED ACTUAL [EXPECTED ACTUAL ...]

Every pair must have the same columns and rows in the same order. Values that parse as numbers
must agree within an absolute tolerance of 5e-6 (both NaN also agrees); all other values, such as
model names, groups and selected settings, must be identical.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def verify(expected: Path, actual: Path, tolerance: float = 5e-6) -> int:
    with expected.open(newline='', encoding='utf-8') as f, actual.open(newline='', encoding='utf-8') as g:
        er, ar = csv.DictReader(f, delimiter='\t'), csv.DictReader(g, delimiter='\t')
        if er.fieldnames is None or er.fieldnames != ar.fieldnames:
            raise AssertionError(f'{actual.name}: columns differ from {expected.name}')
        fields = er.fieldnames
        e, a = list(er), list(ar)
    if not e or len(a) != len(e):
        raise AssertionError(f'{actual.name}: {len(a)} rows, expected {len(e)}')
    for i, (left, right) in enumerate(zip(e, a), 1):
        for key in fields:
            x, y = left[key], right[key]
            u, v = number(x), number(y)
            if u is None or v is None:
                if x != y:
                    raise AssertionError(f'{actual.name} row {i} {key}: {x!r} != {y!r}')
            elif not ((math.isnan(u) and math.isnan(v)) or abs(u-v) <= tolerance):
                raise AssertionError(f'{actual.name} row {i} {key}: {u} != {v}')
    return len(a)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('paths', nargs='+', type=Path)
    args = parser.parse_args()
    if len(args.paths) % 2:
        parser.error('give EXPECTED ACTUAL pairs')
    for expected, actual in zip(args.paths[::2], args.paths[1::2]):
        print(f'Verified {verify(expected, actual)} rows of {actual.name}')


if __name__ == '__main__':
    main()
