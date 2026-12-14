"""Compare a regenerated result table with the committed reference."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


IDENTIFIERS = {'process', 'seed', 'model', 'selected'}


# The v1 table was produced with NumPy's AVX-512 kernels and OpenBLAS's SkylakeX kernels. On a runner without
# AVX-512 the same code drifts by up to 2.1e-5 (December 2026), with an identical printed summary, which the
# workflow also compares exactly. The tolerance covers that drift with a margin.
TOLERANCE = 5e-5


def verify(expected: Path, actual: Path, tolerance: float = TOLERANCE) -> int:
    """Require matching schema, identities, discrete choices and close numeric values."""
    with expected.open(newline='', encoding='utf-8') as f, actual.open(newline='', encoding='utf-8') as g:
        er, ar = csv.DictReader(f), csv.DictReader(g)
        if er.fieldnames != ar.fieldnames or er.fieldnames is None:
            raise AssertionError('Schema mismatch')
        fields = er.fieldnames
        e, a = list(er), list(ar)
    if len(e) != 90 or len(a) != len(e):
        raise AssertionError(f'Expected 90 rows, found {len(e)} and {len(a)}')
    for i, (left, right) in enumerate(zip(e, a), 1):
        for key in fields:
            x, y = left[key], right[key]
            if key in IDENTIFIERS:
                if x != y:
                    raise AssertionError(f'Row {i} {key}: {x} != {y}')
                continue
            u, v = float(x), float(y)
            if math.isnan(u) and math.isnan(v) and key == 'invalid' and left['process'] == 'Gaussian':
                continue
            if not (math.isfinite(u) and math.isfinite(v) and abs(u-v) <= tolerance):
                raise AssertionError(f'Row {i} {key}: {u} != {v}')
    return len(a)


def main() -> None:
    """Command-line reproduction check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('expected', type=Path)
    parser.add_argument('actual', type=Path)
    args = parser.parse_args()
    print(f'Verified {verify(args.expected, args.actual)} result rows')


if __name__ == '__main__':
    main()
