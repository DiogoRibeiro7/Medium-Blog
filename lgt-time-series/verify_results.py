"""Verify rerun CSV results against the committed, independent local benchmark."""
from __future__ import annotations

import csv
from pathlib import Path
import sys
import numpy as np

from experiment import METRICS


def load(path: Path) -> list[dict[str, str]]:
    """Load a result file and reject unexpected schema or missing entries."""
    with path.open(newline='', encoding='utf-8') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ['process', 'seed', 'model', 'selected', *METRICS]:
            raise ValueError(f'Unexpected schema in {path}')
        rows = list(reader)
    if not rows or any(not v for row in rows for v in row.values()):
        raise ValueError(f'Empty or incomplete results in {path}')
    return rows


def verify(expected: Path, actual: Path) -> None:
    """Check exact experimental identities and approximate finite numeric values."""
    reference, reproduced = load(expected), load(actual)
    if len(reference) != len(reproduced):
        raise ValueError('Different row counts')
    for i, (a, b) in enumerate(zip(reference, reproduced, strict=True)):
        for name in ('process', 'seed', 'model', 'selected'):
            if a[name] != b[name]:
                raise ValueError(f'Row {i}: {name} differs: {a[name]} vs {b[name]}')
        x = np.array([float(a[m]) for m in METRICS])
        y = np.array([float(b[m]) for m in METRICS])
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f'Row {i}: non-finite numeric value')
        np.testing.assert_allclose(x, y, atol=5e-6, rtol=0, err_msg=f'Row {i}')
    print(f'Verified {len(reference)} result rows')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('Usage: python verify_results.py expected.csv actual.csv')
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
