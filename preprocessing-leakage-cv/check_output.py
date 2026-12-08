"""Compare a rerun of analysis.py with the committed output.txt, allowing for floating-point differences.

The text must match line by line, and so must every number to within a tolerance. Different processors and BLAS
builds round differently, and an iterative solver or a nearest-neighbour tie can land a few thousandths away on
another machine.

    python check_output.py output.txt rerun.txt

Tolerances: decimals within 0.02 or 2% of the larger value, integers within 2 or 2%.
Exits with status 1 and prints every line that differs by more.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")
DECIMAL_TOL = 0.02
INTEGER_TOL = 2
RELATIVE_TOL = 0.02
EPSILON = 1e-9  # so that a printed difference of exactly the tolerance, such as 0.63 against 0.61, passes


def close(a: str, b: str) -> bool:
    """True if two number tokens agree within the tolerance for their kind."""
    x, y = float(a), float(b)
    scale = RELATIVE_TOL * max(abs(x), abs(y))
    if "." in a or "." in b or "e" in a.lower() or "e" in b.lower():
        return abs(x - y) <= max(DECIMAL_TOL, scale) + EPSILON
    return abs(x - y) <= max(INTEGER_TOL, scale) + EPSILON


def compare(expected: list[str], actual: list[str]) -> list[str]:
    """Descriptions of the lines that differ beyond the tolerances."""
    problems = []
    if len(expected) != len(actual):
        problems.append(f"line count {len(expected)} != {len(actual)}")
    for i, (e, a) in enumerate(zip(expected, actual, strict=False), start=1):
        if NUMBER.sub("#", e) != NUMBER.sub("#", a):
            problems.append(f"line {i}: text differs\n  - {e}\n  + {a}")
            continue
        for p, q in zip(NUMBER.findall(e), NUMBER.findall(a), strict=True):
            if not close(p, q):
                problems.append(f"line {i}: {p} != {q}\n  - {e}\n  + {a}")
                break
    return problems


def main() -> None:
    expected, actual = (Path(p).read_text().splitlines() for p in sys.argv[1:3])
    problems = compare(expected, actual)
    for p in problems:
        print(p)
    if problems:
        sys.exit(1)
    print(f"{len(expected)} lines agree within the tolerances")


if __name__ == "__main__":
    main()
