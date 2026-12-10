"""The variance formula Mathlib proves over ℝ, evaluated in 64-bit floats.

Mathlib proves Var[X] = E[X²] - E[X]² for real numbers (`variance_eq_sub`) and that a
variance is never negative (`variance_nonneg`). Over IEEE 754 doubles the one-pass formula
loses digits when the data sit far from zero, and can even come out negative.
Writes analysis/float_gap.txt.

The data are the four values 4, 7, 13 and 16 shifted by a growing offset. Their population
variance is 22.5 at every offset.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = (4.0, 7.0, 13.0, 16.0)
OFFSETS = (0.0, 1e6, 1e8, 1e9, 1e10)


def one_pass(xs: list[float]) -> float:
    """E[X²] - E[X]², the textbook formula, in floats."""
    n = len(xs)
    mean = sum(xs) / n
    return sum(v * v for v in xs) / n - mean * mean


def one_pass_numpy(xs: list[float]) -> float:
    """The same formula with NumPy, which sums pairwise rather than left to right."""
    a = np.array(xs)
    return float(np.mean(a**2) - np.mean(a) ** 2)


def two_pass(xs: list[float]) -> float:
    """Mean first, then the mean squared deviation, in floats."""
    n = len(xs)
    mean = sum(xs) / n
    return sum((v - mean) ** 2 for v in xs) / n


def exact(xs: list[float]) -> Fraction:
    """The same population variance in exact rational arithmetic."""
    q = [Fraction(v) for v in xs]
    mean = sum(q) / len(q)
    return sum((v - mean) ** 2 for v in q) / len(q)


def main() -> None:
    lines = [
        "Population variance of 4, 7, 13, 16 shifted by an offset (true value 22.5)",
        "one-pass = E[X^2] - E[X]^2 (Mathlib: variance_eq_sub), two-pass = mean squared deviation",
        f"{'offset':>8}  {'one-pass, Python':>17}  {'one-pass, NumPy':>16}  {'two-pass':>9}  {'exact':>6}",
    ]
    for off in OFFSETS:
        xs = [off + b for b in BASE]
        lines.append(
            f"{off:>8.0e}  {one_pass(xs):>17}  {one_pass_numpy(xs):>16}  "
            f"{two_pass(xs):>9}  {float(exact(xs)):>6}"
        )
    text = "\n".join(lines) + "\n"
    (HERE / "float_gap.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
