"""Compare regenerated summary files with committed numerical evidence.

    python check_results.py results/sims_summary.txt results/premise_summary.txt results/forward_summary.txt

Ordinary numbers retain the existing absolute (0.05) or relative (2%) tolerance.
Scientific notation is parsed as a single number and compared relatively, without
an absolute floor that could hide orders-of-magnitude discrepancies. For explicitly
labelled positive p-values at or below 1e-8, allow 5% relative drift in the extreme
tail, where small machine-dependent changes in fits can amplify tail differences.
Text, verdicts and crossing the 0.05 p-value threshold must still agree.
"""

from __future__ import annotations

from decimal import Decimal
import re
import subprocess
import sys

NUM: re.Pattern[str] = re.compile(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?")
P_VALUE_PREFIX: re.Pattern[str] = re.compile(r"\bp(?:[<>]0)?\s*(?:=\s*)?$")
TAIL_LIMIT: Decimal = Decimal("1e-8")
TAIL_REL_TOL: Decimal = Decimal("0.05")
SIGNIFICANCE_LEVEL: Decimal = Decimal("0.05")


def committed(path: str) -> str:
    """Read the baseline summary from the current Git commit."""
    return subprocess.run(["git", "show", f"HEAD:./{path}"], capture_output=True, text=True, check=True).stdout


def numbers_agree(old: re.Match[str], new: re.Match[str], abs_tol: float, rel_tol: float) -> bool:
    """Compare whole numeric tokens, with a bounded extreme-tail exception."""
    x, y = old.group(), new.group()
    # Decimal avoids underflow when comparing extremely small scientific notation.
    a, b = Decimal(x), Decimal(y)
    delta, scale = abs(a - b), max(abs(a), abs(b))
    is_p = bool(P_VALUE_PREFIX.search(old.string[:old.start()])) and bool(
        P_VALUE_PREFIX.search(new.string[:new.start()])
    )
    if is_p:
        if not (0 <= a <= 1 and 0 <= b <= 1):
            return False
        if (a < SIGNIFICANCE_LEVEL) != (b < SIGNIFICANCE_LEVEL):
            return False
        if 0 < a <= TAIL_LIMIT and 0 < b <= TAIL_LIMIT:
            return delta <= TAIL_REL_TOL * scale
    relative = Decimal(str(rel_tol)) * scale
    if "e" in x.lower() or "e" in y.lower():
        return delta <= relative
    return delta <= max(Decimal(str(abs_tol)), relative)


def compare(old: str, new: str, abs_tol: float = 0.05, rel_tol: float = 0.02) -> list[str]:
    """Return differences outside the documented comparison policy."""
    problems: list[str] = []
    old_lines, new_lines = old.splitlines(), new.splitlines()
    if len(old_lines) != len(new_lines):
        return [f"line count {len(old_lines)} -> {len(new_lines)}"]
    for i, (a, b) in enumerate(zip(old_lines, new_lines), start=1):
        if a == b:
            continue
        if NUM.sub("#", a) != NUM.sub("#", b):
            problems.append(f"line {i}: text differs\n  - {a}\n  + {b}")
            continue
        for x, y in zip(NUM.finditer(a), NUM.finditer(b), strict=True):
            if not numbers_agree(x, y, abs_tol, rel_tol):
                problems.append(f"line {i}: {x.group()} -> {y.group()}\n  - {a}\n  + {b}")
                break
    return problems


def main(paths: list[str]) -> int:
    """Compare each named file against Git and fail if discrepancies remain."""
    bad = 0
    for path in paths:
        with open(path, encoding="utf-8") as f:
            new = f.read()
        old = committed(path)
        if old != new:
            print(f"{path}: differs from the committed version")
        for p in compare(old, new):
            print(f"{path}: {p}")
            bad += 1
    if bad:
        print(f"{bad} difference(s) beyond tolerance")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
