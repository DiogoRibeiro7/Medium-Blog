"""Require two same-host smoke runs to agree byte for byte on results and candidates."""
import sys
from pathlib import Path

first, second = map(Path, sys.argv[1:3])
for name in ("results.tsv", "candidates.tsv"):
    if (first/name).read_bytes() != (second/name).read_bytes():
        raise SystemExit(f"Replay mismatch: {name}")
print("Smoke replay identical: results.tsv, candidates.tsv")
