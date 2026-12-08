"""Check deterministic smoke evidence separately from timing and RSS."""
from __future__ import annotations
import sys
from pathlib import Path
for name in ("results.csv", "candidates.csv"):
    if (Path(sys.argv[1])/name).read_bytes() != (Path(sys.argv[2])/name).read_bytes():
        raise SystemExit(f"Deterministic smoke replay mismatch: {name}")
print("Repeated isolated smoke runs reproduced results and candidate records byte for byte.")
