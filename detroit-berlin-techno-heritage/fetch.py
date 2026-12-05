"""Resolve this article's exact canonical inputs through the shared research cache."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    """Preserve the fetch entry point while delegating data access to the platform."""
    helper = HERE.parent / "scripts" / "research_inputs.py"
    return subprocess.run(
        [sys.executable, str(helper), "--project", HERE.name, *sys.argv[1:]], check=False
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
