"""Resolve pinned data for this study using the shared research data adapter."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Preserve the project entry point and allow a separate platform Python."""
    here = Path(__file__).resolve().parent
    helper = here.parent / "scripts" / "research_mixed_data.py"
    python = os.environ.get("DPL_PLATFORM_PYTHON", sys.executable)
    arguments = sys.argv[1:] if argv is None else argv
    command = [python, str(helper), here.name, *arguments]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
