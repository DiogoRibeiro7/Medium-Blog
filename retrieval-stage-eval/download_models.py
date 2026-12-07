"""Download every model at its pinned revision before the run, and time each download.

    python download_models.py [--allow-unpinned]

Prints the resolved revision of any model that ``config.json`` leaves unpinned (only with
``--allow-unpinned``) as a ``PIN`` line, and the seconds each download took.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-unpinned", action="store_true")
    args = ap.parse_args()
    from huggingface_hub import HfApi, snapshot_download

    for spec in [*CONFIG["encoders"], CONFIG["reranker"]]:
        rev = spec["revision"]
        if not rev:
            if not args.allow_unpinned:
                print(f"{spec['repo']}: no pinned revision", file=sys.stderr)
                return 1
            rev = HfApi().model_info(spec["repo"]).sha
            print("PIN " + json.dumps({"repo": spec["repo"], "revision": rev}), flush=True)
        t = time.perf_counter()
        path = snapshot_download(
            spec["repo"], revision=rev, allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model"]
        )
        size = sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())
        print(f"{spec['repo']} @ {rev[:12]}: {size / 1e6:,.0f} MB in {time.perf_counter() - t:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
