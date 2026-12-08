"""Resolve the canonical inputs and verify the separately frozen study forecast."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY_COMMIT = "aa85afce3b60145b1c2aecd2ad3743bb3a9236a5"
STUDY_SHA256 = "46636d6548b5a1d09242bae1e778d7d4050dfc1a5cac6f11365dcdfc69eaf5cb"
STUDY_SIZE = 92779
STUDY_PATH = HERE / "data" / "portugal-gdp-bayesian-revision" / "forecast_2027-03.json"
STUDY_URL = (
    "https://raw.githubusercontent.com/DiogoRibeiro7/portugal-gdp-bayesian-revision/"
    f"{STUDY_COMMIT}/preregistration/forecast_2027-03.json"
)
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"


def download(url: str, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(url)


def verified(body: bytes) -> bool:
    """Check both original pins without normalising or rewriting the bytes."""
    return len(body) == STUDY_SIZE and hashlib.sha256(body).hexdigest() == STUDY_SHA256


def fetch_study(*, allow_download: bool = False) -> int:
    """Reuse a verified forecast, or explicitly retrieve it from its pinned commit."""
    if STUDY_PATH.exists():
        if not verified(STUDY_PATH.read_bytes()):
            print("Local forecast differs from its original pin; investigate before removing it.", file=sys.stderr)
            return 1
        print("Verified local frozen forecast.")
        return 0
    if not allow_download:
        print("Frozen forecast missing; supply the verified local file or explicitly use --fetch-study.", file=sys.stderr)
        return 1

    body = download(STUDY_URL)
    if not verified(body):
        print("Downloaded forecast differs from its original pin.", file=sys.stderr)
        return 1
    STUDY_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = STUDY_PATH.with_suffix(".json.part")
    try:
        temporary.write_bytes(body)
        temporary.replace(STUDY_PATH)
    finally:
        temporary.unlink(missing_ok=True)
    print("Verified frozen forecast from its pinned study commit.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Resolve registry data using the platform; do not implicitly download the forecast."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--backend", choices=("offline", "r2", "registry"), default="offline")
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--fetch-study", action="store_true", help="explicitly retrieve the pinned forecast if missing")
    args = parser.parse_args(argv)
    helper = HERE.parent / "scripts" / "research_data.py"
    python = os.environ.get("DPL_PLATFORM_PYTHON", sys.executable)
    command = [python, str(helper), HERE.name, "--backend", args.backend]
    if args.cache_root is not None:
        command.extend(["--cache-root", str(args.cache_root)])
    result = subprocess.run(command, check=False)
    if result.returncode:
        return result.returncode
    return fetch_study(allow_download=args.fetch_study)


if __name__ == "__main__":
    raise SystemExit(main())
