"""Download the Skoltech Anomaly Benchmark (SKAB) at a pinned commit and check it byte for byte.

SKAB (Katser and Kozitsin 2020, doi:10.34740/KAGGLE/DSV/1693952) records eight sensors of a
water-circulation testbed driven by a centrifugal pump, once a second, in 35 runs: one run with
no anomaly and 34 runs with one labelled anomaly each (valve closures, leaks, rotor imbalance,
cavitation, warm water). The files are read from GitHub at commit b2c0d46 of waico/SKAB and
written to data/skab/ (not committed). Every file is checked against the SHA-256 in digests.txt.

    python fetch_data.py            # download what is missing, then verify everything
    python fetch_data.py --check    # verify only; exit 1 if a file is missing or altered
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "skab"
COMMIT = "b2c0d46c2971dcbfe71e26087b6d231998bb91c2"
BASE = f"https://raw.githubusercontent.com/waico/SKAB/{COMMIT}/data/"


def digests():
    out = {}
    for line in (HERE / "digests.txt").read_text().splitlines():
        if line.strip():
            name, sha = line.split()
            out[name] = sha
    return out


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(check_only=False):
    bad = []
    for name, expected in digests().items():
        target = DATA / name
        if not target.exists() and not check_only:
            target.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(BASE + name, timeout=60) as response:
                target.write_bytes(response.read())
        if not target.exists():
            bad.append(f"missing {name}")
        elif sha256(target) != expected:
            bad.append(f"checksum mismatch {name}")
    if bad:
        print("\n".join(bad))
        return 1
    print(f"SKAB at {COMMIT[:7]}: {len(digests())} files verified in {DATA.relative_to(HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(check_only="--check" in sys.argv))
