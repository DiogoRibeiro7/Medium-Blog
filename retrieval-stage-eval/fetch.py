"""Download the BEIR zips, pinned and checked, into data/.

    python fetch.py --dataset scifact
    python fetch.py --all

Each zip is checked twice. Its MD5 must equal the one BEIR publishes in its README at the commit pinned
in ``config.json``. Its size and SHA-256 must equal the ones in the contract
``../data_sources/beir-benchmark-subsets.json``, which pins the external reference in the data
registry (DiogoRibeiro7/data). A file already present with the right checksum is not downloaded again.
A mismatch stops the run.

Before the registry record exists, ``--allow-unpinned`` downloads, checks the MD5 and prints the size
and SHA-256 that the record needs, as ``PIN`` lines.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
CONTRACT = HERE.parent / "data_sources" / "beir-benchmark-subsets.json"
DATA = HERE / "data"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"


def digest(body: bytes, algo: str) -> str:
    return hashlib.new(algo, body).hexdigest()


def download(url: str, tries: int = 6) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=900) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            print(f"retry {attempt + 1} after {e}", flush=True)
            time.sleep(30 * (attempt + 1))
    raise RuntimeError(url)


def contract_files() -> dict[str, dict]:
    if not CONTRACT.exists():
        return {}
    return {Path(f["path"]).stem: f for f in json.loads(CONTRACT.read_text())["files"]}


def fetch(name: str, allow_unpinned: bool) -> bool:
    spec = CONFIG["datasets"][name]
    url = CONFIG["beir"]["url_template"].format(name=name)
    pinned = contract_files().get(name)
    dest = DATA / f"{name}.zip"
    if pinned and dest.exists() and digest(dest.read_bytes(), "sha256") == pinned["sha256"]:
        print(f"ok      {dest.name}")
        return True
    if pinned and pinned["url"] != url:
        print(f"BAD     {name}: contract URL {pinned['url']} differs from config {url}", file=sys.stderr)
        return False
    if not pinned and not allow_unpinned:
        print(f"BAD     {name}: no entry in {CONTRACT.name}; run with --allow-unpinned to discover", file=sys.stderr)
        return False
    body = download(url)
    md5 = digest(body, "md5")
    if md5 != spec["md5"]:
        print(f"BAD     {name}: md5 {md5}, BEIR README says {spec['md5']}", file=sys.stderr)
        return False
    sha = digest(body, "sha256")
    if pinned and (len(body) != pinned["bytes"] or sha != pinned["sha256"]):
        print(
            f"BAD     {name}: {len(body)} bytes, sha256 {sha}; contract {pinned['bytes']} bytes, {pinned['sha256']}",
            file=sys.stderr,
        )
        return False
    DATA.mkdir(exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(body)
    tmp.replace(dest)
    print(f"fetched {dest.name} ({len(body):,} bytes, md5 matches BEIR README)")
    if not pinned:
        print("PIN " + json.dumps({"name": name, "url": url, "bytes": len(body), "md5": md5, "sha256": sha}))
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(CONFIG["datasets"]))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--allow-unpinned", action="store_true")
    args = ap.parse_args()
    names = sorted(CONFIG["datasets"]) if args.all else [args.dataset]
    if names == [None]:
        ap.error("give --dataset or --all")
    ok = [fetch(n, args.allow_unpinned) for n in names]
    print(f"{sum(ok)} of {len(ok)} files checked")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main())
