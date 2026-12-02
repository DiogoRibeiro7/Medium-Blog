"""Download the Eurostat and INE responses listed in sources.py and check them against the pinned contracts.

    python fetch.py                    # download what is missing, stop if any content changed
    python fetch.py --accept-revision  # keep going after a revision and print the new hashes
    python fetch.py --record           # (maintainer) write the two contracts owned by this folder

Contracts, all in ../data_sources/ and all recorded in the data registry (DiogoRibeiro7/data):

* eurostat-urban-audit-cities-fuas.json: Eurostat serves identical bytes for identical data, so the
  pin is the SHA-256 of the file.
* ine-portugal-centre-users-homes.json and ine-portugal-municipal-infrastructure.json (shared with
  portugal-infrastructure-saturation): INE stamps every response with its extraction time, so the pin
  is a content hash of the indicator code, INE's last-update date and the data block.

Since 1 December 2026 the three contracts are canonical: each file's ``url`` is an exact response stored in
the data registry (datasets/<source>-2026-12-01) at a fixed commit, and ``source_url`` is the live query it
came from. A revision of the live API therefore cannot change or stop this run. ``--record`` still downloads
from the live queries, for a maintainer who wants to move to a new vintage (which then gets a new snapshot).

Nothing is committed here: data/ is rebuilt at each run and ignored by git.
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

from sources import EUROSTAT, INE_NEW, INE_SHARED, eurostat_url, ine_url

HERE = Path(__file__).resolve().parent
SOURCES = HERE.parent / "data_sources"
EU_CONTRACT = SOURCES / "eurostat-urban-audit-cities-fuas.json"
INE_CONTRACT = SOURCES / "ine-portugal-centre-users-homes.json"
SHARED_CONTRACT = SOURCES / "ine-portugal-municipal-infrastructure.json"
RAW = HERE / "data" / "raw"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"


def ine_content_hash(payload: list) -> str:
    head = payload[0]
    core = {"IndicadorCod": head.get("IndicadorCod"), "DataUltimoAtualizacao": head.get("DataUltimoAtualizacao"), "Dados": head.get("Dados")}
    blob = json.dumps(core, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def download(address: str, ine: bool, tries: int = 6) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(address, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=240) as r:
                body = r.read()
            payload = json.loads(body)
            if ine and "Dados" not in payload[0]:
                raise RuntimeError(f"INE refused the query: {payload[0]}")
            if not ine and "value" not in payload:
                raise RuntimeError(f"Eurostat returned no values: {str(payload)[:200]}")
            return body
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            if attempt == tries - 1:
                raise RuntimeError(f"{address}: {e}") from e
            time.sleep(6 * (attempt + 1))
    raise RuntimeError(address)


def plan() -> list[dict]:
    """One entry per file: where it goes, where it comes from, how it is hashed, what it should hash to."""
    shared = {f["path"]: f for f in json.loads(SHARED_CONTRACT.read_text())["files"]}
    eu = {f["path"]: f for f in json.loads(EU_CONTRACT.read_text())["files"]} if EU_CONTRACT.exists() else {}
    ine = {f["path"]: f for f in json.loads(INE_CONTRACT.read_text())["files"]} if INE_CONTRACT.exists() else {}
    out = []
    for label, dataset, query, about in EUROSTAT:
        rel = f"data/raw/{label}.json"
        out.append(
            {
                "rel": rel,
                "url": eu.get(rel, {}).get("url") or eurostat_url(dataset, query),
                "source": eurostat_url(dataset, query),
                "ine": False,
                "expected": eu.get(rel, {}).get("sha256"),
                "meta": {"dataset": dataset, "query": query, "about": about},
            }
        )
    for label in INE_SHARED:
        rel = f"data/raw/{label}.json"
        f = shared[rel]
        out.append({"rel": rel, "url": f["url"], "source": f.get("source_url", f["url"]), "ine": True, "expected": f["content_sha256"], "meta": None})
    for label, code, dims, about in INE_NEW:
        rel = f"data/raw/{label}.json"
        out.append(
            {
                "rel": rel,
                "url": ine.get(rel, {}).get("url") or ine_url(code, dims),
                "source": ine_url(code, dims),
                "ine": True,
                "expected": ine.get(rel, {}).get("content_sha256"),
                "meta": {"indicator": code, "about": about},
            }
        )
    return out


def file_hash(path: Path, ine: bool) -> str:
    body = path.read_bytes()
    return ine_content_hash(json.loads(body)) if ine else hashlib.sha256(body).hexdigest()


def record() -> int:
    items = plan()
    eu_files, ine_files = [], []
    for it in items:
        path = HERE / it["rel"]
        if it["meta"] is None:
            continue
        if it["ine"]:
            payload = json.loads(path.read_bytes())
            ine_files.append(
                {
                    "path": it["rel"],
                    **it["meta"],
                    "url": it["source"],
                    "ine_last_updated": payload[0].get("DataUltimoAtualizacao"),
                    "content_sha256": ine_content_hash(payload),
                }
            )
        else:
            body = path.read_bytes()
            eu_files.append(
                {
                    "path": it["rel"],
                    **it["meta"],
                    "url": it["source"],
                    "eurostat_updated": json.loads(body).get("updated"),
                    "bytes": len(body),
                    "sha256": hashlib.sha256(body).hexdigest(),
                }
            )
    for contract, files in [(EU_CONTRACT, eu_files), (INE_CONTRACT, ine_files)]:
        c = json.loads(contract.read_text()) if contract.exists() else {}
        c["files"] = files
        contract.write_text(json.dumps(c, indent=2, ensure_ascii=False) + "\n")
        print(f"recorded {len(files)} files in {contract.name}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accept-revision", action="store_true")
    ap.add_argument("--record", action="store_true")
    args = ap.parse_args()
    if args.record:
        return record()
    RAW.mkdir(parents=True, exist_ok=True)
    changed = 0
    items = plan()
    for it in items:
        path = HERE / it["rel"]
        if path.exists() and it["expected"] and file_hash(path, it["ine"]) == it["expected"]:
            print(f"ok       {it['rel']}")
            continue
        body = download(it["url"], it["ine"])
        tmp = path.with_suffix(".part")
        tmp.write_bytes(body)
        tmp.replace(path)
        got = file_hash(path, it["ine"])
        if it["expected"] and got != it["expected"]:
            changed += 1
            print(f"REVISED  {it['rel']}: sha256 {got} (pinned {it['expected']})", file=sys.stderr)
        else:
            print(f"fetched  {it['rel']} ({len(body):,} bytes)")
        time.sleep(1.5)
    if changed and not args.accept_revision:
        print(f"{changed} response(s) differ from the pinned vintage; rerun with --accept-revision to use them", file=sys.stderr)
        return 1
    pinned = sum(1 for it in items if it["expected"])
    print(f"{pinned - changed} of {len(items)} responses match the pinned hashes; {len(items) - pinned} have no pin yet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
