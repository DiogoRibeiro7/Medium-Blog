"""Download and verify the sources of the outage study, and reduce the EAGLE-I records to small tables.

    python fetch.py

EAGLE-I years already reduced in ``derived/`` (for example restored from the workflow cache, whose key is the hash
of the contract) are not downloaded again.

Every file in ``../data_sources/outage-extreme-days.json`` is pinned by URL, size and SHA-256. The EIA-861 zips and
the CEER reports are kept in ``.cache/``. The twelve EAGLE-I yearly files (11.7 GB) are downloaded one at a time,
checked, reduced with DuckDB to

- ``derived/eaglei_state_hour.parquet``: customer-minutes interrupted and the largest simultaneous number of
  customers out, by state and UTC hour;
- ``derived/eaglei_national.parquet``: customers out in the whole country at every 15-minute snapshot;
- ``derived/eaglei_counties.parquet``: the number of counties with at least one record, by state and year;

and deleted. Nothing is committed: the tables are rebuilt on every run, or restored from the workflow cache.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent / "data_sources" / "outage-extreme-days.json"
CACHE = HERE / ".cache"
DERIVED = HERE / "derived"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Medium-Blog/outage-extreme-days (dfr@esmad.ipp.pt)"}
MINUTES_PER_SNAPSHOT = 15


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, tries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=1800) as r, tmp.open("wb") as fh:
                while block := r.read(1 << 22):
                    fh.write(block)
            tmp.replace(dest)
            return
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt + 1} for {url}: {e}", flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"could not download {url}")


def verified(entry: dict, path: Path) -> bool:
    return path.exists() and path.stat().st_size == entry["bytes"] and sha256(path) == entry["sha256"]


def fetch(entry: dict) -> Path:
    path = CACHE / entry["path"]
    if not verified(entry, path):
        download(entry["url"], path)
        if not verified(entry, path):
            raise RuntimeError(f"{entry['path']}: size or SHA-256 differs from the contract")
    return path


def reduce_eaglei(path: Path, year: str) -> None:
    import duckdb

    con = duckdb.connect()
    cols = [c[0] for c in con.execute(f"SELECT * FROM read_csv_auto('{path}') LIMIT 1").description]
    val = "customers_out" if "customers_out" in cols else "sum"
    src = f"read_csv('{path}', header=true, auto_detect=true, sample_size=-1)"
    base = f"""
        SELECT lpad(CAST(fips_code AS VARCHAR), 5, '0') AS fips, state, CAST(run_start_time AS TIMESTAMP) AS t,
               COALESCE(CAST({val} AS DOUBLE), 0) AS out
        FROM {src}
    """
    con.execute(f"CREATE TEMP TABLE r AS {base}")
    snap = "SELECT state, t, SUM(out) AS out FROM r GROUP BY 1, 2"
    con.execute(
        f"""COPY (SELECT state, date_trunc('hour', t) AS hour, SUM(out) * {MINUTES_PER_SNAPSHOT} AS customer_minutes,
                         MAX(out) AS peak_out
                  FROM ({snap}) GROUP BY 1, 2 ORDER BY 1, 2)
            TO '{DERIVED / f"state_hour_{year}.parquet"}' (FORMAT parquet)"""
    )
    con.execute(
        f"""COPY (SELECT t, SUM(out) AS out, COUNT(*) AS counties FROM r GROUP BY 1 ORDER BY 1)
            TO '{DERIVED / f"national_{year}.parquet"}' (FORMAT parquet)"""
    )
    con.execute(
        f"""COPY (SELECT state, {year} AS year, COUNT(DISTINCT fips) AS counties FROM r GROUP BY 1, 2)
            TO '{DERIVED / f"counties_{year}.parquet"}' (FORMAT parquet)"""
    )
    con.close()


def combine() -> None:
    import pandas as pd

    for name in ("state_hour", "national", "counties"):
        parts = sorted(DERIVED.glob(f"{name}_20*.parquet"))
        pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).to_parquet(
            DERIVED / f"eaglei_{name}.parquet", index=False
        )


def fetch_all() -> dict[str, Path]:
    contract = json.loads(CONTRACT.read_text())
    DERIVED.mkdir(exist_ok=True)
    paths: dict[str, Path] = {}
    for entry in contract["files"]:
        name = Path(entry["path"]).name
        if name.startswith("eaglei_outages_"):
            year = name[15:19]
            if (DERIVED / f"state_hour_{year}.parquet").exists():
                continue
            print(f"EAGLE-I {year}: download, check and reduce", flush=True)
            path = fetch(entry)
            reduce_eaglei(path, year)
            path.unlink()
            continue
        paths[entry["path"]] = fetch(entry)
    combine()
    for name in ("state_hour", "national", "counties"):
        paths[f"derived/eaglei_{name}"] = DERIVED / f"eaglei_{name}.parquet"
    return paths


def main() -> int:
    paths = fetch_all()
    print(f"{len(paths)} files verified or built")
    return 0


if __name__ == "__main__":
    sys.exit(main())
