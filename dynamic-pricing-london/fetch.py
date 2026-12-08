"""Download and verify the Low Carbon London files, and reduce the readings to monthly Parquet files.

    python fetch.py   # check both files against the contract and build derived/readings/<YYYY-MM>.parquet

Both files are pinned by URL, size and SHA-256 in ``../data_sources/dynamic-pricing-london.json``:

- ``LCL-FullData.zip``: one CSV, 167,932,474 half-hourly readings of 5,566 households from November 2011 to February
  2014, with the household id, its tariff group (``Std``, the flat rate, or ``ToU``, the dynamic tariff of 2013), the
  time stamp and the kWh of the half hour. The archive is compressed with Deflate64, which Python's zipfile cannot
  read, so it is streamed through Info-ZIP's ``unzip``.
- ``Tariffs.xlsx``: the price signal (High, Low or Normal) of every half hour of 2013.

The readings are reduced to one Parquet file a month with a household code, a half-hour index counted from
1 November 2011 and the kWh, keeping only time stamps on the half-hour grid. Nothing is committed: the files are rebuilt
on every run, or restored from the workflow cache.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent / "data_sources" / "dynamic-pricing-london.json"
CACHE = HERE / ".cache"
DERIVED = HERE / "derived"
READINGS = DERIVED / "readings"
ORIGIN = "2011-11-01 00:00:00"  # half-hour index 0
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Medium-Blog/dynamic-pricing-london (dfr@esmad.ipp.pt)"}
CHUNK = 5_000_000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, tries: int = 6) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=1800) as r:
                with tmp.open("wb") as fh:
                    while block := r.read(1 << 22):
                        fh.write(block)
            tmp.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e!r}") from e
            time.sleep(20 * (attempt + 1))


def check(entry: dict, path: Path) -> None:
    got = sha256(path)
    if path.stat().st_size != entry["bytes"] or got != entry["sha256"]:
        raise RuntimeError(
            f"{entry['path']}: {path.stat().st_size} bytes, sha256 {got}; the contract pins {entry['bytes']} bytes,"
            f" sha256 {entry['sha256']}. The provider has replaced the file: review it and update the contract."
        )


def key(files: list[dict]) -> str:
    """A fingerprint of the pinned readings file and of this reduction, stored next to the monthly files."""
    pins = sorted((e["path"], e["sha256"]) for e in files if e["path"].startswith("lcl/"))
    return hashlib.sha256(json.dumps([pins, ORIGIN, CHUNK]).encode()).hexdigest()


def reduce_readings(zip_path: Path) -> dict:
    """Stream the CSV out of the archive and write one Parquet file a month (household code, half hour, kWh)."""
    import pandas as pd

    listing = subprocess.run(["unzip", "-Z1", str(zip_path)], capture_output=True, text=True, check=True)
    name = listing.stdout.split()[0]
    if READINGS.exists():
        shutil.rmtree(READINGS)
    parts = DERIVED / "parts"
    if parts.exists():
        shutil.rmtree(parts)
    parts.mkdir(parents=True)
    codes: dict[str, int] = {}
    groups: dict[str, str] = {}
    log = {"rows": 0, "null_kwh": 0, "off_grid": 0, "duplicates": 0}
    origin = pd.Timestamp(ORIGIN)
    proc = subprocess.Popen(["unzip", "-p", str(zip_path), name], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    reader = pd.read_csv(
        io.TextIOWrapper(proc.stdout, encoding="utf-8"),
        header=0,
        names=["id", "tariff", "ts", "kwh"],
        dtype={"id": "string", "tariff": "string", "ts": "string", "kwh": "string"},
        chunksize=CHUNK,
    )
    for i, c in enumerate(reader):
        log["rows"] += len(c)
        for lcl, tariff in c[["id", "tariff"]].drop_duplicates().itertuples(index=False):
            if lcl not in codes:
                codes[lcl] = len(codes)
                groups[lcl] = tariff
            elif groups[lcl] != tariff:
                raise RuntimeError(f"{lcl} appears under two tariff groups")
        on_grid = c.ts.str.slice(14, 19).isin(["00:00", "30:00"])
        log["off_grid"] += int((~on_grid).sum())
        c = c[on_grid]
        kwh = pd.to_numeric(c.kwh.str.strip(), errors="coerce").astype("float32")
        log["null_kwh"] += int(kwh.isna().sum())
        ts = pd.to_datetime(c.ts.str.slice(0, 19), format="%Y-%m-%d %H:%M:%S")
        out = pd.DataFrame(
            {
                "hh": c.id.map(codes).astype("int16").to_numpy(),
                "t": ((ts - origin) // pd.Timedelta(minutes=30)).astype("int32").to_numpy(),
                "kwh": kwh.to_numpy(),
                "month": ts.dt.strftime("%Y-%m").to_numpy(),
            }
        )
        for month, part in out.groupby("month"):
            d = parts / str(month)
            d.mkdir(exist_ok=True)
            part.drop(columns="month").to_parquet(d / f"{i:04d}.parquet", index=False)
        print(f"chunk {i}: {log['rows']:,} rows", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"unzip exited with {proc.returncode}")
    READINGS.mkdir(parents=True)
    for d in sorted(parts.iterdir()):
        m = pd.concat([pd.read_parquet(p) for p in sorted(d.iterdir())], ignore_index=True)
        m = m.sort_values(["hh", "t"], kind="stable")
        dup = m.duplicated(["hh", "t"])
        log["duplicates"] += int(dup.sum())
        m[~dup].to_parquet(READINGS / f"{d.name}.parquet", index=False, compression="zstd")
    shutil.rmtree(parts)
    pd.DataFrame({"hh": list(codes.values()), "id": list(codes), "group": [groups[k] for k in codes]}).to_parquet(
        DERIVED / "households.parquet", index=False
    )
    log["households"] = len(codes)
    return log


def fetch_all() -> dict[str, Path]:
    """Download what is missing, check both files against the contract and reduce the readings once per pin."""
    files = json.loads(CONTRACT.read_text())["files"]
    marker = DERIVED / "readings.key"
    want = key(files)
    reduced = marker.exists() and marker.read_text().strip() == want and READINGS.exists()
    for e in files:
        if reduced and e["path"].startswith("lcl/"):
            continue  # the monthly files were built from these pinned bytes (see key)
        path = CACHE / e["path"]
        if not path.exists():
            download(e["url"], path)
        check(e, path)
    if not reduced:
        DERIVED.mkdir(exist_ok=True)
        log = reduce_readings(CACHE / "lcl" / "LCL-FullData.zip")
        (DERIVED / "readings_log.json").write_text(json.dumps(log, indent=2) + "\n")
        marker.write_text(want + "\n")
    return {
        "tariffs": CACHE / "tariffs" / "Tariffs.xlsx",
        "readings": READINGS,
        "households": DERIVED / "households.parquet",
        "log": DERIVED / "readings_log.json",
    }


def main() -> int:
    paths = fetch_all()
    print(json.loads(paths["log"].read_text()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
