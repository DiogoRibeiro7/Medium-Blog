"""Download the sources for the fossil-plant closure study, check them against the pinned contract, build the tables.

    python fetch.py build      # writes derived/ (EIA-860 generator tables for 2001, 2011 and 2025, the BNetzA list)
    python fetch.py probe      # lists the files, sheets and first rows (used once, to learn the layouts)

Sources (nothing is committed to this repository), pinned in ../data_sources/fossil-plant-closures.json:

- United States: EIA-860, Annual Electric Generator Report, for 2001 (dBase files), 2011 and 2025 (Excel), with
  the generators that were operable, and those retired, at each date. 2001 gives each unit's fuel at the start of
  the window, so that a coal unit later converted to gas is still counted as coal.
- Germany: Bundesnetzagentur, Kraftwerksliste (data from the Marktstammdatenregister, 5 November 2026): every
  generating unit at a site of 10 MW or more, in operation, in reserve or closed since 2011, with its year of
  commissioning and its year of closure.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import struct
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
CONTRACT = HERE.parent / "data_sources" / "fossil-plant-closures.json"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"


def download(url: str, dest: Path, tries: int = 4) -> str:
    """Stream ``url`` to ``dest``; return the final URL."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            dest.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
                return r.geturl()
        except Exception as e:
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(url)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def fetch_all(log: list[str]) -> dict[str, Path]:
    """Download every pinned file that is not already cached, and check size and SHA-256 of all of them."""
    contract = json.loads(CONTRACT.read_text())
    paths = {}
    for f in contract["files"]:
        dest = CACHE / f["path"]
        if not dest.exists() or dest.stat().st_size != f["bytes"]:
            download(f["url"], dest)
        got = sha256(dest)
        if dest.stat().st_size != f["bytes"] or got != f["sha256"]:
            raise RuntimeError(
                f"{f['path']}: {dest.stat().st_size} bytes, sha256 {got}; the contract pins {f['bytes']} bytes,"
                f" sha256 {f['sha256']}. The provider has replaced the file: review it and update the contract."
            )
        log.append(f"verified {f['path']}: {f['bytes']} bytes, sha256 {got}")
        paths[f["path"]] = dest
    return paths


def read_dbf(data: bytes) -> pd.DataFrame:
    """Read a dBase III table (the format of the EIA-860 files before 2004) into text and numeric columns."""
    nrec, hlen, rlen = struct.unpack("<IHH", data[4:12])
    fields, pos = [], 32
    while data[pos] != 0x0D:
        name = data[pos : pos + 11].split(b"\0")[0].decode("ascii", "replace")
        fields.append((name, chr(data[pos + 11]), data[pos + 16]))
        pos += 32
    rows = []
    for i in range(nrec):
        rec = data[hlen + i * rlen : hlen + (i + 1) * rlen]
        if rec[:1] == b"*":
            continue
        p, row = 1, []
        for _, _, length in fields:
            row.append(rec[p : p + length].decode("latin-1").strip())
            p += length
        rows.append(row)
    df = pd.DataFrame(rows, columns=[f[0] for f in fields])
    for name, kind, _ in fields:
        if kind in "NF":
            df[name] = pd.to_numeric(df[name], errors="coerce")
    return df


def read_sheet(data: bytes, sheet: str, marker: str) -> pd.DataFrame:
    """Read an Excel sheet whose header is the first row containing ``marker``."""
    raw = pd.read_excel(io.BytesIO(data), sheet_name=sheet, header=None, dtype=str)
    hdr = next(i for i in range(min(30, len(raw))) if raw.iloc[i].astype(str).str.strip().eq(marker).any())
    df = raw.iloc[hdr + 1 :].copy()
    df.columns = [str(c).strip() for c in raw.iloc[hdr]]
    return df.dropna(how="all").reset_index(drop=True)


def eia2001(path: Path, log: list[str]) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        g = read_dbf(z.read("GENY01.dbf"))
    log.append(f"EIA-860 2001 GENY01: {len(g)} generators, fields {list(g.columns)}")
    for c in g.columns:
        if g[c].dtype == object and g[c].nunique() < 60:
            log.append(f"  {c}: {g[c].value_counts().head(40).to_dict()}")
    return g


def eia2011(path: Path, log: list[str]) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        data = z.read("GeneratorY2011.xlsx")
    parts = []
    for sheet in ("operable", "retired & canceled"):
        d = read_sheet(data, sheet, "PLANT_CODE")
        d["sheet"] = sheet
        parts.append(d)
        log.append(f"EIA-860 2011 {sheet}: {len(d)} generators")
    keep = [
        "PLANT_CODE", "GENERATOR_ID", "PRIME_MOVER", "STATUS", "NAMEPLATE", "OPERATING_MONTH", "OPERATING_YEAR",
        "RETIREMENT_MONTH", "RETIREMENT_YEAR", "ENERGY_SOURCE_1", "PLANNED_RETIREMENT_YEAR", "sheet",
    ]  # fmt: skip
    g = pd.concat(parts, ignore_index=True)
    return g[[c for c in keep if c in g.columns]]


def eia2025(path: Path, log: list[str]) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if "3_1_Generator" in n)
        data = z.read(name)
    parts = []
    for sheet in ("Operable", "Retired and Canceled"):
        d = read_sheet(data, sheet, "Plant Code")
        d["sheet"] = sheet
        parts.append(d)
        log.append(f"EIA-860 2025 {sheet}: {len(d)} generators")
    g = pd.concat(parts, ignore_index=True)
    g.columns = [" ".join(c.split()) for c in g.columns]
    log.append(f"  2025 columns: {list(g.columns)}")
    keep = [
        "Utility Name", "Plant Code", "Plant Name", "State", "Generator ID", "Technology", "Prime Mover",
        "Nameplate Capacity (MW)", "Summer Capacity (MW)", "Status", "Operating Month", "Operating Year",
        "Retirement Month", "Retirement Year", "Planned Retirement Month", "Planned Retirement Year",
        "Associated with Combined Heat and Power", "Sector Name", "Energy Source 1", "Energy Source 2",
        "Subcritical Technology?", "Supercritical Technology?", "Ultrasupercritical Technology?", "sheet",
    ]  # fmt: skip
    rto = [c for c in g.columns if c.startswith("RTO/ISO Location")]
    return g[[c for c in keep if c in g.columns] + rto]


def bnetza(path: Path, log: list[str]) -> pd.DataFrame:
    d = read_sheet(path.read_bytes(), "Gesamtkraftwerksliste", "EinheitMastrNummer")
    log.append(f"BNetzA Kraftwerksliste: {len(d)} rows")
    for c in ("Kraftwerksstatus", "Energietraeger", "Hauptbrennstoff", "Technologie_Stromerzeugung"):
        log.append(f"  {c}: {d[c].value_counts().to_dict()}")
    return d


def build(out: Path) -> int:
    log: list[str] = []
    paths = fetch_all(log)
    out.mkdir(parents=True, exist_ok=True)
    eia2001(paths["eia8602001.zip"], log).to_csv(out / "us_eia860_2001.csv.gz", index=False)
    eia2011(paths["eia8602011.zip"], log).to_csv(out / "us_eia860_2011.csv.gz", index=False)
    eia2025(paths["eia8602025.zip"], log).to_csv(out / "us_eia860_2025.csv.gz", index=False)
    bnetza(paths["bnetza_kraftwerksliste_2026-11-05.xlsx"], log).to_csv(out / "de_kraftwerksliste.csv.gz", index=False)
    (out / "build_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    return 0


def probe(out: Path) -> int:
    """Sheets and first rows of every pinned file (kept to document how the layouts were learned)."""
    log: list[str] = []
    paths = fetch_all(log)
    for name, p in paths.items():
        log.append(f"FILE {name}")
        if zipfile.is_zipfile(p) and not name.endswith(".xlsx"):
            with zipfile.ZipFile(p) as z:
                log.extend(f"  entry {i.filename} {i.file_size}" for i in z.infolist())
        else:
            for sheet, df in pd.read_excel(p, sheet_name=None, header=None, nrows=10).items():
                log.append(f"  SHEET {sheet}: " + " / ".join(" | ".join(map(str, r))[:300] for r in df.values[:8]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "probe"])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.command == "build":
        return build(a.out or HERE / "derived")
    return probe(a.out or HERE / "probe")


if __name__ == "__main__":
    sys.exit(main())
