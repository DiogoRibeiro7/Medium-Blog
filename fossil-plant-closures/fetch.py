"""Download the sources for the fossil-plant closure study, check them against the pinned contract, build the tables.

    python fetch.py build      # writes derived/ (EIA-860 generators for every year 2011-2025, the BNetzA list)
    python fetch.py pin        # downloads every source and writes its size and SHA-256 to derived/pins.json

Sources (nothing is committed to this repository), pinned in ../data_sources/fossil-plant-closures.json:

- United States: EIA-860, Annual Electric Generator Report, every year from 2011 to 2025, with the generators that
  were operable, and those retired, in each year. Every year is needed: a plant whose last generator has retired
  drops out of later files altogether, so a single recent file misses many retirements. 2011 gives each unit's fuel
  at the start of the window, so that a coal unit later converted to gas is still counted as coal.
- Germany: Bundesnetzagentur, Kraftwerksliste (data from the Marktstammdatenregister, 5 November 2026): every
  generating unit at a site of 10 MW or more, in operation, in reserve or closed since 2011, with its year of
  commissioning and its year of closure.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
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


EIA860_URL = "https://www.eia.gov/electricity/data/eia860/{folder}/eia860{y}.zip"
EIA_YEARS = range(2011, 2026)
BNETZA = {
    "bnetza_kraftwerksliste_2026-11-05.xlsx": (
        "https://www.bundesnetzagentur.de/DE/Fachthemen/ElektrizitaetundGas/Versorgungssicherheit/"
        "Erzeugungskapazitaeten/Kraftwerksliste/_DL/Kraftwerksliste.xlsx?__blob=publicationFile&v=18"
    )
}


def sources() -> dict[str, str]:
    """Every file the study uses: the current EIA year sits under /xls/, earlier years under /archive/xls/."""
    eia = {f"eia860{y}.zip": EIA860_URL.format(folder="xls" if y == 2025 else "archive/xls", y=y) for y in EIA_YEARS}
    return {**eia, **BNETZA}


def pin(out: Path) -> int:
    """Download every source and record its size and SHA-256, for the contract."""
    entries = []
    for name, url in sources().items():
        dest = CACHE / name
        if not dest.exists():
            download(url, dest)
        entries.append({"path": name, "url": url, "bytes": dest.stat().st_size, "sha256": sha256(dest)})
    out.mkdir(parents=True, exist_ok=True)
    (out / "pins.json").write_text(json.dumps(entries, indent=2) + "\n")
    print(json.dumps(entries, indent=2))
    return 0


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


def read_sheet(data: bytes, sheet: str, marker: str) -> pd.DataFrame:
    """Read an Excel sheet whose header is the first row containing ``marker``."""
    raw = pd.read_excel(io.BytesIO(data), sheet_name=sheet, header=None, dtype=str)
    hdr = next(i for i in range(min(30, len(raw))) if raw.iloc[i].astype(str).str.strip().eq(marker).any())
    df = raw.iloc[hdr + 1 :].copy()
    df.columns = [str(c).strip() for c in raw.iloc[hdr]]
    return df.dropna(how="all").reset_index(drop=True)


FIELDS = {
    "plant": ("PLANT_CODE", "PLANT_ID", "PLNTCODE"),
    "gen": ("GENERATOR_ID", "GENCODE", "GEN_ID"),
    "status": ("STATUS",),
    "op_year": ("OPERATING_YEAR", "INSVYEAR"),
    "op_month": ("OPERATING_MONTH", "INSVMONTH"),
    "ret_year": ("RETIREMENT_YEAR", "RETIREYEAR"),
    "ret_month": ("RETIREMENT_MONTH", "RETIREMNTH"),
    "planned_ret_year": ("PLANNED_RETIREMENT_YEAR",),
    "fuel": ("ENERGY_SOURCE_1", "ENSOURCE1"),
    "pm": ("PRIME_MOVER", "PRIMEMOVER"),
    "tech": ("TECHNOLOGY",),
    "mw": ("NAMEPLATE_CAPACITY_MW", "NAMEPLATE"),
}


def norm(c: object) -> str:
    return "_".join("".join(ch if ch.isalnum() else " " for ch in str(c).upper()).split())


def eia_year(path: Path, year: int, log: list[str]) -> pd.DataFrame:
    """Every generator in one year's EIA-860 generator file, operable or retired, in common column names."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith((".xlsx", ".xls")) and "generator" in n.lower()]
        if not names:
            raise RuntimeError(f"{path.name}: no generator workbook among {z.namelist()}")
        data = z.read(names[0])
    parts = []
    book = pd.ExcelFile(io.BytesIO(data))
    for sheet in book.sheet_names:
        kind = sheet.lower()
        if "propos" in kind or not any(k in kind for k in ("operable", "exist", "retire")):
            continue
        raw = book.parse(sheet, header=None, dtype=str)
        hdr = next(
            (i for i in range(min(10, len(raw))) if {"PLANT_CODE", "PLANT_ID"} & {norm(c) for c in raw.iloc[i]}),
            None,
        )
        if hdr is None:
            log.append(f"  {year} {sheet}: no header row found")
            continue
        d = raw.iloc[hdr + 1 :].copy()
        d.columns = [norm(c) for c in raw.iloc[hdr]]
        out = pd.DataFrame({"year": year, "sheet": "retired" if "retire" in kind else "operable"}, index=d.index)
        for field, options in FIELDS.items():
            col = next((o for o in options if o in d.columns), None)
            out[field] = d[col] if col else pd.NA
            if col is None and field not in ("tech", "planned_ret_year", "ret_year", "ret_month"):
                log.append(f"  {year} {sheet}: no column for {field}")
        out = out[out.plant.notna()]
        parts.append(out)
        log.append(
            f"  {year} {sheet} ({names[0]}): {len(out)} generators, status {out.status.value_counts().to_dict()}"
        )
    return pd.concat(parts, ignore_index=True)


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
    history = pd.concat([eia_year(paths[f"eia860{y}.zip"], y, log) for y in EIA_YEARS], ignore_index=True)
    history.to_csv(out / "us_eia860_history.csv.gz", index=False)
    eia2025(paths["eia8602025.zip"], log).to_csv(out / "us_eia860_2025.csv.gz", index=False)
    bnetza(paths["bnetza_kraftwerksliste_2026-11-05.xlsx"], log).to_csv(out / "de_kraftwerksliste.csv.gz", index=False)
    (out / "build_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "pin"])
    ap.add_argument("--out", type=Path, default=HERE / "derived")
    a = ap.parse_args(argv)
    return build(a.out) if a.command == "build" else pin(a.out)


if __name__ == "__main__":
    sys.exit(main())
