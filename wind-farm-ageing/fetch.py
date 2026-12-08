"""Download the sources for the wind-farm ageing study, check them against the pinned contract, build the tables.

    python fetch.py build      # writes derived/ (Danish register files, EIA tables, PNNL plant years, weather index)
    python fetch.py probe      # lists the files, sheets and first rows (used once, to learn the layouts)

Sources (nothing is committed to this repository):

- Denmark: Energistyrelsen, Stamdataregister for vindkraftanlæg (master data register of wind turbines):
  current turbines, park production, and turbines decommissioned more than three years ago.
- United States: EIA-923 (generation by plant and month) and EIA-860 (plant and generator data).

``build`` downloads each file from the URL in ../data_sources/wind-farm-ageing.json: the copies stored in the data
registry for the Danish files and the 2025 EIA files, which the providers replace or move, and EIA's archive for the
other years. ``probe`` still reads the providers' own links.
- PNNL wind plant configurations and simulated capacity factors (the archive pinned for wind-solar-droughts,
  reused from that study's Actions cache).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"

ENS = {
    "ens_vinddata.xlsx": "https://ens.dk/media/8748/download",
    "ens_parkproduktion.xlsx": "https://ens.dk/media/8747/download",
    "ens_historiske_vinddata.xlsx": "https://ens.dk/media/8746/download",
}
EIA923_BASE = "https://www.eia.gov/electricity/data/eia923"
EIA860 = {"eia8602025.zip": "https://www.eia.gov/electricity/data/eia860/xls/eia8602025.zip"}


def eia923_url(year: int) -> str:
    """Current year under /xls/, earlier years under /archive/xls/; before 2008 the files are f906920."""
    name = f"f906920_{year}.zip" if year <= 2007 else f"f923_{year}.zip"
    folder = "xls" if year == 2025 else "archive/xls"
    return f"{EIA923_BASE}/{folder}/{name}"


EIA923_YEARS = range(2001, 2026)
EIA = {**{eia923_url(y).rsplit("/", 1)[-1]: eia923_url(y) for y in EIA923_YEARS}, **EIA860}
PART1 = HERE.parent / "wind-solar-droughts"
PNNL = PART1 / ".cache" / "pnnl_tgw-gen-historical_v1.2.0.zip"
READING = PART1 / ".cache" / "reading_ERA5_energy_hourly.zip"


def download(url: str, dest: Path, tries: int = 4) -> tuple[str, str]:
    """Stream ``url`` to ``dest``; return the final URL and content type."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            dest.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
                return r.geturl(), r.headers.get("Content-Type", "")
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


def excel_heads(data: bytes, name: str, rows: int = 8) -> list[str]:
    import pandas as pd

    out = []
    try:
        book = pd.ExcelFile(io.BytesIO(data))
    except Exception as e:
        return [f"    cannot open {name} as Excel: {e}"]
    for sh in book.sheet_names:
        df = book.parse(sh, header=None, nrows=rows)
        full = book.parse(sh, header=None, usecols=[0])
        out.append(f"  SHEET {sh!r}: {len(full)} rows, {df.shape[1]} columns")
        for i, row in df.iterrows():
            cells = [str(c)[:28] for c in row.tolist()]
            out.append(f"    r{i}: " + " | ".join(cells)[:1500])
    return out


def probe(out: Path) -> int:
    rep: list[str] = []
    for name, url in {**ENS, **EIA}.items():
        dest = CACHE / name
        try:
            final, ctype = download(url, dest)
            rep.append(f"FILE {name}: {dest.stat().st_size} bytes, sha256 {sha256(dest)}, from {final} ({ctype})")
            data = dest.read_bytes()
            if zipfile.is_zipfile(dest) and not name.endswith(".xlsx"):
                with zipfile.ZipFile(dest) as z:
                    for i in z.infolist():
                        rep.append(f"  entry {i.filename} {i.file_size}")
                    for i in z.infolist():
                        if i.filename.lower().endswith((".xlsx", ".xls")) and (
                            "Schedule_2_3_4_5" in i.filename
                            or "3_2_Wind" in i.filename
                            or "2___Plant" in i.filename
                            or "3_1_Generator" in i.filename
                            or name.startswith("f9")
                        ):
                            rep.append(f"  EXCEL {i.filename}")
                            rep += excel_heads(z.read(i.filename), i.filename, rows=7)
            else:
                rep += excel_heads(data, name, rows=10)
        except Exception as e:
            rep.append(f"FILE {name} failed: {type(e).__name__}: {e}")
    if PNNL.exists():
        with zipfile.ZipFile(PNNL) as z:
            for n in z.namelist():
                if n.endswith("eia_wind_configs.csv"):
                    with z.open(n) as fh:
                        text = io.TextIOWrapper(fh, encoding="utf-8")
                        for k, line in enumerate(text):
                            if k > 4:
                                break
                            rep.append(f"  PNNL {n} r{k}: {line.rstrip()[:1500]}")
    else:
        rep.append(f"PNNL archive not in cache at {PNNL}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.txt").write_text("\n".join(rep) + "\n")
    for i in range(0, len(rep), 200):
        print("\n".join(rep[i : i + 200]))
    return 0


# --------------------------------------------------------------------------------------------------
# Build: compact tables from the raw files
# --------------------------------------------------------------------------------------------------


def find_header(df_raw, must: str = "plant id", max_rows: int = 12) -> int:
    """Index of the first row whose cells include ``must`` (case-insensitive, spaces ignored)."""
    key = must.replace(" ", "").lower()
    for i in range(min(max_rows, len(df_raw))):
        cells = [str(c).replace(" ", "").replace("\n", "").lower() for c in df_raw.iloc[i].tolist()]
        if any(key == c or c.startswith(key) for c in cells):
            return i
    raise ValueError(f"no header row containing {must!r}")


def norm(c) -> str:
    return " ".join(str(c).replace("\n", " ").split()).strip().lower()


def eia923_wind(path: Path, year: int, log: list[str]):
    """Wind rows (fuel code WND) of the generation-and-fuel page: plant id, annual and monthly net generation."""
    import pandas as pd

    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.lower().endswith((".xls", ".xlsx"))]
        # the generation-and-fuel workbook: first by its usual names, then any workbook with that sheet
        pref = [n for n in names if "2_3_4_5" in n.replace(" ", "_") or "f906920" in n.lower() or "eia923" in n.lower()]
        book, name, sheet = None, None, None
        for n in sorted(pref, key=len) + [n for n in names if n not in pref]:
            try:
                b = pd.ExcelFile(io.BytesIO(z.read(n)))
            except Exception:
                continue
            sh = [x for x in b.sheet_names if "generation" in x.lower() and "fuel" in x.lower()]
            if sh:
                book, name, sheet = b, n, sh[0]
                break
        if book is None:
            raise ValueError(f"no generation-and-fuel sheet in {names}")
    raw = book.parse(sheet, header=None, nrows=15)
    h = find_header(raw)
    df = book.parse(sheet, header=h)
    df.columns = [norm(c) for c in df.columns]
    pid = next(c for c in df.columns if c in ("plant id", "plant_id"))
    fuel = next(c for c in df.columns if "reported" in c and "fuel" in c and "code" in c)
    tot = [c for c in df.columns if "net generation" in c and "megawatthours" in c]
    months = [c for c in df.columns if c.startswith("netgen")]
    w = df[df[fuel].astype(str).str.strip().str.upper() == "WND"].copy()
    out = pd.DataFrame({"year": year, "plant_id": pd.to_numeric(w[pid], errors="coerce")})
    out["net_mwh"] = pd.to_numeric(w[tot[0]], errors="coerce") if tot else float("nan")
    for k, c in enumerate(months[:12], start=1):
        out[f"m{k:02d}"] = pd.to_numeric(w[c], errors="coerce")
    out = out.dropna(subset=["plant_id"]).groupby(["year", "plant_id"], as_index=False).sum(min_count=1)
    log.append(
        f"EIA-923 {year}: {name} / {sheet!r}, header row {h}, plant {pid!r}, fuel {fuel!r}, annual {tot[:1]},"
        f" {len(months)} monthly columns, {len(out)} wind plants, {out.net_mwh.sum() / 1e6:.1f} TWh"
    )
    return out


def eia860_tables(path: Path, log: list[str]):
    """Wind generators (operable and retired) and the wind schedule of EIA-860."""
    import pandas as pd

    gens, wind = [], []
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            low = n.lower()
            if not low.endswith((".xlsx", ".xls")):
                continue
            if "3_1_generator" in low or "3_2_wind" in low:
                book = pd.ExcelFile(io.BytesIO(z.read(n)))
                for sh in book.sheet_names:
                    raw = book.parse(sh, header=None, nrows=6)
                    try:
                        h = find_header(raw, "plant code", 6)
                    except ValueError:
                        continue
                    df = book.parse(sh, header=h)
                    df.columns = [norm(c) for c in df.columns]
                    df["sheet"] = sh
                    log.append(f"EIA-860 {n} / {sh!r}: header row {h}, {len(df)} rows; columns {list(df.columns)}")
                    if "3_1_generator" in low:
                        pm = next((c for c in df.columns if c == "prime mover"), None)
                        if pm is not None:
                            gens.append(df[df[pm].astype(str).str.strip().isin(["WT", "WS"])])
                    else:
                        wind.append(df)
    g = pd.concat(gens, ignore_index=True)
    w = pd.concat(wind, ignore_index=True)
    log.append(f"EIA-860 wind generators: {len(g)} rows; wind schedule: {len(w)} rows")
    return g, w


def pnnl_wind_annual(path: Path, log: list[str]):
    """Annual mean simulated capacity factor of every PNNL wind plant (uncorrected wind files), plus configs."""
    import pandas as pd

    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        cfg_name = next(n for n in names if n.endswith("/wind/eia_wind_configs.csv"))
        with z.open(cfg_name) as fh:
            cfg = pd.read_csv(fh)
        keep = [c for c in cfg.columns if not c.startswith(("wind_farm_", "wind_turbine_powercurve"))]
        cfg = cfg[keep]
        files = sorted(n for n in names if re.search(r"/wind/historical/wind_gen_cf_\d{4}\.csv$", n))
        rows = []
        for n in files:
            yr = int(re.search(r"(\d{4})\.csv$", n).group(1))
            with z.open(n) as fh:
                df = pd.read_csv(fh, index_col=0)
            m = df.mean(axis=0)
            rows.append(pd.DataFrame({"plant_code_unique": m.index.astype(str), "year": yr, "sim_cf": m.values}))
    ann = pd.concat(rows, ignore_index=True)
    log.append(f"PNNL wind: {len(cfg)} configured plants, {len(files)} years, {len(ann)} plant-years")
    return cfg, ann


def dk_weather_index(log: list[str]):
    """Denmark's simulated wind capacity factor by year (2017 fleet, ERA5), from the University of Reading archive
    pinned for wind-solar-droughts: hourly values averaged to UTC days, then days averaged to years."""
    import importlib.util

    import pandas as pd

    # the Part 1 reader of the Reading archive, loaded by path (both scripts are called fetch.py)
    spec = importlib.util.spec_from_file_location("part1_fetch", PART1 / "fetch.py")
    part1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(part1)

    with zipfile.ZipFile(READING) as z:
        daily = part1.reading_daily(z, log)
    dk = daily[daily.region == "Denmark"].copy()
    dk["year"] = pd.to_datetime(dk["date"]).dt.year
    out = dk.groupby("year", as_index=False).agg(wind_cf=("wind_cf", "mean"), days=("wind_cf", "count"))
    log.append(f"Denmark weather index: {len(out)} years, {out.year.min()}-{out.year.max()}")
    return out


CONTRACT = HERE.parent / "data_sources" / "wind-farm-ageing.json"


def build(out: Path) -> int:
    import json
    import shutil

    import pandas as pd

    log: list[str] = []
    out.mkdir(parents=True, exist_ok=True)
    pins = {f["path"]: f for f in json.loads(CONTRACT.read_text())["files"]}
    for name in {**ENS, **EIA}:
        dest = CACHE / name
        pin = pins[name]
        url = pin["url"]  # the contract's URL: a registry copy for files the providers replace, else the provider
        if not (dest.exists() and dest.stat().st_size == pin["bytes"]):
            download(url, dest)
        size, digest = dest.stat().st_size, sha256(dest)
        log.append(f"FILE {name}: {size} bytes, sha256 {digest}, url {url}")
        if size != pin["bytes"] or digest != pin["sha256"]:
            raise RuntimeError(f"{name} differs from the pinned contract ({pin['bytes']} bytes, {pin['sha256']})")
    # Danish register: raw files go along unchanged (4 MB in all), with the head of each sheet in the log
    for name in ENS:
        shutil.copy(CACHE / name, out / name)
        log += [f"HEAD {name}"] + excel_heads((CACHE / name).read_bytes(), name, rows=4)
    frames = []
    for y in EIA923_YEARS:
        name = eia923_url(y).rsplit("/", 1)[-1]
        try:
            frames.append(eia923_wind(CACHE / name, y, log))
        except Exception as e:
            log.append(f"EIA-923 {y} failed: {type(e).__name__}: {e}")
    pd.concat(frames, ignore_index=True).to_csv(out / "us_eia923_wind.csv.gz", index=False)
    g, w = eia860_tables(CACHE / "eia8602025.zip", log)
    g.to_csv(out / "us_eia860_wind_generators.csv.gz", index=False)
    w.to_csv(out / "us_eia860_wind_schedule.csv.gz", index=False)
    if READING.exists():
        dk_weather_index(log).to_csv(out / "dk_weather_index.csv", index=False)
    else:
        log.append(f"Reading archive missing at {READING}")
    if PNNL.exists():
        cfg, ann = pnnl_wind_annual(PNNL, log)
        cfg.to_csv(out / "us_pnnl_wind_configs.csv.gz", index=False)
        ann.to_csv(out / "us_pnnl_wind_annual.csv.gz", index=False, float_format="%.5f")
    else:
        log.append(f"PNNL archive missing at {PNNL}")
    (out / "build_log.txt").write_text("\n".join(log) + "\n")
    for i in range(0, len(log), 200):
        print("\n".join(log[i : i + 200]))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["probe", "build"])
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.action == "probe":
        return probe(a.out or HERE / "probe")
    return build(a.out or HERE / "derived")


if __name__ == "__main__":
    sys.exit(main())
