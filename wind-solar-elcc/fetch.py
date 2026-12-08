"""Download the sources for the capacity-credit study, check them against the pinned contract, build hourly tables.

    python fetch.py pin        # download files the contract lists without a SHA-256, and write their pins
    python fetch.py build      # verify every file against ../data_sources/wind-solar-elcc.json, write derived/

Most files are the same vintage as earlier parts of the series and are pinned with the same URLs, sizes and SHA-256:

- Great Britain: Bloomfield, Brayshaw and Charlton-Perez (2020), "ERA5 derived time series of European
  country-aggregate electricity demand, wind power generation and solar power generation: hourly data from
  1979-2019", University of Reading, doi:10.17864/1947.272 (the archive of Part 1). Hourly weather-dependent
  demand and wind and solar capacity factors for the United Kingdom, the fleets fixed at their 2017 layout.
- Texas, wind and solar: Pacific Northwest National Laboratory, "Hourly wind and solar generation profiles for
  every EIA 2020 plant in the CONUS", v1.2.0, Zenodo record 16414713, CC0 1.0 (the archive of Part 1). The plants
  of the ERCOT balancing authority, weighted by capacity.
- Texas, demand: ERCOT's hourly native load, 2015 to 2025 (the files of Part 4).
- Texas, temperature: ERA5 2 m temperature at Dallas-Fort Worth, Houston and San Antonio through the Open-Meteo
  historical weather API (CC BY 4.0): 2015 to 2025 are the files of Part 4; 1980 to 2014 are new, one file per
  cell and year, used to give ERCOT's demand the same weather years as its wind and solar.

Files already downloaded for Parts 1 and 4 are read from those folders' caches when their pins agree, so the large
archives are not downloaded twice. Nothing downloaded is committed to this repository.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
CONTRACT = HERE.parent / "data_sources" / "wind-solar-elcc.json"
SHARED = [HERE.parent / "wind-solar-droughts" / ".cache", HERE.parent / "merit-order-effect" / ".cache"]
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"
OM = "https://archive-api.open-meteo.com/v1/archive"
PACE = {"archive-api.open-meteo.com": 12.0, "www.ercot.com": 1.0}
LOAD_CELLS = {"tx_dfw": (32.75, -97.00), "tx_hou": (29.75, -95.25), "tx_sa": (29.50, -98.50)}
NEW_YEARS = range(1980, 2015)


def new_t2m_files() -> dict[str, str]:
    """The Open-Meteo files added for this study: 2 m temperature only, one per load cell and year."""
    out = {}
    for y in NEW_YEARS:
        for cell, (lat, lon) in LOAD_CELLS.items():
            out[f"om_t2m_{cell}_{y}.csv"] = (
                f"{OM}?latitude={lat}&longitude={lon}&start_date={y}-01-01&end_date={y}-12-31"
                "&hourly=temperature_2m&models=era5&timezone=GMT&format=csv"
            )
    return out


# ---------------------------------------------------------------- downloading and checking


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def host(url: str) -> str:
    return url.split("/")[2]


def download(url: str, dest: Path, tries: int = 8) -> None:
    """Fetch ``url`` to ``dest``, waiting out rate limits (HTTP 429) and retrying transient failures."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
            tmp.replace(dest)
            return
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode("utf-8", "replace")
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: HTTP {e.code} {msg}") from e
            wait = 900 if "Hourly" in msg else (75 if e.code == 429 else 20 * (attempt + 1))
            print(f"HTTP {e.code} for {dest.name}: {msg.strip()[:120]}; waiting {wait} s", flush=True)
            time.sleep(wait)
        except Exception as e:  # noqa: BLE001 - network errors are retried, then raised
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e!r}") from e
            time.sleep(20 * (attempt + 1))


def download_all(todo: dict[str, str]) -> None:
    """Download ``todo`` (name -> url), one queue per host so each host's pace is kept while hosts run in parallel."""
    queues: dict[str, list[tuple[str, str]]] = {}
    for name, url in todo.items():
        queues.setdefault(host(url), []).append((name, url))
    lock = threading.Lock()

    def run(h: str) -> None:
        for i, (name, url) in enumerate(queues[h]):
            download(url, CACHE / name)
            with lock:
                print(f"{h}: {i + 1}/{len(queues[h])} {name}", flush=True)
            time.sleep(PACE.get(h, 2.0))

    with ThreadPoolExecutor(max_workers=max(1, len(queues))) as ex:
        for f in [ex.submit(run, h) for h in queues]:
            f.result()


def locate(item: dict) -> Path | None:
    """The file in this folder's cache, or in the cache of an earlier part, if its size matches the contract."""
    for d in [CACHE, *SHARED]:
        p = d / item["path"]
        if p.exists() and p.stat().st_size == item.get("bytes", -1):
            return p
    return None


def pin() -> int:
    """Download the files listed without a SHA-256, then write their sizes and SHA-256 into the contract."""
    contract = json.loads(CONTRACT.read_text())
    todo = {f["path"]: f["url"] for f in contract["files"] if "sha256" not in f and not (CACHE / f["path"]).exists()}
    if todo:
        download_all(todo)
    n = 0
    for f in contract["files"]:
        if "sha256" not in f:
            p = CACHE / f["path"]
            f["bytes"], f["sha256"] = p.stat().st_size, sha256(p)
            n += 1
    CONTRACT.write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n")
    print(f"pinned {n} files")
    return 0


def fetch_all(log: list[str]) -> dict[str, Path]:
    """Every pinned file, downloaded if no cache has it, each checked against the contract."""
    files = json.loads(CONTRACT.read_text())["files"]
    unpinned = [f["path"] for f in files if "sha256" not in f]
    if unpinned:
        raise RuntimeError(f"{len(unpinned)} files have no pin; run `python fetch.py pin` first")
    todo = {f["path"]: f["url"] for f in files if locate(f) is None}
    if todo:
        download_all(todo)
    paths = {}
    for f in files:
        p = locate(f)
        got = sha256(p) if p else None
        if p is None or got != f["sha256"]:
            raise RuntimeError(
                f"{f['path']}: sha256 {got}; the contract pins {f['bytes']} bytes, sha256 {f['sha256']}."
                " The provider has replaced the file: review it and update the contract."
            )
        paths[f["path"]] = p
    log.append(f"verified {len(files)} files against the contract")
    return paths


# ---------------------------------------------------------------- Great Britain (Reading archive)


def reading_table(z: zipfile.ZipFile, pattern: str, country: str, log: list[str]) -> pd.Series:
    """One country's hourly series (UTC) from the single CSV of the Reading archive whose name matches ``pattern``."""
    names = [n for n in z.namelist() if n.lower().endswith(".csv") and "__MACOSX" not in n]
    cands = [n for n in names if re.search(pattern, n.rsplit("/", 1)[-1], re.I)]
    if len(cands) != 1:
        raise RuntimeError(f"{len(cands)} files match {pattern!r}: {cands}; files: {names}")
    name = cands[0]
    with z.open(name) as fh:
        df = pd.read_csv(fh)
    tcol = df.columns[0]
    t = pd.DatetimeIndex(pd.to_datetime(df[tcol], format="%Y-%m-%d %H:%M:%S"))
    if not (t.is_unique and t.is_monotonic_increasing and (t[1:] - t[:-1] == pd.Timedelta(hours=1)).all()):
        raise RuntimeError(f"{name}: stamps are not a regular hourly sequence")
    col = [c for c in df.columns[1:] if re.search(country, c, re.I)]
    if len(col) != 1:
        raise RuntimeError(f"{name}: columns matching {country!r}: {col}")
    s = pd.Series(pd.to_numeric(df[col[0]], errors="coerce").to_numpy(), index=t, name=col[0])
    log.append(
        f"UK from {name.rsplit('/', 1)[-1]}: column {col[0]}, {s.notna().sum()} hours, {t.min()} to {t.max()},"
        f" mean {s.mean():.4f}, max {s.max():.4f}"
    )
    return s


def great_britain(paths: dict[str, Path], log: list[str]) -> pd.DataFrame:
    """Demand (GW, with weekday and holiday effects), wind and solar capacity factors of the United Kingdom, UTC."""
    with zipfile.ZipFile(paths["reading_ERA5_energy_hourly.zip"]) as z:
        demand = reading_table(z, r"^ERA5_full_demand_.*hourly\.csv$", r"^United_Kingdom_", log)
        wind = reading_table(z, r"^ERA5_wind_power_capacity_factor_.*\.csv$", r"_United_Kingdom_", log)
        solar = reading_table(z, r"^ERA5_solar_power_capacity_factor_.*hourly\.csv$", r"^United_Kingdom_", log)
    df = pd.DataFrame({"demand": demand, "wind_cf": wind, "solar_cf": solar})
    df.index.name = "time_utc"
    return df[(df.index >= "1980-01-01") & (df.index < "2020-01-01")]


# ---------------------------------------------------------------- Texas (PNNL archive, ERCOT, ERA5)


def ercot_plants(paths: dict[str, Path], log: list[str]) -> pd.DataFrame:
    """Capacity-weighted hourly capacity factors (UTC hour start) of the ERCOT plants in the PNNL archive."""
    out = {}
    with zipfile.ZipFile(paths["pnnl_tgw-gen-historical_v1.2.0.zip"]) as z:
        names = z.namelist()
        for tech in ("wind", "solar"):
            cfg_name = next(n for n in names if n.endswith(f"/{tech}/eia_{tech}_configs.csv"))
            with z.open(cfg_name) as fh:
                cfg = pd.read_csv(fh, usecols=["plant_code_unique", "ba", "system_capacity"])
            cfg["plant_code_unique"] = cfg["plant_code_unique"].astype(str)
            cfg = cfg[(cfg["ba"] == "ERCO") & ~cfg["plant_code_unique"].duplicated()]
            cap = cfg.set_index("plant_code_unique")["system_capacity"].astype(float)
            log.append(f"ERCOT {tech}: {len(cap)} plants, {cap.sum() / 1e6:.2f} GW in EIA-860 2020")
            bc = [n for n in names if re.search(rf"/{tech}/historical_bc/{tech}_gen_cf_\d{{4}}_bc\.csv$", n)]
            raw = [n for n in names if re.search(rf"/{tech}/historical/{tech}_gen_cf_\d{{4}}\.csv$", n)]
            files = sorted(bc) if bc else sorted(raw)
            log.append(f"ERCOT {tech}: {'bias-corrected' if bc else 'uncorrected'} files, {len(files)} years")
            parts = []
            for n in files:
                with z.open(n) as fh:
                    df = pd.read_csv(fh, index_col=0)
                df.columns = df.columns.astype(str)
                keep = [c for c in df.columns if c in cap.index]
                x = df[keep].to_numpy(dtype=float)
                w = cap[keep].to_numpy()
                ok = ~np.isnan(x)
                den = ok @ w
                cf = np.where(den > 0.5 * w.sum(), (np.where(ok, x, 0.0) @ w) / np.maximum(den, 1e-9), np.nan)
                t = pd.to_datetime(df.index, utc=True).tz_localize(None) - pd.Timedelta(hours=1)  # hour ending
                parts.append(pd.Series(cf, index=t))
            out[f"{tech}_cf"] = pd.concat(parts)
    df = pd.DataFrame(out)
    df.index.name = "time_utc"
    return df


def dst_dates(years: range) -> set[date]:
    """Dates on which US daylight saving time starts or ends (second Sunday of March, first Sunday of November)."""
    out = set()
    for y in years:
        mar = date(y, 3, 1) + timedelta(days=(6 - date(y, 3, 1).weekday()) % 7 + 7)
        nov = date(y, 11, 1) + timedelta(days=(6 - date(y, 11, 1).weekday()) % 7)
        out |= {mar, nov}
    return out


DST = dst_dates(range(2015, 2026))


def to_utc(day: pd.Series, hour_ending: pd.Series) -> pd.Series:
    """UTC start of a local (Central prevailing time) hour given by its date and hour ending 1-24."""
    start = pd.to_datetime(pd.Series(day).reset_index(drop=True)) + pd.to_timedelta(
        pd.Series(hour_ending).reset_index(drop=True).astype(int) - 1, unit="h"
    )
    loc = start.dt.tz_localize("America/Chicago", ambiguous="NaT", nonexistent="NaT")
    return loc.dt.tz_convert("UTC").dt.tz_localize(None)


def ercot_load(p: Path, log: list[str]) -> pd.Series:
    """ERCOT hourly native load (MW) from one yearly archive file, by UTC hour start (as in Part 4)."""
    if p.suffix == ".zip":
        with zipfile.ZipFile(p) as zf:
            data = zf.read(zf.namelist()[0])
    else:
        data = p.read_bytes()
    raw = pd.read_excel(io.BytesIO(data), engine="xlrd" if data[:4] == b"\xd0\xcf\x11\xe0" else None)
    raw.columns = [str(c).strip() for c in raw.columns]
    stamp, total = raw.iloc[:, 0], pd.to_numeric(raw["ERCOT"], errors="coerce")
    if pd.api.types.is_datetime64_any_dtype(stamp):
        t = stamp.dt.round("h")
        day = (t - pd.Timedelta(hours=1)).dt.normalize()
        he = ((t - day) / pd.Timedelta(hours=1)).astype(int)
        dst_tag = pd.Series(False, index=raw.index)
    else:
        s = stamp.astype(str).str.strip()
        dst_tag = s.str.contains("DST")
        m = s.str.extract(r"(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}):00")
        day = pd.to_datetime(m[0], format="%m/%d/%Y")
        he = m[1].astype(float)
        ok = he.notna()
        day, he, total, dst_tag = day[ok], he[ok].astype(int), total[ok], dst_tag[ok]
    keep = (~day.dt.date.isin(DST) & ~dst_tag).to_numpy()
    out = pd.Series(total[keep].to_numpy(), index=to_utc(day[keep], he[keep]).to_numpy(), name="load")
    out = out[out.index.notna() & ~out.index.duplicated()]
    log.append(f"{p.name}: {len(out)} hours of native load")
    return out


def open_meteo_t2m(p: Path) -> pd.Series:
    """2 m temperature (degrees C) by UTC hour from an Open-Meteo CSV, with or without other variables."""
    _, body = p.read_text().split("\n\n", 1)
    df = pd.read_csv(io.StringIO(body))
    col = next(c for c in df.columns if c.startswith("temperature_2m"))
    return pd.Series(df[col].to_numpy(dtype=float), index=pd.to_datetime(df[df.columns[0]]))


def texas_temperature(paths: dict[str, Path]) -> pd.DataFrame:
    cols = {}
    for cell in LOAD_CELLS:
        parts = []
        for name, p in sorted(paths.items()):
            if re.fullmatch(rf"om_(t2m_)?{cell}_\d{{4}}\.csv", name):
                parts.append(open_meteo_t2m(p))
        s = pd.concat(parts).sort_index()
        cols[f"t2m_{cell.removeprefix('tx_')}"] = s[~s.index.duplicated()]
    df = pd.DataFrame(cols)
    df.index.name = "time_utc"
    return df


def build(out: Path) -> int:
    log: list[str] = []
    try:
        paths = fetch_all(log)
        out.mkdir(parents=True, exist_ok=True)
        gb = great_britain(paths, log)
        gb.round(5).to_csv(out / "gb_hourly.csv.gz")
        tx = ercot_plants(paths, log).join(texas_temperature(paths), how="outer")
        tx.round(5).to_csv(out / "tx_hourly.csv.gz")
        load = pd.concat([ercot_load(paths[n], log) for n in sorted(paths) if n.startswith("ercot_native_load_")])
        load = load[~load.index.duplicated()].sort_index()
        load.index.name = "time_utc"
        load.to_frame().to_csv(out / "tx_load.csv.gz")
        for name, df in (("GB", gb), ("Texas", tx)):
            log.append(
                f"{name}: {len(df)} hours {df.index.min()} to {df.index.max()}; means "
                + ", ".join(f"{c} {df[c].mean():.4f}" for c in df.columns)
                + "; missing "
                + ", ".join(f"{c} {int(df[c].isna().sum())}" for c in df.columns)
            )
        log.append(f"ERCOT load: {len(load)} hours {load.index.min()} to {load.index.max()}, max {load.max():.0f} MW")
        out.mkdir(parents=True, exist_ok=True)
        (out / "build_log.txt").write_text("\n".join(log) + "\n")
    finally:
        print("\n".join(log), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["pin", "build"])
    ap.add_argument("--out", type=Path, default=HERE / "derived")
    a = ap.parse_args(argv)
    return pin() if a.command == "pin" else build(a.out)


if __name__ == "__main__":
    sys.exit(main())
