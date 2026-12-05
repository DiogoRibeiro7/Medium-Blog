"""Download the two source archives, check them against the pinned contract, and build the daily tables.

    python fetch.py            # writes derived/eu_daily.csv.gz, derived/us_daily.csv.gz, derived/us_regions.csv

Sources (pinned by URL, size and SHA-256 in ../data_sources/wind-solar-droughts.json; nothing is committed here):

- Europe: Bloomfield, Brayshaw and Charlton-Perez (2020), "ERA5 derived time series of European
  country-aggregate electricity demand, wind power generation and solar power generation: hourly
  data from 1979-2019", University of Reading, doi:10.17864/1947.272. Country-aggregate hourly
  capacity factors for 28 countries, with the wind and solar fleets fixed at their 2017 layout.
- United States: Pacific Northwest National Laboratory, "Hourly wind and solar generation profiles for
  every EIA 2020 plant in the CONUS", v1.2.0, Zenodo record 16414713 (CC0 1.0), described by Campbell,
  Bracken, Underwood and Voisin (2024), Scientific Data. Plant-level hourly capacity factors, 1980-2024,
  for the fleet in EIA-860 2020; the bias-corrected solar files are used.

The archives are kept in ``.cache/`` (the workflow keeps that folder in the Actions cache) and every table
is rebuilt from them. An archive whose size or SHA-256 differs from the contract stops the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent / "data_sources" / "wind-solar-droughts.json"
CACHE = HERE / ".cache"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, tries: int = 5) -> None:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            dest.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
            return
        except Exception as e:  # network errors are retried, then reported
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(10 * (attempt + 1))


def archive(item: dict, log: list[str]) -> Path:
    """The archive named in the contract, downloaded if absent, and checked byte for byte."""
    dest = CACHE / item["path"]
    if not (dest.exists() and dest.stat().st_size == item["bytes"]):
        download(item["url"], dest)
    size, digest = dest.stat().st_size, sha256_file(dest)
    log.append(f"{item['path']}: {size} bytes, sha256 {digest}")
    if size != item["bytes"] or digest != item["sha256"]:
        raise RuntimeError(
            f"{item['path']} differs from the contract (expected {item['bytes']} bytes, {item['sha256']})"
        )
    return dest


# --------------------------------------------------------------------------------------------------
# Daily tables
# --------------------------------------------------------------------------------------------------

# EIA Hourly Electric Grid Monitor regions (EIA-930), by balancing authority.
EIA_REGION_BY_BA = {
    **dict.fromkeys(["BANC", "CISO", "IID", "LDWP", "TIDC"], "CAL"),
    **dict.fromkeys(["CPLE", "CPLW", "DUK", "SC", "SCEG", "YAD"], "CAR"),
    **dict.fromkeys(["SPA", "SWPP"], "CENT"),
    **dict.fromkeys(["FMPP", "FPC", "FPL", "GVL", "HST", "JEA", "NSB", "SEC", "TAL", "TEC"], "FLA"),
    "PJM": "MIDA",
    **dict.fromkeys(["AECI", "EEI", "LGEE", "MISO"], "MIDW"),
    "ISNE": "NE",
    "NYIS": "NY",
    **dict.fromkeys(
        [
            "AVA",
            "AVRN",
            "BPAT",
            "CHPD",
            "DOPD",
            "GCPD",
            "GRID",
            "GWA",
            "IPCO",
            "NEVP",
            "NWMT",
            "PACE",
            "PACW",
            "PGE",
            "PSCO",
            "PSEI",
            "SCL",
            "TPWR",
            "WACM",
            "WAUW",
            "WWA",
        ],
        "NW",
    ),
    **dict.fromkeys(["SEPA", "SOCO"], "SE"),
    **dict.fromkeys(["AZPS", "DEAA", "EPE", "GRIF", "GRMA", "HGMA", "PNM", "SRP", "TEPC", "WALC"], "SW"),
    "TVA": "TEN",
    "ERCO": "TEX",
}
# Used only for plants whose balancing authority is not in the table above.
EIA_REGION_BY_STATE = {
    **dict.fromkeys(["CA"], "CAL"),
    **dict.fromkeys(["NC", "SC"], "CAR"),
    **dict.fromkeys(["KS", "OK", "NE"], "CENT"),
    "FL": "FLA",
    **dict.fromkeys(["PA", "NJ", "MD", "DE", "DC", "VA", "WV", "OH"], "MIDA"),
    **dict.fromkeys(["MN", "IA", "MO", "WI", "IL", "IN", "MI", "ND", "SD", "AR", "LA", "MS", "KY"], "MIDW"),
    **dict.fromkeys(["ME", "NH", "VT", "MA", "RI", "CT"], "NE"),
    "NY": "NY",
    **dict.fromkeys(["WA", "OR", "ID", "MT", "WY", "UT", "NV", "CO"], "NW"),
    **dict.fromkeys(["GA", "AL"], "SE"),
    **dict.fromkeys(["AZ", "NM"], "SW"),
    "TN": "TEN",
    "TX": "TEX",
}
US_DAY_OFFSET_H = 7  # US days run from 07:00 UTC (midnight MST), so every local solar day falls in one day


def pnnl_daily(z, log: list[str]):
    """Capacity-weighted hourly capacity factors by EIA region, averaged to days; plus region metadata."""
    import numpy as np
    import pandas as pd

    names = z.namelist()
    out, meta = {}, []
    for tech in ("wind", "solar"):
        cfg_name = next(n for n in names if n.endswith(f"/{tech}/eia_{tech}_configs.csv"))
        with z.open(cfg_name) as fh:
            cfg = pd.read_csv(fh, usecols=["plant_code_unique", "ba", "state", "system_capacity", "lat", "lon"])
        cfg["plant_code_unique"] = cfg["plant_code_unique"].astype(str)
        dup = cfg["plant_code_unique"].duplicated()
        if dup.any():
            log.append(f"{tech}: {int(dup.sum())} duplicated plant codes dropped")
            cfg = cfg[~dup]
        region = cfg["ba"].map(EIA_REGION_BY_BA)
        fallback = region.isna()
        region[fallback] = cfg.loc[fallback, "state"].map(EIA_REGION_BY_STATE)
        cfg["region"] = region
        log.append(
            f"{tech}: {len(cfg)} plants, {cfg.system_capacity.sum() / 1e3:.0f} MW; "
            f"{int(fallback.sum())} placed by state; unplaced {int(cfg.region.isna().sum())}; "
            f"BAs by state: {sorted(cfg.loc[fallback, 'ba'].dropna().unique().tolist())}"
        )
        cfg = cfg.dropna(subset=["region"])
        cap = cfg.set_index("plant_code_unique")["system_capacity"].astype(float)
        reg = cfg.set_index("plant_code_unique")["region"]
        for r, g in cfg.groupby("region"):
            w = g.system_capacity.astype(float)
            meta.append(
                {
                    "region": r,
                    "tech": tech,
                    "capacity_mw": float(w.sum() / 1e3),
                    "plants": int(len(g)),
                    "lat": float(np.average(g.lat, weights=w)),
                    "lon": float(np.average(g.lon, weights=w)),
                }
            )
        bc = [n for n in names if re.search(rf"/{tech}/historical_bc/{tech}_gen_cf_\d{{4}}_bc\.csv$", n)]
        raw = [n for n in names if re.search(rf"/{tech}/historical/{tech}_gen_cf_\d{{4}}\.csv$", n)]
        files = sorted(bc) if bc else sorted(raw)
        log.append(f"{tech}: {'bias-corrected' if bc else 'uncorrected'} files, {len(files)} years")
        frames = []
        for n in files:
            with z.open(n) as fh:
                df = pd.read_csv(fh, index_col=0)
            df.columns = df.columns.astype(str)
            keep = [c for c in df.columns if c in cap.index]
            missing = len(cap) - len(keep)
            if missing:
                log.append(f"  {n.rsplit('/', 1)[-1]}: {missing} configured plants not in the file")
            t = pd.to_datetime(df.index, utc=True) - pd.Timedelta(hours=1)  # hour-ending stamps
            day = (t - pd.Timedelta(hours=US_DAY_OFFSET_H)).tz_localize(None).normalize()
            x = df[keep].to_numpy(dtype=np.float32)
            w = cap[keep].to_numpy()
            rg = reg[keep].to_numpy()
            ok = ~np.isnan(x)
            x0 = np.where(ok, x, 0.0)
            cols = {}
            for r in [*sorted(set(rg)), "US48"]:
                m = np.ones(len(rg), bool) if r == "US48" else rg == r
                den = ok[:, m] @ w[m]
                cols[r] = np.where(den > 0.5 * w[m].sum(), (x0[:, m] @ w[m]) / np.maximum(den, 1e-9), np.nan)
            frames.append(pd.DataFrame(cols, index=day))
        h = pd.concat(frames)
        g = h.groupby(level=0)
        out[tech] = g.mean().where(g.count() >= 20)  # a day needs most of its hours
    long = out["wind"].stack().rename("wind_cf").to_frame().join(out["solar"].stack().rename("solar_cf"), how="outer")
    long.index.names = ["date", "region"]
    return long.reset_index(), pd.DataFrame(meta)


def country_of(column: str) -> str:
    """Country name from a Reading column label, e.g. 'ERA5_native_grid_Czech_Republic_capacity_factor_...'
    or 'United_Kingdom_cf_no_pop_weights_...' -> 'Czech Republic', 'United Kingdom'."""
    c = re.sub(r"^ERA5_native_grid_", "", column)
    c = re.split(r"_(?:capacity_factor|cf|wind|solar|T2m|demand)(?:_|$)", c)[0]
    return c.replace("_", " ").strip()


def reading_daily(z, log: list[str]):
    """Country hourly capacity factors (UTC) averaged to UTC days."""
    import pandas as pd

    names = z.namelist()
    tables = {}
    for tech, pat in (("wind", r"wind.*capacity.*fa?ctor"), ("solar", r"solar.*capacity.*fa?ctor")):
        cands = [n for n in names if re.search(pat, n, re.I) and n.lower().endswith(".csv") and "__MACOSX" not in n]
        hourly = [n for n in cands if "hourly" in n.lower() and "3hourly" not in n.lower()]
        cands = hourly or cands
        log.append(f"europe {tech}: candidates {cands}")
        n = sorted(cands, key=len)[0]
        with z.open(n) as fh:
            df = pd.read_csv(fh)
        log.append(f"europe {tech}: {n} shape {df.shape}; columns {list(df.columns)[:40]}")
        tcol = df.columns[0]
        t = pd.to_datetime(df[tcol], dayfirst=False, errors="coerce")
        if t.isna().mean() > 0.01:
            t = pd.to_datetime(df[tcol], dayfirst=True, errors="coerce")
        log.append(f"europe {tech}: first stamps {df[tcol].iloc[:3].tolist()} -> {t.iloc[:3].tolist()}")
        df = df.drop(columns=[tcol]).apply(pd.to_numeric, errors="coerce")
        df.columns = [country_of(c) for c in df.columns]
        df.index = t.dt.normalize()
        tables[tech] = df.groupby(level=0).mean()
    long = (
        tables["wind"]
        .stack()
        .rename("wind_cf")
        .to_frame()
        .join(tables["solar"].stack().rename("solar_cf"), how="outer")
    )
    long.index.names = ["date", "region"]
    return long.reset_index()


def build(out: Path) -> int:
    contract = json.loads(CONTRACT.read_text())
    files = {f["path"]: f for f in contract["files"]}
    log: list[str] = []
    out.mkdir(parents=True, exist_ok=True)
    rz = archive(files["reading_ERA5_energy_hourly.zip"], log)
    with zipfile.ZipFile(rz) as z:
        eu = reading_daily(z, log)
    eu.to_csv(out / "eu_daily.csv.gz", index=False, float_format="%.5f")
    log.append(f"eu_daily: {len(eu)} rows, {eu.region.nunique()} countries, {eu.date.min()} to {eu.date.max()}")
    pz = archive(files["pnnl_tgw-gen-historical_v1.2.0.zip"], log)
    with zipfile.ZipFile(pz) as z:
        us, regions = pnnl_daily(z, log)
    us.to_csv(out / "us_daily.csv.gz", index=False, float_format="%.5f")
    regions.to_csv(out / "us_regions.csv", index=False, float_format="%.4f")
    log.append(f"us_daily: {len(us)} rows, {us.region.nunique()} regions, {us.date.min()} to {us.date.max()}")
    (out / "build_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=HERE / "derived")
    return build(ap.parse_args(argv).out)


if __name__ == "__main__":
    sys.exit(main())
