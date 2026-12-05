"""Download the sources for the merit-order study, check them against the pinned contract, build hourly tables.

    python fetch.py build      # verifies every source against ../data_sources/merit-order-effect.json, writes derived/
    python fetch.py pin        # downloads every source and writes its size and SHA-256 to derived/pins.json

Window: 1 January 2015 to 30 September 2025, the last day before the German day-ahead auction moved from hourly
to quarter-hour products. Nothing downloaded is committed to this repository.

Germany (Energy-Charts API of Fraunhofer ISE, CC BY 4.0; prices from Bundesnetzagentur | SMARD.de):
- day-ahead prices of the German bidding zone (DE-AT-LU until 30 September 2018, DE-LU from 1 October 2018);
- public net generation by source and load, every 15 minutes;
- the day-ahead forecasts of onshore wind, offshore wind, solar and load published by the transmission operators.

Texas (Electric Reliability Council of Texas, public reports):
- day-ahead settlement point prices at the hubs (report NP4-180-ER, one file a year);
- generation by fuel every 15 minutes (Fuel Mix Report), for wind and solar;
- hourly native load.

Weather (ERA5 reanalysis, Hersbach et al. 2020, Copernicus Climate Change Service, served by the Open-Meteo
historical weather API, CC BY 4.0): hourly wind speed at 100 m, global horizontal irradiance and 2 m temperature at
eight grid cells in Germany, two in Denmark and the Netherlands, and eight in Texas, chosen before any estimation
from where the wind and solar fleets and the load centres are.
"""

from __future__ import annotations

import argparse
import datetime as dt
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
CONTRACT = HERE.parent / "data_sources" / "merit-order-effect.json"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"

YEARS = range(2015, 2026)
END = date(2025, 9, 30)
EC = "https://api.energy-charts.info"
OM = "https://archive-api.open-meteo.com/v1/archive"
ERCOT_DL = "https://www.ercot.com/misdownload/servlets/mirDownload?doclookupId={doc}"
FUELMIX_ZIP = "https://www.ercot.com/files/docs/2021/03/10/FuelMixReport_PreviousYears.zip"
FUELMIX_2025 = "https://www.ercot.com/files/docs/2025/02/07/IntGenbyFuel2025.xlsx"
# Document ids of the yearly day-ahead hub and load-zone price files (report type 13060), from ERCOT's listing.
DAM_DOCS = {
    2015: 505281022,
    2016: 547013266,
    2017: 592990685,
    2018: 642564845,
    2019: 694281912,
    2020: 751351545,
    2021: 814918746,
    2022: 886627599,
    2023: 969803138,
    2024: 1065468714,
    2025: 1177667469,
}
NATIVE_LOAD = {
    2015: "https://www.ercot.com/files/docs/2016/01/07/native_load_2015.xls",
    2016: "https://www.ercot.com/files/docs/2017/01/10/native_Load_2016.zip",
    2017: "https://www.ercot.com/files/docs/2018/01/09/native_load_2017.zip",
    2018: "https://www.ercot.com/files/docs/2019/01/07/native_load_2018.zip",
    2019: "https://www.ercot.com/files/docs/2020/01/09/Native_Load_2019.zip",
    2020: "https://www.ercot.com/files/docs/2021/01/12/Native_Load_2020.zip",
    2021: "https://www.ercot.com/files/docs/2021/11/12/Native_Load_2021.zip",
    2022: "https://www.ercot.com/files/docs/2022/02/08/Native_Load_2022.zip",
    2023: "https://www.ercot.com/files/docs/2023/02/09/Native_Load_2023.zip",
    2024: "https://www.ercot.com/files/docs/2024/02/06/Native_Load_2024.zip",
    2025: "https://www.ercot.com/files/docs/2025/02/11/Native_Load_2025.zip",
}
FUELMIX_MEMBERS = ["IntGenByFuel2015.xls", "IntGenByFuel2016.xlsx"] + [
    f"IntGenbyFuel{y}.xlsx" for y in range(2017, 2025)
]

# ERA5 grid cells (0.25 degree), with what each stands for. Germany's onshore wind is concentrated in the north
# and east, offshore in the German Bight, solar in the south; Texas wind is in the west, the Panhandle and on the
# southern coast, and load is in Dallas-Fort Worth, Houston and the San Antonio-Austin corridor.
SITES: dict[str, tuple[float, float, str]] = {
    "de_sh": (54.50, 9.25, "onshore wind, Nordfriesland, Schleswig-Holstein"),
    "de_ni": (52.75, 7.50, "onshore wind, Emsland, Lower Saxony"),
    "de_bb": (53.00, 13.75, "onshore wind, Uckermark, Brandenburg"),
    "de_st": (52.00, 11.50, "onshore wind, Magdeburger Boerde, Saxony-Anhalt"),
    "de_nw": (51.75, 8.75, "onshore wind and solar, Paderborn, North Rhine-Westphalia"),
    "de_ns": (54.25, 6.50, "offshore wind, German Bight"),
    "de_by": (48.50, 11.50, "solar and load, Upper Bavaria"),
    "de_bw": (48.75, 9.25, "solar and load, Stuttgart region"),
    "dk_jy": (56.00, 8.50, "neighbouring wind, western Jutland, Denmark"),
    "nl_fl": (52.50, 5.50, "neighbouring wind, Flevoland, Netherlands"),
    "tx_wc": (32.25, -100.50, "wind, Nolan and Taylor counties"),
    "tx_pb": (31.25, -102.25, "wind and solar, Upton and Crane counties, Permian Basin"),
    "tx_ph": (35.00, -101.50, "wind, Panhandle"),
    "tx_nc": (33.50, -99.25, "wind, Baylor and Throckmorton counties"),
    "tx_cs": (26.75, -97.75, "wind, Kenedy and Willacy counties, coast"),
    "tx_dfw": (32.75, -97.00, "solar and load, Dallas-Fort Worth"),
    "tx_hou": (29.75, -95.25, "load, Houston"),
    "tx_sa": (29.50, -98.50, "solar and load, San Antonio"),
}


def year_span(y: int) -> tuple[str, str]:
    return f"{y}-01-01", (END.isoformat() if y == END.year else f"{y}-12-31")


def sources() -> dict[str, str]:
    """Every file the study uses, by cache name."""
    s: dict[str, str] = {}
    for y in YEARS:
        a, b = year_span(y)
        if y <= 2018:
            s[f"ec_price_DE-AT-LU_{y}.json"] = f"{EC}/price?bzn=DE-AT-LU&start={a}&end={b}"
        if y >= 2018:
            s[f"ec_price_DE-LU_{y}.json"] = f"{EC}/price?bzn=DE-LU&start={a}&end={b}"
        s[f"ec_power_{y}.json"] = f"{EC}/public_power?country=de&start={a}&end={b}"
        for t in ("wind_onshore", "wind_offshore", "solar", "load"):
            s[f"ec_fc_{t}_{y}.json"] = (
                f"{EC}/public_power_forecast?country=de&production_type={t}&forecast_type=day-ahead&start={a}&end={b}"
            )
        s[f"ercot_dam_{y}.zip"] = ERCOT_DL.format(doc=DAM_DOCS[y])
        s[f"ercot_native_load_{y}{Path(NATIVE_LOAD[y]).suffix}"] = NATIVE_LOAD[y]
        for site, (lat, lon, _) in SITES.items():
            s[f"om_{site}_{y}.csv"] = (
                f"{OM}?latitude={lat}&longitude={lon}&start_date={a}&end_date={b}"
                "&hourly=wind_speed_100m,shortwave_radiation,temperature_2m&models=era5&wind_speed_unit=ms"
                "&timezone=GMT&format=csv"
            )
    s["ercot_fuelmix_previous_years.zip"] = FUELMIX_ZIP
    s["ercot_fuelmix_2025.xlsx"] = FUELMIX_2025
    return s


# ---------------------------------------------------------------- downloading

PACE = {"api.energy-charts.info": 20.0, "archive-api.open-meteo.com": 12.0, "www.ercot.com": 1.0}


def host(url: str) -> str:
    return url.split("/")[2]


def download(url: str, dest: Path, tries: int = 8) -> None:
    """Fetch ``url`` to ``dest``, waiting out rate limits (HTTP 429) and retrying transient failures."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(body)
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


def sha256(p: Path | bytes) -> str:
    return hashlib.sha256(p if isinstance(p, bytes) else p.read_bytes()).hexdigest()


def zip_members(p: Path) -> dict[str, str]:
    with zipfile.ZipFile(p) as zf:
        return {m: sha256(zf.read(m)) for m in FUELMIX_MEMBERS}


def pin(out: Path) -> int:
    """Download every source and record its size and SHA-256, for the contract."""
    srcs = sources()
    download_all({n: u for n, u in srcs.items() if not (CACHE / n).exists()})
    entries = []
    for name, url in srcs.items():
        p = CACHE / name
        e = {"path": name, "url": url, "bytes": p.stat().st_size, "sha256": sha256(p)}
        if name == "ercot_fuelmix_previous_years.zip":
            e["members"] = zip_members(p)
        entries.append(e)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pins.json").write_text(json.dumps(entries, indent=2) + "\n")
    print(f"pinned {len(entries)} files")
    return 0


def fetch_all(log: list[str], pins: Path | None = None) -> dict[str, Path]:
    """Download every pinned file not already cached, and check each against the contract.

    The ERCOT fuel-mix archive is replaced every year with one more year in it, so for it the files inside the
    archive are pinned rather than the archive itself.
    """
    files = json.loads(pins.read_text()) if pins else json.loads(CONTRACT.read_text())["files"]
    missing = {f["path"]: f["url"] for f in files if not (CACHE / f["path"]).exists()}
    if missing:
        download_all(missing)
    paths = {}
    for f in files:
        dest = CACHE / f["path"]
        if "members" in f:
            got = zip_members(dest)
            bad = [m for m, h in f["members"].items() if got.get(m) != h]
            if bad:
                raise RuntimeError(f"{f['path']}: members {bad} differ from the contract; review and re-pin.")
            log.append(f"verified {f['path']}: {len(got)} members by SHA-256")
        else:
            got = sha256(dest)
            if dest.stat().st_size != f["bytes"] or got != f["sha256"]:
                raise RuntimeError(
                    f"{f['path']}: {dest.stat().st_size} bytes, sha256 {got}; the contract pins {f['bytes']} bytes,"
                    f" sha256 {f['sha256']}. The provider has replaced the file: review it and update the contract."
                )
        paths[f["path"]] = dest
    log.append(f"verified {len(files)} files against the contract")
    return paths


# ---------------------------------------------------------------- Germany


def hourly(seconds: list[int], values: list[float | None]) -> pd.Series:
    """Mean of each clock hour (UTC) of a series given at 15-minute or hourly steps."""
    s = pd.Series(pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(), index=pd.to_datetime(seconds, unit="s"))
    return s.groupby(s.index.floor("h")).mean()


def germany(paths: dict[str, Path], log: list[str]) -> pd.DataFrame:
    cols: dict[str, list[pd.Series]] = {}
    split = pd.Timestamp("2018-09-30 22:00")  # 1 October 2018 00:00 in Berlin: the DE-LU zone starts
    for y in YEARS:
        for bzn in ("DE-AT-LU", "DE-LU"):
            p = paths.get(f"ec_price_{bzn}_{y}.json")
            if p is None:
                continue
            j = json.loads(p.read_text())
            s = hourly(j["unix_seconds"], j["price"])
            s = s[s.index < split] if bzn == "DE-AT-LU" else s[s.index >= split]
            cols.setdefault("price", []).append(s)
        j = json.loads(paths[f"ec_power_{y}.json"].read_text())
        names = {
            "Wind onshore": "wind_on",
            "Wind offshore": "wind_off",
            "Solar": "solar",
            "Load": "load",
            "Cross border electricity trading": "cross_border",
        }
        for pt in j["production_types"]:
            if pt["name"] in names:
                cols.setdefault(names[pt["name"]], []).append(hourly(j["unix_seconds"], pt["data"]))
        for t, c in [("wind_onshore", "wind_on_fc"), ("wind_offshore", "wind_off_fc"), ("solar", "solar_fc")]:
            j = json.loads(paths[f"ec_fc_{t}_{y}.json"].read_text())
            cols.setdefault(c, []).append(hourly(j["unix_seconds"], j["forecast_values"]))
        j = json.loads(paths[f"ec_fc_load_{y}.json"].read_text())
        cols.setdefault("load_fc", []).append(hourly(j["unix_seconds"], j["forecast_values"]))
    df = pd.DataFrame({k: pd.concat(v).groupby(level=0).mean() for k, v in cols.items()})
    df = df[(df.index >= "2014-12-31 23:00") & (df.index < "2025-09-30 22:00")]
    df.index.name = "time_utc"
    for c in df.columns:
        log.append(f"Germany {c}: {df[c].notna().sum()} hours, mean {df[c].mean():.1f}, missing {df[c].isna().sum()}")
    return df


# ---------------------------------------------------------------- Texas


def dst_dates(years: range) -> set[date]:
    """Dates on which US daylight saving time starts or ends (second Sunday of March, first Sunday of November)."""
    out = set()
    for y in years:
        mar = date(y, 3, 1) + timedelta(days=(6 - date(y, 3, 1).weekday()) % 7 + 7)
        nov = date(y, 11, 1) + timedelta(days=(6 - date(y, 11, 1).weekday()) % 7)
        out |= {mar, nov}
    return out


DST = dst_dates(YEARS)


def to_utc(day: pd.Series, hour_ending: pd.Series) -> pd.Series:
    """UTC start of a local (Central prevailing time) hour given by its date and hour ending 1-24.

    Daylight-saving transition days are dropped upstream, so every local hour exists exactly once.
    """
    start = pd.to_datetime(pd.Series(day).reset_index(drop=True)) + pd.to_timedelta(
        pd.Series(hour_ending).reset_index(drop=True).astype(int) - 1, unit="h"
    )
    loc = start.dt.tz_localize("America/Chicago", ambiguous="NaT", nonexistent="NaT")
    return loc.dt.tz_convert("UTC").dt.tz_localize(None)


def ercot_dam(p: Path, log: list[str]) -> pd.DataFrame:
    with zipfile.ZipFile(p) as zf:
        data = zf.read(zf.namelist()[0])
    df = pd.concat(pd.read_excel(io.BytesIO(data), sheet_name=None).values(), ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]
    df = df[df["Repeated Hour Flag"].astype(str).str.strip() == "N"]
    day = pd.to_datetime(df["Delivery Date"], format="%m/%d/%Y")
    df = df[~day.dt.date.isin(DST).to_numpy()].reset_index(drop=True)
    he = df["Hour Ending"].astype(str).str.slice(0, 2).astype(int)
    df["time_utc"] = to_utc(pd.to_datetime(df["Delivery Date"], format="%m/%d/%Y"), he).to_numpy()
    keep = {"HB_HUBAVG": "price", "HB_WEST": "price_west", "HB_NORTH": "price_north", "HB_HOUSTON": "price_houston"}
    df = df[df["Settlement Point"].isin(keep)]
    out = df.pivot_table(index="time_utc", columns="Settlement Point", values="Settlement Point Price", aggfunc="mean")
    log.append(f"{p.name}: {len(out)} hours")
    return out.rename(columns=keep)


def ercot_load(p: Path, log: list[str]) -> pd.Series:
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


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def fuel_mix_book(data: bytes, name: str, log: list[str]) -> pd.DataFrame:
    """Hourly wind and solar (MW) from one year of the ERCOT Fuel Mix Report (MWh in each 15-minute interval)."""
    engine = "xlrd" if data[:4] == b"\xd0\xcf\x11\xe0" else "openpyxl"
    book = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, engine=engine)
    parts = []
    for sheet, raw in book.items():
        if sheet[:3] not in MONTHS:
            continue
        hdr = [
            i
            for i in range(min(10, len(raw)))
            if {"Date", "Fuel"} <= set(raw.iloc[i].astype(str).str.strip()) or raw.iloc[i, 0] == "Date-Fuel"
        ]
        if not hdr:
            log.append(f"{name} {sheet}: no header row; first rows {raw.head(3).to_numpy().tolist()}")
            continue
        df = raw.iloc[hdr[0] + 1 :].copy()
        df.columns = [
            f"{c.hour}:{c.minute:02d}" if isinstance(c, dt.time) else str(c).strip() for c in raw.iloc[hdr[0]]
        ]
        if "Date-Fuel" in df.columns:  # 2015 and 2016: one column "06/01/15_Wind"
            date_fuel = df["Date-Fuel"].astype(str).str.split("_", n=1, expand=True)
            df["Date"] = pd.to_datetime(date_fuel[0], format="%m/%d/%y", errors="coerce")
            df["Fuel"] = date_fuel[1]
        df = df[df["Fuel"].astype(str).str.strip().isin(["Wind", "Solar"])]
        if "Settlement Type" in df.columns:
            df = df.sort_values("Settlement Type").drop_duplicates(["Date", "Fuel"], keep="last")
        day = pd.to_datetime(df["Date"], errors="coerce")
        df = df[(day.notna() & ~day.dt.date.isin(DST)).to_numpy()].assign(Date=day)
        ivl = [c for c in df.columns if re.fullmatch(r"\d{1,2}:\d{2}", c)]
        long = df.melt(id_vars=["Date", "Fuel"], value_vars=ivl, var_name="ivl", value_name="mwh")
        hm = long["ivl"].str.split(":", expand=True).astype(int)
        minutes = hm[0] * 60 + hm[1]
        minutes = minutes.where(minutes > 0, 1440)
        long["he"] = np.ceil(minutes / 60).astype(int)
        long["mwh"] = pd.to_numeric(long["mwh"], errors="coerce")
        hourly_mwh = long.groupby(["Date", "Fuel", "he"])["mwh"].agg(["sum", "count"]).reset_index()
        hourly_mwh = hourly_mwh[hourly_mwh["count"] == 4]
        parts.append(hourly_mwh)
    if not parts:
        log.append(f"{name}: nothing read; sheets {list(book)}")
        return pd.DataFrame()
    h = pd.concat(parts, ignore_index=True)
    h["time_utc"] = to_utc(h["Date"], h["he"]).to_numpy()
    out = h.pivot_table(index="time_utc", columns="Fuel", values="sum", aggfunc="mean")
    out.columns = [str(c).strip().lower() for c in out.columns]
    log.append(f"{name}: {len(out)} hours, wind mean {out['wind'].mean():.0f} MW")
    return out


def texas(paths: dict[str, Path], log: list[str]) -> pd.DataFrame:
    dam = pd.concat([ercot_dam(paths[f"ercot_dam_{y}.zip"], log) for y in YEARS])
    load = pd.concat(
        [ercot_load(next(p for n, p in paths.items() if n.startswith(f"ercot_native_load_{y}")), log) for y in YEARS]
    )
    books = []
    with zipfile.ZipFile(paths["ercot_fuelmix_previous_years.zip"]) as zf:
        for m in FUELMIX_MEMBERS:
            books.append(fuel_mix_book(zf.read(m), m, log))
    books.append(fuel_mix_book(paths["ercot_fuelmix_2025.xlsx"].read_bytes(), "IntGenbyFuel2025.xlsx", log))
    gen = pd.concat([b for b in books if len(b)])
    gen = gen[~gen.index.duplicated()]
    df = dam.join(load[~load.index.duplicated()], how="left").join(gen, how="left")
    df = df[(df.index >= "2015-01-01 06:00") & (df.index < "2025-10-01 05:00")]
    df.index.name = "time_utc"
    for c in df.columns:
        log.append(f"Texas {c}: {df[c].notna().sum()} hours, mean {df[c].mean():.1f}, missing {df[c].isna().sum()}")
    return df


# ---------------------------------------------------------------- weather


def weather(paths: dict[str, Path], log: list[str]) -> pd.DataFrame:
    parts = []
    for site, (lat, lon, _) in SITES.items():
        meta: dict[str, str] = {}
        for y in YEARS:
            text = paths[f"om_{site}_{y}.csv"].read_text()
            head, body = text.split("\n\n", 1)
            rows = [r.split(",") for r in head.strip().splitlines()]
            meta = dict(zip(rows[0], rows[1], strict=True))
            df = pd.read_csv(io.StringIO(body))
            df.columns = ["time_utc", "wind100", "ghi", "t2m"]
            df["site"] = site
            parts.append(df)
        log.append(f"weather {site}: requested {lat},{lon}, ERA5 cell {meta['latitude']},{meta['longitude']}")
    out = pd.concat(parts, ignore_index=True)
    out["time_utc"] = pd.to_datetime(out["time_utc"])
    log.append(f"weather: {len(out)} site-hours, missing wind {out['wind100'].isna().sum()}")
    return out


def build(out: Path, pins: Path | None = None) -> int:
    log: list[str] = []
    paths = fetch_all(log, pins)
    out.mkdir(parents=True, exist_ok=True)
    weather(paths, log).to_csv(out / "weather.csv.gz", index=False)
    germany(paths, log).round(3).to_csv(out / "de_hourly.csv.gz")
    texas(paths, log).round(3).to_csv(out / "tx_hourly.csv.gz")
    (out / "build_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "pin"])
    ap.add_argument("--out", type=Path, default=HERE / "derived")
    ap.add_argument("--pins", type=Path, default=None, help="verify against this pins.json instead of the contract")
    a = ap.parse_args(argv)
    return build(a.out, a.pins) if a.command == "build" else pin(a.out)


if __name__ == "__main__":
    sys.exit(main())
