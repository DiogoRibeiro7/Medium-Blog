"""Download the sources for the battery study, check them against the pinned contract, build hourly tables.

    python fetch.py build      # verifies every source against ../data_sources/battery-predict-then-optimise.json,
                               # writes derived/

The files are the same vintage as the merit-order study (Part 4 of the series): the same URLs, sizes and SHA-256,
restricted to 1 January 2019 to 30 September 2025, the last day before the German day-ahead auction moved from
hourly to quarter-hour products. Nothing downloaded is committed to this repository.

Germany (Energy-Charts API of Fraunhofer ISE, CC BY 4.0; prices from Bundesnetzagentur | SMARD.de):
- day-ahead prices of the DE-LU bidding zone;
- the day-ahead forecasts of load, onshore wind, offshore wind and solar published by the transmission operators.

Texas (Electric Reliability Council of Texas, public reports): day-ahead settlement point prices at the hubs
(report NP4-180-ER, one file a year).

Weather for Texas (ERA5 reanalysis, Hersbach et al. 2020, Copernicus Climate Change Service, served by the
Open-Meteo historical weather API, CC BY 4.0): hourly wind speed at 100 m, global horizontal irradiance and 2 m
temperature at eight grid cells, chosen in Part 4 from where the wind and solar fleets and the load centres are.

Days on which clocks change (23 or 25 hours) are left out in both markets, so every day has 24 hours.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
CONTRACT = HERE.parent / "data_sources" / "battery-predict-then-optimise.json"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"

YEARS = range(2019, 2026)
FORECASTS = {"load": "load_fc", "wind_onshore": "wind_on_fc", "wind_offshore": "wind_off_fc", "solar": "solar_fc"}
FIRST, LAST = "2019-01-01", "2025-09-30"
TX_SITES = ["tx_wc", "tx_pb", "tx_ph", "tx_nc", "tx_cs", "tx_dfw", "tx_hou", "tx_sa"]
PACE = {"api.energy-charts.info": 20.0, "archive-api.open-meteo.com": 12.0, "www.ercot.com": 1.0}


# ---------------------------------------------------------------- downloading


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


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch_all(log: list[str]) -> dict[str, Path]:
    """Download every pinned file not already cached, and check each against the contract."""
    files = json.loads(CONTRACT.read_text())["files"]
    missing = {f["path"]: f["url"] for f in files if not (CACHE / f["path"]).exists()}
    if missing:
        download_all(missing)
    paths = {}
    for f in files:
        dest = CACHE / f["path"]
        got = sha256(dest)
        if dest.stat().st_size != f["bytes"] or got != f["sha256"]:
            raise RuntimeError(
                f"{f['path']}: {dest.stat().st_size} bytes, sha256 {got}; the contract pins {f['bytes']} bytes,"
                f" sha256 {f['sha256']}. The provider has replaced the file: review it and update the contract."
            )
        paths[f["path"]] = dest
    log.append(f"verified {len(files)} files against the contract")
    return paths


# ---------------------------------------------------------------- tables


def local_hours(utc: pd.DatetimeIndex, tz: str) -> pd.DataFrame:
    """Delivery date and hour (0-23) in local time of UTC hour starts."""
    loc = utc.tz_localize("UTC").tz_convert(tz)
    return pd.DataFrame({"date": loc.tz_localize(None).normalize(), "hour": loc.hour}, index=utc)


def clock_change_days(tz: str) -> set[pd.Timestamp]:
    """Local dates on which the clocks change (days of 23 or 25 hours)."""
    days = pd.date_range("2018-12-31", "2025-10-01", freq="D")
    loc = days.tz_localize(tz)
    length = (loc[1:] - loc[:-1]) / pd.Timedelta(hours=1)
    return {d for d, n in zip(days[:-1], length, strict=True) if n != 24}


def full_days(df: pd.DataFrame, cols: list[str], log: list[str], name: str, tz: str) -> pd.DataFrame:
    """Keep the days that have all 24 hours and every column present, leaving out the days the clocks change."""
    change = df["date"].isin(clock_change_days(tz))
    n = df.groupby("date")["hour"].transform("nunique")
    m = df.groupby("date")["hour"].transform("size")
    ok = (n == 24) & (m == 24) & ~change
    dropped = sorted(df.loc[~ok, "date"].dt.date.unique())
    df = df[ok]
    bad = df[df[cols].isna().any(axis=1)]["date"].unique()
    df = df[~df["date"].isin(bad)]
    log.append(
        f"{name}: {df['date'].nunique()} full days {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d};"
        f" dropped {len(dropped)} days without 24 hours or with a clock change and {len(bad)} with a missing value"
    )
    return df.sort_values(["date", "hour"]).reset_index(drop=True)


def ec_series(p: Path, key: str) -> pd.Series:
    """Hourly mean (UTC hour start) of an Energy-Charts series given at hourly or 15-minute steps."""
    j = json.loads(p.read_text())
    values = pd.to_numeric(pd.Series(j[key]), errors="coerce").to_numpy()
    s = pd.Series(values, index=pd.to_datetime(j["unix_seconds"], unit="s"))
    return s.groupby(s.index.floor("h")).mean()


def germany(paths: dict[str, Path], log: list[str]) -> pd.DataFrame:
    """Day-ahead price and the transmission operators' day-ahead forecasts, by delivery date and hour (Berlin)."""
    cols: dict[str, list[pd.Series]] = {}
    for y in YEARS:
        cols.setdefault("price", []).append(ec_series(paths[f"ec_price_DE-LU_{y}.json"], "price"))
        for t, c in FORECASTS.items():
            cols.setdefault(c, []).append(ec_series(paths[f"ec_fc_{t}_{y}.json"], "forecast_values"))
    df = pd.DataFrame({k: pd.concat(v).groupby(level=0).mean() for k, v in cols.items()})
    df = df.join(local_hours(df.index, "Europe/Berlin"))
    df = df[(df["date"] >= FIRST) & (df["date"] <= LAST)]
    return full_days(df, ["price", "load_fc", "wind_on_fc", "wind_off_fc", "solar_fc"], log, "Germany", "Europe/Berlin")


def ercot_dam(p: Path) -> pd.DataFrame:
    """Hub prices by delivery date and hour (Central prevailing time), from one yearly NP4-180-ER file."""
    with zipfile.ZipFile(p) as zf:
        data = zf.read(zf.namelist()[0])
    df = pd.concat(pd.read_excel(io.BytesIO(data), sheet_name=None).values(), ignore_index=True)
    df.columns = [str(c).strip() for c in df.columns]
    df = df[df["Repeated Hour Flag"].astype(str).str.strip() == "N"]
    keep = {
        "HB_HUBAVG": "price",
        "HB_WEST": "price_west",
        "HB_NORTH": "price_north",
        "HB_SOUTH": "price_south",
        "HB_HOUSTON": "price_houston",
    }
    df = df[df["Settlement Point"].isin(keep)].copy()
    df["date"] = pd.to_datetime(df["Delivery Date"], format="%m/%d/%Y")
    df["hour"] = df["Hour Ending"].astype(str).str.slice(0, 2).astype(int) - 1
    out = df.pivot_table(
        index=["date", "hour"], columns="Settlement Point", values="Settlement Point Price", aggfunc="mean"
    )
    return out.rename(columns=keep).reset_index()


def texas_weather(paths: dict[str, Path]) -> pd.DataFrame:
    """ERA5 wind at 100 m, irradiance and temperature at the eight Texas cells, by local date and hour."""
    parts = []
    for site in TX_SITES:
        for y in YEARS:
            text = paths[f"om_{site}_{y}.csv"].read_text()
            _, body = text.split("\n\n", 1)
            df = pd.read_csv(io.StringIO(body))
            df.columns = ["time_utc", "wind100", "ghi", "t2m"]
            df["site"] = site
            parts.append(df)
    w = pd.concat(parts, ignore_index=True)
    w["time_utc"] = pd.to_datetime(w["time_utc"])
    wide = w.pivot_table(index="time_utc", columns="site", values=["wind100", "ghi", "t2m"])
    wide.columns = [f"{v}_{s}" for v, s in wide.columns]
    # Wind and temperature are instantaneous values at the full hour, so an hour gets the mean of its two ends.
    # Irradiance is the mean of the preceding hour, so an hour gets the value stamped at its end.
    inst = [c for c in wide.columns if c.startswith(("wind100", "t2m"))]
    rad = [c for c in wide.columns if c.startswith("ghi")]
    wide[inst] = (wide[inst] + wide[inst].shift(-1)) / 2
    wide[rad] = wide[rad].shift(-1)
    return wide


def texas(paths: dict[str, Path], log: list[str]) -> pd.DataFrame:
    dam = pd.concat([ercot_dam(paths[f"ercot_dam_{y}.zip"]) for y in YEARS], ignore_index=True)
    dam = dam[(dam["date"] >= FIRST) & (dam["date"] <= LAST)]
    wx = texas_weather(paths)
    wx = wx.join(local_hours(wx.index, "America/Chicago"))
    wx = wx.groupby(["date", "hour"]).mean().reset_index()
    df = dam.merge(wx, on=["date", "hour"], how="left", validate="one_to_one")
    wcols = [c for c in df.columns if c.startswith(("wind100", "ghi", "t2m"))]
    return full_days(df, ["price", *wcols], log, "Texas", "America/Chicago")


def build(out: Path) -> int:
    log: list[str] = []
    paths = fetch_all(log)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in (("de_hourly", germany(paths, log)), ("tx_hourly", texas(paths, log))):
        df.round(4).to_csv(out / f"{name}.csv.gz", index=False)
        p = df["price"]
        log.append(
            f"{name}: price mean {p.mean():.2f}, min {p.min():.2f}, max {p.max():.2f}, negative hours {(p < 0).sum()}"
        )
    (out / "build_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build"])
    ap.add_argument("--out", type=Path, default=HERE / "derived")
    a = ap.parse_args(argv)
    return build(a.out)


if __name__ == "__main__":
    sys.exit(main())
