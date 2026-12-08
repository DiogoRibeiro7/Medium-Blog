"""Download and verify the sources of the peak-demand study, and reduce the EIA-930 files to one small table.

    python fetch.py              # download and check every file against the contract, reduce EIA-930
    python fetch.py --upstream   # ask the providers again and list any file that no longer matches its pin
    python fetch.py --pin DIR    # download every source and write DIR/pins.json (sizes and SHA-256) for the contract

Every file in ``../data_sources/peak-demand-temperature.json`` is pinned by URL, size and SHA-256:

- Energy-Charts (Fraunhofer ISE): one ``/public_power`` response a year, 2016 to 2025, for France, Spain, Italy and
  Germany, holding the ``Load`` series at 15-minute or hourly steps. The German responses for 2016 to 2024 are the
  same requests, and the same bytes, as those of the merit-order study.
- EIA-930 (U.S. Energy Information Administration): the twenty six-month ``BALANCE`` files of 2016 to 2025, hourly
  demand of every US balancing authority. They are downloaded one at a time, checked, reduced to the five balancing
  authorities of this study in ``derived/eia930.parquet`` and deleted.
- ERA5 hourly 2 m temperature at 30 grid cells, at the largest cities of each system, from the Open-Meteo
  historical weather API, one CSV a cell and year. The three Texas cells and the Munich cell for 2016 to 2024 are the
  files of the merit-order study.
- GeoNames ``cities15000``, places of 15,000 people or more, as stored in the data registry, to weight the cells
  by the population around them.

The Energy-Charts and Open-Meteo files are read from the copies stored in the data registry, datasets
``energy-charts-public-power-fr-es-it-de-2016-2025-2026-12-07`` and ``open-meteo-era5-city-cells-2016-2025-2026-12-07``:
both APIs have to be called slowly, so asking them on every run took about two hours and most of Open-Meteo's daily
quota. Each contract entry keeps the provider's request as ``source_url``, and ``--upstream`` asks the providers again
to show whether they have revised anything. EIA-930 is read from EIA. Nothing is committed here: the tables are rebuilt
on every run, or restored from the workflow cache.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent / "data_sources" / "peak-demand-temperature.json"
CACHE = HERE / ".cache"
DERIVED = HERE / "derived"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Medium-Blog/peak-demand-temperature (dfr@esmad.ipp.pt)"}
YEARS = range(2016, 2026)
EC = "https://api.energy-charts.info"
OM = "https://archive-api.open-meteo.com/v1/archive"
EIA = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles"
GEONAMES = (  # the copy of 7 December 2026 stored in the data registry; the upstream file is rebuilt every day
    "https://raw.githubusercontent.com/DiogoRibeiro7/data/3849920d806f812bb726f619865809d4fc3d13c5/datasets/"
    "geonames-cities15000-2026-12-07/raw/geonames/cities15000-2026-12-07.zip"
)
COUNTRIES = {"France": "fr", "Spain": "es", "Italy": "it", "Germany": "de"}
BALANCING_AUTHORITIES = {
    "ERCOT": "ERCO",
    "PJM": "PJM",
    "CAISO": "CISO",
    "NYISO": "NYIS",
    "ISO-NE": "ISNE",
}

# ERA5 grid cells (0.25 degree) at the largest cities of each system, chosen before any estimation. The weight of
# each cell is the population of the GeoNames places nearest to it (see prep.cell_weights). Cells marked
# "merit" are the cells of the merit-order study, whose files for 2016 to 2024 are reused.
CELLS: dict[str, tuple[float, float, str, str, bool]] = {
    "fr_par": (48.75, 2.25, "France", "Paris", False),
    "fr_lyo": (45.75, 4.75, "France", "Lyon", False),
    "fr_mrs": (43.50, 5.25, "France", "Marseille", False),
    "fr_lil": (50.75, 3.00, "France", "Lille", False),
    "es_mad": (40.50, -3.75, "Spain", "Madrid", False),
    "es_bcn": (41.50, 2.00, "Spain", "Barcelona", False),
    "es_vlc": (39.50, -0.50, "Spain", "Valencia", False),
    "es_svq": (37.50, -6.00, "Spain", "Seville", False),
    "it_mil": (45.50, 9.25, "Italy", "Milan", False),
    "it_rom": (42.00, 12.50, "Italy", "Rome", False),
    "it_nap": (41.00, 14.25, "Italy", "Naples", False),
    "it_tor": (45.00, 7.75, "Italy", "Turin", False),
    "de_ber": (52.50, 13.50, "Germany", "Berlin", False),
    "de_ham": (53.50, 10.00, "Germany", "Hamburg", False),
    "de_rhr": (51.25, 7.00, "Germany", "Rhine-Ruhr", False),
    "de_by": (48.50, 11.50, "Germany", "Munich", True),
    "tx_dfw": (32.75, -97.00, "ERCOT", "Dallas-Fort Worth", True),
    "tx_hou": (29.75, -95.25, "ERCOT", "Houston", True),
    "tx_sa": (29.50, -98.50, "ERCOT", "San Antonio", True),
    "pjm_phl": (40.00, -75.25, "PJM", "Philadelphia", False),
    "pjm_dca": (39.00, -77.00, "PJM", "Washington", False),
    "pjm_chi": (41.75, -87.75, "PJM", "Chicago", False),
    "pjm_pit": (40.50, -80.00, "PJM", "Pittsburgh", False),
    "ca_lax": (34.00, -118.25, "CAISO", "Los Angeles", False),
    "ca_bay": (37.75, -122.00, "CAISO", "San Francisco Bay", False),
    "ca_san": (32.75, -117.00, "CAISO", "San Diego", False),
    "ny_nyc": (40.75, -74.00, "NYISO", "New York City", False),
    "ny_buf": (43.00, -78.75, "NYISO", "Buffalo", False),
    "ne_bos": (42.25, -71.00, "ISO-NE", "Boston", False),
    "ne_hfd": (41.75, -72.75, "ISO-NE", "Hartford", False),
}


def year_span(y: int) -> tuple[str, str]:
    return f"{y}-01-01", f"{y}-12-31"


def sources() -> dict[str, str]:
    """Every file the study uses, by cache name."""
    s: dict[str, str] = {}
    for y in YEARS:
        a, b = year_span(y)
        for cc in COUNTRIES.values():
            s[f"ec/ec_power_{cc}_{y}.json"] = f"{EC}/public_power?country={cc}&start={a}&end={b}"
        for site, (lat, lon, _, _, merit) in CELLS.items():
            if merit and y <= 2024:
                hourly = "wind_speed_100m,shortwave_radiation,temperature_2m&models=era5&wind_speed_unit=ms"
            else:
                hourly = "temperature_2m&models=era5"
            s[f"om/om_{site}_{y}.csv"] = (
                f"{OM}?latitude={lat}&longitude={lon}&start_date={a}&end_date={b}&hourly={hourly}"
                "&timezone=GMT&format=csv"
            )
        for half in ("Jan_Jun", "Jul_Dec"):
            s[f"eia930/EIA930_BALANCE_{y}_{half}.csv"] = f"{EIA}/EIA930_BALANCE_{y}_{half}.csv"
    s["geonames/cities15000-2026-12-07.zip"] = GEONAMES
    return s


# ---------------------------------------------------------------- downloading

PACE = {
    "api.energy-charts.info": 25.0,
    "archive-api.open-meteo.com": 20.0,
    "www.eia.gov": 1.0,
    "raw.githubusercontent.com": 0.1,
}


def host(url: str) -> str:
    return url.split("/")[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, tries: int = 8) -> None:
    """Fetch ``url`` to ``dest``, waiting out rate limits (HTTP 429) and retrying transient failures."""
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
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode("utf-8", "replace")
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: HTTP {e.code} {msg}") from e
            wait = 900 if "Hourly" in msg else (75 if e.code == 429 else 20 * (attempt + 1))
            print(
                f"HTTP {e.code} for {dest.name}: {msg.strip()[:120]}; waiting {wait} s",
                flush=True,
            )
            time.sleep(wait)
        except Exception as e:  # network errors are retried, then raised
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e!r}") from e
            time.sleep(20 * (attempt + 1))


def download_all(todo: dict[str, str], after=None, root: Path = CACHE) -> None:
    """Download ``todo`` (name -> url), one queue per host so each host's pace is kept while hosts run in parallel.

    ``after(name, path)`` runs once a file is on disk, in the host's thread (used to reduce and delete EIA-930).
    """
    from concurrent.futures import ThreadPoolExecutor

    queues: dict[str, list[tuple[str, str]]] = {}
    for name, url in todo.items():
        queues.setdefault(host(url), []).append((name, url))

    def run(h: str) -> None:
        for i, (name, url) in enumerate(queues[h]):
            download(url, root / name)
            print(f"{h}: {i + 1}/{len(queues[h])} {name}", flush=True)
            if after:
                after(name, root / name)
            time.sleep(PACE.get(h, 2.0))

    with ThreadPoolExecutor(max_workers=max(1, len(queues))) as ex:
        for f in [ex.submit(run, h) for h in queues]:
            f.result()


# ---------------------------------------------------------------- EIA-930

EIA_COLUMNS = {
    "Balancing Authority": "ba",
    "UTC Time at End of Hour": "utc_end",
    "Demand (MW)": "demand",
    "Demand (MW) (Adjusted)": "demand_adjusted",
    "Demand Forecast (MW)": "demand_forecast",
}


def reduce_eia(path: Path) -> None:
    """Keep the five balancing authorities' hourly demand from one six-month file, in derived/eia930_<name>.parquet."""
    import pandas as pd

    head = pd.read_csv(path, nrows=0).columns
    cols = [c for c in EIA_COLUMNS if c in head]
    df = pd.read_csv(path, usecols=cols, dtype=str)
    df = df.rename(columns=EIA_COLUMNS)
    df = df[df.ba.isin(BALANCING_AUTHORITIES.values())].copy()
    for c in ("demand", "demand_adjusted", "demand_forecast"):
        if c in df:
            df[c] = pd.to_numeric(df[c].str.replace(",", "", regex=False), errors="coerce")
        else:
            df[c] = float("nan")
    df["utc_end"] = pd.to_datetime(df.utc_end, format="%m/%d/%Y %I:%M:%S %p")
    DERIVED.mkdir(exist_ok=True)
    df[["ba", "utc_end", "demand", "demand_adjusted", "demand_forecast"]].to_parquet(
        DERIVED / f"eia930_{path.stem}.parquet", index=False
    )


def combine_eia() -> Path:
    import pandas as pd

    parts = sorted(DERIVED.glob("eia930_EIA930_BALANCE_*.parquet"))
    out = DERIVED / "eia930.parquet"
    pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).sort_values(["ba", "utc_end"]).to_parquet(
        out, index=False
    )
    return out


def eia_key(files: list[dict]) -> str:
    """A fingerprint of the pinned EIA-930 files, stored next to the reduced table."""
    pins = sorted((e["path"], e["sha256"]) for e in files if e["path"].startswith("eia930/"))
    return hashlib.sha256(json.dumps(pins).encode()).hexdigest()


# ---------------------------------------------------------------- contract


def pin(out: Path) -> int:
    """Download every source, record its size and SHA-256 for the contract, and reduce EIA-930."""
    srcs = sources()
    entries: dict[str, dict] = {}

    def record(name: str, path: Path) -> None:
        entries[name] = {
            "path": name,
            "url": srcs[name],
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        if name.startswith("eia930/"):
            reduce_eia(path)
            path.unlink()

    todo = {n: u for n, u in srcs.items() if not (CACHE / n).exists()}
    for n in set(srcs) - set(todo):
        record(n, CACHE / n)
    download_all(todo, after=record)
    combine_eia()
    files = [entries[n] for n in srcs]
    (DERIVED / "eia930.key").write_text(eia_key(files) + "\n")
    out.mkdir(parents=True, exist_ok=True)
    (out / "pins.json").write_text(json.dumps(files, indent=2) + "\n")
    print(f"pinned {len(files)} files")
    return 0


def check(entry: dict, path: Path) -> None:
    got = sha256(path)
    if path.stat().st_size != entry["bytes"] or got != entry["sha256"]:
        raise RuntimeError(
            f"{entry['path']}: {path.stat().st_size} bytes, sha256 {got}; the contract pins {entry['bytes']} bytes,"
            f" sha256 {entry['sha256']}. The provider has replaced the file: review it and update the contract."
        )


def fetch_all() -> dict[str, Path]:
    """Download every pinned file not already cached or reduced, and check each against the contract."""
    files = json.loads(CONTRACT.read_text())["files"]
    marker = DERIVED / "eia930.key"
    eia_done = marker.exists() and marker.read_text().strip() == eia_key(files)
    if not eia_done:
        for p in DERIVED.glob("eia930*.parquet"):
            p.unlink()
    by_name = {e["path"]: e for e in files}

    def verify(name: str, path: Path) -> None:
        check(by_name[name], path)
        if name.startswith("eia930/"):
            reduce_eia(path)
            path.unlink()

    todo = {
        e["path"]: e["url"]
        for e in files
        if not (CACHE / e["path"]).exists() and not (eia_done and e["path"].startswith("eia930/"))
    }
    for e in files:
        if e["path"] not in todo and not e["path"].startswith("eia930/"):
            check(e, CACHE / e["path"])
    download_all(todo, after=verify)
    if not eia_done:
        combine_eia()
        marker.write_text(eia_key(files) + "\n")
    paths = {e["path"]: CACHE / e["path"] for e in files if not e["path"].startswith("eia930/")}
    paths["derived/eia930"] = DERIVED / "eia930.parquet"
    return paths


def check_upstream() -> int:
    """Download every file that has a provider request (``source_url``) again and list those that changed.

    GeoNames is left out: it rebuilds ``cities15000`` every day, which is why the study reads a stored copy. The files
    go to ``.cache-upstream`` and the study's own cache is not touched.
    """
    files = json.loads(CONTRACT.read_text())["files"]
    entries = {e["path"]: e for e in files if e.get("source_url") and not e["path"].startswith("geonames/")}
    target = HERE / ".cache-upstream"
    changed: list[str] = []

    def compare(name: str, path: Path) -> None:
        e = entries[name]
        if path.stat().st_size != e["bytes"] or sha256(path) != e["sha256"]:
            changed.append(f"{name}: {path.stat().st_size} bytes, sha256 {sha256(path)}")

    todo = {n: e["source_url"] for n, e in entries.items() if not (target / n).exists()}
    for n in set(entries) - set(todo):
        compare(n, target / n)
    download_all(todo, after=compare, root=target)
    print(f"{len(entries)} provider files checked, {len(changed)} differ from the pins")
    for line in sorted(changed):
        print("  " + line)
    return 1 if changed else 0


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--pin":
        return pin(Path(sys.argv[2]))
    if len(sys.argv) == 2 and sys.argv[1] == "--upstream":
        return check_upstream()
    paths = fetch_all()
    print(f"{len(paths)} files verified or built")
    return 0


if __name__ == "__main__":
    sys.exit(main())
