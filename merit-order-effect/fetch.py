"""Download the sources for the merit-order study (wind, solar and day-ahead prices in Germany and ERCOT).

python fetch.py probe --out probe     # reachability, formats and repeatability of every candidate source
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"


def get(url: str, timeout: int = 300) -> tuple[int, bytes, str, dict]:
    """Return (status, body, final url, headers); never raise on HTTP errors."""
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), r.geturl(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:2000], url, dict(e.headers or {})
    except Exception as e:  # noqa: BLE001 - a probe reports every failure
        return -1, repr(e).encode(), url, {}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


EC = "https://api.energy-charts.info"
SMARD = "https://www.smard.de/app/chart_data"
OM = "https://archive-api.open-meteo.com/v1/archive"
EIA930 = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{y}_{h}.csv"
ERCOT_LIST = "https://www.ercot.com/misapp/servlets/IceDocListJsonWS?reportTypeId={rid}"
ERCOT_DL = "https://www.ercot.com/misdownload/servlets/mirDownload?doclookupId={doc}"


def probe(out: Path) -> None:
    """Second probe: ERCOT archives, EIA-930 repeatability, Open-Meteo yearly requests, forecast coverage."""
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    # EIA-930: the same file as in the first probe, to see whether it is regenerated
    st, body, _, hdr = get(EIA930.format(y=2019, h="Jan_Jun"))
    log(
        f"EIA930 2019 Jan_Jun: {st}, {len(body)} bytes, sha {sha(body)[:16]} (first probe 02548d6bc49f3cff), "
        f"last-modified {hdr.get('Last-Modified')}"
    )

    # ERCOT: generation and load archive pages, every link to a data file
    for page in ["https://www.ercot.com/gridinfo/generation", "https://www.ercot.com/gridinfo/load/load_hist"]:
        st, body, _, _ = get(page)
        log(f"\n## {page}: {st}")
        for m in sorted(set(re.findall(r'href="([^"]+)"', body.decode("utf-8", "replace")))):
            if re.search(r"\.(zip|xlsx?|csv)$", m, re.I):
                log("  " + m)
    st, z, _, _ = get("https://www.ercot.com/files/docs/2021/03/10/FuelMixReport_PreviousYears.zip")
    log(f"\nFuelMixReport_PreviousYears.zip: {st}, {len(z)} bytes")
    try:
        with zipfile.ZipFile(io.BytesIO(z)) as zf:
            for i in zf.infolist():
                log(f"  {i.filename} {i.file_size}")
    except Exception as e:  # noqa: BLE001
        log(f"  not a zip {e!r}")
    for y in [2021, 2022, 2023, 2024]:
        st, b, _, _ = get(f"https://www.ercot.com/gridinfo/generation?year={y}")
        hits = sorted(set(re.findall(r'href="([^"]*IntGenbyFuel[^"]*)"', b.decode("utf-8", "replace"))))
        log(f"generation?year={y}: {st} {hits}")
    st, b, _, _ = get("https://www.ercot.com/files/docs/2025/02/07/IntGenbyFuel2025.xlsx")
    log(f"IntGenbyFuel2025.xlsx: {st}, {len(b)} bytes, sha {sha(b)[:16]}")
    try:
        import openpyxl

        wb = openpyxl.load_workbook(io.BytesIO(b), read_only=True)
        log(f"  sheets {wb.sheetnames}")
        ws = wb[wb.sheetnames[1]]
        for r in list(ws.iter_rows(max_row=4, values_only=True)):
            log("  " + repr(r[:8]))
    except Exception as e:  # noqa: BLE001
        log(f"  read failed {e!r}")

    # Energy-Charts day-ahead forecasts: first year with data
    for y in [2015, 2016, 2018]:
        st, b, _, _ = get(
            f"{EC}/public_power_forecast?country=de&production_type=wind_onshore"
            f"&forecast_type=day-ahead&start={y}-01-01&end={y}-12-31"
        )
        try:
            j = json.loads(b)
            v = [x for x in j.get("forecast_values", []) if x is not None]
            log(
                f"EC wind_onshore forecast {y}: {st}, {len(j.get('unix_seconds', []))} stamps, {len(v)} values, "
                f"keys {list(j)}"
            )
        except Exception as e:  # noqa: BLE001
            log(f"EC forecast {y}: {st} {e!r} {b[:200]!r}")
        time.sleep(30)

    # Open-Meteo: one point, one year per request, three years
    for y in [2016, 2020, 2024]:
        q = (
            f"?latitude=53.0&longitude=13.75&start_date={y}-01-01&end_date={y}-12-31"
            "&hourly=wind_speed_100m,shortwave_radiation,temperature_2m&models=era5&wind_speed_unit=ms"
            "&timezone=GMT&format=csv"
        )
        t0 = time.time()
        st, b, _, hdr = get(OM + q, timeout=120)
        log(f"OM {y}: {st}, {len(b)} bytes, {time.time() - t0:.1f}s, {b[-120:]!r}")
        time.sleep(3)

    (out / "report2.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe"])
    ap.add_argument("--out", type=Path, default=Path("probe"))
    a = ap.parse_args()
    if a.cmd == "probe":
        probe(a.out)


if __name__ == "__main__":
    main()
