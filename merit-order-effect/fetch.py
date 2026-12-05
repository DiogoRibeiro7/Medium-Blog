"""Download the sources for the merit-order study (wind, solar and day-ahead prices in Germany and ERCOT).

python fetch.py probe --out probe     # reachability, formats and repeatability of every candidate source
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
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
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    def show(name: str, url: str, keep: int = 600, save: bool = False) -> bytes:
        t0 = time.time()
        st, body, final, hdr = get(url)
        log(f"\n## {name}\n{url}\nstatus {st}, {len(body)} bytes, {time.time() - t0:.1f}s, sha {sha(body)[:16]}")
        if final != url:
            log(f"final url {final}")
        log(f"content-type {hdr.get('Content-Type')}, last-modified {hdr.get('Last-Modified')}")
        log(body[:keep].decode("utf-8", "replace"))
        if save:
            (out / (re.sub(r"[^A-Za-z0-9]+", "_", name)[:60] + ".txt")).write_bytes(body[:200_000])
        return body

    # ---------------- Germany: Energy-Charts ----------------
    for bzn, s, e in [
        ("DE-LU", "2019-01-07", "2019-01-08"),
        ("DE-AT-LU", "2015-01-05", "2015-01-06"),
        ("DE-LU", "2025-10-06", "2025-10-07"),
    ]:
        show(f"EC price {bzn} {s}", f"{EC}/price?bzn={bzn}&start={s}&end={e}", 900)
    b1 = show("EC public_power 2015", f"{EC}/public_power?country=de&start=2015-01-05&end=2015-01-05", 400)
    try:
        j = json.loads(b1)
        log("production types: " + ", ".join(p["name"] for p in j.get("production_types", [])))
        log(f"points {len(j.get('unix_seconds', []))}, step {j['unix_seconds'][1] - j['unix_seconds'][0]}")
    except Exception as e:  # noqa: BLE001
        log(f"parse failed {e!r}")
    for pt in ["wind_onshore", "wind_offshore", "solar", "load"]:
        show(
            f"EC forecast {pt} 2016",
            f"{EC}/public_power_forecast?country=de&production_type={pt}"
            f"&forecast_type=day-ahead&start=2016-03-07&end=2016-03-07",
            500,
        )
    time.sleep(35)
    a = get(f"{EC}/price?bzn=DE-LU&start=2020-01-01&end=2020-12-31")
    time.sleep(35)
    b = get(f"{EC}/price?bzn=DE-LU&start=2020-01-01&end=2020-12-31")
    log(f"\n## EC full-year price twice: status {a[0]},{b[0]} bytes {len(a[1])},{len(b[1])} same {a[1] == b[1]}")
    time.sleep(35)
    show("EC public_power full year 2020", f"{EC}/public_power?country=de&start=2020-01-01&end=2020-12-31", 200)

    # ---------------- Germany: SMARD ----------------
    for flt, reg in [("4169", "DE-LU"), ("4996", "DE-AT-LU"), ("4067", "DE"), ("123", "DE"), ("410", "DE")]:
        body = show(f"SMARD index {flt} {reg}", f"{SMARD}/{flt}/{reg}/index_hour.json", 200)
        try:
            ts = json.loads(body)["timestamps"]
            log(f"{len(ts)} weekly files, first {ts[0]}, last {ts[-1]}")
            show(f"SMARD week {flt} {reg}", f"{SMARD}/{flt}/{reg}/{flt}_{reg}_hour_{ts[10]}.json", 300)
        except Exception as e:  # noqa: BLE001
            log(f"parse failed {e!r}")

    # ---------------- United States: EIA-930 ----------------
    body = show("EIA930 2019 Jan_Jun", EIA930.format(y=2019, h="Jan_Jun"), 1500)
    erco = [ln for ln in body.decode("utf-8", "replace").splitlines() if ln.startswith("ERCO")][:3]
    log("ERCO rows:\n" + "\n".join(erco))
    st, body2, _, hdr = get(EIA930.format(y=2025, h="Jul_Dec"))
    log(f"\n## EIA930 2025 Jul_Dec status {st} bytes {len(body2)} last-modified {hdr.get('Last-Modified')}")
    log(body2[:1500].decode("utf-8", "replace"))

    # ---------------- United States: ERCOT ----------------
    for rid, name in [
        ("13060", "DAM hub and load zone prices, historical"),
        ("13061", "RTM hub and load zone prices, historical"),
    ]:
        body = show(f"ERCOT list {rid} {name}", ERCOT_LIST.format(rid=rid), 300, save=True)
        try:
            docs = json.loads(body)["ListDocsByRptTypeRes"]["DocumentList"]
            for d in docs[:30]:
                doc = d["Document"]
                log(f"  {doc.get('DocID')} {doc.get('FriendlyName')} {doc.get('PublishDate')}")
            if rid == "13060" and docs:
                doc = docs[0]["Document"]["DocID"]
                st, z, _, hdr = get(ERCOT_DL.format(doc=doc))
                log(f"  download {doc}: status {st}, {len(z)} bytes, {hdr.get('Content-Type')}, sha {sha(z)[:16]}")
        except Exception as e:  # noqa: BLE001
            log(f"parse failed {e!r}")
    page = show("ERCOT generation page", "https://www.ercot.com/gridinfo/generation", 200)
    for m in sorted(set(re.findall(r'href="([^"]+)"', page.decode("utf-8", "replace")))):
        if any(k in m.lower() for k in ("fuel", "wind", "solar", "doclookup", ".zip", ".xls")):
            log("  link " + m)

    # ---------------- Weather: Open-Meteo archive (ERA5) ----------------
    q = (
        "?latitude=54.5&longitude=9.3&start_date=2019-01-01&end_date=2019-01-31"
        "&hourly=wind_speed_100m,shortwave_radiation,temperature_2m&models=era5&wind_speed_unit=ms&timezone=GMT"
    )
    c1 = show("OM csv 1", OM + q + "&format=csv", 700)
    time.sleep(5)
    c2 = get(OM + q + "&format=csv")[1]
    log(f"OM csv repeat identical: {c1 == c2}")
    j1 = show("OM json", OM + q, 400)
    log(f"generationtime in json: {b'generationtime' in j1}")
    t0 = time.time()
    st, big, _, _ = get(OM + q.replace("2019-01-01", "2015-01-01").replace("2019-01-31", "2025-09-30") + "&format=csv")
    log(f"\n## OM 2015-2025 one point: status {st}, {len(big)} bytes, {time.time() - t0:.1f}s")
    log(big[-300:].decode("utf-8", "replace"))

    (out / "report.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe"])
    ap.add_argument("--out", type=Path, default=Path("probe"))
    a = ap.parse_args()
    if a.cmd == "probe":
        probe(a.out)


if __name__ == "__main__":
    main()
