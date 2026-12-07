"""Data check for the outage study (temporary): which sources answer from a runner, and what they hold."""

from __future__ import annotations

import io
import json
import re
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

OUT = Path("probe_out")
OUT.mkdir(exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Medium-Blog/outage-extreme-days (dfr@esmad.ipp.pt)"}


def get(url: str, limit: int | None = None) -> tuple[int, bytes, dict]:
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read(limit) if limit else r.read()
            return r.status, data, dict(r.headers)
    except Exception as e:  # noqa: BLE001
        return -1, str(e).encode(), {}


def save(name: str, data: bytes) -> None:
    (OUT / name).write_bytes(data)


def log(*a) -> None:
    print(*a, flush=True)


def ods_search(host: str, term: str, tag: str) -> None:
    q = urllib.parse.quote(f'search("{term}")')
    url = f"https://{host}/api/explore/v2.1/catalog/datasets?where={q}&limit=50"
    s, d, _ = get(url)
    log(f"[{tag}] {term}: {s} {len(d)} bytes")
    save(f"{tag}_{term}.json", d)
    if s == 200:
        try:
            for r in json.loads(d).get("results", []):
                m = r.get("metas", {}).get("default", {})
                log(f"   {r.get('dataset_id')} | {m.get('title')} | records {m.get('records_count')} | "
                    f"modified {m.get('modified')} | licence {m.get('license')}")
        except Exception as e:  # noqa: BLE001
            log("   parse error", e)


def ods_sample(host: str, ds: str, tag: str) -> None:
    url = f"https://{host}/api/explore/v2.1/catalog/datasets/{ds}/records?limit=20"
    s, d, _ = get(url)
    log(f"[{tag}] sample {ds}: {s} {len(d)} bytes")
    save(f"{tag}_{ds}_sample.json", d)
    url = f"https://{host}/api/explore/v2.1/catalog/datasets/{ds}"
    s, d, _ = get(url)
    save(f"{tag}_{ds}_meta.json", d)


def ckan(host: str, q: str, tag: str) -> None:
    url = f"https://{host}/api/3/action/package_search?q={urllib.parse.quote(q)}&rows=50"
    s, d, _ = get(url)
    log(f"[{tag}] ckan {q}: {s} {len(d)} bytes")
    save(f"{tag}_{q}.json", d)
    if s == 200:
        try:
            for p in json.loads(d)["result"]["results"]:
                log(f"   {p.get('name')} | {p.get('title')} | licence {p.get('license_title')}")
                for res in p.get("resources", []):
                    log(f"      - {res.get('name')} | {res.get('format')} | {res.get('url')}")
        except Exception as e:  # noqa: BLE001
            log("   parse error", e)


def main() -> None:
    # 1. EAGLE-I on figshare
    s, d, _ = get("https://api.figshare.com/v2/articles/24237376")
    log(f"[eaglei] figshare article: {s}")
    save("eaglei_figshare.json", d)
    if s == 200:
        art = json.loads(d)
        log("   version", art.get("version"), "licence", art.get("license", {}).get("name"))
        for f in art.get("files", []):
            log(f"   {f['name']} {f['size']} {f['download_url']} md5 {f.get('computed_md5')}")
        # the smallest outage year, to see the columns
        files = {f["name"]: f for f in art.get("files", [])}
        for name in ("MCC.csv", "coverage_history.csv", "DQI.csv"):
            if name in files:
                s2, d2, _ = get(files[name]["download_url"])
                save(f"eaglei_{name}", d2)
                log(f"   fetched {name}: {s2} {len(d2)}")
        yearly = sorted((f for f in art.get("files", []) if re.search(r"20\d\d", f["name"])), key=lambda f: f["size"])
        if yearly:
            f = yearly[0]
            s2, d2, _ = get(f["download_url"], limit=2_000_000)
            save(f"eaglei_head_{f['name']}", d2[:200_000])
            log(f"   head of {f['name']}: {s2}")

    # 2. EIA-861 (reliability)
    for y in (2024, 2023):
        s, d, _ = get(f"https://www.eia.gov/electricity/data/eia861/zip/f861{y}.zip")
        log(f"[eia861] {y}: {s} {len(d)} bytes")
        if s == 200:
            z = zipfile.ZipFile(io.BytesIO(d))
            log("   " + ", ".join(z.namelist()))
            for n in z.namelist():
                if "eliab" in n.lower():
                    save(f"eia861_{Path(n).name}", z.read(n))
            break

    # 3. OE-417
    s, d, _ = get("https://www.oe.netl.doe.gov/OE417_annual_summary.aspx")
    log(f"[oe417] page: {s} {len(d)}")
    save("oe417_page.html", d)
    links = sorted(set(re.findall(rb'href="([^"]+\.xlsx?)"', d)))
    for ln in links[:60]:
        log("   ", ln.decode(errors="replace"))
    if links:
        url = urllib.parse.urljoin("https://www.oe.netl.doe.gov/", links[-1].decode())
        s2, d2, _ = get(url)
        save("oe417_last" + Path(url).suffix, d2)
        log(f"   fetched {url}: {s2} {len(d2)}")

    # 4. GB distribution network operators
    for host, tag in (
        ("ukpowernetworks.opendatasoft.com", "ukpn"),
        ("spenergynetworks.opendatasoft.com", "spen"),
        ("electricitynorthwest.opendatasoft.com", "enwl"),
        ("northernpowergrid.opendatasoft.com", "npg"),
    ):
        for term in ("interruption", "fault", "incentive"):
            ods_search(host, term, tag)
    for host, tag in (("connecteddata.nationalgrid.co.uk", "nged"), ("data.ssen.co.uk", "ssen")):
        for q in ("fault", "interruption", "nafirs"):
            ckan(host, q, tag)
    for url, name in (
        ("https://data.ssen.co.uk/api/3/action/package_show?id=nafirs", "ssen_nafirs_show.json"),
        ("https://data.ssen.co.uk/ssen-distribution/nafirs", "ssen_nafirs_page.html"),
    ):
        s, d, _ = get(url)
        save(name, d)
        log(f"[ssen] {url}: {s} {len(d)}")

    # 5. Samples of the datasets that look like fault records
    for host, tag in (
        ("ukpowernetworks.opendatasoft.com", "ukpn"),
        ("spenergynetworks.opendatasoft.com", "spen"),
        ("electricitynorthwest.opendatasoft.com", "enwl"),
        ("northernpowergrid.opendatasoft.com", "npg"),
    ):
        seen = set()
        for term in ("interruption", "fault", "incentive"):
            p = OUT / f"{tag}_{term}.json"
            try:
                res = json.loads(p.read_bytes()).get("results", [])
            except Exception:  # noqa: BLE001
                continue
            for r in res:
                ds = r.get("dataset_id")
                title = (r.get("metas", {}).get("default", {}).get("title") or "").lower()
                keys = ("fault", "interruption", "incentive", "power cut")
                if ds and ds not in seen and any(k in title for k in keys):
                    seen.add(ds)
                    ods_sample(host, ds, tag)


if __name__ == "__main__":
    main()
