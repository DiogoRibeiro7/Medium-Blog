"""Data check for the outage study (temporary), third pass: CEER reports, EIA-861 reliability files, and the EAGLE-I
county records aggregated to daily state totals."""

from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import duckdb

OUT = Path("probe_out")
OUT.mkdir(exist_ok=True)
TMP = Path("/tmp/eaglei")
TMP.mkdir(exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Medium-Blog/outage-extreme-days (dfr@esmad.ipp.pt)"}
manifest: list[dict] = []


def get(url: str) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, r.read()
    except Exception as e:  # noqa: BLE001
        return -1, str(e).encode()


def download(url: str, dest: Path) -> dict:
    req = urllib.request.Request(url, headers=UA)
    h = hashlib.sha256()
    n = 0
    with urllib.request.urlopen(req, timeout=1800) as r, dest.open("wb") as fh:
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            fh.write(b)
            h.update(b)
            n += len(b)
    rec = {"url": url, "file": dest.name, "bytes": n, "sha256": h.hexdigest()}
    manifest.append(rec)
    print("   ", rec, flush=True)
    return rec


def ceer() -> None:
    pages = [
        "https://www.ceer.eu/?s=benchmarking+report",
        "https://www.ceer.eu/publication/7th-ceer-ecrb-benchmarking-report-on-the-quality-of-electricity-and-gas-supply/",
    ]
    links: set[str] = set()
    for p in pages:
        s, d = get(p)
        print(f"[ceer] {p}: {s} {len(d)}", flush=True)
        (OUT / f"ceer_page_{len(links)}.html").write_bytes(d)
        for m in re.findall(rb'href="([^"]+\.pdf)"', d):
            u = urllib.parse.urljoin(p, m.decode())
            if re.search(r"(?i)benchmark|quality|continuity|eqs", u):
                links.add(u)
    links |= {
        "https://ceer.eu/wp-content/uploads/2024/04/7th-Benchmarking-Report-2022.pdf",
        "https://ceer.eu/wp-content/uploads/2024/04/C18-EQS-86-03_Benchmarking_Report_6.1.pdf",
        "https://www.nve.no/Media/4865/4-c16-eqs-72-03_ceer-6thbr_annexes-lists.pdf",
        "https://webfileservice.nve.no/API/PublishedFiles/Download/201506197/1577423",
    }
    for u in sorted(links):
        print("   link", u, flush=True)
    for u in sorted(links):
        name = "ceer_" + re.sub(r"[^A-Za-z0-9._-]", "_", u.split("/")[-1])[:80]
        if not name.endswith(".pdf"):
            name += ".pdf"
        try:
            download(u, OUT / name)
        except Exception as e:  # noqa: BLE001
            print("   failed", u, e, flush=True)


def eia861() -> None:
    for y in range(2013, 2026):
        for url in (
            f"https://www.eia.gov/electricity/data/eia861/zip/f861{y}.zip",
            f"https://www.eia.gov/electricity/data/eia861/archive/zip/f861{y}.zip",
        ):
            s, d = get(url)
            ok = s == 200 and d[:2] == b"PK"
            print(f"[eia861] {y} {url}: {s} {len(d)} zip={ok}", flush=True)
            if ok:
                manifest.append({"url": url, "bytes": len(d), "sha256": hashlib.sha256(d).hexdigest()})
                z = zipfile.ZipFile(io.BytesIO(d))
                for n in z.namelist():
                    if "eliab" in n.lower():
                        (OUT / f"eia861_{y}_{Path(n).name}").write_bytes(z.read(n))
                        print("     ", n, flush=True)
                break


def eaglei() -> None:
    s, d = get("https://api.figshare.com/v2/articles/24237376")
    art = json.loads(d)
    files = {f["name"]: f for f in art["files"]}
    download(files["MCC.csv"]["download_url"], OUT / "eaglei_MCC.csv")
    con = duckdb.connect()
    parts = []
    for name in sorted(n for n in files if n.startswith("eaglei_outages_")):
        path = TMP / name
        download(files[name]["download_url"], path)
        cols = con.execute(f"SELECT * FROM read_csv_auto('{path}', sample_size=20000) LIMIT 1").description
        names = [c[0] for c in cols]
        val = "customers_out" if "customers_out" in names else "sum"
        q = f"""
            SELECT state, CAST(run_start_time AS DATE) AS day,
                   SUM(COALESCE({val}, 0)) * 15.0 AS customer_minutes,
                   COUNT(*) AS records, COUNT(DISTINCT run_start_time) AS snapshots
            FROM read_csv('{path}', header=true, all_varchar=false, auto_detect=true, sample_size=-1)
            GROUP BY 1, 2
        """
        df = con.execute(q).df()
        df["file"] = name
        parts.append(df)
        # the largest simultaneous count per state and day: sum over counties within a snapshot, then max
        q2 = f"""
            WITH s AS (
              SELECT state, run_start_time, SUM(COALESCE({val}, 0)) AS out
              FROM read_csv('{path}', header=true, auto_detect=true, sample_size=-1)
              GROUP BY 1, 2)
            SELECT state, CAST(run_start_time AS DATE) AS day, MAX(out) AS peak_out FROM s GROUP BY 1, 2
        """
        pk = con.execute(q2).df()
        pk.to_parquet(OUT / f"eaglei_peak_{name[:-4]}.parquet")
        df.to_parquet(OUT / f"eaglei_daily_{name[:-4]}.parquet")
        q3 = f"""
            SELECT run_start_time AS t, SUM(COALESCE({val}, 0)) AS out, COUNT(*) AS counties
            FROM read_csv('{path}', header=true, auto_detect=true, sample_size=-1) GROUP BY 1 ORDER BY 1
        """
        con.execute(q3).df().to_parquet(OUT / f"eaglei_national_{name[:-4]}.parquet")
        print(f"[eaglei] {name}: {len(df)} state-days, {df.customer_minutes.sum():.3e} customer-minutes", flush=True)
        path.unlink()


def main() -> None:
    ceer()
    eia861()
    eaglei()
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
