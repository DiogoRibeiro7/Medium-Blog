"""Download the sources for the auction study (German onshore wind tenders and US offshore wind lease sales).

python fetch.py probe --out probe    # what the Bundesnetzagentur and BOEM publish, and in which formats
"""

from __future__ import annotations

import argparse
import hashlib
import io
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"
BNETZA = "https://www.bundesnetzagentur.de"
BOEM = "https://www.boem.gov"


def get(url: str, timeout: int = 120) -> tuple[int, bytes, str, dict]:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(), r.geturl(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:2000], url, dict(e.headers or {})
    except Exception as e:  # noqa: BLE001 - a probe reports every failure
        return -1, repr(e).encode(), url, {}


def links(html: bytes, base: str) -> list[tuple[str, str]]:
    out = []
    for href, text in re.findall(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', html.decode("utf-8", "replace"), re.S):
        t = re.sub(r"<[^>]+>|\s+", " ", text).strip()
        out.append((urllib.parse.urljoin(base, href.replace("&amp;", "&")), t))
    return out


def probe(out: Path) -> None:
    import pandas as pd

    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    # ---------------- Bundesnetzagentur: onshore wind tenders ----------------
    start = (
        f"{BNETZA}/DE/Fachthemen/ElektrizitaetundGas/Ausschreibungen/Wind_Onshore/BeendeteAusschreibungen/start.html"
    )
    st, html, final, _ = get(start)
    log(f"## BNetzA results page {st} {final} {len(html)} bytes")
    (out / "bnetza_start.html").write_bytes(html)
    try:
        tables = pd.read_html(io.BytesIO(html), decimal=",", thousands=".")
        log(f"{len(tables)} tables")
        for i, t in enumerate(tables):
            log(f"-- table {i}: shape {t.shape}")
            log(t.to_string(max_cols=12, max_colwidth=40)[:3000])
    except Exception as e:  # noqa: BLE001
        log(f"read_html failed {e!r}")
    year_pages = [u for u, t in links(html, final) if "BeendeteAusschreibungen" in u]
    log("links on the results page:\n" + "\n".join(sorted(set(year_pages)))[:4000])
    round_pages = set()
    for u in sorted(set(year_pages))[:40]:
        st, h, f, _ = get(u)
        for v, _t in links(h, f):
            if "Gebotstermin" in v or "GT" in v.split("/")[-2:][0]:
                round_pages.add(v)
        time.sleep(0.5)
    log(f"\nround pages found: {len(round_pages)}")
    xlsx = []
    for u in sorted(round_pages)[:60]:
        st, h, f, _ = get(u)
        files = [
            (v, t) for v, t in links(h, f) if re.search(r"\.(xlsx?|pdf|csv)", v, re.I) or "blob=publicationFile" in v
        ]
        log(f"{u} -> {st}: " + "; ".join(f"{t[:50]} <{v}>" for v, t in files)[:1200])
        xlsx += [v for v, t in files if "xlsx" in (t + v).lower() or "Zuschl" in v]
        time.sleep(0.5)
    for u in xlsx[:3] + xlsx[-2:]:
        st, b, f, h = get(u)
        log(f"\n### {u}: {st}, {len(b)} bytes, {h.get('Content-Type')}")
        try:
            book = pd.read_excel(io.BytesIO(b), sheet_name=None, header=None)
            for name, df in book.items():
                log(f"sheet {name} shape {df.shape}")
                log(df.head(8).to_string(max_colwidth=30)[:2500])
        except Exception as e:  # noqa: BLE001
            log(f"not a workbook {e!r}")

    # ---------------- BOEM: offshore wind lease sales ----------------
    pages = [
        "/renewable-energy/state-activities/new-york-bight",
        "/renewable-energy/state-activities/carolina-long-bay",
        "/renewable-energy/state-activities/gulf-america-activities",
        "/renewable-energy/state-activities/maine/gulf-maine",
        "/renewable-energy/state-activities/central-atlantic",
        "/renewable-energy/state-activities/california",
        "/renewable-energy/state-activities/humboldt-wind-energy-area",
        "/renewable-energy/state-activities/morro-bay-wind-energy-area",
        "/renewable-energy/state-activities/massachusetts",
        "/renewable-energy/state-activities/new-jersey",
        "/renewable-energy/state-activities/new-york",
        "/renewable-energy/state-activities/north-carolina",
        "/renewable-energy/state-activities/maryland",
        "/renewable-energy/state-activities/virginia",
        "/renewable-energy/state-activities/rhode-island-massachusetts",
        "/renewable-energy/lease-and-grant-information",
        "/oil-gas-energy/leasing/swiler-table-offshore-wind-competitive-lease-sales",
    ]
    docs = set()
    for p in pages:
        st, h, f, _ = get(BOEM + p)
        found = [
            (v, t)
            for v, t in links(h, f)
            if re.search(r"round|result|bid|winner|sale|swiler|lease", (v + t), re.I)
            and re.search(r"\.(pdf|xlsx?|csv)", v, re.I)
        ]
        log(f"\n## BOEM {p}: {st} -> {f}")
        for v, t in found:
            log(f"  {t[:70]} <{v}>")
            docs.add(v)
        time.sleep(0.5)
    for v in sorted(docs):
        if re.search(r"round", v, re.I):
            st, b, f, h = get(v)
            log(f"\n### {v}: {st}, {len(b)} bytes, {h.get('Content-Type')}, sha {hashlib.sha256(b).hexdigest()[:12]}")
            if v.lower().endswith((".xlsx", ".xls")):
                try:
                    book = pd.read_excel(io.BytesIO(b), sheet_name=None, header=None)
                    for name, df in book.items():
                        log(f"sheet {name} shape {df.shape}")
                        log(df.head(12).to_string(max_colwidth=25)[:2500])
                except Exception as e:  # noqa: BLE001
                    log(f"read failed {e!r}")
            elif v.lower().endswith(".pdf"):
                try:
                    import pdfplumber

                    with pdfplumber.open(io.BytesIO(b)) as pdf:
                        log(f"pages {len(pdf.pages)}")
                        log((pdf.pages[0].extract_text() or "")[:1500])
                        tb = pdf.pages[0].extract_tables()
                        log(f"tables on page 1: {len(tb)}; first rows {tb[0][:6] if tb else None}")
                except Exception as e:  # noqa: BLE001
                    log(f"pdf read failed {e!r}")
            time.sleep(0.5)

    (out / "report.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe"])
    ap.add_argument("--out", type=Path, default=Path("probe"))
    a = ap.parse_args()
    probe(a.out)


if __name__ == "__main__":
    main()
