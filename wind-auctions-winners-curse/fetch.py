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
    """Second probe: the BNetzA statistics workbook and award lists, and the BOEM documents."""
    import pandas as pd

    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    def dump_book(name: str, b: bytes, rows: int = 12) -> None:
        try:
            book = pd.read_excel(io.BytesIO(b), sheet_name=None, header=None)
        except Exception as e:  # noqa: BLE001
            log(f"{name}: not a workbook {e!r} {b[:200]!r}")
            return
        log(f"\n### {name}: sheets {list(book)}")
        for sh, df in book.items():
            log(f"-- {sh}: shape {df.shape}")
            log(df.head(rows).to_string(max_colwidth=28, max_cols=16)[:3500])

    root = BNETZA + "/"
    stat = (
        root
        + "DE/Fachthemen/ElektrizitaetundGas/Ausschreibungen/_DL/Statistiken/Statistik_Onshore.xlsx?__blob=publicationFile&v=18"
    )
    st, b, f, h = get(stat)
    log(
        f"## Statistik_Onshore.xlsx: {st}, {len(b)} bytes, {h.get('Last-Modified')}, sha {hashlib.sha256(b).hexdigest()[:12]}"
    )
    (out / "Statistik_Onshore.xlsx").write_bytes(b)
    dump_book("Statistik_Onshore.xlsx", b, 40)

    base = root + "DE/Fachthemen/ElektrizitaetundGas/Ausschreibungen/Wind_Onshore/BeendeteAusschreibungen/"
    rounds = [
        "2017/Gebotstermin_01_05_2017/Gebotstermin_01_05_17_node.html",
        "2018/Gebotstermin_01_02_2018/Gebotstermin_01_02_18_node.html",
        "2020/Gebotstermin_01_03_2020/Gebotstermin_01_03_20_node.html",
        "2025/GT1112025/start.html",
    ]
    for r in rounds:
        st, html, f, _ = get(base + r)
        files = [(u, t) for u, t in links(html, root) if "publicationFile" in u or re.search(r"\.(xlsx?|pdf)", u)]
        log(f"\n## round {r}: {st}")
        for u, t in files:
            log(f"  {t[:60]} <{u}>")
        for u, t in files:
            if "xlsx" in (u + t).lower() and "Zuschl" in (u + t):
                st, b, f, h = get(u)
                dump_book(u.split("/")[-1][:80], b, 6)
                break
        time.sleep(1)
    st, html, f, _ = get(
        root
        + "DE/Fachthemen/ElektrizitaetundGas/Ausschreibungen/_DL/Statistiken/Hintergrundpapier_OnShore_01_11_2017.html?nn=860426"
    )
    log(f"\n## Hintergrundpapier Nov 2017 page: {st}, {len(html)} bytes")
    for u, t in links(html, root):
        if "publicationFile" in u or u.endswith(".pdf"):
            log(f"  {t[:60]} <{u}>")

    # BOEM
    for p in [
        "/renewable-energy/state-activities/new-york-bight",
        "/renewable-energy/state-activities/central-atlantic",
    ]:
        st, html, f, _ = get(BOEM + p)
        (out / (p.split("/")[-1] + ".html")).write_bytes(html[:400_000])
        hrefs = sorted(set(re.findall(r'href=["\']([^"\']+)["\']', html.decode("utf-8", "replace"))))
        log(f"\n## BOEM {p}: {st}, {len(html)} bytes, {len(hrefs)} hrefs")
        for u in hrefs:
            if "/files/" in u or "round" in u.lower():
                log(f"  {u}")
    for u in [
        BOEM
        + "/sites/default/files/documents/renewable-energy/state-activities/New%20York%20Bight%20Results%20Round%20by%20Round.pdf",
        BOEM
        + "/sites/default/files/documents/renewable-energy/state-activities/Round%20by%20Round%20Results%20ATLW-10%202.pdf",
        BOEM
        + "/sites/default/files/documents/oil-gas-energy/leasing/Swiler%20Table%20-%20Offshore%20Wind%20Competitive%20Lease%20Sales_0.pdf",
    ]:
        st, b, f, h = get(u)
        log(f"\n### {u}: {st}, {len(b)} bytes, {h.get('Content-Type')}, {h.get('Last-Modified')}")
        try:
            import pdfplumber

            with pdfplumber.open(io.BytesIO(b)) as pdf:
                log(f"pages {len(pdf.pages)}")
                for pg in pdf.pages[:2]:
                    log((pg.extract_text() or "")[:2500])
                    tb = pg.extract_tables()
                    log(f"tables {len(tb)}; first rows {tb[0][:8] if tb else None}")
        except Exception as e:  # noqa: BLE001
            log(f"pdf read failed {e!r}")
        time.sleep(1)

    (out / "report2.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe"])
    ap.add_argument("--out", type=Path, default=Path("probe"))
    a = ap.parse_args()
    probe(a.out)


if __name__ == "__main__":
    main()
