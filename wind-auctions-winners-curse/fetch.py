"""Download the sources for the auction study (German onshore wind tenders and US offshore wind lease sales).

python fetch.py probe --out probe    # what the Bundesnetzagentur and BOEM publish, and in which formats
"""

from __future__ import annotations

import argparse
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


CANDIDATES = {
    "bnetza_statistik_onshore.xlsx": BNETZA
    + "/DE/Fachthemen/ElektrizitaetundGas/Ausschreibungen/_DL/Statistiken/Statistik_Onshore.xlsx?__blob=publicationFile&v=18",
    "bnetza_results.html": BNETZA
    + "/DE/Fachthemen/ElektrizitaetundGas/Ausschreibungen/Wind_Onshore/BeendeteAusschreibungen/start.html",
    "boem_swiler.pdf": BOEM
    + "/sites/default/files/documents/oil-gas-energy/leasing/Swiler%20Table%20-%20Offshore%20Wind%20Competitive%20Lease%20Sales_0.pdf",
    "boem_leases.html": BOEM + "/renewable-energy/lease-and-grant-information",
    "boem_atlw4a.pdf": BOEM
    + "/sites/default/files/renewable-energy-program/State-Activities/MA/Bids-Received-Lease-Sale-ATLW-4-A.pdf",
    "boem_atlw8_v1.pdf": BOEM
    + "/sites/default/files/documents/renewable-energy/state-activities/New%20York%20Bight%20Results%20Round%20by%20Round.pdf",
    "boem_atlw8.pdf": BOEM
    + "/sites/default/files/documents/renewable-energy/state-activities/Results%20Round%20by%20Round%20v2.pdf",
    "boem_atlw9.page": BOEM + "/renewable-energy/state-activities/round-round-atlw-9-carolina-long-bay",
    "boem_pacw1.pdf": BOEM
    + "/sites/default/files/documents/renewable-energy/state-activities/PACW-1-Round-by-Round-Results.pdf",
    "boem_gulf.page": BOEM + "/renewable-energy/state-activities/gulf-america-activities",
    "boem_atlw10.pdf": BOEM
    + "/sites/default/files/documents/renewable-energy/state-activities/Round%20by%20Round%20Results%20ATLW-10%202.pdf",
    "boem_maine.page": BOEM + "/renewable-energy/state-activities/maine/gulf-maine",
}


def probe(out: Path) -> None:
    """Fourth probe: download the candidate files for hand-over, follow the pages to their round-by-round files."""
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for name, url in CANDIDATES.items():
        st, b, f, h = get(url)
        lines.append(f"{name}: {st} {len(b)} bytes {h.get('Content-Type')} {h.get('Last-Modified')} final {f}")
        (out / name).write_bytes(b)
        if name.endswith(".page"):
            for v, t in links(b, BOEM + "/"):
                if re.search(r"round|result|summary|bid", v + " " + t, re.I):
                    st2, b2, f2, h2 = get(v)
                    lines.append(f"  link {t[:60]} <{v}> -> {st2} {len(b2)} {h2.get('Content-Type')} final {f2}")
                    if "pdf" in (h2.get("Content-Type") or ""):
                        (
                            out / (name.replace(".page", "") + "_" + re.sub(r"[^A-Za-z0-9]+", "_", t)[:30] + ".pdf")
                        ).write_bytes(b2)
        time.sleep(1)
    (out / "report4.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe"])
    ap.add_argument("--out", type=Path, default=Path("probe"))
    a = ap.parse_args()
    probe(a.out)


if __name__ == "__main__":
    main()
