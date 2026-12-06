"""Download the sources for the auction study (German onshore wind tenders and US offshore wind lease sales).

python fetch.py probe --out probe    # what the Bundesnetzagentur and BOEM publish, and in which formats
"""

from __future__ import annotations

import argparse
import hashlib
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
    """Third probe: every BOEM page that links round-by-round results or bids received, and the lease table."""
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    def hrefs(html: bytes, base: str) -> list[tuple[str, str]]:
        return links(html, base)

    st, html, f, _ = get(BOEM + "/renewable-energy/lease-and-grant-information")
    (out / "boem_leases.html").write_bytes(html)
    log(f"lease page {st} {len(html)} bytes")

    st, html, f, _ = get(BOEM + "/renewable-energy/state-activities")
    state_pages = sorted(
        {u for u, t in hrefs(html, BOEM + "/") if "/renewable-energy/state-activities/" in u and "#" not in u}
    )
    log(f"state activity pages: {len(state_pages)}")
    seen, docs = set(), {}
    queue = [(u, 0) for u in state_pages] + [
        (BOEM + "/Bids-Received-Lease-Sale-ATLW-4-A", 1),
        (BOEM + "/renewable-energy/state-activities/pacw-1-round-round-results", 1),
        (BOEM + "/renewable-energy/state-activities/new-york-bight-results-round-round", 1),
        (BOEM + "/renewable-energy/state-activities/round-round-results-atlw-10-2", 1),
    ]
    pat = re.compile(
        r"round|bids?[-_ %20]*received|bid[-_ ]?results|auction[-_ ]?results|sale[-_ ]?results|winning", re.I
    )
    while queue:
        u, depth = queue.pop(0)
        if u in seen or len(seen) > 400:
            continue
        seen.add(u)
        st, html, f, h = get(u)
        ctype = h.get("Content-Type", "")
        if "pdf" in ctype or "spreadsheet" in ctype or "excel" in ctype:
            docs[u] = (f, len(html), ctype, h.get("Last-Modified"), hashlib.sha256(html).hexdigest()[:12])
            continue
        for v, t in hrefs(html, BOEM + "/"):
            if "boem.gov" not in v:
                continue
            if pat.search(v + " " + t):
                log(f"  from {u.replace(BOEM, '')}: {t[:70]} <{v}>")
                if depth < 2:
                    queue.append((v, depth + 1))
        time.sleep(0.3)
    log("\ndocuments reached:")
    for u, d in sorted(docs.items()):
        log(f"  {u} -> {d}")
    (out / "report3.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe"])
    ap.add_argument("--out", type=Path, default=Path("probe"))
    a = ap.parse_args()
    probe(a.out)


if __name__ == "__main__":
    main()
