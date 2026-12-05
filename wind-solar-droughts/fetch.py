"""Download the two source datasets and look inside them, or build the daily tables.

    python fetch.py probe --out probe     # list the files and print the head of each table
    python fetch.py build --out derived   # daily regional capacity factors (see build_daily)

Sources (no data are committed to this repository):

- Europe: Bloomfield, Brayshaw and Charlton-Perez (2020), "ERA5 derived time series of European
  country-aggregate electricity demand, wind power generation and solar power generation: hourly
  data from 1979-2019", University of Reading, doi:10.17864/1947.272. Country-aggregate hourly
  capacity factors for a fleet fixed at its 2017 layout.
- United States: Bracken, Campbell, Underwood and Voisin, "Hourly wind and solar generation profiles
  for every EIA 2020 plant in the CONUS", Pacific Northwest National Laboratory, Zenodo record
  8240163 and its later versions (CC0 1.0). Plant-level hourly capacity factors, 1980-2022, for the
  fleet in EIA-860 2020.

Both hosts are reached from a GitHub runner (workflow wind-solar-droughts-data.yml). Every download
is logged with its size and SHA-256 in ``<out>/fetch_log.txt``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path

UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"
READING_PAGE = "https://researchdata.reading.ac.uk/id/eprint/272"
ZENODO_LATEST = "https://zenodo.org/api/records/8240163/versions/latest"
CACHE = Path(__file__).resolve().parent / ".cache"


def get(url: str, dest: Path | None = None, tries: int = 5) -> bytes | Path:
    """GET a URL into memory, or stream it to ``dest`` when given."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=300) as r:
                if dest is None:
                    return r.read()
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, "wb") as f:
                    while chunk := r.read(1 << 22):
                        f.write(chunk)
                return dest
        except Exception as e:  # network errors are retried, then reported
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(url)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


class Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.hrefs: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data):
        if self._href is not None:
            self._text.append(data.strip())

    def handle_endtag(self, tag):
        if tag == "a" and self._href is not None:
            self.hrefs.append((self._href, " ".join(t for t in self._text if t)))
            self._href = None


def reading_zip(log: list[str]) -> Path:
    """Find the 'Download all' archive on the dataset page and download it."""
    dest = CACHE / "reading_272.zip"
    if dest.exists() and zipfile.is_zipfile(dest):
        log.append(f"reading cached {dest.name} {dest.stat().st_size} {sha256_file(dest)}")
        return dest
    page = get(READING_PAGE).decode("utf-8", "replace")
    p = Links()
    p.feed(page)
    log.append(f"reading page {READING_PAGE}: {len(p.hrefs)} links")
    cands = [h for h, t in p.hrefs if "zip" in h.lower() or "download all" in t.lower()]
    for h, t in p.hrefs:
        if "272" in h or "zip" in h.lower():
            log.append(f"  link {h!r} text={t!r}")
    if not cands:
        raise RuntimeError("no archive link on the Reading page")
    url = cands[0]
    if url.startswith("/"):
        url = "https://researchdata.reading.ac.uk" + url
    get(url, dest)
    log.append(f"reading {url} {dest.stat().st_size} {sha256_file(dest)}")
    return dest


def pnnl_zip(log: list[str]) -> tuple[Path, dict]:
    meta = json.loads(get(ZENODO_LATEST).decode())
    log.append(
        f"zenodo latest record {meta['id']} version {meta['metadata'].get('version')} "
        f"doi {meta.get('doi')} license {meta['metadata'].get('license')}"
    )
    files = meta["files"]
    for f in files:
        log.append(f"  file {f['key']} {f['size']} {f['checksum']} {f['links']['self']}")
    target = max(files, key=lambda f: f["size"])
    dest = CACHE / f"pnnl_{meta['id']}_{target['key']}"
    if not (dest.exists() and dest.stat().st_size == target["size"]):
        get(target["links"]["self"], dest)
    md5 = hashlib.md5()
    with open(dest, "rb") as fh:
        while chunk := fh.read(1 << 22):
            md5.update(chunk)
    ok = "md5:" + md5.hexdigest() == target["checksum"]
    log.append(f"pnnl {dest.name} {dest.stat().st_size} sha256 {sha256_file(dest)} md5 match {ok}")
    if not ok:
        raise RuntimeError("PNNL archive checksum differs from Zenodo's")
    return dest, meta


def head_of(z: zipfile.ZipFile, name: str, lines: int = 3, width: int = 600) -> list[str]:
    out = []
    with z.open(name) as fh:
        text = io.TextIOWrapper(fh, encoding="utf-8", errors="replace")
        for i, line in enumerate(text):
            if i >= lines:
                break
            ncol = line.count(",") + 1
            out.append(f"    [{ncol} cols] {line.rstrip()[:width]}")
    return out


def probe(out: Path) -> int:
    log: list[str] = []
    report: list[str] = []
    try:
        rz = reading_zip(log)
        with zipfile.ZipFile(rz) as z:
            infos = z.infolist()
            report.append(f"READING archive: {len(infos)} entries")
            for i in infos:
                report.append(f"  {i.filename} {i.file_size}")
            for i in infos:
                if i.filename.lower().endswith((".csv", ".txt")) and i.file_size > 0:
                    report.append(f"  HEAD {i.filename}")
                    report += head_of(z, i.filename)
    except Exception as e:
        report.append(f"READING failed: {e}")
    try:
        pz, _ = pnnl_zip(log)
        with zipfile.ZipFile(pz) as z:
            infos = z.infolist()
            report.append(f"PNNL archive: {len(infos)} entries, {sum(i.file_size for i in infos)} bytes uncompressed")
            for i in infos[:80]:
                report.append(f"  {i.filename} {i.file_size}")
            seen: set[str] = set()
            for i in infos:
                stem = re.sub(r"\d{4}", "YYYY", i.filename)
                if i.filename.lower().endswith((".csv", ".txt")) and stem not in seen and i.file_size > 0:
                    seen.add(stem)
                    report.append(f"  HEAD {i.filename}")
                    report += head_of(z, i.filename)
    except Exception as e:
        report.append(f"PNNL failed: {e}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "fetch_log.txt").write_text("\n".join(log) + "\n")
    (out / "probe.txt").write_text("\n".join(report) + "\n")
    print("\n".join(log + report)[:20000])
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["probe"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return probe(a.out)


if __name__ == "__main__":
    sys.exit(main())
