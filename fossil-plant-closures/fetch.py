"""Download the sources for the fossil-plant closure study, check them against the pinned contract, build the tables.

    python fetch.py probe      # lists the files, sheets, columns and first rows (used once, to learn the layouts)

Candidate sources (nothing is committed to this repository):

- United States: EIA-860 2025, generators operable, proposed, retired and cancelled (the file already pinned for
  wind-farm-ageing).
- Germany: Bundesnetzagentur, Kraftwerksliste (power plants of 10 MW or more per site) and the publication of
  new plant capacity and closures (Zu- und Rückbau).
- Europe: Europe Beyond Coal coal plant database (EU-27, UK, Turkey, Western Balkans, units of 15 MW or more, ODbL),
  JRC Open Power Plants Database (JRC-PPDB-OPEN 1.0), Open Power System Data conventional power plants (2020-10-01).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"

EIA860 = {"eia8602025.zip": "https://www.eia.gov/electricity/data/eia860/xls/eia8602025.zip"}
BNETZA_BASE = (
    "https://www.bundesnetzagentur.de/DE/Fachthemen/ElektrizitaetundGas/Versorgungssicherheit/"
    "Erzeugungskapazitaeten/Kraftwerksliste/_DL/"
)
BNETZA = {
    "bnetza_kraftwerksliste": BNETZA_BASE + "Kraftwerksliste.html?nn=694750",
    "bnetza_kraftwerksliste_csv": BNETZA_BASE + "Kraftwerksliste_CSV.html?nn=694750",
    "bnetza_zu_und_rueckbau": BNETZA_BASE + "ZuUndRueckbau.html?nn=694750",
}
PAGES = [
    "https://beyond-coal.eu/database",
    "https://beyondfossilfuels.org/coal-plant-database/",
    "https://beyondfossilfuels.org/download/coal-database/",
    "https://beyondfossilfuels.org/download/gas-database/",
]
ZENODO_JRC = "https://zenodo.org/api/records/3574566"
OPSD = {
    "opsd_conventional_DE.csv": (
        "https://data.open-power-system-data.org/conventional_power_plants/2020-10-01/conventional_power_plants_DE.csv"
    ),
    "opsd_conventional_EU.csv": (
        "https://data.open-power-system-data.org/conventional_power_plants/2020-10-01/conventional_power_plants_EU.csv"
    ),
}


def fetch_bytes(url: str, tries: int = 4) -> tuple[bytes, str, str]:
    """Return the body, final URL and content type of ``url``."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read(), r.geturl(), r.headers.get("Content-Type", "")
        except Exception as e:
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(url)


def sha256b(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def links(page: bytes, base: str) -> list[str]:
    text = page.decode("utf-8", "replace")
    hrefs = re.findall(r'href=["\']([^"\']+)["\']', text)
    return [urllib.parse.urljoin(base, html.unescape(h)) for h in hrefs]


def is_html(b: bytes, ctype: str) -> bool:
    return "html" in ctype.lower() or b[:200].lstrip().lower().startswith((b"<!doctype", b"<html"))


def excel_report(data: bytes, name: str, rows: int = 12) -> list[str]:
    import pandas as pd

    out = []
    try:
        book = pd.ExcelFile(io.BytesIO(data))
    except Exception as e:
        return [f"    cannot open {name} as Excel: {e}"]
    for sh in book.sheet_names:
        full = book.parse(sh, header=None)
        out.append(f"  SHEET {sh!r}: {full.shape[0]} rows, {full.shape[1]} columns")
        for i, row in full.head(rows).iterrows():
            cells = [str(c).replace("\n", " ")[:40] for c in row.tolist()]
            out.append(f"    r{i}: " + " | ".join(cells)[:2500])
        # distinct values of short text columns that look like status or fuel, to learn the codes
        for j in range(full.shape[1]):
            col = full.iloc[:, j].dropna().astype(str)
            head = " ".join(full.iloc[:rows, j].dropna().astype(str).tolist()).lower()
            if any(
                k in head
                for k in (
                    "status",
                    "energieträger",
                    "energietraeger",
                    "fuel",
                    "energy source",
                    "prime mover",
                    "technology",
                    "technologie",
                    "stilleg",
                    "retire",
                    "jahr",
                    "year",
                    "datum",
                    "inbetrieb",
                )
            ):
                vc = col.value_counts()
                out.append(
                    f"    col {j} ({len(vc)} distinct): " + "; ".join(f"{k[:30]}={v}" for k, v in vc.head(40).items())
                )
    return out


def csv_report(data: bytes, name: str) -> list[str]:
    import pandas as pd

    out = []
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    lines = text.splitlines()
    out.append(f"  CSV {name}: {len(lines)} lines, encoding {enc}")
    for k, ln in enumerate(lines[:14]):
        out.append(f"    l{k}: {ln[:2500]}")
    sep = (
        ";" if lines and lines[min(10, len(lines) - 1)].count(";") > lines[min(10, len(lines) - 1)].count(",") else ","
    )
    for skip in range(0, 12):
        try:
            df = pd.read_csv(io.StringIO(text), sep=sep, skiprows=skip, low_memory=False)
        except Exception:
            continue
        if df.shape[1] > 5 and sum(str(c).startswith("Unnamed") for c in df.columns) < df.shape[1] / 2:
            out.append(f"  parsed with sep {sep!r}, skiprows {skip}: {df.shape}")
            out.append("  columns: " + " | ".join(str(c).replace("\n", " ")[:60] for c in df.columns))
            for c in df.columns:
                s = df[c].dropna().astype(str)
                lc = str(c).lower()
                if any(
                    k in lc
                    for k in (
                        "status",
                        "energ",
                        "fuel",
                        "techn",
                        "stilleg",
                        "shutdown",
                        "commission",
                        "inbetrieb",
                        "year",
                        "jahr",
                        "type",
                        "country",
                        "retire",
                    )
                ):
                    vc = s.value_counts()
                    out.append(
                        f"    {str(c)[:50]} ({len(vc)} distinct): "
                        + "; ".join(f"{k[:30]}={v}" for k, v in vc.head(40).items())
                    )
            break
    return out


def report_file(name: str, data: bytes, rep: list[str]) -> None:
    low = name.lower()
    if zipfile.is_zipfile(io.BytesIO(data)) and not low.endswith(".xlsx"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for i in z.infolist():
                rep.append(f"  entry {i.filename} {i.file_size}")
            for i in z.infolist():
                fn = i.filename.lower()
                if fn.endswith((".xlsx", ".xls")) and (not name.startswith("eia") or "3_1_generator" in fn):
                    rep.append(f"  EXCEL {i.filename}")
                    rep.extend(excel_report(z.read(i.filename), i.filename))
                elif fn.endswith(".csv"):
                    rep.extend(csv_report(z.read(i.filename), i.filename))
    elif low.endswith((".xlsx", ".xls")) or data[:4] == b"PK\x03\x04":
        rep.extend(excel_report(data, name))
    else:
        rep.extend(csv_report(data, name))


def get_and_report(name: str, url: str, rep: list[str]) -> None:
    try:
        data, final, ctype = fetch_bytes(url)
        rep.append(f"FILE {name}: {len(data)} bytes, sha256 {sha256b(data)}, from {final} ({ctype})")
        if is_html(data, ctype):
            cands = [u for u in links(data, final) if re.search(r"blob=publicationFile|\.xlsx|\.csv|\.zip|download", u)]
            rep.append(f"  HTML page; candidate links: {cands[:30]}")
            for u in cands:
                if "blob=publicationFile" in u or u.lower().split("?")[0].endswith((".xlsx", ".csv", ".zip")):
                    data2, final2, ctype2 = fetch_bytes(u)
                    rep.append(f"  FOLLOWED {u}: {len(data2)} bytes, sha256 {sha256b(data2)}, from {final2} ({ctype2})")
                    if not is_html(data2, ctype2):
                        (CACHE / name).write_bytes(data2)
                        report_file(final2.split("?")[0].rsplit("/", 1)[-1], data2, rep)
                        break
            return
        (CACHE / name).write_bytes(data)
        report_file(final.split("?")[0].rsplit("/", 1)[-1], data, rep)
    except Exception as e:
        rep.append(f"FILE {name} failed: {type(e).__name__}: {e}")


EIA860_ARCHIVE = "https://www.eia.gov/electricity/data/eia860/archive/xls/eia860{y}.zip"


def probe_eia_history(out: Path) -> int:
    """Layouts of earlier EIA-860 generator files, to classify each unit's fuel at the start of the window."""
    CACHE.mkdir(parents=True, exist_ok=True)
    rep: list[str] = []
    for y in (2001, 2002, 2011):
        name, url = f"eia860{y}.zip", EIA860_ARCHIVE.format(y=y)
        try:
            data, final, ctype = fetch_bytes(url)
            rep.append(f"FILE {name}: {len(data)} bytes, sha256 {sha256b(data)}, from {final} ({ctype})")
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for i in z.infolist():
                    rep.append(f"  entry {i.filename} {i.file_size}")
                for i in z.infolist():
                    fn = i.filename.lower()
                    if "gen" in fn and fn.endswith((".xls", ".xlsx")):
                        rep.append(f"  EXCEL {i.filename}")
                        rep.extend(excel_report(z.read(i.filename), i.filename, rows=6))
                    elif "gen" in fn and fn.endswith((".csv", ".txt")):
                        rep.extend(csv_report(z.read(i.filename), i.filename))
                    elif "gen" in fn and fn.endswith(".dbf"):
                        rep.append(f"  DBF {i.filename}: first bytes {z.read(i.filename)[:600]!r}")
        except Exception as e:
            rep.append(f"FILE {name} failed: {type(e).__name__}: {e}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe_eia_history.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    return 0


def probe(out: Path) -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    rep: list[str] = []
    for name, url in {**EIA860, **BNETZA, **OPSD}.items():
        get_and_report(name, url, rep)
    for page in PAGES:
        try:
            data, final, ctype = fetch_bytes(page)
            ls = sorted(set(links(data, final)))
            rep.append(f"PAGE {page} -> {final} ({ctype}), {len(data)} bytes")
            rep.append(
                "  links: " + " ".join(u for u in ls if re.search(r"download|xlsx|database|wpdm|licen", u, re.I))[:4000]
            )
            text = re.sub(r"<[^>]+>", " ", data.decode("utf-8", "replace"))
            for m in re.finditer(r"(?i)(version|updated|last update|licen[cs]e)[^.]{0,160}", text):
                rep.append(f"  text: {' '.join(m.group(0).split())[:200]}")
            for u in ls:
                if re.search(r"wpdmdl=|/download/[^/]*coal[^/]*/?$|\.xlsx($|\?)", u, re.I):
                    get_and_report("bff_" + re.sub(r"\W+", "_", u)[-60:], u, rep)
        except Exception as e:
            rep.append(f"PAGE {page} failed: {type(e).__name__}: {e}")
    try:
        data, final, ctype = fetch_bytes(ZENODO_JRC)
        rec = json.loads(data)
        rep.append(f"ZENODO {rec.get('metadata', {}).get('title')} version {rec.get('metadata', {}).get('version')}")
        rep.append(f"  licence {rec.get('metadata', {}).get('license')}")
        for f in rec.get("files", []):
            rep.append(f"  file {f.get('key')} {f.get('size')} {f.get('checksum')} {f.get('links', {}).get('self')}")
            get_and_report("jrc_" + f["key"], f["links"]["self"], rep)
    except Exception as e:
        rep.append(f"ZENODO failed: {type(e).__name__}: {e}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.txt").write_text("\n".join(rep) + "\n")
    for i in range(0, len(rep), 200):
        print("\n".join(rep[i : i + 200]))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["probe", "probe-eia-history"])
    ap.add_argument("--out", type=Path, default=HERE / "probe")
    a = ap.parse_args(argv)
    return probe(a.out) if a.command == "probe" else probe_eia_history(a.out)


if __name__ == "__main__":
    sys.exit(main())
