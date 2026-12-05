"""Download the sources for the wind-farm ageing study and look inside them (probe), or build the panels.

    python fetch.py probe --out probe

Sources (nothing is committed to this repository):

- Denmark: Energistyrelsen, Stamdataregister for vindkraftanlæg (master data register of wind turbines):
  current turbines, park production, and turbines decommissioned more than three years ago.
- United States: EIA-923 (generation by plant and month) and EIA-860 (plant and generator data).
- PNNL wind plant configurations and simulated capacity factors (the archive pinned for wind-solar-droughts,
  reused from that study's Actions cache).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"

ENS = {
    "ens_vinddata.xlsx": "https://ens.dk/media/8748/download",
    "ens_parkproduktion.xlsx": "https://ens.dk/media/8747/download",
    "ens_historiske_vinddata.xlsx": "https://ens.dk/media/8746/download",
}
EIA = {
    "f923_2024.zip": "https://www.eia.gov/electricity/data/eia923/xls/f923_2024.zip",
    "f923_2010.zip": "https://www.eia.gov/electricity/data/eia923/archive/xls/f923_2010.zip",
    "f906920_2004.zip": "https://www.eia.gov/electricity/data/eia923/archive/xls/f906920_2004.zip",
    "eia8602025.zip": "https://www.eia.gov/electricity/data/eia860/xls/eia8602025.zip",
}
PNNL = HERE.parent / "wind-solar-droughts" / ".cache" / "pnnl_tgw-gen-historical_v1.2.0.zip"


def download(url: str, dest: Path, tries: int = 4) -> tuple[str, str]:
    """Stream ``url`` to ``dest``; return the final URL and content type."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            dest.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
                return r.geturl(), r.headers.get("Content-Type", "")
        except Exception as e:
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(url)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def excel_heads(data: bytes, name: str, rows: int = 8) -> list[str]:
    import pandas as pd

    out = []
    try:
        book = pd.ExcelFile(io.BytesIO(data))
    except Exception as e:
        return [f"    cannot open {name} as Excel: {e}"]
    for sh in book.sheet_names:
        df = book.parse(sh, header=None, nrows=rows)
        full = book.parse(sh, header=None, usecols=[0])
        out.append(f"  SHEET {sh!r}: {len(full)} rows, {df.shape[1]} columns")
        for i, row in df.iterrows():
            cells = [str(c)[:28] for c in row.tolist()]
            out.append(f"    r{i}: " + " | ".join(cells)[:1500])
    return out


def probe(out: Path) -> int:
    rep: list[str] = []
    for name, url in {**ENS, **EIA}.items():
        dest = CACHE / name
        try:
            final, ctype = download(url, dest)
            rep.append(f"FILE {name}: {dest.stat().st_size} bytes, sha256 {sha256(dest)}, from {final} ({ctype})")
            data = dest.read_bytes()
            if zipfile.is_zipfile(dest):
                with zipfile.ZipFile(dest) as z:
                    for i in z.infolist():
                        rep.append(f"  entry {i.filename} {i.file_size}")
                    for i in z.infolist():
                        if i.filename.lower().endswith((".xlsx", ".xls")) and (
                            "Schedule_2_3_4_5" in i.filename
                            or "3_2_Wind" in i.filename
                            or "2___Plant" in i.filename
                            or "3_1_Generator" in i.filename
                            or name.startswith("f9")
                        ):
                            rep.append(f"  EXCEL {i.filename}")
                            rep += excel_heads(z.read(i.filename), i.filename, rows=7)
            else:
                rep += excel_heads(data, name, rows=10)
        except Exception as e:
            rep.append(f"FILE {name} failed: {type(e).__name__}: {e}")
    if PNNL.exists():
        with zipfile.ZipFile(PNNL) as z:
            for n in z.namelist():
                if n.endswith("eia_wind_configs.csv"):
                    with z.open(n) as fh:
                        text = io.TextIOWrapper(fh, encoding="utf-8")
                        for k, line in enumerate(text):
                            if k > 4:
                                break
                            rep.append(f"  PNNL {n} r{k}: {line.rstrip()[:1500]}")
    else:
        rep.append(f"PNNL archive not in cache at {PNNL}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe.txt").write_text("\n".join(rep) + "\n")
    for i in range(0, len(rep), 200):
        print("\n".join(rep[i : i + 200]))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["probe"])
    ap.add_argument("--out", type=Path, default=HERE / "probe")
    a = ap.parse_args(argv)
    return probe(a.out)


if __name__ == "__main__":
    sys.exit(main())
