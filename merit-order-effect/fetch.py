"""Download the sources for the merit-order study (wind, solar and day-ahead prices in Germany and ERCOT).

python fetch.py probe --out probe     # reachability, formats and repeatability of every candidate source
"""

from __future__ import annotations

import argparse
import hashlib
import io
import urllib.error
import urllib.request
import zipfile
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
    """Third probe: layouts of the ERCOT fuel-mix, native-load and day-ahead price files."""
    out.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    def dump_book(name: str, data: bytes, sheets: list[str], rows: int = 6) -> None:
        import pandas as pd

        engine = "xlrd" if name.endswith(".xls") else "openpyxl"
        book = pd.read_excel(io.BytesIO(data), sheet_name=None, header=None, engine=engine)
        log(f"\n### {name}: sheets {list(book)}")
        for sh in sheets:
            if sh not in book:
                continue
            df = book[sh]
            log(f"-- sheet {sh}: shape {df.shape}")
            for r in df.head(rows).itertuples(index=False):
                log("  " + repr(list(r)[:7] + ["..."] + list(r)[-4:]))
            fuels = df.iloc[:, 1].astype(str).value_counts().head(20).to_dict() if df.shape[1] > 1 else {}
            log(f"  column 1 values: {fuels}")
            n_cols = df.notna().sum(axis=1).value_counts().head(5).to_dict()
            log(f"  non-empty cells per row: {n_cols}")

    st, z, _, _ = get("https://www.ercot.com/files/docs/2021/03/10/FuelMixReport_PreviousYears.zip")
    with zipfile.ZipFile(io.BytesIO(z)) as zf:
        for m in ["IntGenByFuel2015.xls", "IntGenbyFuel2019.xlsx", "IntGenbyFuel2024.xlsx"]:
            data = zf.read(m)
            log(f"member {m}: {len(data)} bytes, sha {sha(data)[:16]}")
            dump_book(m, data, ["Mar", "Nov", "Jun"])
    st, b, _, _ = get("https://www.ercot.com/files/docs/2025/02/07/IntGenbyFuel2025.xlsx")
    dump_book("IntGenbyFuel2025.xlsx", b, ["Mar", "Sep", "Summary"])

    for url in [
        "https://www.ercot.com/files/docs/2016/01/07/native_load_2015.xls",
        "https://www.ercot.com/files/docs/2021/01/12/Native_Load_2020.zip",
        "https://www.ercot.com/files/docs/2025/02/11/Native_Load_2025.zip",
    ]:
        st, b, _, hdr = get(url)
        log(f"\n## {url}: {st}, {len(b)} bytes, last-modified {hdr.get('Last-Modified')}")
        if url.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(b)) as zf:
                for i in zf.infolist():
                    log(f"  member {i.filename} {i.file_size}")
                    import pandas as pd

                    df = pd.read_excel(io.BytesIO(zf.read(i.filename)), header=None)
                    log(f"  shape {df.shape}")
                    for r in df.head(4).itertuples(index=False):
                        log("  " + repr(list(r)))
                    log("  ... " + repr(list(df.iloc[-1])))
        else:
            import pandas as pd

            df = pd.read_excel(io.BytesIO(b), header=None, engine="xlrd")
            log(f"  shape {df.shape}")
            for r in df.head(4).itertuples(index=False):
                log("  " + repr(list(r)))

    for doc in ["751351545", "1177667469"]:
        st, b, _, hdr = get(ERCOT_DL.format(doc=doc))
        log(f"\n## DAM doc {doc}: {st}, {len(b)} bytes, {hdr.get('Content-Disposition')}")
        with zipfile.ZipFile(io.BytesIO(b)) as zf:
            for i in zf.infolist():
                log(f"  member {i.filename} {i.file_size}")
            data = zf.read(zf.infolist()[0].filename)
        import pandas as pd

        book = pd.read_excel(io.BytesIO(data), sheet_name=None)
        log(f"  sheets {list(book)}")
        df = next(iter(book.values()))
        log(f"  columns {list(df.columns)}; rows {len(df)}")
        log(df.head(3).to_string())
        log(f"  settlement points {sorted(df.iloc[:, 3].unique())}")
        log(f"  repeated-hour flags {df.iloc[:, 2].value_counts().to_dict()}")

    (out / "report3.txt").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["probe"])
    ap.add_argument("--out", type=Path, default=Path("probe"))
    a = ap.parse_args()
    if a.cmd == "probe":
        probe(a.out)


if __name__ == "__main__":
    main()
