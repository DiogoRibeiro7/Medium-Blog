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
    # the dataset's own archive, not the "Download all" request page
    cands = [h for h, _ in p.hrefs if h.lower().endswith(".zip")]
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


# --------------------------------------------------------------------------------------------------
# Daily tables
# --------------------------------------------------------------------------------------------------

# EIA Hourly Electric Grid Monitor regions (EIA-930), by balancing authority.
EIA_REGION_BY_BA = {
    **dict.fromkeys(["BANC", "CISO", "IID", "LDWP", "TIDC"], "CAL"),
    **dict.fromkeys(["CPLE", "CPLW", "DUK", "SC", "SCEG", "YAD"], "CAR"),
    **dict.fromkeys(["SPA", "SWPP"], "CENT"),
    **dict.fromkeys(["FMPP", "FPC", "FPL", "GVL", "HST", "JEA", "NSB", "SEC", "TAL", "TEC"], "FLA"),
    "PJM": "MIDA",
    **dict.fromkeys(["AECI", "EEI", "LGEE", "MISO"], "MIDW"),
    "ISNE": "NE",
    "NYIS": "NY",
    **dict.fromkeys(
        [
            "AVA",
            "AVRN",
            "BPAT",
            "CHPD",
            "DOPD",
            "GCPD",
            "GRID",
            "GWA",
            "IPCO",
            "NEVP",
            "NWMT",
            "PACE",
            "PACW",
            "PGE",
            "PSCO",
            "PSEI",
            "SCL",
            "TPWR",
            "WACM",
            "WAUW",
            "WWA",
        ],
        "NW",
    ),
    **dict.fromkeys(["SEPA", "SOCO"], "SE"),
    **dict.fromkeys(["AZPS", "DEAA", "EPE", "GRIF", "GRMA", "HGMA", "PNM", "SRP", "TEPC", "WALC"], "SW"),
    "TVA": "TEN",
    "ERCO": "TEX",
}
# Used only for plants whose balancing authority is not in the table above.
EIA_REGION_BY_STATE = {
    **dict.fromkeys(["CA"], "CAL"),
    **dict.fromkeys(["NC", "SC"], "CAR"),
    **dict.fromkeys(["KS", "OK", "NE"], "CENT"),
    "FL": "FLA",
    **dict.fromkeys(["PA", "NJ", "MD", "DE", "DC", "VA", "WV", "OH"], "MIDA"),
    **dict.fromkeys(["MN", "IA", "MO", "WI", "IL", "IN", "MI", "ND", "SD", "AR", "LA", "MS", "KY"], "MIDW"),
    **dict.fromkeys(["ME", "NH", "VT", "MA", "RI", "CT"], "NE"),
    "NY": "NY",
    **dict.fromkeys(["WA", "OR", "ID", "MT", "WY", "UT", "NV", "CO"], "NW"),
    **dict.fromkeys(["GA", "AL"], "SE"),
    **dict.fromkeys(["AZ", "NM"], "SW"),
    "TN": "TEN",
    "TX": "TEX",
}
US_DAY_OFFSET_H = 7  # US days run from 07:00 UTC (midnight MST), so every local solar day falls in one day


def pnnl_daily(z, log: list[str]):
    """Capacity-weighted hourly capacity factors by EIA region, averaged to days; plus region metadata."""
    import numpy as np
    import pandas as pd

    names = z.namelist()
    out, meta = {}, []
    for tech in ("wind", "solar"):
        cfg_name = next(n for n in names if n.endswith(f"/{tech}/eia_{tech}_configs.csv"))
        with z.open(cfg_name) as fh:
            cfg = pd.read_csv(fh, usecols=["plant_code_unique", "ba", "state", "system_capacity", "lat", "lon"])
        cfg["plant_code_unique"] = cfg["plant_code_unique"].astype(str)
        dup = cfg["plant_code_unique"].duplicated()
        if dup.any():
            log.append(f"{tech}: {int(dup.sum())} duplicated plant codes dropped")
            cfg = cfg[~dup]
        region = cfg["ba"].map(EIA_REGION_BY_BA)
        fallback = region.isna()
        region[fallback] = cfg.loc[fallback, "state"].map(EIA_REGION_BY_STATE)
        cfg["region"] = region
        log.append(
            f"{tech}: {len(cfg)} plants, {cfg.system_capacity.sum() / 1e3:.0f} MW; "
            f"{int(fallback.sum())} placed by state; unplaced {int(cfg.region.isna().sum())}; "
            f"BAs by state: {sorted(cfg.loc[fallback, 'ba'].dropna().unique().tolist())}"
        )
        cfg = cfg.dropna(subset=["region"])
        cap = cfg.set_index("plant_code_unique")["system_capacity"].astype(float)
        reg = cfg.set_index("plant_code_unique")["region"]
        for r, g in cfg.groupby("region"):
            w = g.system_capacity.astype(float)
            meta.append(
                {
                    "region": r,
                    "tech": tech,
                    "capacity_mw": float(w.sum() / 1e3),
                    "plants": int(len(g)),
                    "lat": float(np.average(g.lat, weights=w)),
                    "lon": float(np.average(g.lon, weights=w)),
                }
            )
        bc = [n for n in names if re.search(rf"/{tech}/historical_bc/{tech}_gen_cf_\d{{4}}_bc\.csv$", n)]
        raw = [n for n in names if re.search(rf"/{tech}/historical/{tech}_gen_cf_\d{{4}}\.csv$", n)]
        files = sorted(bc) if bc else sorted(raw)
        log.append(f"{tech}: {'bias-corrected' if bc else 'uncorrected'} files, {len(files)} years")
        frames = []
        for n in files:
            with z.open(n) as fh:
                df = pd.read_csv(fh, index_col=0)
            df.columns = df.columns.astype(str)
            keep = [c for c in df.columns if c in cap.index]
            missing = len(cap) - len(keep)
            if missing:
                log.append(f"  {n.rsplit('/', 1)[-1]}: {missing} configured plants not in the file")
            t = pd.to_datetime(df.index, utc=True) - pd.Timedelta(hours=1)  # hour-ending stamps
            day = (t - pd.Timedelta(hours=US_DAY_OFFSET_H)).tz_localize(None).normalize()
            x = df[keep].to_numpy(dtype=np.float32)
            w = cap[keep].to_numpy()
            rg = reg[keep].to_numpy()
            ok = ~np.isnan(x)
            x0 = np.where(ok, x, 0.0)
            cols = {}
            for r in [*sorted(set(rg)), "US48"]:
                m = np.ones(len(rg), bool) if r == "US48" else rg == r
                den = ok[:, m] @ w[m]
                cols[r] = np.where(den > 0.5 * w[m].sum(), (x0[:, m] @ w[m]) / np.maximum(den, 1e-9), np.nan)
            frames.append(pd.DataFrame(cols, index=day))
        h = pd.concat(frames)
        g = h.groupby(level=0)
        out[tech] = g.mean().where(g.count() >= 20)  # a day needs most of its hours
    long = out["wind"].stack().rename("wind_cf").to_frame().join(out["solar"].stack().rename("solar_cf"), how="outer")
    long.index.names = ["date", "region"]
    return long.reset_index(), pd.DataFrame(meta)


def country_of(column: str) -> str:
    """Country name from a Reading column label, e.g. 'ERA5_native_grid_Czech_Republic_capacity_factor_...'
    or 'United_Kingdom_cf_no_pop_weights_...' -> 'Czech Republic', 'United Kingdom'."""
    c = re.sub(r"^ERA5_native_grid_", "", column)
    c = re.split(r"_(?:capacity_factor|cf|wind|solar|T2m|demand)(?:_|$)", c)[0]
    return c.replace("_", " ").strip()


def reading_daily(z, log: list[str]):
    """Country hourly capacity factors (UTC) averaged to UTC days."""
    import pandas as pd

    names = z.namelist()
    tables = {}
    for tech, pat in (("wind", r"wind.*capacity.*fa?ctor"), ("solar", r"solar.*capacity.*fa?ctor")):
        cands = [n for n in names if re.search(pat, n, re.I) and n.lower().endswith(".csv") and "__MACOSX" not in n]
        hourly = [n for n in cands if "hourly" in n.lower() and "3hourly" not in n.lower()]
        cands = hourly or cands
        log.append(f"europe {tech}: candidates {cands}")
        n = sorted(cands, key=len)[0]
        with z.open(n) as fh:
            df = pd.read_csv(fh)
        log.append(f"europe {tech}: {n} shape {df.shape}; columns {list(df.columns)[:40]}")
        tcol = df.columns[0]
        t = pd.to_datetime(df[tcol], dayfirst=False, errors="coerce")
        if t.isna().mean() > 0.01:
            t = pd.to_datetime(df[tcol], dayfirst=True, errors="coerce")
        log.append(f"europe {tech}: first stamps {df[tcol].iloc[:3].tolist()} -> {t.iloc[:3].tolist()}")
        df = df.drop(columns=[tcol]).apply(pd.to_numeric, errors="coerce")
        df.columns = [country_of(c) for c in df.columns]
        df.index = t.dt.normalize()
        tables[tech] = df.groupby(level=0).mean()
    long = (
        tables["wind"]
        .stack()
        .rename("wind_cf")
        .to_frame()
        .join(tables["solar"].stack().rename("solar_cf"), how="outer")
    )
    long.index.names = ["date", "region"]
    return long.reset_index()


def build(out: Path) -> int:
    log: list[str] = []
    out.mkdir(parents=True, exist_ok=True)
    status = 0
    try:
        rz = reading_zip(log)
        with zipfile.ZipFile(rz) as z:
            for i in z.infolist():
                log.append(f"  reading entry {i.filename} {i.file_size}")
            for i in z.infolist():
                if i.filename.lower().endswith(".csv") and i.file_size > 0:
                    log.append(f"  HEAD {i.filename}")
                    log += head_of(z, i.filename, lines=3, width=300)
            eu = reading_daily(z, log)
        eu.to_csv(out / "eu_daily.csv.gz", index=False, float_format="%.5f")
        log.append(f"eu_daily: {len(eu)} rows, {eu.region.nunique()} regions, {eu.date.min()} to {eu.date.max()}")
    except Exception as e:
        log.append(f"EUROPE failed: {type(e).__name__}: {e}")
        status = 1
    try:
        pz, meta = pnnl_zip(log)
        with zipfile.ZipFile(pz) as z:
            us, regions = pnnl_daily(z, log)
        us.to_csv(out / "us_daily.csv.gz", index=False, float_format="%.5f")
        regions.to_csv(out / "us_regions.csv", index=False, float_format="%.4f")
        log.append(f"us_daily: {len(us)} rows, {us.region.nunique()} regions, {us.date.min()} to {us.date.max()}")
        log.append(f"pnnl record {meta['id']} version {meta['metadata'].get('version')}")
    except Exception as e:
        import traceback

        log.append(f"US failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        status = 1
    (out / "build_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log)[-30000:])
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["probe", "build"])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    return probe(a.out) if a.action == "probe" else build(a.out)


if __name__ == "__main__":
    sys.exit(main())
