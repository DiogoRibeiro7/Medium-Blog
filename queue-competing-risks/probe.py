"""Temporary data check for the queue study: download the sources on a runner and describe them."""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path("probe_out")
SOURCES = {
    "lbnl_ix_queue_data_file_thru2025.xlsx": "https://eta-publications.lbl.gov/sites/default/files/2026-05/lbnl_ix_queue_data_file_thru2025.xlsx",
    "repd_q3_2026.csv": "https://assets.publishing.service.gov.uk/media/6af42ff0a4004bdbe54e54a5/REPD_Publication_Q3_2026.csv",
}
UA = {"User-Agent": "Mozilla/5.0 (research data check; dfr@esmad.ipp.pt)"}


def get(url: str, path: Path) -> None:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=300) as r, path.open("wb") as fh:
        fh.write(r.read())


def main() -> int:
    OUT.mkdir(exist_ok=True)
    meta = {}
    for name, url in SOURCES.items():
        p = OUT / name
        get(url, p)
        meta[name] = {"url": url, "bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    # NESO TEC register, current only, for context
    try:
        req = urllib.request.Request(
            "https://api.neso.energy/api/3/action/datapackage_show?id=transmission-entry-capacity-tec-register", headers=UA
        )
        pkg = json.loads(urllib.request.urlopen(req, timeout=120).read())
        res = pkg["result"]["resources"]
        meta["tec_resources"] = [{k: r.get(k) for k in ("name", "path", "last_modified")} for r in res]
        path = res[0]["path"]
        get(path, OUT / "tec_register.csv")
        meta["tec_register.csv"] = {"url": path, "bytes": (OUT / "tec_register.csv").stat().st_size}
    except Exception as e:  # noqa: BLE001
        meta["tec_error"] = repr(e)
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))

    lines = []
    xl = pd.ExcelFile(OUT / "lbnl_ix_queue_data_file_thru2025.xlsx")
    lines.append(f"LBNL sheets: {xl.sheet_names}")
    for sh in xl.sheet_names[:4]:
        raw = pd.read_excel(xl, sheet_name=sh, header=None, nrows=8)
        lines.append(f"--- sheet {sh} first rows:\n{raw.to_string(max_colwidth=40)}")
    # find the project-level sheet: the widest/longest
    sizes = {}
    for sh in xl.sheet_names:
        try:
            sizes[sh] = pd.read_excel(xl, sheet_name=sh, header=None, usecols=[0]).shape[0]
        except Exception:  # noqa: BLE001
            pass
    lines.append(f"rows per sheet: {sizes}")
    main_sheet = max(sizes, key=sizes.get)
    raw = pd.read_excel(xl, sheet_name=main_sheet, header=None, nrows=15)
    hdr = int(raw.notna().sum(axis=1).idxmax())
    df = pd.read_excel(xl, sheet_name=main_sheet, header=hdr)
    lines.append(f"main sheet {main_sheet}, header row {hdr}, shape {df.shape}")
    lines.append("columns: " + json.dumps([str(c) for c in df.columns]))
    for c in df.columns:
        s = df[c]
        nn = int(s.notna().sum())
        if s.dtype == object and s.nunique() <= 40:
            lines.append(f"  {c}: {nn} non-null, values {s.value_counts(dropna=False).head(40).to_dict()}")
        else:
            try:
                lines.append(f"  {c}: {nn} non-null, dtype {s.dtype}, min {s.min()}, max {s.max()}, e.g. {s.dropna().head(3).tolist()}")
            except Exception:  # noqa: BLE001
                lines.append(f"  {c}: {nn} non-null, dtype {s.dtype}, e.g. {s.dropna().head(3).tolist()}")
    if len(xl.sheet_names) > 1:
        for sh in xl.sheet_names:
            if "code" in sh.lower() or "dictionary" in sh.lower() or "notes" in sh.lower():
                lines.append(f"--- {sh}:\n" + pd.read_excel(xl, sheet_name=sh, header=None).to_string(max_colwidth=120))

    repd = pd.read_csv(OUT / "repd_q3_2026.csv", encoding="latin-1", low_memory=False)
    lines.append(f"\nREPD shape {repd.shape}")
    lines.append("columns: " + json.dumps(list(repd.columns)))
    for c in repd.columns:
        s = repd[c]
        nn = int(s.notna().sum())
        if s.dtype == object and s.nunique() <= 40:
            lines.append(f"  {c}: {nn} non-null, values {s.value_counts(dropna=False).head(40).to_dict()}")
        else:
            lines.append(f"  {c}: {nn} non-null, e.g. {s.dropna().head(4).tolist()}")
    if (OUT / "tec_register.csv").exists():
        tec = pd.read_csv(OUT / "tec_register.csv", low_memory=False)
        lines.append(f"\nTEC shape {tec.shape}, columns {list(tec.columns)}")
        for c in tec.columns:
            s = tec[c]
            if s.dtype == object and s.nunique() <= 30:
                lines.append(f"  {c}: {s.value_counts(dropna=False).to_dict()}")
    (OUT / "describe.txt").write_text("\n".join(lines))
    print("\n".join(lines)[:20000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
