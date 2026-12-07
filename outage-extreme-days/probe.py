"""Data check for the outage study (temporary), second pass: the layout of every EAGLE-I year and EIA-861 year."""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path

OUT = Path("probe_out")
OUT.mkdir(exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Medium-Blog/outage-extreme-days (dfr@esmad.ipp.pt)"}


def get(url: str, limit: int | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, (r.read(limit) if limit else r.read())
    except Exception as e:  # noqa: BLE001
        return -1, str(e).encode()


def main() -> None:
    s, d = get("https://api.figshare.com/v2/articles/24237376")
    art = json.loads(d)
    for f in sorted(art["files"], key=lambda f: f["name"]):
        if not f["name"].startswith("eaglei_outages_"):
            continue
        s, d = get(f["download_url"], limit=300_000)
        lines = d.decode(errors="replace").splitlines()
        print(f"[eaglei] {f['name']}: {s}")
        for ln in lines[:3]:
            print("    ", ln)
        (OUT / f"head_{f['name']}").write_text("\n".join(lines[:2000]))
    for y in range(2013, 2026):
        for url in (
            f"https://www.eia.gov/electricity/data/eia861/zip/f861{y}.zip",
            f"https://www.eia.gov/electricity/data/eia861/archive/zip/f861{y}.zip",
        ):
            s, d = get(url)
            print(f"[eia861] {y} {url}: {s} {len(d)}")
            if s == 200:
                z = zipfile.ZipFile(io.BytesIO(d))
                names = [n for n in z.namelist() if "eliab" in n.lower()]
                print("     ", names)
                for n in names:
                    (OUT / f"eia861_{y}_{Path(n).name}").write_bytes(z.read(n))
                break


if __name__ == "__main__":
    main()
