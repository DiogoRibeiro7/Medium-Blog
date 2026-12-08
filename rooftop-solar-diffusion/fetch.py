"""Download and verify the files of the contract, and reduce Tracking the Sun to one Parquet file.

    python fetch.py              # check every file against the contract, build derived/tts.parquet once per pin
    python fetch.py --upstream   # also rebuild the MaStR extract from the Bundesnetzagentur's 3.2 GB export (slow)

The files are pinned by URL, size and SHA-256 in ``../data_sources/rooftop-solar-diffusion.json``:

- ``tts/``: the Tracking the Sun public data file of 28 July 2026 (Berkeley Lab, CC BY 4.0), one zip with one CSV of
  3,995,665 systems, compressed with Deflate64, which Python's zipfile cannot read, so it is streamed through Info-ZIP's
  ``unzip``. Missing values are coded -1.
- ``mastr/``: the column-reduced extract of every solar unit in the Marktstammdatenregister export of 1 October 2026
  (Bundesnetzagentur, dl-de/by-2-0), one gzipped CSV per federal state, stored by the data registry. The export itself
  (3.2 GB, about 70 minutes to download) is named in the registry dataset by URL, size and SHA-256; ``--upstream``
  downloads it and rebuilds the extract with the registry's script to show that the stored files are what it gives.
- ``eia/``: the Form EIA-861 annual zips of 2013 to 2025 (public domain), for the net-metering table.

Nothing is committed: the files are downloaded on each run, or restored from the workflow cache.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONTRACT = HERE.parent / "data_sources" / "rooftop-solar-diffusion.json"
CACHE = HERE / ".cache"
DERIVED = HERE / "derived"
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) Medium-Blog/rooftop-solar-diffusion (dfr@esmad.ipp.pt)"}
TTS_COLUMNS = {
    "installation_date": "date",
    "customer_segment": "segment",
    "state": "state",
    "zip_code": "zip",
    "data_provider_1": "provider",
    "PV_system_size_DC": "kw",
    "total_installed_price": "price",
    "third_party_owned": "tpo",
    "expansion_system": "expansion",
    "battery_rated_capacity_kW": "battery_kw",
}
TTS_VERSION = 1  # change when the reduction changes, so the cache is rebuilt


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, tries: int = 6) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=3600) as r, tmp.open("wb") as fh:
                while block := r.read(1 << 22):
                    fh.write(block)
            tmp.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e!r}") from e
            time.sleep(20 * (attempt + 1))


def check(entry: dict, path: Path) -> None:
    got = sha256(path)
    if path.stat().st_size != entry["bytes"] or got != entry["sha256"]:
        raise RuntimeError(
            f"{entry['path']}: {path.stat().st_size} bytes, sha256 {got}; the contract pins {entry['bytes']} bytes,"
            f" sha256 {entry['sha256']}. The file has changed: review it and update the contract."
        )


def tts_key(files: list[dict]) -> str:
    pins = sorted((e["path"], e["sha256"]) for e in files if e["path"].startswith("tts/"))
    return hashlib.sha256(json.dumps([pins, TTS_COLUMNS, TTS_VERSION]).encode()).hexdigest()


def zip5(s):
    """Zip codes are written as decimals (95648.0); keep five-digit integers, drop the 26 longer or odd values."""
    import pandas as pd

    z = pd.to_numeric(s, errors="coerce")
    return z.where((z == z.round()) & (z >= 0) & (z <= 99999)).astype("Int32")


def reduce_tts(zip_path: Path) -> dict:
    """Keep ten columns of every system, with -1 turned into missing values."""
    import pandas as pd

    member = next(
        n
        for n in subprocess.run(["unzip", "-Z1", str(zip_path)], capture_output=True, text=True, check=True).stdout.split()
        if n.endswith(".csv")
    )
    proc = subprocess.Popen(["unzip", "-p", str(zip_path), member], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    parts = []
    for c in pd.read_csv(
        io.TextIOWrapper(proc.stdout, encoding="utf-8"),
        dtype=str,
        keep_default_na=False,
        usecols=list(TTS_COLUMNS),
        chunksize=500_000,
    ):
        c = c.rename(columns=TTS_COLUMNS).replace({"-1": None, "-1.0": None})
        out = pd.DataFrame(
            {
                "date": pd.to_datetime(c["date"].str.slice(0, 10), format="%Y-%m-%d", errors="coerce"),
                "segment": c["segment"].astype("category"),
                "state": c["state"].astype("category"),
                "zip": zip5(c["zip"]),
                "provider": c["provider"].astype("category"),
                "kw": pd.to_numeric(c["kw"], errors="coerce").astype("float32"),
                "price": pd.to_numeric(c["price"], errors="coerce").astype("float32"),
                "tpo": c["tpo"].map({"1.0": True, "0.0": False, "1": True, "0": False}).astype("boolean"),  # -1: unknown
                "expansion": c["expansion"].map({"True": True, "False": False}).astype("boolean"),
                "battery_kw": pd.to_numeric(c["battery_kw"], errors="coerce").astype("float32"),
            }
        )
        parts.append(out)
    if proc.wait() != 0:
        raise RuntimeError(f"unzip exited with {proc.returncode}")
    df = pd.concat(parts, ignore_index=True)
    for col in ("segment", "state", "provider"):
        df[col] = df[col].astype(str).astype("category")
    DERIVED.mkdir(exist_ok=True)
    df.to_parquet(DERIVED / "tts.parquet", index=False, compression="zstd")
    return {"member": member, "rows": len(df), "no_date": int(df.date.isna().sum())}


def upstream(contract: dict) -> None:
    """Download the full MaStR export and rebuild the extract with the registry's script; compare with the stored files."""
    reg = contract["mastr_upstream"]
    zpath = CACHE / "upstream" / reg["file"]
    if not zpath.exists():
        download(reg["url"], zpath)
    check({"path": reg["file"], "bytes": reg["bytes"], "sha256": reg["sha256"]}, zpath)
    script = CACHE / "upstream" / "extract_mastr_solar_units.py"
    download(reg["script_url"], script)
    check({"path": "extract script", "bytes": reg["script_bytes"], "sha256": reg["script_sha256"]}, script)
    out = CACHE / "upstream" / "derived"
    subprocess.run([sys.executable, str(script), "--zip", str(zpath), "--output", str(out)], check=True)
    for e in contract["files"]:
        if e["path"].startswith("mastr/") and e["path"].endswith(".csv.gz"):
            got = sha256(out / Path(e["path"]).name)
            print(f"{e['path']}: {'same bytes' if got == e['sha256'] else 'DIFFERENT ' + got}")


def fetch_all() -> dict[str, Path]:
    contract = json.loads(CONTRACT.read_text())
    files = contract["files"]
    marker = DERIVED / "tts.key"
    reduced = marker.exists() and marker.read_text().strip() == tts_key(files) and (DERIVED / "tts.parquet").exists()
    for e in files:
        if reduced and e["path"].startswith("tts/"):
            continue  # derived/tts.parquet was built from these pinned bytes (see tts_key)
        path = CACHE / e["path"]
        if not path.exists():
            download(e["url"], path)
        check(e, path)
    if not reduced:
        zip_path = next(CACHE / e["path"] for e in files if e["path"].startswith("tts/"))
        log = reduce_tts(zip_path)
        (DERIVED / "tts_log.json").write_text(json.dumps(log, indent=2) + "\n")
        marker.write_text(tts_key(files) + "\n")
    return {
        "tts": DERIVED / "tts.parquet",
        "mastr": CACHE / "mastr",
        "eia": CACHE / "eia",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", action="store_true", help="rebuild the MaStR extract from the full export")
    args = parser.parse_args()
    paths = fetch_all()
    print({k: str(v) for k, v in paths.items()})
    if args.upstream:
        upstream(json.loads(CONTRACT.read_text()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
