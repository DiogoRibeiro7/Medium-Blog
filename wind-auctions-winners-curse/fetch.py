"""Download and read the sources for the auction study: German onshore wind tenders, US offshore wind lease sales and
New York's renewable energy contracts.

    python fetch.py build      # verifies every source against ../data_sources/wind-auctions-winners-curse.json,
                               # writes derived/
    python fetch.py pin        # downloads every source and writes its size and SHA-256 to derived/pins.json

Germany (Bundesnetzagentur, the tendering authority under the EEG):
- the statistics workbook of the onshore wind tenders, one row per bidding date since May 2017: tendered volume,
  ceiling price, bid and award volumes, the number of bids and awards, and the lowest, highest and volume-weighted
  mean bid values, of all bids and of the awarded bids;
- the page of completed tenders, which adds the realisation rate of the rounds from 2017 to 2021 and the results of
  the latest round before they reach the workbook.

United States (Bureau of Ocean Energy Management, BOEM):
- the table of every competitive offshore wind lease sale since 2013 (lease, acres, minimum bid, winning bid);
- the lease and grant table with each lease's current status (active, relinquished, cancelled);
- the round-by-round results of the six sales from 2018 to 2024 that published them.

New York (NYSERDA, on the state's open data portal): every large-scale renewable energy contract NYSERDA has
awarded since 2004, with the bid price, the solicitation and the project's status, including cancelled contracts.

Nothing downloaded is committed to this repository.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
CONTRACT = HERE.parent / "data_sources" / "wind-auctions-winners-curse.json"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-download (dfr@esmad.ipp.pt)"

BNETZA = "https://www.bundesnetzagentur.de/DE/Fachthemen/ElektrizitaetundGas/Ausschreibungen"
BOEM = "https://www.boem.gov/sites/default/files/documents"
BOEM_RE = BOEM + "/renewable-energy/state-activities"
SOURCES: dict[str, str] = {
    "bnetza_statistik_onshore.xlsx": BNETZA + "/_DL/Statistiken/Statistik_Onshore.xlsx?__blob=publicationFile&v=18",
    "bnetza_results.html": BNETZA + "/Wind_Onshore/BeendeteAusschreibungen/start.html",
    "boem_swiler.pdf": BOEM
    + "/oil-gas-energy/leasing/Swiler%20Table%20-%20Offshore%20Wind%20Competitive%20Lease%20Sales_0.pdf",
    "boem_leases.html": "https://www.boem.gov/renewable-energy/lease-and-grant-information",
    "boem_atlw4a.pdf": "https://www.boem.gov/sites/default/files/renewable-energy-program/State-Activities/MA/Bids-Received-Lease-Sale-ATLW-4-A.pdf",
    "boem_atlw8.pdf": BOEM_RE + "/Results%20Round%20by%20Round%20v2.pdf",
    "boem_atlw9.pdf": BOEM_RE + "/Round%20by%20Round%20ATLW-9%20Carolina%20Long%20Bay%20.pdf",
    "boem_pacw1.pdf": BOEM_RE + "/PACW-1-Round-by-Round-Results.pdf",
    "boem_gomw1.pdf": BOEM_RE + "/GOMW-1-Round-by-Round-Results_0.pdf",
    "boem_atlw10.pdf": BOEM_RE + "/Round%20by%20Round%20Results%20ATLW-10%202.pdf",
    "nyserda_large_scale_renewables.csv": "https://data.ny.gov/api/views/dprp-55ye/rows.csv?accessType=DOWNLOAD",
}
ROUND_FILES = {
    "ATLW-4A": "boem_atlw4a.pdf",
    "ATLW-8": "boem_atlw8.pdf",
    "ATLW-9": "boem_atlw9.pdf",
    "PACW-1": "boem_pacw1.pdf",
    "GOMW-1": "boem_gomw1.pdf",
    "ATLW-10": "boem_atlw10.pdf",
}


def download(url: str, dest: Path, tries: int = 6) -> None:
    """Fetch ``url`` to ``dest``, retrying transient failures."""
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=300) as r:
                body = r.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(body)
            tmp.replace(dest)
            return
        except urllib.error.HTTPError as e:
            if attempt == tries - 1 or e.code in (403, 404, 410):
                raise RuntimeError(f"{url}: HTTP {e.code}") from e
            time.sleep(20 * (attempt + 1))
        except Exception as e:  # noqa: BLE001 - network errors are retried, then raised
            if attempt == tries - 1:
                raise RuntimeError(f"{url}: {e!r}") from e
            time.sleep(20 * (attempt + 1))


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pin(out: Path) -> int:
    """Download every source and record its size and SHA-256, for the contract."""
    entries = []
    for name, url in SOURCES.items():
        p = CACHE / name
        if not p.exists():
            download(url, p)
            time.sleep(2)
        entries.append({"path": name, "url": url, "bytes": p.stat().st_size, "sha256": sha256(p)})
        print(f"{name}: {p.stat().st_size} bytes", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pins.json").write_text(json.dumps(entries, indent=2) + "\n")
    print(f"pinned {len(entries)} files")
    return 0


def fetch_all(log: list[str], pins: Path | None = None) -> dict[str, Path]:
    """Download every pinned file not already cached, and check each against the contract."""
    files = json.loads(pins.read_text()) if pins else json.loads(CONTRACT.read_text())["files"]
    paths = {}
    for f in files:
        dest = CACHE / f["path"]
        if not dest.exists():
            download(f["url"], dest)
            time.sleep(2)
        got = sha256(dest)
        if dest.stat().st_size != f["bytes"] or got != f["sha256"]:
            raise RuntimeError(
                f"{f['path']}: {dest.stat().st_size} bytes, sha256 {got}; the contract pins {f['bytes']} bytes,"
                f" sha256 {f['sha256']}. The provider has replaced the file: review it and update the contract."
            )
        paths[f["path"]] = dest
    log.append(f"verified {len(files)} files against the contract")
    return paths


def germany(paths: dict[str, Path], log: list[str]) -> pd.DataFrame:
    """One row per bidding date: the workbook's statistics, the bidder types and the results page's realisation."""
    import bnetza

    book = paths["bnetza_statistik_onshore.xlsx"]
    ov = bnetza.overview(book)
    bt = bnetza.bidder_types(book)
    page = bnetza.results_page(paths["bnetza_results.html"])
    df = ov.merge(bt, on="date", how="left", validate="one_to_one")
    df = df.merge(page, on="date", how="outer", validate="one_to_one")
    # rounds published on the page but not yet in the workbook take the page's figures
    late = df["procedure"].isna()
    for a, b in (
        ("volume_kw", "volume_page"),
        ("ceiling", "ceiling_page"),
        ("bid_kw", "bid_page"),
        ("award_kw", "award_page"),
        ("n_bids", "n_bids_page"),
        ("award_mean", "award_mean_page"),
    ):
        df.loc[late, a] = df.loc[late, b]
    df["source"] = df["procedure"].notna().map({True: "workbook", False: "results page"})
    both = df[~late]
    gap = (both["award_mean"].round(2) - both["award_mean_page"]).abs().max()
    log.append(
        f"Germany: {len(df)} bidding dates {df['date'].min():%b %Y} to {df['date'].max():%b %Y},"
        f" {int(late.sum())} from the results page only; realisation rate for {int(df['realisation'].notna().sum())};"
        f" largest gap between workbook and page award means {gap:.3f} ct/kWh"
    )
    return df.sort_values("date").reset_index(drop=True)


def us_leases(paths: dict[str, Path], log: list[str]) -> pd.DataFrame:
    """Every lease area offered in a competitive sale, with the winning bid and the lease's status today."""
    import boem_rounds

    sw = boem_rounds.parse_swiler(paths["boem_swiler.pdf"])
    status = pd.read_html(io.BytesIO(paths["boem_leases.html"].read_bytes()))[0]
    status = status.rename(
        columns={
            "Lease or Grant Number": "lease",
            "Lessee or Grantee": "lessee",
            "Status": "status",
            "Lease Effective Year": "effective_year",
        }
    )[["lease", "lessee", "status", "effective_year"]]
    status["lease"] = status["lease"].str.replace(r"\s+", " ", regex=True).str.strip()
    if status["lease"].duplicated().any():
        raise ValueError("lease table: duplicate lease numbers")
    df = sw.merge(status, on="lease", how="left", validate="one_to_one")
    missing = df[df["issued"] & df["status"].isna()]
    if len(missing):
        raise ValueError(f"leases sold but absent from the lease table: {missing['lease'].tolist()}")
    log.append(
        f"US leases: {len(df)} areas offered in {df['sale'].nunique()} sales, {int(df['issued'].sum())} leased;"
        f" status counts {df.loc[df['issued'], 'status'].value_counts().to_dict()}"
    )
    return df


def us_rounds(paths: dict[str, Path], leases: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    """One row per bidder, round and lease of the six sales with published round-by-round results."""
    import boem_rounds

    parts = []
    for sale, name in ROUND_FILES.items():
        d = boem_rounds.parse_pdf(paths[name], sale)
        prefix = "OCS-G " if sale.startswith("GOMW") else ("OCS-P " if sale.startswith("PACW") else "OCS-A ")
        d["lease"] = prefix + d["lease"]
        # check: the winning bid in BOEM's sale table is a bid placed on the lease, or its minimum bid when it
        # had a single bidder and the sale charged the second-highest bid
        sold = leases[(leases["sale"] == sale) & leases["issued"]].set_index("lease")
        how = []
        for lease, row in sold.iterrows():
            prices = set(d.loc[d["lease"] == lease, "price"].round(0))
            last = d.loc[(d["lease"] == lease) & (d["round"] == d.loc[d["lease"] == lease, "round"].max()), "price"]
            if round(row["high"]) in set(last.round(0)):
                how.append("last round")
            elif round(row["high"]) in prices:
                how.append("earlier bid")
            elif round(row["high"]) == round(row["minbid"]):
                how.append("minimum bid")
            else:
                raise ValueError(f"{sale} {lease}: winning bid {row['high']:,.0f} is not a bid on the lease")
        log.append(
            f"{sale}: {d['round'].max()} rounds, {d['bidder'].nunique()} bidders, {d['lease'].nunique()} leases;"
            f" winning bids found in the bids ({', '.join(how)})"
        )
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def new_york(paths: dict[str, Path], log: list[str]) -> pd.DataFrame:
    """NYSERDA's contracts from its competitive solicitations (RESRFP for land-based renewables, ORECRFP for
    offshore wind), one row per project and solicitation, with the strike or REC price and the status today."""
    raw = pd.read_csv(paths["nyserda_large_scale_renewables.csv"])
    through = raw["Data Through Date"].dropna().unique()
    sol = raw["Solicitation Name"].astype(str)
    df = raw[sol.str.fullmatch(r"(RES|OREC)RFP\d{2}-1")].copy()
    index = df["Index (O)REC Strike Price"]
    fixed = df["Fixed REC Price"]
    out = pd.DataFrame(
        {
            "project": df["Project Name"].str.strip(),
            "solicitation": df["Solicitation Name"],
            "program": df["Solicitation Name"].str.extract(r"^(RES|OREC)", expand=False),
            "year": 2000 + df["Solicitation Name"].str.extract(r"(\d{2})-1$", expand=False).astype(int),
            "technology": df["Renewable Technology"],
            "price_type": index.notna().map({True: "index"}).fillna(fixed.notna().map({True: "fixed", False: ""})),
            "price": index.fillna(fixed),
            "status": df["Project Status"],
            "cancelled": df["Project Status"].str.startswith("Cancel"),
            "bid_mw": df["Bid Capacity (MW)"],
            "price_adjustment": df["Price Adjustment"],
            "developer": df["Developer Name"],
        }
    )
    log.append(
        f"New York: {len(raw)} rows (data through {', '.join(through)}); {len(out)} contracts from"
        f" {out['solicitation'].nunique()} competitive solicitations, {int(out['cancelled'].sum())} cancelled,"
        f" {int(out['price'].notna().sum())} with a published price"
    )
    return out.reset_index(drop=True)


def build(out: Path, pins: Path | None = None) -> int:
    log: list[str] = []
    paths = fetch_all(log, pins)
    out.mkdir(parents=True, exist_ok=True)
    germany(paths, log).to_csv(out / "de_rounds.csv", index=False)
    leases = us_leases(paths, log)
    leases.to_csv(out / "us_leases.csv", index=False)
    us_rounds(paths, leases, log).to_csv(out / "us_rounds.csv", index=False)
    new_york(paths, log).to_csv(out / "ny_contracts.csv", index=False)
    (out / "build_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["build", "pin"])
    ap.add_argument("--out", type=Path, default=HERE / "derived")
    ap.add_argument("--pins", type=Path, default=None, help="verify against this pins.json instead of the contract")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(HERE))
    return build(a.out, a.pins) if a.command == "build" else pin(a.out)


if __name__ == "__main__":
    sys.exit(main())
