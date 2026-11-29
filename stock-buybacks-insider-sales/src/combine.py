"""Concatenate shard outputs and run the analysis.  python3 -I src/combine.py shards_dir out_dir"""
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

import analysis


def main(shards, out):
    files = sorted(glob.glob(os.path.join(shards, "**", "events.csv"), recursive=True))
    frames, report = [], []
    for f in files:
        try:
            d = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            d = pd.DataFrame()
        report.append((os.path.relpath(f, shards), len(d), d.cik.nunique() if len(d) else 0))
        if len(d):
            frames.append(d)
    for name, n, firms in report:
        print(f"{name}: {n} events, {firms} firms" + ("   <-- EMPTY, check this shard's log" if n == 0 else ""))
    ev = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    ev = ev.drop_duplicates(["cik", "accession", "kind", "date"]) if "accession" in ev else ev
    os.makedirs(out, exist_ok=True)
    ev.to_csv(os.path.join(out, "events.csv"), index=False)
    if len(ev):
        aud = ev[ev.kind.str.startswith("announcement")]
        aud = aud.sample(min(50, len(aud)), random_state=7) if len(aud) else aud
        aud[["ticker", "date", "kind", "accession", "snippet"]].to_csv(
            os.path.join(out, "announcement_audit_sample.csv"), index=False)
    nm = []
    for f in sorted(glob.glob(os.path.join(shards, "**", "near_miss.csv"), recursive=True)):
        try:
            nm.append(pd.read_csv(f))
        except pd.errors.EmptyDataError:
            pass
    nm = pd.concat(nm, ignore_index=True) if nm else pd.DataFrame()
    if len(nm):
        nm.sort_values(["ticker", "date"]).groupby("ticker").head(15).to_csv(os.path.join(out, "near_miss_sample.csv"), index=False)
    if len(ev):
        analysis.profile(ev).to_csv(os.path.join(out, "profile.csv"), index=False)
        with open(os.path.join(out, "by_period.json"), "w") as f:
            json.dump(analysis.by_period(ev), f, indent=2)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(analysis.summary(ev) if len(ev) else {}, f, indent=2)
    print("shards:", len(files), "events:", len(ev), "firms:", ev.cik.nunique() if len(ev) else 0)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
