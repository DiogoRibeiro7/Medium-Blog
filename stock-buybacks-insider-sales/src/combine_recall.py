"""Concatenate shard outputs of recall.py.  python3 -I src/combine_recall.py shards_dir out_dir"""
import glob
import os
import sys

import pandas as pd


def main(shards, out, name="tenk_authorizations.csv"):
    frames = []
    for f in sorted(glob.glob(os.path.join(shards, "**", name), recursive=True)):
        try:
            d = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            continue
        print(os.path.relpath(f, shards), len(d), "rows")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    os.makedirs(out, exist_ok=True)
    key = ["cik", "auth_date", "amount", "tenk_accession"] if "tenk_accession" in df else ["cik", "auth_date", "precision"]
    df.drop_duplicates(key).to_csv(os.path.join(out, name), index=False)
    print("total", len(df), "rows,", df.cik.nunique() if len(df) else 0, "firms")


if __name__ == "__main__":
    main(*sys.argv[1:4])
