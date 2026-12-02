"""Collect board approval dates of buyback programs from 10-Ks.

python3 -I src/recall.py --tickers config/sp500_2026-11-28.txt --out out --since 2010-01-01 --shard 0/16
Writes out/tenk_authorizations.csv: one row per program mentioned, with the 10-K it came from.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

import tenk
from edgar import Edgar

COLS = ["ticker", "cik", "tenk_date", "tenk_accession", "auth_date", "precision", "amount", "snippet"]


def firm_rows(ed, ticker, cik, since):
    rows = []
    for s in ed.submissions(cik):
        if s["form"] != "10-K" or s["filing_date"] < since:
            continue
        raw = ed.get(Edgar.doc_url(cik, s["accession"], s["primary_doc"]))
        if not raw:
            continue
        for a in tenk.authorizations(raw.decode("utf-8", "ignore")):
            if a["auth_date"] > s["filing_date"]:
                continue
            rows.append({"ticker": ticker, "cik": cik, "tenk_date": s["filing_date"],
                         "tenk_accession": s["accession"], **a})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--since", default="2010-01-01")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    ed = Edgar(a.cache)
    tmap = ed.ticker_map()
    tickers = [t.strip().upper().replace(".", "-") for t in open(a.tickers) if t.strip() and not t.startswith("#")]
    k, n = (int(x) for x in a.shard.split("/"))
    tickers = [t for i, t in enumerate(tickers) if i % n == k]
    rows, seen = [], set()
    for t in tickers:
        if t not in tmap or tmap[t] in seen:
            continue
        seen.add(tmap[t])
        try:
            rows += firm_rows(ed, t, tmap[t], a.since)
        except Exception as e:
            print(f"FAILED {t}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        print(t, len(rows), "rows so far", file=sys.stderr, flush=True)
    os.makedirs(a.out, exist_ok=True)
    df = pd.DataFrame(rows, columns=COLS)
    df.to_csv(os.path.join(a.out, "tenk_authorizations.csv"), index=False)
    print("done", len(df), "rows")


if __name__ == "__main__":
    main()
