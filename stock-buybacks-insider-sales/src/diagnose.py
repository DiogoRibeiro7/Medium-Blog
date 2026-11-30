"""Why the 8-K search misses a program: look at every 8-K around each 10-K approval date.

python3 -I src/diagnose.py --tickers config/sp500_2026-11-28.txt --out out --shard 0/16
Writes out/diagnosis.csv: one row per program with the outcome class.

Outcome classes, in order of how close the 8-K search came:
  found                 the detector flags an announcement within the window
  rejected_candidate    an 8-K in the window has buyback wording with authorization wording and a
                        dollar amount, but the detector rejected it (flags show which rule failed)
  buyback_no_amount     an 8-K in the window mentions buybacks without authorization and amount
  no_buyback_text       8-Ks exist in the window but none mentions buybacks
  no_8k                 the firm filed no 8-K in the window
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

import events
import tenk
from edgar import Edgar

WINDOW = 7
COLS = ["ticker", "cik", "auth_date", "precision", "amount", "outcome", "flags", "n_8k", "items", "tenk_date", "filing_date", "snippet"]


def classify_program(ed, cik, eight_ks, auth_date, precision, window=WINDOW):
    d0 = pd.Timestamp(auth_date)
    lo = d0 - pd.Timedelta(days=window)
    hi = d0 + pd.Timedelta(days=window + (31 if precision == "month" else 0))
    cands = [s for s in eight_ks if lo <= pd.Timestamp(s["filing_date"]) <= hi]
    if not cands:
        return "no_8k", "", 0, "", "", ""
    best, flags, items = "no_buyback_text", "", ";".join(sorted({s["items"] for s in cands}))
    when, snip = cands[0]["filing_date"], ""
    for s in cands:
        raw = ed.full_submission(cik, s["accession"])
        if not raw:
            continue
        text = raw.decode("utf-8", "ignore")
        kind, _ = events.classify(s["items"], text)
        _ = _ or ""
        if kind is not None and kind.startswith("announcement"):
            return "found", "", len(cands), items, s["filing_date"], _[:300]
        f, ctx = events.mentions_buyback(text)
        if ctx:
            best, flags, when, snip = "rejected_candidate", f, s["filing_date"], ctx[:300]
        elif events.BUYBACK.search(events.clean(text)) and best == "no_buyback_text":
            best = "buyback_no_amount"
    return best, flags, len(cands), items, when, snip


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
        cik = tmap[t]
        seen.add(cik)
        try:
            subs = ed.submissions(cik)
            eight_ks = [s for s in subs if s["form"] == "8-K" and s["filing_date"] >= a.since]
            progs = {}
            for s in subs:
                if s["form"] != "10-K" or s["filing_date"] < a.since:
                    continue
                raw = ed.get(Edgar.doc_url(cik, s["accession"], s["primary_doc"]))
                if not raw:
                    continue
                for p in tenk.authorizations(raw.decode("utf-8", "ignore")):
                    if p["auth_date"] <= s["filing_date"] and p["auth_date"] >= a.since:
                        progs.setdefault((p["auth_date"], p["precision"]), (p["amount"], s["filing_date"]))
            for (d, prec), (amt, tdate) in sorted(progs.items()):
                out, flags, n8, items, when, snip = classify_program(ed, cik, eight_ks, d, prec)
                rows.append({"ticker": t, "cik": cik, "auth_date": d, "precision": prec, "amount": amt,
                             "outcome": out, "flags": flags, "n_8k": n8, "items": items, "tenk_date": tdate, "filing_date": when,
                             "snippet": snip})
        except Exception as e:
            print(f"FAILED {t}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        print(t, len(rows), "programs so far", file=sys.stderr, flush=True)
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(rows, columns=COLS).to_csv(os.path.join(a.out, "diagnosis.csv"), index=False)
    print("done", len(rows))


if __name__ == "__main__":
    main()
