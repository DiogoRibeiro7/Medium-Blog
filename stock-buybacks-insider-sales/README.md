# Insider selling around buyback announcements, from EDGAR

Companion to `stock-buybacks-ceo-wealth`. That article could not settle whether insiders sell after
buyback announcements: an SEC staff sample says yes, and a 2025 study says the corporate calendar
explains it. This folder tests that disagreement on open data.

## Design

- **Events** come from each firm's 8-K filings. An 8-K with item 8.01, 7.01 or 2.02 whose text pairs
  buyback wording with authorization and board wording is an *announcement*. If it is filed with
  item 2.02 (earnings) it is kept apart as *announcement_with_earnings*.
- **Placebos** are 2.02 earnings 8-Ks with no authorization wording. Insiders trade in open windows
  after earnings, so the placebo carries the calendar lift.
- **Outcomes** (Form 4, open-market sales, code S): number of selling insiders, whether the CEO sold,
  and log shares sold, in the 10 trading days before versus from the event day to 10 days after.
- **Estimate**: firm-level mean change at announcements minus the firm-level mean change at
  placebo dates; 95% interval from a firm bootstrap (2,000 draws, seed 7). Firms need both kinds.

## Run

Needs a User-Agent that identifies you, as SEC fair access requires.

```
pip install -r requirements.txt
python -m pytest -q tests
EDGAR_USER_AGENT="Name contact@email" python3 -I src/run.py --tickers config/tickers_example.txt --out out
```

On GitHub the list is split into 16 shards that run in parallel (8 at a time), then a `combine` job
builds one `events.csv`, `summary.json` and audit sample. The full S&P 500 list is
`config/sp500_2026-11-28.txt` (current members only, so survivorship bias). First check the 10-ticker
list, then run the full list. On GitHub: set the repository variable `EDGAR_USER_AGENT`, then run the workflow
`stock-buybacks-insider-sales` (Actions, workflow_dispatch). Results are uploaded as an artifact;
nothing is committed. The EDGAR cache is kept by `actions/cache`.

## Live runs so far (10 tickers, 9 with data)

Run 1 read only the 8-K cover page and found 11 announcements. Run 2 (exhibits read) found 81
(29 stand-alone, 52 filed with earnings) in 668 events. Two things were learned from it:

- **Detector precision was about 40%.** In the 50-announcement audit sample about 20 were true new
  authorizations. Most false positives were earnings supplements (mainly JPMorgan) that restate an
  authorization in a footnote. The detector now looks only at the first 5,000 characters of each
  document and drops a repeat of the same dollar amount within 300 days. Check the audit sample again.
- **The placebo was wrong for stand-alone announcements.** Earnings dates carry the trading-window
  lift (0.12 insiders selling in the 10 days before an earnings filing, 1.94 from it). A stand-alone
  announcement does not sit on an earnings date, so comparing it with earnings dates produced a
  spurious negative estimate (-1.6 sellers, 6 firms). Stand-alone announcements are now compared with
  `matched_placebo` dates: the same number of days after the previous earnings date, in other quarters.
  Announcements filed with earnings are still compared with earnings dates.

Run 3 (new detector) raised precision to about 65% in a hand check of the 49-announcement audit sample;
the rest were past-purchase mentions (Chevron), earnings restatements (JPMorgan) and XBRL pages (Microsoft),
now filtered by document type and wording. Run 3 had no matched placebos in the output: `combine` removed
them as duplicates because they share the announcement's filing number. Fixed.

With 5 firms the earnings-bundled estimate was +0.18 sellers (95% interval -0.39 to 0.71): no detectable
difference, and far too few firms to conclude anything.

## Run 4 (matched placebos working; 9 firms)

Hand check of all 36 detected announcements: about 32 are true new authorizations (roughly 90%). The
false ones are Chevron's 2023 Hess merger note and a few JPMorgan earnings restatements. Stand-alone
announcements (5 firms, 17 events) show no rise in insider selling relative to calendar-matched dates:
-0.47 insiders (bootstrap interval -0.86 to -0.15), mean change 0.0 at announcements against +0.47 at matched
dates. That is the opposite sign to the 2018 SEC staff pattern, but five firms are a pilot, not a result,
and a bootstrap over five units is not reliable. Earnings-bundled announcements have only 4 firms (minimum 5).
Recall is not yet known: Microsoft, Coca-Cola and Procter & Gamble show no announcements in 16 years, which
is unlikely. `near_miss_sample.csv` lists up to 100 8.01/7.01 filings that mention buybacks but were not
flagged; read it to see what the detector misses.

## Status and limits

- `out/announcement_audit_sample.csv` lists up to 50 detected announcements with the matched text. Check it by hand.
- The offline tests pass (Form 4 parsing, event classification, windows, the difference-in-differences
  on synthetic data, and an end-to-end run against a fake EDGAR). **No live EDGAR run has been done**:
  the authoring environment could not reach sec.gov. Check the first live output before trusting it.
- Windows use weekdays and ignore exchange holidays.
- Plan sales: the `aff10b5One` flag exists only in filings from 2023, so earlier 10b5-1 sales are not
  separated. Do the main analysis from 2023 on as well as the full sample.
- Announcements are detected by text matching, so some are missed or wrongly flagged. Hand-check a
  sample of 50 before reporting.
- `config/tickers_example.txt` has ten tickers. Replace it with S&P 500 constituents at a dated snapshot.
- Insiders are the reporting owners of the issuer's own Form 4s: officers and directors, plus 10% holders.
