# The winner's curse in wind auctions: order statistics on German tenders, US offshore leases and New York contracts

Companion code for Part 5 of the energy-methods series: whether the bidders who win renewable energy auctions are the ones who erred most, measured with the order statistics of the selected bids. Three markets: the German onshore wind tenders (pay-as-bid, 43 bidding dates from May 2017 to November 2026), the US federal offshore wind lease sales (ascending clock auctions, 2018 to 2024) and New York's contracts for land-based renewables and offshore wind (pay-as-bid solicitations, 2017 to 2025).

## What it finds

All numbers are from `output.txt`.

- **The selection gap is published in Germany, round by round.** The Bundesnetzagentur gives the volume-weighted mean of all bids and of the awarded bids. Their gap is the winner's curse of the normal selection model, *σ h*(*s*), with *s* the awarded share of the bid volume and *h* the inverse Mills ratio. In 2017 the gap was 0.11 to 0.35 ct/kWh (implied spread of the bids about 0.22 ct). From November 2024 the rounds are oversubscribed again (bid volume up to 2.57 times the tendered volume) and the gap rose from 0.04 ct to 0.40 ct in August 2026 (implied spread about 0.20 ct).
- **The common movement is larger than the selection gap.** The mean award fell from 7.15 ct/kWh (November 2024) to 4.48 ct (November 2026), down 37.3%. The mean of all bids fell 2.00 ct between November 2024 and August 2026; that month's selection gap is a fifth of that fall.
- **After 2017, selection did not predict failure to build.** Realisation was 0.7% to 32.5% in the three rounds of 2017 (citizens' energy companies could bid without a permit) and 61.5% in February 2018. From May 2018 to September 2021 the four oversubscribed rounds realised 94.8% on average, the fifteen others 89.9%.
- **In the New York Bight sale of February 2022 the losers bid as much as the winners.** Fourteen bidders, six leases, 64 rounds, $4.37 billion. The best offer per acre of a bidder that won nothing was $10,346; five of the six winners paid less.
- **The 2022 vintage of US leases is where the exits are.** Of the 23 leases sold from 2018 to 2024, 10 are cancelled or relinquished in BOEM's lease table: 0 of 3 sold in 2018, 7 of 13 sold in 2022, 3 of 7 sold in 2023 and 2024. They carried $3.29 billion of the $5.97 billion paid.
- **In New York, the year of the bid decided which contracts were cancelled.** 84.1% of the land-based contracts awarded from 2017 to 2021 are cancelled, 9.7% of those awarded from 2023 to 2025. Within a solicitation, technology and price type, the cheaper half of the contracts were cancelled 10.1 points more often (se 5.8); on log price the effect is indistinguishable from zero. Seven projects won twice after a cancellation: their second strike price was 20% to 88% higher (median 36%), and five of the seven were cancelled again.

## Data

Sources are pinned by URL, size and SHA-256 in [`../data_sources/wind-auctions-winners-curse.json`](../data_sources/wind-auctions-winners-curse.json). Nothing is committed here. `fetch.py build` downloads everything, checks every file and writes the tables to `derived/`.

- **Germany.** Bundesnetzagentur: the statistics workbook of the onshore wind tenders (sheet `Übersicht`, one row per bidding date, and `Übersicht_Bietertyp`), and the page of completed tenders, which adds the realisation rates of the rounds of 2017 to 2021 and the November 2026 round.
- **United States.** Bureau of Ocean Energy Management: the table of every competitive offshore wind lease sale, the lease and grant table (status of each lease) and the round-by-round results of ATLW-4A, ATLW-8, ATLW-9, PACW-1, GOMW-1 and ATLW-10. `boem_rounds.py` reads the four layouts of those PDFs; `fetch.py` checks that every winning bid in BOEM's sale table appears among the bids read.
- **New York.** NYSERDA, Large-scale Renewable Projects Reported by NYSERDA, Beginning 2004 (data.ny.gov, dataset dprp-55ye): the contracts from the RESRFP and ORECRFP solicitations, with strike or REC price and status.

The workbook, the results page, BOEM's two tables and NYSERDA's table are revised in place by their providers. The Bundesnetzagentur replaced the workbook two days after it was pinned, so the build reads the Bundesnetzagentur and BOEM files from the copies of 6 December 2026 stored in [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data) (datasets `bnetza-onshore-wind-tenders-2026-12-06` and `boem-offshore-wind-lease-sales-2026-12-06`), and the contract keeps each original link as `source_url`. NYSERDA's table is still downloaded from the portal. When NYSERDA refreshes it, the build stops at the check and the contract needs a review.

## Model

Bids are *b*ᵢ = *m* + *e*ᵢ with *e*ᵢ ~ N(0, *σ*²). An auction that awards the lowest share *s* of the bids selects

E[*e* | awarded] = −*σ h*(*s*),  *h*(*s*) = *φ*(*z*ₛ) / *s*,  *z*ₛ = *Φ*⁻¹(*s*)

so the gap between the mean bid and the mean award gives *σ*, and the highest awarded bid, the *s*-quantile, gives a second estimate. For New York, a linear probability model of cancellation on the contract's price relative to its solicitation, technology and price type, with a fixed effect per cell and HC1 errors.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # order statistics against simulation, the model against statsmodels
python fetch.py build                       # download and verify 11 files, read them into derived/
python auction_numbers.py > output.txt      # every number in the article; results/results.json
python figures.py                           # publication_figures/ (Medium) and figures/print/ (book)
```

Run with `OPENBLAS_NUM_THREADS=1`, as the workflow does. The workflow `.github/workflows/wind-auctions-winners-curse.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Files

- **`fetch.py`**: download and verify, build the German round table, the US lease and round tables and the New York contract table.
- **`bnetza.py`**: the Bundesnetzagentur workbook and results page.
- **`boem_rounds.py`**: BOEM's round-by-round PDFs (round numbers from the margin, rounds cut by a page break) and the sale table.
- **`selection.py`**: the inverse Mills ratio, the two estimates of *σ*, expected order statistics, simulation, and the within-cell linear probability model.
- **`auction_numbers.py`**: every number in the article, in order.
- **`figures.py`**: eight figures, each in a Medium version and a print version.
- **`tests/test_core.py`**: 8 checks, including that *h*(*s*) matches simulated tails, that *σ* is recovered from published means, and that the linear probability model matches statsmodels with dummies.

## Licence

Code: Apache-2.0. Data: Bundesnetzagentur statistics (cite the Bundesnetzagentur), BOEM and NYSERDA public records (cite the agencies).
