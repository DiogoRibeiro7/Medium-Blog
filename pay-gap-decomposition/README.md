# The productivity-pay gap, decomposed: United States 1973–2025, Europe 2000–2025, a broad panel and China

Companion code for a Medium article written in answer to a viral post claiming that "the gap between how much workers produce and how much they are paid is the single best lens" for watching income move from labour to capital. The article's thesis (the author's) is that the gap is the wrong lens. It writes the gap as an exact sum of five log terms and shows how much of it each explains: only one term, the labour share of net output, is a transfer from labour to capital.

## The identity

For one country, with *q* real output per person employed, *s* the adjusted labour share of GDP, *n* net over gross domestic product, *P_Y*, *P_C* and *CPI* the GDP deflator, the consumption deflator and the consumer price index, and *m* median over mean earnings:

```
median pay / CPI = q · (s / n) · n · (P_Y / P_C) · (P_C / CPI) · m      (up to a constant)

gap = Δln q − Δln(median pay / CPI)
    = −Δln(s/n)      labour share of net output   (transfer to capital)
      −Δln n         depreciation
      −Δln(P_Y/P_C)  output vs consumer prices
      −Δln(P_C/CPI)  CPI vs consumption deflator
      −Δln m         median vs mean pay
```

A term is positive when it widens the gap. All results are in natural-log points (100 × Δln), so the terms add up exactly. Without *m* the same sum is the gap to mean pay. `decompose.py` holds the identity, the twelve-specification grid, the variance shares Cov(term, gap) / Var(gap) and their country bootstrap.

## What it finds

All numbers are from `output.txt`.

- **United States, 1973–2025** (AMECO total economy, per person employed; OECD median-to-mean ratio of full-time earnings). Output per worker +74.1 log points (+110%), median pay in CPI prices +9.9 (+10%), gap 64.2. Terms: labour share of net output 9.1 (14%), depreciation 4.5 (7%), output vs consumer prices 2.0 (3%), CPI vs consumption deflator 24.3 (38%), median vs mean pay 24.4 (38%).
  - 2000–2025: gap 28.5, labour share 10.8 (38%). 2015–2025: gap 5.4, labour share 4.0 (75%). In ten-year windows the labour-share share of the gap runs from −23% to 75%, median 11%.
  - The adjusted wage share is 54.0% of GDP in 2025, its lowest since 1960 (61.9% in 1973, 61.4% in 2000).
  - Twelve common specifications (gross or net output × CPI, consumption or GDP deflator × mean or median pay) give a 1973–2025 gap from 9.1 to 64.2 log points. Net output, CPI and median pay give 59.7, of which the labour share is 9.1 (15%).
  - The median-to-mean ratio falls 7.7 log points in 1994, the year of the Current Population Survey redesign, out of 24.4 over 1973–2025. AMECO's U.S. CPI is the official CPI-U (13.5% in 1980), not the research series.
- **AMECO panel, 2000–2025, 32 economies** (the EU27, the UK, the United States, Japan, Switzerland, Iceland). Median gap to mean pay −2.3: pay in CPI prices grew faster than output per worker in 19 of 32. Variance shares of the gap: labour share 42% [24%, 53%], depreciation 6%, output vs consumer prices 48% [31%, 68%], CPI vs deflator 5%. Correlation of the gap with the labour-share term 0.53 (R² 0.29). With the median, 19 countries: labour share 38%, output prices 29%, dispersion 20%. EU27: gap 4.7, labour-share term −1.5. Ireland's labour-share term is 28.0, Romania's 48.5 against an output-price term of −55.4.
- **Broad panel, 2000–2016, 66 economies** (Penn World Table 10.01 labour share and output per worker, WDI deflators and CPI; gross labour share, three terms). Variance shares: labour share 44% [26%, 60%], output vs consumer prices 32%, CPI vs deflator 24%. Correlation 0.60 (R² 0.36); gap and labour-share term of opposite sign in 17 of 66. Windows 1995–2016 and 2000–2014 give labour-share shares of 27% and 31%.
- **China, 1995–2016**: output per worker +128.0 log points, implied mean pay in CPI prices +150.0, gap −22.0, of which output vs consumer prices −23.0. The PWT labour share falls from 56.7% (1995) to 54.8% (2010) and rises to 58.6% (2016). WDI's output per worker grows 173.2 log points over the same years, so the level of China's productivity growth depends on the employment series.
- **Korea, 1995–2016**: gap 22.1, of which output vs consumer prices 17.9 (81%).

## Data

Nothing is stored here. Four contracts in [`../data_sources`](../data_sources) pin each file by URL, size and SHA-256 to records in the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)):

- `ec-ameco-autumn-2026-2026-11-27-canonical.json`: the AMECO autumn 2026 file (re-issue of 27 November 2026): `RVGDE`, `ALCD0`, `PVGD`, `PCPH`, `ZCPIN`, `UKCT`, `UVGD`, plus `RWCDC` for the identity check, `UWSH`/`UWCH` for wages against compensation and `NETN`/`NWTD` for the share of employees in employment. Outturns to 2025; the forecasts 2026–2028 are cut.
- `oecd-minimum-to-mean-median-wages-2026-12-07.json`: OECD `DSD_EARNINGS@MIN2AVE`, the minimum wage as a percentage of mean and of median full-time earnings, 33 countries, 1960–2025. MEAN / MEDIAN is the median-to-mean ratio.
- `world-bank-wdi-deflators-cpi-productivity-2026-12-07.json`: WDI `NY.GDP.DEFL.ZS`, `NE.CON.PRVT.CN`, `NE.CON.PRVT.KN`, `FP.CPI.TOTL`, `SL.GDP.PCAP.EM.KD`, all economies, 1990–2025, release 2026-11-11.
- `penn-world-table-10-01.json`: PWT 10.01 (`labsh`, `rgdpna`, `emp`). PWT 11.0 (October 2025, to 2023) has no pinned mirror yet.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v   # the identity and the statistics on constructed data with known answers
python fetch.py                           # 10 pinned files into data/
python pay_gap_numbers.py > output.txt    # every number in the article; writes results/
python figures.py                         # publication_figures/fig1 ... fig6
```

The workflow `.github/workflows/pay-gap-decomposition.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Method notes

- **Labour share.** AMECO's adjusted wage share imputes to the self-employed the average compensation per employee, so it equals compensation per employee over GDP per person employed. The identity check (real compensation per employee = output per worker × wage share × GDP deflator / consumption deflator) holds to 8e-7 log units for every country. Aggregates (EU27, euro area) chain each series separately and miss by up to 0.03.
- **Net output.** Net over gross is 1 − consumption of fixed capital / GDP. Net output per worker is valued in GDP prices.
- **Median.** The OECD ratio covers full-time employees in countries with a statutory minimum wage. Israel 2000 is published as zero and read as missing.
- **Broad panel rules.** Labour share at both ends, changed in the end year (PWT carries the last value forward when it has no new data: China's 2017–2019 repeat 2016), at least five distinct values in the window (constant series are imputed), WDI prices at both ends, average CPI inflation at most 15% a year (Iran left out).
- **Variance shares.** Cov(term, gap) / Var(gap) across countries; the shares add up to one. Intervals are the 5th and 95th percentiles of 2,000 draws resampling countries (seed 20261207).
