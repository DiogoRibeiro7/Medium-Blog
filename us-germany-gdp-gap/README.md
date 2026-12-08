# US and German GDP since 1991: decomposing the dollar ratio and testing the stock-market channel

Reproduction code for the article *Decomposing the Dollar Gap Between US and German GDP, and Testing the Stock-Market Channel*.

A viral chart plots US and German nominal GDP in US dollars from 1991 and asks why Germany "fell behind". The article does two things with it. First, it splits the change in the ratio of US to German GDP in dollars exactly into four parts: real GDP per head, population, GDP deflators and the exchange rate. Second, it tests the author's conjecture that part of the American lead runs on stock prices, which are not in GDP but move consumption through household wealth, by comparing how consumption in the two countries responds to real share prices, splitting the US response into valuation (CAPE) and earnings, and measuring the spending that falling saving rates and rising valuations financed.

## Run

Set up the pinned resolver using the [shared research data instructions](../docs/shared-research-data.md). Internal research uses `python fetch.py` (offline/cache-only) or `python fetch.py --backend r2` (private mirror) for canonical inputs. External references must already exist locally with their original checksums unless you explicitly add `--fetch-external`. External files are not copied into the shared cache or R2. Public reproduction explicitly selects registry transport and the original external references.

```
pip install -r requirements.txt
python fetch.py --backend registry --fetch-external  # verifies all original pins
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 python analysis.py > output.txt     # a few seconds
python figures.py                # publication_figures/fig1 ... fig7
```

`output.txt` is the committed reference output; every number in the article is in it. The workflow `.github/workflows/us-germany-gdp-gap.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. Four contracts in [`../data_sources`](../data_sources) pin each file by URL, size and SHA-256 and point to records in the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)):

- `ec-ameco-autumn-2026-2026-11-27-canonical.json`: AMECO (European Commission), autumn 2026 release as re-issued on 27 November 2026, stored in the registry. Series for the United States and Germany: `UVGD` (GDP at current prices, national currency and PPS), `OVGD` (GDP at 2020 reference levels), `PVGD` (GDP deflator), `NPTD` (population), `XNE` (national currency per euro), `HVGDP` (GDP per head, PPS), `UCPH`, `OCPH`, `PCPH` (private consumption at current and 2020 prices, deflator), `UVGH`, `UVNH` (gross and net household disposable income), `ASGH`, `ASNH` (gross and net household saving rates), and `D_W.UVGH` (West German household disposable income, 1980-1991). 2026 to 2028 are Commission forecasts.
- `oecd-share-prices-bond-yields-cpi.json`: OECD monthly share price indices (`DF_FINMARK`) and consumer price indices (`DF_PRICES_ALL`), stored in the registry. The United States has no October 2025 consumer price index, so its 2025 annual average is not computed.
- `oecd-household-balance-sheets-usa-deu-2026-12-04.json`: OECD financial dashboard (`DSD_FIN_DASH@DF_FIN_DASH`), every measure for the United States and Germany, 1995-2025, retrieved 4 December 2026 and stored in the registry as `datasets/oecd-household-balance-sheets-usa-deu-2026-12-04`.
- `shiller-sp-composite-monthly.json`: Robert Shiller's monthly S&P Composite series (real price, CAPE) from the Datahub mirror at a fixed commit. CAPE ends in September 2023, so complete years end in 2022.

## Scripts

- `panel.py`: reads the four inputs; builds the annual US-Germany table (with the identity nominal GDP = real GDP x deflator checked for both countries), the monthly real share price indices, the household balance-sheet table and Shiller's annual CAPE and ten-year earnings.
- `methods.py`: the exact decomposition of the dollar ratio, least squares with Newey-West standard errors, Frisch-Waugh residuals, and the two level counterfactuals.
- `analysis.py`: prints `output.txt` in nine sections and writes `results/results.json` for the figures.
- `figures.py`: draws the seven figures in `publication_figures/`.
- `tests/test_methods.py`: unit tests on constructed data (the decomposition recovers known growth rates, the estimator recovers known coefficients, the counterfactuals do the stated arithmetic).

## Choices that matter

- **Dollar ratio.** US nominal GDP divided by German nominal GDP converted at AMECO's annual average exchange rate. Before 1999 the German figures are Deutsche Mark converted to euro units at 1.95583, so the dollar per Deutsche Mark rate is expressed per euro unit. The change in log(ratio) equals the difference in growth of real GDP per head plus the difference in population growth plus the difference in GDP deflator growth minus the change in log(dollars per euro). The residual is checked to be below 1e-6.
- **Germany before 1991.** AMECO links West German data into the German consumption series. Household disposable income is chained by its West German growth rate up to 1991 and the unified German growth rate from 1992.
- **Consumption regressions.** Annual, 1982-2024 for both countries: the log change in real private consumption on the log change in real household disposable income (deflated by the consumption deflator) and the log change in the annual average of the real share price index, current and lagged. Newey-West standard errors with two lags. Checks: 1972-2024 and 1992-2024 for the United States, 1992-2024 for Germany, dropping 2020-2021, December-to-December share prices, and Germany against US share prices.
- **Valuation against earnings.** Shiller's real price is CAPE times the ten-year average of real earnings, so its log change splits exactly into the two. Annual averages of complete years, 1972-2022.
- **Growth contribution.** The estimated share-price coefficients times each year's share price change, times last year's consumption share of nominal GDP. It is the consumption growth that moved with the market, not a causal estimate, and it ignores imports, so it is an upper bound.
- **Level counterfactuals.** Saving rate: (s in 1991 - s in year t) x disposable income / GDP, gross and net. Valuation: the CAPE elasticity times log(CAPE_t / CAPE_1991) times consumption's share of GDP. Both are static accounting with no feedback from spending to income. The CAPE scenarios (40, 27.9 and 17) are external inputs stated in `analysis.py`, not data from the pinned files.

Contact: dfr@esmad.ipp.pt
