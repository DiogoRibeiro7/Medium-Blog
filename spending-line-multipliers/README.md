# Spending-line multipliers: wages, pensions and the other lines

Reproduction code for Part 7 of the series *Public Investment, Debt and the Rules*. It asks six lines of general government spending the same question: when the line moves by one euro, what happens to GDP and to private consumption over the next two years? The lines are compensation of employees, social benefits in cash, social transfers in kind bought from market producers, intermediate consumption, subsidies and gross fixed capital formation. Three designs answer it: local projections on quarterly data for 26 EU countries (1995-2026), growth forecast errors in the Commission's autumn forecasts (2012-2019), and annual data that separate pensions from the other cash benefits. Each line's multiplier is then set against the threshold above which a cut raises the debt ratio in the short run.

```bash
pip install -r requirements.txt
python fetch.py        # downloads and verifies the pinned files into data/
python analysis.py     # prints every number the article quotes, output.txt is the reference run (about 90 seconds)
python figures.py      # draws publication_figures/fig1 ... fig9
python -m unittest discover -s tests
```

## Inputs

No data is committed here. `fetch.py` reads five contracts in `../data_sources/` and checks every file by size and SHA-256:

* `eurostat-government-spending-lines-2026-12-02` (registry, canonical): Eurostat `gov_10q_ggnfa` (quarterly government expenditure and revenue by ESA transaction, not seasonally adjusted), `namq_10_gdp` (quarterly GDP and consumption, seasonally adjusted, volumes and current prices) and `gov_10a_exp` (annual social protection by COFOG function). New for this folder: the registry held quarterly net lending and annual totals, not the quarterly transactions or the COFOG split for all 27 countries.
* `eurostat-government-subsector-accounts-2026-12-01` (registry, reused): annual `gov_10a_main` in million euro.
* `eurostat-government-spending-gdp-2026-11-28` (registry, reused): annual expenditure in % of GDP, nominal GDP and real growth.
* `ec-ameco-autumn-2026-2026-11-27` (registry, reused): AMECO autumn 2026, for revenue and debt ratios and GDP outturns.
* `ec-ameco-vintages-2011-2021` (registry external reference, reused): the Commission's archived AMECO releases, of which the eight autumn releases 2011-2018 are fetched.

## Files

* `panel.py` reads the inputs into tables: the quarterly panel (real GDP, real private consumption and every line in 2020 euro, deflated by the GDP deflator), the annual panel with pensions split out, the forecast panel built from the archived releases, and AMECO ratios.
* `measures.py` holds the methods: the moving-median seasonal adjustment, two-stage least squares with clustered errors, the cumulative local projection, the wild cluster bootstrap and the debt-ratio threshold.
* `analysis.py` prints nine sections: the data, what was cut in 2009-2013, the cumulative multipliers by horizon, private consumption, robustness, cuts against increases, the forecast errors, the annual pension test, and the thresholds.
* `figures.py` draws the nine figures from the same functions.
* `tests/test_methods.py` checks the methods on synthetic data.

## Method notes

* **Sample.** 26 member states. Ireland is left out of every estimate because its GDP has carried multinationals' accounting since 2015 (real growth of 24.5% that year). A robustness line puts it back. Quarters from 2020Q1 to 2021Q4 are not used as shocks.
* **Seasonal adjustment.** Eurostat publishes the transactions seasonally adjusted for four countries only. Each series is adjusted here with a moving seasonal factor: trend by a centred 2x4 average, each quarter's factor the median of that quarter's ratio to trend over five years. The median keeps a one-off (Spain's suspended December pay in 2012) in the adjusted series. Robustness: a mean factor, and raw data with country-by-quarter effects.
* **Local projections.** Cumulative multiplier as in Ramey and Zubairy (2018): the sum over the first eight quarters of the change in GDP (or consumption) relative to the quarter before, in % of that quarter's GDP, regressed on the same sum for the line, instrumented by the line's change in the first quarter. Four lags of the change in GDP, consumption, every line, revenue and other primary spending, the lagged ratio of each to GDP, country and quarter effects, errors clustered by country. Identification: spending does not respond to output within the quarter (Blanchard and Perotti 2002). Robustness lines: output and consumption ordered first, same-quarter revenue controlled, pandemic quarters included, outcomes before 2020 only, without 2008-2013, from 2008, all lines together, and each country left out.
* **Cuts and increases.** The line's change and its cumulative sum split by whether the quarter was a cut, under five definitions: a real fall after adjustment, a nominal fall after adjustment (median or mean factor), and a raw nominal level below the same quarter a year earlier (adjusted data or raw data with country-by-quarter effects).
* **Forecast errors.** For each country and year 2012-2019, the planned real change of each line in the Commission's autumn forecast of the year before (nominal change less the cost of keeping the line constant at the forecast GDP deflator, % of GDP) and the growth forecast error (outturn in AMECO autumn 2026 less forecast). Year effects, the planned revenue change, forecast growth, the forecast change in unemployment and the debt ratio as controls, one-year and two-year spans, and wild cluster bootstrap p-values (4,999 Rademacher draws).
* **Pensions.** Annual local projections with old-age and survivors' cash benefits, unemployment benefits and the other cash benefits as separate lines (COFOG 10.2, 10.3, 10.5), alongside wages, intermediate consumption, transfers in kind and investment, two lags.
* **Thresholds.** A cut of g points of GDP at multiplier m moves the debt ratio by g [m (tau + b) - 1] in the short run, with tau the revenue ratio and b the debt ratio (Eyraud and Weber 2013), so the ratio rises when m exceeds 1 / (tau + b). The deficit itself worsens only when m exceeds 1 / tau. Both from AMECO 2025.

## Limitations

The quarterly design attributes to spending any co-movement within the quarter. For social benefits in cash this works against finding a positive multiplier, because unemployment benefits rise as output falls: the annual estimate for unemployment benefits (about -2.6) shows the size of that pull. The cut-side estimates for wages and cash benefits swing with the definition of a cut and with the seasonal treatment, and leaving Romania out moves them most. The forecast-error design covers eight years and measures the multiplier relative to what the Commission assumed, not the multiplier itself, and its strongly negative in-kind coefficient has no clear reading (it is smallest without Malta but negative in every leave-one-out run). None of the designs identifies narrative consolidation episodes, which would need the IMF or Alesina-Favero-Giavazzi datasets.

Licence: code MIT. Data: Eurostat and Commission reuse policies (attribution).
