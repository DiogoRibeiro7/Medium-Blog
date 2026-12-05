# Wind and solar droughts in Europe and the contiguous US, 1980–2019

Companion code for the first article of the energy-methods series: how often wind and solar output fail together, how long the failures last, how far apart two regions must be for their failures to stop coinciding, and how bad the worst week of a year gets, in 28 European countries and 9 US regions, with each fleet held fixed so that only the weather varies.

## What it finds

All numbers are from `output.txt`. A drought day is a day when the output of equal wind and solar capacity falls below half of the region's own 1980–2019 mean.

- **How many.** The median European country has 47.4 drought days a year (range 17.3–90.8), the median US region 11.2 (3.9–48.6). In Europe 59.4% of them fall in November to February, in the US 30.0%. The gap widens at deeper thresholds: at 30% of the mean, 11.3 against 1.1 days a year.
- **Same-day dependence (copulas).** Within each calendar month, wind and solar are negatively related in every European country (median Spearman −0.21). Days when both sit in their lowest tenth occur at 0.37 times the rate independence implies (range 0.12–0.65), below 1 in all 28 countries, and below the 0.46 that a Gaussian copula with the same correlation predicts. In the US the median is +0.12 and the ratio 1.26, above 1 in 6 of 9 regions, with the Central region at 2.05 and Texas at 1.66.
- **Length (Markov chains).** European spells average 1.84 days; the longest is 21 days (Italy, from 23 October 2005). A one-day-memory chain with month-specific transition probabilities predicts 65 spells of ten days or more across Europe; there were 125, and nine countries reject the chain at 5%. In the US the same seasonal chain predicts 15 such spells against 16 observed, and no region rejects it.
- **Distance.** The chance that a second region is in its lowest tenth when the first is falls from 0.34 for European pairs under 500 km to 0.10, the independence value, beyond 2,500 km; the excess over independence halves every 323 km (US: 562 km, on regions that are larger to start with).
- **Pooling.** Equal capacity in all 28 European countries has 2.1 drought days a year, against 49.3 for a single country drawn at random; the nine US regions pooled have 0.3.
- **The worst week (GEV).** For Europe pooled, the lowest 7-day mean of each July–June year has a median of 0.65 of the long-run mean; the lowest was 0.50 (week ending 22 November 2011). The 50-year return level is 0.506 (90% interval 0.476–0.535). For the US pooled the median is 0.68, the lowest 0.63, and the yearly minimum falls in August or September in 24 of 39 years.
- **Trend.** With fixed fleets, no trend in drought days over 1980–2019: Kendall's tau −0.08 (permutation p 0.53) for Europe pooled, +0.10 (p 0.47) for the US, and no single region significant at 5%.

## Data

Two archives, pinned by URL, size and SHA-256 in [`../data_sources/wind-solar-droughts.json`](../data_sources/wind-solar-droughts.json). Nothing is committed here: `fetch.py` downloads them into `.cache/`, checks every byte and rebuilds the daily tables in `derived/` at each run.

- **Europe.** Bloomfield, Brayshaw and Charlton-Perez (2020), *ERA5 derived time series of European country-aggregate electricity demand, wind power generation and solar power generation: hourly data from 1979–2019*, University of Reading, [doi:10.17864/1947.272](https://doi.org/10.17864/1947.272). Hourly capacity factors for 28 countries, computed from ERA5 with the wind and solar fleets of 2017. Days are UTC days.
- **United States.** Pacific Northwest National Laboratory, *Hourly wind and solar generation profiles for every EIA 2020 plant in the CONUS*, v1.2.0, [Zenodo 16414713](https://doi.org/10.5281/zenodo.16414713), CC0 1.0; described in Campbell, Bracken, Underwood and Voisin (2024), *Scientific Data* 11, [doi:10.1038/s41597-024-03894-w](https://doi.org/10.1038/s41597-024-03894-w). Hourly capacity factors for 1,395 wind plants (118.4 GW) and 4,026 solar plants (48.1 GW, bias-corrected files) in EIA-860 2020, from WRF simulations driven by ERA5. Plants are grouped into the EIA-930 regions by balancing authority (three wind plants by state) and weighted by capacity. Days run from 07:00 UTC, so that each local solar day falls in a single day. The files have 8,760 hours a year, so in leap years the last day is incomplete; those 20 days per region are filled by linear interpolation.

Both sources are reanalysis-driven simulations of a fixed fleet, not metered output. Four US regions have too little wind or solar (under 0.25 GW of one of them) and are left out: Carolinas, Florida, Southeast and Tennessee.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v      # the methods against answers known by construction
python fetch.py                              # 3.7 GB of archives, checked, then derived/ (about 5 minutes)
python droughts_numbers.py > output.txt      # every number in the article; tables in results/
python figures.py                            # publication_figures/ (Medium) and figures/print/ (book)
```

The workflow `.github/workflows/wind-solar-droughts.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Method notes

- **Combined output.** The equal-capacity mean of the wind and solar capacity factors of a region, so that the result does not depend on how much of each a country happened to build by 2017 or 2020. Pooled regions are also weighted equally; the US result with the actual 2020 fleet weights is printed for comparison.
- **Copula tails.** Pseudo-observations are ranks within each calendar month, so the seasonal cycle of both margins is removed and only day-to-day dependence remains. The joint-low ratio is P(U ≤ q, V ≤ q) / q² at q = 0.10, with a 30-day moving-block bootstrap; the Gaussian benchmark uses the normal-scores correlation of the same pseudo-observations.
- **Runs.** Spells of consecutive drought days are compared with two-state Markov chains fitted to the same days, one with constant transition probabilities and one with a pair of probabilities per calendar month (300 simulated paths each); the p-value is the share of paths with at least as many long spells.
- **Distance.** Region pairs, with the European countries at their approximate geographic centres and the US regions at their capacity-weighted plant centres. The fit is λ(d) = 0.1 + a·exp(−d/L), so L describes the decay of the excess over independence.
- **Extremes.** A GEV fitted to the 39 July–June minima of the 7-day rolling mean of the pooled output (fitted to the negated minima), with intervals from 500 bootstrap resamples of years.

## Files

- **`fetch.py`**: download and verify the archives, group the US plants into regions, write the daily tables.
- **`droughts_core.py`**: pseudo-observations, copula tails, runs, Markov chains, rolling minima, GEV, distances, pooling, trend tests.
- **`droughts_numbers.py`**: all numbers, printed in order, and the tables in `results/`.
- **`regions.py`**: country codes and centres, US region names.
- **`figures.py`**: five figures, each in a Medium version and a print version.
- **`tests/test_core.py`**: 14 checks.

## Licence

Code: Apache-2.0. Data: the PNNL profiles are CC0 1.0. The University of Reading dataset is published as open data by the University of Reading, which holds the rights; cite Bloomfield, Brayshaw and Charlton-Perez (2020) when reusing it.
