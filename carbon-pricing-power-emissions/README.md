# Difference in differences and synthetic control on carbon pricing: RGGI and the UK Carbon Price Support

Companion code for Part 13 of the energy-methods series: what difference in differences, synthetic control and synthetic difference in differences say about two carbon prices on power plants. In the United States, nine north-eastern states have capped power-sector CO2 under the Regional Greenhouse Gas Initiative (RGGI) since 2009, and most other states have no carbon price. In Europe, the EU Emissions Trading System covers every member state from 2005, so no European country is untreated. The case that can be compared is the United Kingdom's Carbon Price Support, a tax added on top of the EU ETS price for fossil fuels burnt in power stations in Great Britain from April 2013.

## What it finds

All numbers are from `output.txt`. Effects are average gaps in log points, shown as percentage changes.

- **Two different pasts.** RGGI-9 power-sector CO2 fell 18.1% from 2005 to 2008, before the programme started, while the donor states' total fell 1.17%. UK CO2 from public electricity and heat (inventory category 1.A.1.a) followed its EU donors until 2012 and then fell 48.3% from 2012 to 2016, against 12% for the donors' total.
- **Textbook difference in differences, United States.** With state and year fixed effects, the eight RGGI states with fossil plants against 33 donor states give -0.369 log points (-30.9%), cluster-robust SE 0.128. Randomization inference over 2,000 random sets of eight states puts 0.0005 of the draws at or beyond that size. But the event study shows a pre-trend: the coefficients from eight to two years before 2009 average 0.119 against the 2008 reference, so the RGGI states were already falling away from the donors.
- **Three weightings, RGGI-9.** Against the same 33 donors, difference in differences (equal weights) gives -36.2%, synthetic control -29.5% (Michigan 0.79, Nevada 0.17, Montana 0.038) and synthetic difference in differences -23.7% (14 donors above 0.01, time weights on 2001 and 2008). Synthetic control halves the pre-period error of difference in differences (RMSPE 0.0587 against 0.123).
- **Inference by placebo, RGGI-9.** By the size of the effect, the RGGI-9 rank first of 34 units for synthetic control (p 0.029). By the ratio of post-period to pre-period error, they rank 13 of 34 (p 0.38). Backdating the start to 2006, every method opens a gap in 2006 (-0.119 to -0.194 log points), three years before the first compliance period.
- **Where the tonnes went, United States.** Against the synthetic control, RGGI-9 generation fell 13.4% and retail sales 3.67%. Net imports rose from 5.81% of retail sales in 2008 to 14.8% in 2016, and coal fell from 21.9% of generation in 2008 to 6.47% in 2016.
- **New Jersey.** Against its synthetic control, New Jersey was 6.86% below in 2009-2011 (in RGGI), 17.5% above in 2012-2019 (out) and 23.4% above in 2020-2024 (back in). Difference in differences and synthetic difference in differences give the same order of signs.
- **Three weightings, UK.** Against 26 EU donors with a pre-period of 2000-2012, the UK effect in 2013-2020 is -27.7% (difference in differences), -30.3% (synthetic control, Ireland 0.34, Cyprus 0.16, Spain 0.15, Germany 0.11, Malta 0.11) and -26.8% (synthetic difference in differences). The gap is near zero in 2013 and 2014 and opens from 2015: -17.3% to -20.7% in 2013-2017 and -42.1% to -43.8% in 2018-2020. In 2021-2024, under the UK ETS, it stays at -39.3% to -46.8%.
- **Robustness, UK.** Starting the pre-period in 1990, 1995 or 2005 gives -21.3% to -33.7%. Leaving out each donor with weight gives -24.4% to -34.8%. Without Malta and Cyprus, -28% to -33.4%. With Ember's lifecycle emissions as the outcome, -24.6% to -28.9%. Among in-space placebos, the UK ranks second of 27 by the error ratio (p 0.074, behind Germany), and fourth by the size of the effect.
- **Coal.** UK coal was 39.2% of generation in 2012 against 14.5% for the donors combined with the synthetic-control weights, and 9.04% against 12.3% in 2016.
- **The EU ETS itself.** Without an untreated country, an exposure design compares countries by their carbon intensity in 2015-2017. Its coefficients drift before the 2018 reform (mean -0.306 in 2005-2012) and the 2019-2021 contrast is -0.174 log points per kg/kWh with a standard error of 0.246. This design says nothing reliable about the EU ETS.

Limitations: emissions are EIA estimates for US states and inventory estimates for European countries, not stack measurements. The UK series includes Northern Ireland, where the Carbon Price Support does not apply. Every design compares a few treated units with donors that face their own changes (shale gas, coal plant closures, renewables support), and placebo p-values are bounded below by one over the number of units. The RGGI pre-trend means no method here separates RGGI from what was already happening in the region before 2009.

## Method

- **Outcome.** Log of power-sector CO2: EIA's Total Electric Power Industry, All Sources, by state, and inventory category 1.A.1.a by country (Eurostat for EU countries, DESNZ for the UK, both from the 2026 inventory submissions).
- **United States.** Treated: the nine states in RGGI in every year since 2009 (CT, DE, MA, MD, ME, NH, NY, RI, VT), as one aggregate. Donors: every other state except New Jersey and Virginia (in and out of RGGI), Pennsylvania (joined on paper in 2022, and a neighbour), California and Washington (their own carbon markets for power), Alaska and Hawaii (islanded grids), DC, Puerto Rico and Idaho (under 1 Mt a year before 2009). Pre-period 1990-2008, post-period 2009-2024.
- **Europe.** Treated: the UK. Donors: the EU-27 and Norway, without countries under 1 Mt a year in 2000-2012 (Luxembourg, Norway). Pre-period 2000-2012, post-period 2013-2020, with 2021-2024 reported apart because the UK left the EU ETS.
- **Estimators** (`methods.py`). Difference in differences: equal donor weights plus a level shift. Synthetic control: non-negative donor weights summing to one, fitted to the pre-period outcomes with a free intercept. Synthetic difference in differences (Arkhangelsky et al. 2021): unit weights with a ridge penalty and an intercept, time weights over the pre-period years, then a weighted difference in differences. All three are solved deterministically (SLSQP from uniform weights). Two-way fixed effects on the state panel with standard errors clustered by state, an event study with ends binned at -10 and +10, and randomization inference over random sets of states.
- **Inference and checks.** In-space placebos (each donor refitted as if treated), ranked by the post/pre RMSPE ratio and by the size of the effect. Leave-one-out over donors with weight, backdating, other pre-periods, other donor pools and, for the UK, Ember's lifecycle emissions as a second outcome.
- **Mechanisms.** RGGI-9 generation and retail sales through the same estimators, net imports as retail sales minus generation (losses ignored), and coal shares from EIA and Ember.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # estimators and readers on synthetic data
python fetch.py                             # download and verify the seven pinned files (39 MB)
python carbon_numbers.py > output.txt       # every number in the article, about 20 seconds
python figures.py                           # publication_figures/ (Medium) and figures/print/ (book)
```

Run with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, as the workflow does. Fitted quantities are rounded to three significant digits. `python fetch.py --upstream` also downloads each file from its provider and reports whether it has been revised since it was pinned. The workflow `.github/workflows/carbon-pricing-power-emissions.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Data

Pinned by URL, size and SHA-256 in [`../data_sources/carbon-pricing-power-emissions.json`](../data_sources/carbon-pricing-power-emissions.json) and read from the copies stored by the [data registry](https://github.com/DiogoRibeiro7/data), because the providers replace their files in place. Nothing is committed here.

- **EIA state electricity tables**: U.S. Energy Information Administration, emissions 1990-2024, net generation 1990-2025 and retail sales (Form EIA-861) 1990-2025, public domain (registry dataset `eia-state-electricity-data-2026-12-08`).
- **Final UK greenhouse gas emissions statistics 1990-2024**: Department for Energy Security and Net Zero, dataset of emissions by source, Open Government Licence v3.0 (registry dataset `desnz-final-uk-ghg-emissions-1990-2024-by-source`).
- **Eurostat env_air_gge**: CO2 from category 1.A.1.a, 1990-2024, Eurostat free re-use policy (registry dataset `eurostat-power-sector-co2-crf1a1a-2026-12-08`).
- **Ember yearly electricity data**: global release of 8 December 2026, CC BY 4.0 (registry dataset `ember-yearly-electricity-data-2026-12-08`).

## Files

- **`fetch.py`**: download, verification and the upstream comparison.
- **`data.py`**: the readers (EIA workbooks, DESNZ dataset, Eurostat JSON-stat, Ember CSV).
- **`methods.py`**: the three estimators, placebos, leave-one-out, two-way fixed effects, the event study and randomization inference.
- **`analysis.py`**: the designs, donor pools and periods shared by the numbers and the figures.
- **`carbon_numbers.py`**: every number in the article, in order.
- **`figures.py`**: five figures, each in a Medium version and a print version.
- **`tests/test_core.py`**: 12 checks: simplex weights and the profiled intercept, synthetic control, difference in differences and synthetic difference in differences recover a known effect, a large effect ranks first among placebos, two-way fixed effects recover a coefficient, event-time binning, the JSON-stat reader, the HS861 header reader and the formatting.

## Licence

Code: Apache-2.0. Data: U.S. EIA (public domain), DESNZ (Open Government Licence v3.0), Eurostat (free re-use with attribution), Ember (CC BY 4.0).
