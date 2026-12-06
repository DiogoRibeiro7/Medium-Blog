# The merit-order effect of wind and solar in Germany and ERCOT: instrumental variables with weather

Companion code for Part 4 of the energy-methods series: how much one more gigawatt of wind or solar output lowers the day-ahead electricity price, estimated hour by hour in Germany and in ERCOT (Texas) from 1 January 2015 to 30 September 2025, by ordinary least squares and by two-stage least squares with ERA5 weather as the instrument.

## What it finds

All numbers are from `output.txt`. Effects are per GW of hourly output, in euros per MWh for Germany and dollars per MWh at ERCOT's hub average, with standard errors clustered by week.

- **Instrumenting moves the answer by a few percent.** Pooled over the window (instruments and controls interacted with year), one more GW of wind lowers the German price by 2.27 (OLS) or 2.37 (2SLS), and the ERCOT price by 2.15 (OLS) or 2.07 (2SLS). Year by year the German 2SLS effect is 2% to 10% larger than OLS, and in ERCOT the two are within each other's intervals. The weather instruments are strong: Sanderson-Windmeijer first-stage F of 883 (wind) and 253 (solar) in Germany, 679 and 824 in ERCOT.
- **The endogeneity is real but rare.** In the 815 German hours below -10 EUR/MWh, wind output is 3.33 GW below the mean of hours of the same year with the same weather (1.45 GW against hours of the same month): output held back when the price is negative. Only 2.7% of German hours have a negative price, and the ERCOT hub average almost never does.
- **The auction sees forecasts, and they are good.** German day-ahead wind forecasts correlate 0.985 with realised output. OLS on the forecast gives 2.37, the same as 2SLS on realised output.
- **In euros the German effect follows fuel prices, in percent it does not.** The German 2SLS effect is about 1 EUR/MWh per GW from 2015 to 2020, 2.80 in 2021, 7.08 in 2022 and 2.68 to 2.95 from 2023 to 2025, but every year it is between 2.9% and 3.8% of that year's mean price (3.26% pooled). ERCOT's relative effect rises from 1.7% in 2015 to 8.0% in 2024.
- **Texas is convex, Germany is flat.** Over 2023 to September 2025, one more GW of wind lowers the ERCOT price by 1.27 to 2.04 in the four lower fifths of hours ranked by load, and by 10.22 (2.66) in the highest fifth. In Germany the effect is 2.61 to 3.03 in every fifth.
- **Germany exports part of its wind.** Each extra GW of German wind lowers net imports by 0.36 GW (solar: 0.49 GW). Holding Danish and Dutch wind fixed lowers the German wind effect from 2.37 to 2.21.
- **Where the wind is.** In ERCOT the effect is 2.79 at the West hub and 1.72 at the Houston hub.
- **The instrument checks.** Each ERA5 grid cell used alone as the wind instrument gives 2.28 to 2.40 in Germany and 1.89 to 2.40 in ERCOT. Hansen's J rejects the overidentifying restrictions all the same (323 on 31 df in Germany, 82 on 20 in ERCOT). Weather one week later, a placebo, moves the price by about a fifteenth (German wind) to a sixth (German solar) of the effect of this hour's weather, in the opposite direction for wind. Controlling for temperature instead of load gives 2.26 (Germany) and 2.02 (ERCOT).

## Data

Sources are pinned by URL, size and SHA-256 in [`../data_sources/merit-order-effect.json`](../data_sources/merit-order-effect.json). Nothing is committed here. `fetch.py build` downloads everything, checks every file and writes hourly tables to `derived/`.

- **Germany.** Energy-Charts API of Fraunhofer ISE (CC BY 4.0): day-ahead prices of the German bidding zone (DE-AT-LU to 30 September 2018, DE-LU after; prices from Bundesnetzagentur | SMARD.de), public net generation by source and load every 15 minutes, and the transmission operators' day-ahead forecasts of wind, solar and load.
- **Texas.** ERCOT public reports: day-ahead settlement point prices at the hubs (NP4-180-ER, one file a year), the Fuel Mix Report (generation by fuel every 15 minutes) and hourly native load.
- **Weather.** ERA5 (Hersbach et al. 2020, Copernicus Climate Change Service) through the Open-Meteo historical weather API (CC BY 4.0): hourly wind at 100 m, irradiance and 2 m temperature at 18 grid cells chosen before any estimation (`fetch.SITES`): five onshore wind cells, one offshore cell and two solar cells in Germany, one cell each in Denmark and the Netherlands, five wind cells and three solar or load cells in Texas.

The window ends on 30 September 2025 because the German day-ahead auction moved from hourly to quarter-hour products on 1 October 2025. ERCOT's emergency of 10 to 20 February 2021, when prices were held at the cap by regulatory order while load was shed, is set aside and kept in one check. ERCOT's daylight-saving transition days are dropped.

ERCOT replaces its fuel-mix archive each year with one more year in it, so for that archive the files inside are pinned rather than the archive.

## Model

For each hour *t*, price *p*ₜ, wind output *W*ₜ and solar output *S*ₜ (GW):

*p*ₜ = *β* *W*ₜ + *γ* *S*ₜ + *f*(load or temperature) + week + hour×month + hour×day type + *u*ₜ

The instruments are a wind index (a generic power curve applied to ERA5 wind at 100 m, averaged over the wind cells; in Germany onshore and offshore separately) and mean irradiance over the solar cells, each interacted with the year because the fleets grow. Load enters as a quadratic by year, temperature as a piecewise-linear function by year. Day types are working days, Saturdays, and Sundays with public holidays.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # the estimators against linearmodels and simulated data
python fetch.py build                       # download and verify 289 files; Open-Meteo paces the weather
python merit_numbers.py > output.txt        # every number in the article; tables in results/
python figures.py                           # publication_figures/ (Medium) and figures/print/ (book)
```

Run with `OPENBLAS_NUM_THREADS=1`, as the workflow does, so floating-point sums run in a fixed order. The workflow `.github/workflows/merit-order-effect.yml` runs all of this from a clean checkout and fails if `output.txt` changes. The weather requests take about an hour and a quarter at the pace the free Open-Meteo API allows; the workflow caches them.

## Files

- **`fetch.py`**: download and verify, read the Energy-Charts responses, the ERCOT price, load and fuel-mix workbooks (two layouts) and the Open-Meteo files into hourly tables.
- **`panels.py`**: the hourly panels: GW, weather instruments, calendar (holidays, day types, weeks in local time) and the February 2021 window.
- **`iv_core.py`**: fixed effects by sparse normal equations, OLS and two-stage least squares with clustered standard errors, first-stage F and Sanderson-Windmeijer F, Hansen's J, and the power curve.
- **`merit_numbers.py`**: every number in the article, in order.
- **`figures.py`**: six figures, each in a Medium version and a print version.
- **`tests/test_core.py`**: 7 checks, including that the estimators match linearmodels to rounding, that Hansen's J flags an invalid instrument, and that 2SLS recovers a known effect that OLS misses when cheap hours lose output.

## Licence

Code: Apache-2.0. Data: Energy-Charts and Open-Meteo data are CC BY 4.0 (cite Fraunhofer ISE Energy-Charts, Bundesnetzagentur | SMARD.de, and Open-Meteo with ERA5). ERCOT public reports are published for public use; cite ERCOT.
