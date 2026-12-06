# Predict, then optimise: a battery on the day-ahead market in Germany and ERCOT

Companion code for Part 6 of the energy-methods series: how much of a battery's day-ahead arbitrage profit a price forecast captures, whether the most accurate forecast is the one that earns the most, and what decision-focused training (the SPO+ loss of Elmachtoub and Grigas) adds. Two markets: the German-Luxembourg bidding zone (DE-LU) and the ERCOT hub average in Texas, with a test period from January 2024 to September 2025.

## What it finds

All numbers are from `output.txt`. Battery: 1 MW, 2 MWh, 85% round trip, at most one full cycle a day.

- **Perfect foresight earns 72,722 EUR per MW-year in Germany and 45,373 USD in ERCOT.** Germany's money comes every day (the best 5% of days carry 14.5% of it), ERCOT's on a few days (35.7%).
- **Every forecaster captures most of it.** From 85.1% (last week's prices) to 96.1% in Germany, from 83.3% to 95.1% in ERCOT.
- **The most accurate forecast is not the one that earns the most.** Boosting with fundamentals has the lowest mean absolute error in both markets (14.44 EUR/MWh, 9.87 USD/MWh) and captures 95.4% and 92.2%. The SPO+ correction of the ridge has a larger error than any other learned model (21.14 and 12.41) and captures the most, 96.1% and 95.1%.
- **Decision-focused training pays a little, and the interval excludes zero.** SPO+ minus the ridge it corrects: +0.46 points [+0.01, +0.93] and +0.78 [+0.36, +1.25] in Germany, +1.00 [+0.38, +1.74] and +1.95 [+0.82, +3.37] in ERCOT (2,000 resamples of calendar weeks).
- **The shape of the day is the whole game.** Given the cleared shape at their own daily level, the six forecasters checked capture 99.8% to 100%. Given the cleared level with their own shape, they change by at most 0.1 points in Germany and do no better in ERCOT (the ridge on set A falls from 92.4% to 88.9%).
- **Germany's operator forecasts are worth 3.27 points** [+2.06, +4.69] to the ridge. In ERCOT even a perfect weather forecast (ERA5 at delivery, an upper bound) adds 0.73 [−0.80, +2.18].
- **In ERCOT the ranking turned over.** In 2023, the year the settings were chosen on, yesterday's prices captured 91.4% and the ridge 80.7%, and 70.7% of the gap came on ten days from 10 August to 8 September, when the price peaked at 19:00 and the ridge, fitted on 2019 to 2022, expected 16:00. The hour of the highest average price was 16:00 in 2019, 2020 and 2022 and 19:00 from 2023. In the test period the ridge captured 92.4% and yesterday's prices 86.5%.

## Data

Sources are pinned by URL, size and SHA-256 in [`../data_sources/battery-predict-then-optimise.json`](../data_sources/battery-predict-then-optimise.json): 98 files, the same vintage as the merit-order study (Part 4), restricted to 2019 to September 2025. Nothing is committed here. `fetch.py build` downloads them (or copies them from the merit-order cache), checks every file and writes hourly tables to `derived/`.

- **Germany.** Energy-Charts API (Fraunhofer ISE): DE-LU day-ahead prices (Bundesnetzagentur | SMARD.de, CC BY 4.0) and the transmission operators' day-ahead forecasts of load, onshore wind, offshore wind and solar.
- **Texas.** ERCOT, Historical DAM Load Zone and Hub Prices (NP4-180-ER), hub average `HB_HUBAVG`.
- **Weather for Texas.** ERA5 (Hersbach et al. 2020, Copernicus Climate Change Service) through the Open-Meteo historical weather API (CC BY 4.0): wind at 100 m, irradiance and temperature at eight grid cells.

Days on which the clocks change are left out, so every day has 24 hours.

## Model

The battery's schedule for day *d* solves a linear programme: maximise Σₕ *p*ₕ (*dis*ₕ − *ch*ₕ) subject to the state of charge *s*ₕ = *s*ₕ₋₁ + *η ch*ₕ − *dis*ₕ / *η*, 0 ≤ *s*ₕ ≤ 2, 0 ≤ *ch*ₕ, *dis*ₕ ≤ 1, *s* empty at both ends of the day and Σₕ *dis*ₕ ≤ 2, with *η* = √0.85. The schedule is chosen with forecast prices and paid with the cleared prices.

Forecasters, refitted at the start of each quarter on all earlier days:

- rules: yesterday's prices, last week's prices, the 28-day mean of each hour;
- ridge per hour on asinh of the price scaled by the last known day's mean and standard deviation (after Lago, Marcjasz, De Schutter and Weron 2021), and histogram gradient boosting on the same target;
- SPO+: the ridge forecast plus a linear correction per hour, fitted with Adam on the SPO+ loss, whose subgradient is 2(*w*\*(*c*) − *w*\*(2*ĉ* − *c*)), on cross-fitted ridge forecasts.

Two information sets: A, prices and calendar only; B adds Germany's operator forecasts, or for Texas ERA5 weather at delivery (a perfect weather forecast, labelled as an upper bound). The ridge penalty and the boosting iterations are chosen on 2023 by mean absolute error, the SPO+ passes on 2023 by money, from models fitted on 2019 to 2022.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # the battery programme, SPO+, calendars and the evaluation
python fetch.py build                       # verify 98 files, write derived/
python battery_numbers.py > output.txt      # every number in the article, about 20 minutes; results/
python figures.py                           # publication_figures/ (Medium) and figures/print/ (book)
```

Run with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, as the workflow does. The workflow `.github/workflows/battery-predict-then-optimise.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Files

- **`fetch.py`**: download and verify, build the hourly tables for both markets.
- **`battery.py`**: the daily linear programme, many days at once with HiGHS.
- **`features.py`**: daily price matrices, the two information sets, holidays.
- **`forecasters.py`**: rules, ridge, boosting, SPO+, the 2023 tuning and the quarterly refits.
- **`evaluation.py`**: accuracy, capture, the weekly block bootstrap, concentration, level against shape.
- **`battery_numbers.py`**: every number in the article, in order.
- **`figures.py`**: seven figures, each in a Medium version and a print version.
- **`tests/test_core.py`**: 17 checks, including a hand-computed cycle, scale invariance of the schedule, the SPO+ subgradient at the truth and in a known direction, and the bootstrap of identical strategies.

## Licence

Code: Apache-2.0. Data: Energy-Charts / Bundesnetzagentur | SMARD.de (CC BY 4.0), ERCOT public reports (credit ERCOT), ERA5 through Open-Meteo (CC BY 4.0, credit Copernicus Climate Change Service and Open-Meteo).
