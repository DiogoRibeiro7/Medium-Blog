# Capacity credit of wind and solar by Monte Carlo reliability: Great Britain and ERCOT

Companion code for Part 7 of the energy-methods series: how much firm capacity a gigawatt of wind or solar can replace, measured by its effective load-carrying capability (ELCC, Garver 1966), in Great Britain and in ERCOT, over the same forty weather years, 1980 to 2019. The conventional fleet is a set of identical units with a fixed chance of breakdown, sized so that each system without wind or solar meets Great Britain's standard of a loss-of-load expectation (LOLE) of 3 hours a year.

## What it finds

All numbers are from `output.txt`.

- **The first gigawatts are worth a quarter to a third of their capacity, except solar in Great Britain.** The ELCC of wind at 1% of peak demand is 28.4% in Great Britain and 25.8% in ERCOT. Solar's is 38.5% in ERCOT and 0.9% in Great Britain, whose shortfall risk falls on winter evenings (97.9% of the LOLE in December to February, 83.6% at 17:00 and 18:00 local time).
- **The value falls as the fleets grow, fastest for ERCOT solar.** At the size of today's fleets, the average ELCC is 11.7% for wind and 0.6% for solar in Great Britain (33 GW and 21 GW), 17.9% and 14.8% in ERCOT (fleets scaled to 45.2% and 46.6% of peak demand, ERCOT's shares in November 2026). The marginal ELCC of ERCOT solar falls from 38.5% for the first step to 5.2% for the step that reaches 40% of peak.
- **Together they are worth more than apart in ERCOT.** Today's wind and solar together carry 15.37 GW, 2.93 GW more than the two separately. Solar pushes the risk to the evening (19:00 takes 49.5% of it, winter 32.5%), where wind blows, so the next 1% of peak in wind is worth 20.8%, more than wind's average alone. In Great Britain the gain is 0.12 GW.
- **ERCOT's risk is a few bad years.** Without wind and solar, 2011 carries 61.1 of the 120 expected hours of shortfall in forty years, and the five worst years 81.0%, while 14 of the 40 years have less than 0.1 hours. Great Britain's five worst carry 51.6% and no year is under 0.1 hours.
- **One weather year is not enough.** With a single year, the ELCC of today's wind ranges from 4.7% to 18.9% in Great Britain and 9.5% to 24.6% in ERCOT. With 10 years drawn at random the 5th to 95th percentile range is 10.2% to 13.2% and 14.9% to 19.6%. ERCOT solar shows why short samples mislead: with three years the 5th percentile is 3.9%, and every draw in the lowest tenth includes the December freeze of 1983 or of 1989, whose risk falls on winter nights.
- **Capacity factor shortcuts miss.** The mean capacity factor of ERCOT solar is 20.6% and its capacity factor in the 100 highest-demand hours of each year 40.7%, against an ELCC of 38.5% for the first step and 3.4% for the next step after today's fleets.
- **Adding 2020 to 2024 changes ERCOT's answer.** With forty-five weather years, the ELCC of today's wind falls from 17.9% to 13.5%, and 2023 carries 58.3 hours of shortfall and 2011 39.7.

## Data

Sources are pinned by URL, size and SHA-256 in [`../data_sources/wind-solar-elcc.json`](../data_sources/wind-solar-elcc.json): 151 files. Nothing is committed here. `fetch.py build` downloads them, or reads them from the caches of the two earlier studies that pinned the same files, checks every file and writes hourly tables to `derived/`.

- **Great Britain.** Bloomfield, Brayshaw and Charlton-Perez (2020), ERA5 country aggregates, University of Reading, [doi:10.17864/1947.272](https://doi.org/10.17864/1947.272): the United Kingdom's modelled demand (with weekday and holiday effects, the `full_demand` table) and its wind and solar capacity factors with the fleets of 2017, hourly, UTC. The same archive as the wind-and-solar-droughts study (Part 1). The series covers the United Kingdom, Northern Ireland included.
- **ERCOT, wind and solar.** PNNL hourly profiles of every EIA-860 2020 plant, v1.2.0, [doi:10.5281/zenodo.16414713](https://doi.org/10.5281/zenodo.16414713), CC0 1.0 (Campbell, Bracken, Underwood and Voisin 2024): the plants of the ERCO balancing authority, weighted by capacity, bias-corrected solar files. The same archive as Part 1.
- **ERCOT, demand.** ERCOT hourly native load 2015 to 2025 (the files of the merit-order study, Part 4), and ERA5 2 m temperature at three grid cells (Dallas-Fort Worth, Houston, San Antonio) through the Open-Meteo historical weather API (CC BY 4.0), 2015 to 2025 from Part 4 and 1980 to 2014 new to this study.

## Model

- **Demand for ERCOT** (`demand.py`). Hourly native load in GW regressed on the hour of the day by kind of day, the month, a flat level per year and piecewise-linear terms of the three-cell mean temperature (heating below 15, 10, 5, 0 and −5 °C, cooling above 18, 24, 28 and 32 °C, the moderate terms by four-hour block, the extreme ones for the whole day) and of the daily mean of today and yesterday. The days of load shed in February 2021 are left out. Predictions use the 2024 level. In leave-one-year-out tests the mean absolute percentage error is 3.0% and the annual peak is missed by at most 1.5 GW in 2022 to 2025. A multiplicative version, on log demand with a percentage level per year, overstates the peaks of 2023 to 2025 by 4.02 to 7.83 GW in the same test, because recent growth has come from loads that run around the clock. The shed days of February 2021, which the fit never saw, are predicted at 82.17 GW at the 2021 level, against ERCOT's estimate of 76.8 GW.
- **Reliability** (`reliability.py`). Units of 0.5 GW, available 92% and independent, so the available count is binomial, and a firm remainder between 0 and one unit makes the LOLE exactly 3 hours a year. LOLE and expected unserved energy are sums over hours of the probability and the expected size of a shortfall of net demand (demand minus wind and solar).
- **ELCC.** The constant demand that can be added with the resource in place before the LOLE is back at 3 hours, found by bisection. The average ELCC divides it by all the installed capacity, the marginal ELCC is the same for one step on a system already re-sized to the standard.
- **Weather years.** The ELCC with the standard met in each year alone, a bootstrap of whole years (1,000 resamples) for the forty-year value, and 500 draws without replacement of 1, 3, 5, 10 and 20 years, using LOLE curves tabulated by year.
- **Sequential Monte Carlo.** Each unit fails and is repaired at random (mean repair 50 hours, mean time to failure set for 92% availability), 50 passes over the forty years, for the number and length of shortfall events.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # the reliability model and the demand regression on fixed inputs
python fetch.py build                       # verify 151 files (3.7 GB), write derived/
python elcc_numbers.py > output.txt         # every number in the article, about 2 minutes, results/
python figures.py                           # publication_figures/ (Medium) and figures/print/ (book)
```

Run with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, as the workflow does. The workflow `.github/workflows/wind-solar-elcc.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Files

- **`fetch.py`**: download and verify, build the hourly tables for both systems.
- **`demand.py`**: the ERCOT demand regression, its calendar and the leave-one-year-out check.
- **`markets.py`**: the two systems on a common footing, weather years 1980 to 2019 (ERCOT also to 2024).
- **`reliability.py`**: the capacity outage probability table, LOLE, expected unserved energy, fleet sizing, ELCC, the per-year curves and the sequential simulation.
- **`elcc_numbers.py`**: every number in the article, in order.
- **`figures.py`**: six figures, each in a Medium version and a print version.
- **`tests/test_core.py`**: 13 checks, including the loss-of-load probability of one unit by hand, expected unserved energy against enumeration of every outage state, a firm resource worth exactly its size, a falling ELCC per gigawatt as a variable resource grows, the per-year curves against the direct solution, the sequential simulation against the probabilities, and the recovery of a known temperature response and a known percentage level by the two versions of the demand regression.

## Licence

Code: Apache-2.0. Data: University of Reading (cite Bloomfield, Brayshaw and Charlton-Perez 2020), PNNL (CC0 1.0), ERCOT public reports (credit ERCOT), ERA5 through Open-Meteo (CC BY 4.0, credit Copernicus Climate Change Service and Open-Meteo).
