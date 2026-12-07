# Segmented and quantile regression of daily peak electricity demand on temperature

Companion code for Part 10 of the energy-methods series: where the daily peak load of nine electricity systems starts to rise as the weather gets colder or hotter, how fast it rises, and whether the upper tail of the peak rises faster than its middle. The systems are four European countries (France, Spain, Italy, Germany) and five US grids (ERCOT, PJM, CAISO, NYISO, ISO-NE), 2016 to 2025.

## What it finds

All numbers are from `output.txt`.

- **Two breakpoints, and America's are lower.** A segmented least-squares fit of the daily peak on the population-weighted daily mean temperature, with calendar controls, puts the heating breakpoint at 14.5 °C in France, 16.5 °C in Spain, 15.5 °C in Italy and 15.0 °C in Germany, against 12.5 °C in ERCOT, 11.0 °C in PJM, 14.0 °C in CAISO and 10.0 °C in NYISO and ISO-NE. The cooling breakpoints are 19.5 to 21.0 °C in Europe and 17.0 to 19.5 °C in the US.
- **Europe's peaks answer the cold, America's the heat.** The heating slope is 3.57% of the median daily peak per degree in France (1,958 MW per °C) and 0.59% to 1.79% elsewhere in Europe. The cooling slope is 5.29% to 6.57% per degree in the five US grids (5,569 MW per °C in PJM) and 0.41% to 2.37% in Europe.
- **The usual 18 °C base costs fit.** With both breakpoints fixed at 18 °C, the sum of squared errors is 1.86 times the fitted model's in PJM, 1.41 in ISO-NE, 1.28 in NYISO and 1.23 in France, and 1.01 to 1.03 in Germany, Italy and Spain.
- **The top of the summer peak climbs faster in southern Europe, slower in Texas.** At the least-squares breakpoints, the cooling slope of the 0.9 quantile is 1,458 MW per °C in Italy against 1,118 at the median, and 770 against 670 in Spain. In ERCOT it is 2,616 against 2,810. In PJM, NYISO and ISO-NE the slopes barely change across quantiles.
- **Hour by hour.** Relative to each hour's mean load, the heating slope is largest at night or early morning (France 4.50% per °C at 5:00) and the cooling slope in the late afternoon (CAISO 8.01% per °C at 16:00). On cold days the French peak comes most often at 19:00.
- **Five years later.** At the same breakpoints, the cooling slope rose between 2016-2020 and 2021-2025 in ERCOT (2,659 to 2,897 MW per °C), PJM and CAISO, and the heating slope in Germany (328 to 448), NYISO and ISO-NE, with 95% block-bootstrap intervals of the difference above zero.
- **Out of sample.** Fitted to 2016-2023, the model's 0.9 quantile covers 87.7% of the French days of 2024-2025 but 36.6% of ERCOT's, whose median daily peak rose 14.4% from 2023.

## Data

Sources are pinned by URL, size and SHA-256 in [`../data_sources/peak-demand-temperature.json`](../data_sources/peak-demand-temperature.json) and registered in the [data registry](https://github.com/DiogoRibeiro7/data). Nothing is committed here. The Energy-Charts and Open-Meteo files are read from the copies the registry stores (datasets `energy-charts-public-power-fr-es-it-de-2016-2025-2026-12-07` and `open-meteo-era5-city-cells-2016-2025-2026-12-07`), because both APIs must be called slowly. Each contract entry keeps the provider's request as `source_url`.

- **Energy-Charts** (Fraunhofer ISE): the `Load` series of France, Spain, Italy and Germany, one `/public_power` response a year, 2016-2025, CC BY 4.0. The German responses for 2016 to 2024 are those of `merit-order-effect`.
- **EIA-930** (U.S. Energy Information Administration): hourly demand of every balancing authority, twenty six-month files, reduced to ERCOT, PJM, CAISO, NYISO and ISO-NE. EIA's adjusted demand is used where it exists. Public domain.
- **ERA5** 2 m temperature (Copernicus Climate Change Service) at 30 grid cells, one per large city of each system, from the Open-Meteo historical weather API, CC BY 4.0. The three Texas cells and the cell north of Munich for 2016 to 2024 are the files of `merit-order-effect`.
- **GeoNames** `cities15000`, CC BY 4.0, read from the copy stored in the data registry (`geonames-cities15000-2026-12-07`), since GeoNames rebuilds the file every day. Each cell is weighted by the population of the places of 15,000 or more in its system's territory that are nearest to it, within 300 km, leaving out parts of cities already counted in the city (sections, the arrondissements of Paris and Marseille, the boroughs of New York City).

## Method

- **Days.** Hourly load and temperature in UTC, turned into local calendar days in each system's time zone. A day is kept if load and temperature cover at least 22 hours. One-hour spikes and dips (an hour more than 12% above or below both neighbours) and hours under a quarter of the median load are set to missing. ERCOT's four days of ordered load shedding in February 2021 are left out.
- **Segmented least squares** (`models.py`): the daily peak on two hinges of the daily mean temperature, degrees below the heating breakpoint and degrees above the cooling breakpoint, plus day of week, national holidays, the Christmas week, the spring 2020 lockdown, year effects and day length. The breakpoints are found by profiling the sum of squares on a 0.5 °C grid, with a Frisch-Waugh-Lovell shortcut. Newey-West standard errors and a moving-block bootstrap (28-day blocks, 199 replications) that re-estimates the breakpoints.
- **Quantile regression** at the least-squares breakpoints, solved exactly as a linear programme (HiGHS), quantiles 0.1 to 0.95, with block-bootstrap intervals at 0.5 and 0.9.
- **Hour by hour**: the same model for the load at each local hour, at the daily breakpoints.
- **Change and test**: the slopes fitted separately to 2016-2020 and 2021-2025, and a fit to 2016-2023 that predicts 2024-2025.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # the methods on simulated data
python fetch.py                             # verify the sources, reduce EIA-930 to derived/
python peak_numbers.py > output.txt         # every number in the article, results/
python figures.py                           # publication_figures/ (Medium) and figures/print/ (book)
```

Run with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, as the workflow does. The download takes a few minutes, most of it the EIA-930 files, and the workflow caches it. `python fetch.py --upstream` asks Energy-Charts and Open-Meteo again and lists any file that no longer matches its pin; it takes about two hours, because of the APIs' limits, and the workflow runs it only when started by hand with `upstream` ticked. The workflow `.github/workflows/peak-demand-temperature.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Files

- **`fetch.py`**: the sources, download and verification, the reduction of EIA-930.
- **`prep.py`**: hourly load, population weights, population-weighted temperature, local days, calendar.
- **`models.py`**: the segmented model, the breakpoint search, quantile regression as a linear programme, the block bootstrap and Newey-West covariance.
- **`peak_numbers.py`**: every number in the article, in order.
- **`figures.py`**: six figures, each in a Medium version and a print version.
- **`tests/test_core.py`**: 6 checks, including the recovery of known breakpoints and slopes, the least-squares minimum of the shortcut, a known shifted quantile slope, day length at 52° N, hourly means of quarter hours, and the population weights of a small territory.

## Licence

Code: Apache-2.0. Data: Energy-Charts (CC BY 4.0, energy-charts.info), U.S. EIA (public domain), ERA5 via Open-Meteo (CC BY 4.0; Hersbach et al. 2020), GeoNames (CC BY 4.0).
