# Major event days under extreme value theory: US outage records and European reliability statistics

Companion code for Part 9 of the energy-methods series: how heavy the tail of power outages is, and what the rules that remove the worst days from reliability statistics do with it. In the United States the rule is IEEE 1366's major event day: a day whose SAIDI (minutes of interruption per customer) exceeds exp(α + 2.5β), with α and β the mean and standard deviation of log daily SAIDI over the five previous years. It was calibrated to flag about 2.3 days a year if daily SAIDI were log-normal. In Europe each country removes "exceptional events" by its own definition.

## What it finds

All numbers are from `output.txt`.

- **Daily outage time is not log-normal in its tail.** Standardising log daily SAIDI within each of 51 states (EAGLE-I, 2021-2025), 2.19% of state-days lie above α + 2.5β, against 0.621% for a log-normal, 1.34% above 3β against 0.135%, and 0.41% above 4β against 0.003%.
- **Most states' tails are heavier than a log-normal's.** A generalised Pareto fit to daily SAIDI above each state's 95th percentile gives a shape ξ above 0 in all 51 (median 0.79), above 1, a tail without a finite mean, in 17. A log-normal also gives ξ > 0 at this threshold: 500 simulated log-normal samples per state, with the state's α and β, give a median ξ of 0.28, and the observed shape is above their 95th percentile in 38 of 51 states. At the 97.5th percentile the median ξ is 0.57 and the observed shape is beyond the log-normal's in 27 states.
- **The 2.5-beta rule flags far more days than it was designed to.** With α, β and the days from the same five years, the median state has 9.0 days a year above the threshold, not 2.3, and they carry 49.5% of the five years' outage minutes. Applied as utilities do, with each year's threshold from the five years before, the median state had 5 to 10 major event days a year in 2020-2025.
- **Utilities' own reports agree.** In the EIA-861 reports of utilities using IEEE 1366, customer-weighted SAIDI without major event days stays between 111 and 132 minutes from 2013 to 2025, while SAIDI with them runs from 210 to 666. Over the thirteen years 66.7% of the minutes fell on major event days, 80.2% in 2024.
- **Europe removes less.** In CEER's 6th report (2002-2014), countries' exceptional events remove a median 11.1% of a year's unplanned SAIDI (pooled 23.9%), and nothing at all in 28.0% of country-years. In the 7th report (2010-2018) the figures are 22.2% and 37.7%. Across US states the median is 45.7%.
- **Bad years are more frequent in US states.** A US state's yearly SAIDI is more than twice its median year in 12.2% of state-years and more than five times in 3.5%, against 5.2% and 1.1% of European country-years (6th report), while the generalised Pareto shapes of the two tails are similar (0.61 and 0.61).
- **National events follow a power law.** EAGLE-I holds 435 events with more than 100,000 customers out for three hours across 2015-2025. Above 500,000 customers the peaks have ξ = 0.51 (Hill tail index 1.45 to 1.75), and the fitted 10-year event peak is 5.77 million customers. Irma's sustained peak, 6.89 million in September 2017, is the largest.

## Data

Sources are pinned by URL, size and SHA-256 in [`../data_sources/outage-extreme-days.json`](../data_sources/outage-extreme-days.json) and registered as external records in the [data registry](https://github.com/DiogoRibeiro7/data). Nothing is committed here.

- **EAGLE-I** (Oak Ridge National Laboratory): customers out in every US county at the start of each 15-minute collection run, 2014-2025, figshare doi:10.6084/m9.figshare.24237376 (version 4), described in Brelsford et al. (2024), *Scientific Data* 11, 271, and the modelled customers per county (2022). `fetch.py` downloads the twelve yearly files (11.7 GB) one at a time, checks them, reduces them with DuckDB to hourly state totals and national 15-minute totals, and deletes them. Days run in each state's main local time zone. A county without a record counts as zero, which is how EAGLE-I marks both no outage and no data, and coverage grows from 2,152 counties in 2014 to about 3,050 from 2021, so the main window is 2021-2025.
- **Spikes.** The records hold some: on 8 January 2025 the national total jumps to 3,575,598 customers out at 21:00 UTC while only 257,494 were out for the whole three hours around it, and during Irma the total oscillates by millions. The national events use peaks sustained for three hours, a morphological opening of the series, and the daily results are repeated on the opened series.
- **EIA-861** (U.S. Energy Information Administration), 2013-2025: utility SAIDI with and without major event days under IEEE 1366, and customers. Public domain.
- **CEER benchmarking reports**: national unplanned SAIDI with all events and without exceptional events, from the 6th report (2016, 2002-2014, as published by NVE) and the 7th CEER-ECRB report (2022, 2010-2018), read from the tables' word positions with pdfplumber. The two releases are never mixed: values were revised between them, and some year conventions changed.

## Method

- **IEEE 1366** (`extremes.py`): α and β of log daily SAIDI without zero days, the threshold exp(α + 2.5β), applied within a window and year by year with five years of history.
- **Peaks over threshold**: generalised Pareto fits by maximum likelihood, with standard errors from the observed information, at three thresholds, compared with fits to simulated log-normal samples, return levels, and the Hill estimator.
- **Annual tails**: each unit's yearly SAIDI over its own median year, US states (customer-weighted EIA-861) against European countries.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # the tail methods on simulated data
python fetch.py                             # verify the sources, reduce EAGLE-I (11.7 GB) to derived/
python outage_numbers.py > output.txt       # every number in the article, results/
python figures.py                           # publication_figures/ (Medium) and figures/print/ (book)
```

Run with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, as the workflow does. The workflow `.github/workflows/outage-extreme-days.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Files

- **`fetch.py`**: download and verify, reduce EAGLE-I, the morphological opening.
- **`prep.py`**: daily state SAIDI in local time, national events, the EIA-861 reliability tables and the CEER tables.
- **`extremes.py`**: the IEEE 1366 threshold and major event days, generalised Pareto fits and return levels, the Hill estimator, mean excess.
- **`outage_numbers.py`**: every number in the article, in order.
- **`figures.py`**: seven figures, each in a Medium version and a print version.
- **`tests/test_core.py`**: 5 checks, including the threshold by hand with a zero day left out, the nominal 0.62% of days above 2.5β on simulated log-normal data, the recovery of a known generalised Pareto shape, return levels that invert the survival function, and the Hill estimator on Pareto data.

## Licence

Code: Apache-2.0. Data: EAGLE-I (Oak Ridge National Laboratory, cite Brelsford et al. 2024), U.S. EIA (public domain), CEER (cite the reports).
