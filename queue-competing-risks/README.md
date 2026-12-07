# Competing risks from application to operation: US interconnection queues and the British planning pipeline

Companion code for Part 8 of the energy-methods series: what share of the power projects that ask to be built are built, how long it takes, and what happens to the rest, estimated as competing risks. Every project that enters ends in one of several ways, or is still waiting when the data end, so the share that reaches operation by year *t* is a cumulative incidence function, estimated by Aalen-Johansen, not one minus a Kaplan-Meier curve.

The two sides are measured at different gates, and the comparison is only as good as that is kept in mind. In the United States the clock starts at the interconnection request, the grid gate, and the projects leave by withdrawal. In Great Britain the clock starts at the planning application, the planning gate, and the projects leave by refusal, withdrawal, a permission that lapses or a revised application. Britain's grid queue, the TEC register, keeps no history, so it appears only as a snapshot of what waits today.

## What it finds

All numbers are from `output.txt`.

- **One US request in six is built within ten years, against more than two British applications in five.** Of the 15,343 requests to CAISO, MISO and PJM entered from 2000, 9.9% are operational five years after the request and 17.0% after ten (95% bootstrap interval 16.3% to 17.8%), while 68.3% and 76.8% have been withdrawn. Of the 8,309 British applications of 1 MW or more, 29.9% are operational after five years and 44.0% after ten (42.6% to 45.5%). After ten years 14.0% have been refused, 6.3% withdrawn, 13.3% have lapsed, 9.7% were replaced by a revised application, and 12.7% still wait.
- **The naive estimate turns a minority into a majority.** One minus Kaplan-Meier, with every other outcome treated as censoring, gives 57.0% operational after ten years in the US and 66.6% in Great Britain, against 17.0% and 44.0%. The gap is widest where most projects leave by another route.
- **By capacity the picture is slower.** Weighted by MW, 4.8% of the US capacity is operational after five years and 12.5% after ten; in Great Britain 11.0% and 40.4%, because large projects, offshore wind above all, take longer.
- **The built ones are quick; the rest leave early.** US requests that reach operation take a median of 3.43 years, those withdrawn leave after 1.63. British projects that are built take 2.05 years from application, 0.41 to permission and 1.46 from permission to operation, and refusals come after a median of 1.13 years.
- **The cohorts since 2018 are the slowest on both sides.** In the US the share operational five years after entry is 34.7% for requests of 2000 to 2004, 14.8% for 2010 to 2014 and 4.4% for 2018 to 2020. In Great Britain it is 48.1% for 2010 to 2014, 34.7% for 2015 to 2017 and 16.9% for 2018 to 2020.
- **Technology matters differently at the two gates.** In cause-specific Cox models for entries of 2000 to 2020, a US gas request reaches operation at 3.10 times the rate of a solar one, a battery at 0.57. In Great Britain onshore wind reaches operation at 0.21 times the rate of solar and is refused at 2.32 times the rate. A doubling of size lowers the rate of operation by about a sixth in both (hazard ratio 0.84 in the US, 0.83 in Great Britain).
- **Period, not technology, explains Britain's slow batteries.** Of British battery applications of 2000 to 2020, 23.9% were operational within five years. Holding period, place and size as observed, a logistic model puts the share at 54.5% had every application been a battery, close to solar's 58.0%.
- **Other US regions, from statuses alone.** For requests of 2000 to 2015, whose outcomes are nearly all known, the share operational by the end of 2025 is 32.8% in ERCOT, 35.0% in ISO-NE, 28.7% in PJM, 25.4% in MISO and 14.4% in CAISO and the Southeast.
- **What waits today.** At the end of 2025, 8,983 US requests for 1,980 GW were still in the queues, 74.4% of them entered in 2021 or later. In Great Britain 3,215 projects of 1 MW or more (271.6 GW) wait in the planning pipeline, 2,077 of them with permission and not yet built. The TEC register of 4 December 2026 holds 591.4 GW contracted to connect against 81.8 GW connected, 81.2% of it from 2030 or later.

## Data

Sources are pinned by URL, size and SHA-256 in [`../data_sources/queue-competing-risks.json`](../data_sources/queue-competing-risks.json), and registered as external records in the [data registry](https://github.com/DiogoRibeiro7/data). Nothing is committed here. `fetch.py` downloads the three files to `.cache/` and checks every one.

- **United States.** Lawrence Berkeley National Laboratory and GridTracker, *Queued Up: 2026 Edition* data file through 2025 (Rand et al. 2026), CC BY 4.0. Sheet `03. Complete Queue Data`, 38,201 requests. Operational and withdrawal dates are complete only for CAISO, MISO and PJM, so the timed analysis uses those three; the other regions enter only through the statuses of requests old enough to be resolved. Suspended requests count as waiting. Interconnection agreement dates are missing for most built projects, so the study does not split the queue into stages.
- **Great Britain.** Department for Energy Security and Net Zero, Renewable Energy Planning Database, Q3 2026 (October 2026), Open Government Licence v3.0. Projects in England, Scotland and Wales with an application date, of 1 MW or more (the threshold until 2020, 150 kW since). Northern Ireland, in the database but outside the British system, is left out. Outcomes: operational (decommissioned included), refused (including on appeal or by the Secretary of State), withdrawn, lapsed (permission expired, dated by the scheduled expiry, or abandoned, dated by the record's last update) and revised (dated by the last update). Application submitted, appeal lodged, awaiting construction and under construction are still waiting at the end of October 2026.
- **TEC register.** National Energy System Operator, Transmission Entry Capacity register of 4 December 2026, NESO Open Data Licence (Supported by National Energy SO Open Data). NESO replaces the file twice a week, so this copy is read from the data registry, which stores it as `neso-tec-register-2026-12-04`.

## Model

- **Cumulative incidence** (`competing.py`). The Aalen-Johansen estimator on the time from request or application to the first outcome, with events at the same time handled together, optional weights (MW), and the survivor function of still waiting. Ninety-five percent intervals of the share operational come from 500 bootstrap resamples of projects.
- **The naive estimate.** One minus Kaplan-Meier for operation, the other outcomes treated as censoring, for comparison.
- **Cohorts.** Curves by period of entry, reported at a horizon only when at least half the period's projects could be followed that long.
- **Cause-specific Cox models.** One model per outcome, the others treated as censoring, on technology, period of entry, region or nation and log capacity, Breslow ties, fitted by Newton-Raphson. Entries of 2000 to 2020.
- **Logistic regression.** Operational within five years, for the same entries, every one followed at least five years, with the same covariates. A technology with no successes is folded into Other (US offshore wind). Standardised shares average the model's predictions with every entry given one technology and the other covariates as observed.
- **Sensitivity.** British permissions past their expiry date counted as lapsed, outcomes with approximate dates treated as still waiting, and the 150 kW threshold for applications from 2021.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # the estimators on fixed inputs
python fetch.py                             # verify the three files (21 MB) in .cache/
python queue_numbers.py > output.txt        # every number in the article, about 10 seconds, results/
python figures.py                           # publication_figures/ (Medium) and figures/print/ (book)
```

Run with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, as the workflow does. The workflow `.github/workflows/queue-competing-risks.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Files

- **`fetch.py`**: download and verify the pinned files.
- **`prep.py`**: one row per project, with its entry date, outcome, time to outcome, technology, place and capacity, for each source, and the TEC register.
- **`competing.py`**: Aalen-Johansen, Kaplan-Meier, the naive estimate, the Cox model and the logistic regression.
- **`queue_numbers.py`**: every number in the article, in order.
- **`figures.py`**: five figures, each in a Medium version and a print version.
- **`tests/test_core.py`**: 7 checks, including a small example worked by hand, curves and survival that add to one, a single outcome where Aalen-Johansen equals one minus Kaplan-Meier, a naive estimate above the cumulative incidence when another outcome competes, integer weights equal to repeated rows, and the recovery of known coefficients by the Cox model and the logistic regression.

## Licence

Code: Apache-2.0. Data: Lawrence Berkeley National Laboratory and GridTracker (CC BY 4.0, cite Rand et al. 2026), DESNZ (Open Government Licence v3.0), NESO (NESO Open Data Licence).
