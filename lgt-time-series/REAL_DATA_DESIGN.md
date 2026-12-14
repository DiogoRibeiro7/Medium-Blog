# Real-data validation of Part 2: frozen design

Written on 11 December 2026, before any generator was fitted to these data. Before writing it I looked only at the files' structure, sampling steps and missing values. This design extends the synthetic benchmark in `experiment.py` and leaves its results, `results.csv`, `output.txt` and figures unchanged.

## Question

Do the Part 2 findings hold on real bivariate trajectories? In the synthetic benchmark the fitted VAR beat both LGT variants on the linear process, the block bootstrap captured persistence best on the switching process, and the temporal/spectral kernel did not consistently beat the level-only kernel. The real paths here have a strong daily cycle, a weekday/weekend mixture and cross-country dependence, which none of the synthetic processes had.

## Data

- Energy-Charts (Fraunhofer ISE) `Load`, France and Germany, 1 January 2016 to 31 December 2019 (UTC), from the data registry's canonical snapshot `energy-charts-public-power-fr-es-it-de-2016-2025-2026-12-07`, read at registry commit `b384a21fb006bf0233bb7923277679c6c095225f` and checked file by file against SHA-256 pins in `../data_sources/energy-charts-lgt-real-data.json`. CC BY 4.0.
- Hourly value: mean of the readings in each UTC hour (Germany is 15-minute, France hourly). An hour is missing if it has no reading, or if its value is below a quarter of the country's median load over the four years (the data-error floor used in `peak-demand-temperature`).
- A path is one UTC day: 24 hourly values for each country, channel 1 France and channel 2 Germany. Days with a missing hour in either country are dropped. The years stop before 2020 so that the COVID-19 lockdowns are not part of the population.

## Splits and replications

Whole ISO weeks (Monday to Sunday, UTC) are assigned at random to training, validation, test and reference with probabilities 0.4, 0.2, 0.2 and 0.2, using `numpy.random.default_rng(SeedSequence([20261211, s]))` for split seeds s in (11, 23, 37, 51, 79). Whole weeks keep adjacent, strongly dependent days in the same split. The five splits reuse the same four years, so they are repeated partitions, not independent replications. Standardisation uses pooled training channel means and standard deviations only.

## Generators

Unchanged functions from `experiment.py`, with the synthetic DGPs replaced by the real paths:

- Gaussian, VAR-residual, Block bootstrap (block length 4, 8 or 12 chosen by validation energy), LGT-level and LGT-temporal, with every hyperparameter, landmark rule, copy-eligibility screen and validation criterion of the synthetic benchmark.
- The fitting and probe clouds keep 240 Gaussian particles each, as in the synthetic benchmark. Every generator releases as many paths as the test split holds.
- **Reference** replaces the oracle: the held-out reference days, never used to fit or select. It is the finite-sample floor from the same population, not a fitted competitor.

## Evaluation

The `evaluate` function of `experiment.py`, unchanged: energy, ACF, cross-correlation, spectrum, coherence, occupancy, dwell and the close-copy diagnostic, all on the test days. The occupancy and dwell threshold is the training mean of French load (standardised value 0). Reported per split seed and as means over the five seeds, with the selected block length and LGT checkpoints.

Two diagnostics are added because real days mix weekdays and weekends: the mean standardised daily profile of each generator against the test profile, and the weekend share, the fraction of generated paths whose nearest training day (Euclidean, standardised) is a Saturday or Sunday, against the same share computed for the test days. Neither enters model selection.

## What would count

The real-data section reports whether each synthetic finding replicates, reverses or cannot be judged. No significance claims: five repeated partitions of one dataset. Any deviation from this design is recorded in the README with its reason before results are reported.
