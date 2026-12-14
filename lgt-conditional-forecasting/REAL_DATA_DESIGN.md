# Real-data validation of Part 5: frozen design

Written on 11 December 2026, before any forecaster was fitted to these data. Before writing it I looked only at the files' structure, sampling steps and missing values. This design extends the synthetic benchmark in `experiment.py` and leaves its results, `results.csv`, `output.txt` and figures unchanged.

## Question

Does the context-weighted Bures correction improve four-step bivariate probabilistic forecasts on real data, over the matched means-only flow and its local Gaussian source, and how does it compare with the recursive VAR, the conditional GMM and weighted resampling? In the synthetic nonlinear process conditional LGT improved on its local source in every seed, but local resampling was better in four of five. Real hourly load gives a test the synthetic processes did not: the same current load can come before a rising morning ramp or a falling evening one, so the conditional law of the next four hours is bimodal given the current state alone.

## Data

- Energy-Charts (Fraunhofer ISE) `Load`, hourly means of each UTC hour, 2016 to 2019, from the registry snapshot `energy-charts-public-power-fr-es-it-de-2016-2025-2026-12-07` at commit `b384a21fb006bf0233bb7923277679c6c095225f`, checked against SHA-256 pins in `../data_sources/energy-charts-lgt-real-data.json`. CC BY 4.0. An hour is missing if it has no reading or if its value is below a quarter of the country's median load over the four years.
- Two bivariate series, analysed separately: France with Germany, and Spain with Italy.
- Splits by time: training 1 January 2016 to 31 December 2018, validation 1 January to 31 March 2019, test 1 April to 31 December 2019. Each channel is standardised with its training mean and standard deviation.
- Origins: within each split, the series is cut into runs of consecutive hours with no missing hour; in each run, `origins` of `experiment.py` takes the current state every four hours and the next four hours as the eight-dimensional target. Origins never use hours from another split.

## Forecasters

The seven forecasters of `experiment.py`, unchanged in every hyperparameter and selection rule: unconditional Gaussian, VAR-residual, conditional GMM (1, 3 or 6 components), local resampling, local Gaussian, Mean-only and conditional LGT (96 particles, 24 landmarks, three bandwidths of four attempts, checkpoints 0, 4, 8 and 12). The locality k (12, 32 or 80) is chosen on validation by the local Gaussian and shared by the local methods; each flow chooses one checkpoint by mean validation energy. Models are frozen after validation and are not refitted during the test period. The oracle has no real-data counterpart and is dropped.

One reference forecaster is added and reported apart from the comparison: **hour-matched resampling**, which draws 96 training futures uniformly from training origins at the same UTC hour of day. It uses the clock, which the other seven do not see, and shows how much a two-dimensional context leaves out.

## Evaluation

The `evaluate` function of `experiment.py` at every test origin: fair energy score, fair CRPS, variogram score, 80% interval coverage and width, RMSE of the ensemble mean, and the joint Brier score for both channels above their training 80th percentiles at the fourth hour. Units of replication: the nine test months of each pair, reported as monthly means and as the mean over months, with monthly win counts against each comparator. Successive origins are dependent; no significance claims.

Any deviation from this design is recorded in the README with its reason before results are reported.
