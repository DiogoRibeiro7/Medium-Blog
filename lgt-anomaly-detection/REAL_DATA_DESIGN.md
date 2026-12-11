# Real-data validation of Part 9: frozen design

Written on 11 December 2026, before any detector was fitted to these data. Before writing it I looked only at the files' structure: the readings per run, the labelled anomaly positions, the operating points and the sensor ranges. This design extends the synthetic benchmark in `experiment.py` and leaves its results, `results.csv`, `output.txt` and figures unchanged.

## Question

Does the covariance term of the lifted Gaussian distance improve block anomaly detection on labelled real faults, beyond the matched Nyström MMD, and how does it compare with the point detectors of Part 9 at a calibrated 5% block false-positive rate? In the synthetic benchmark the covariance term helped on context and cross-dependence alternatives for the nonlinear process and failed on others, where a Gaussian contrast or point detectors were better.

## Data and representation

- SKAB v0.9 (Katser and Kozitsin 2020, doi:10.34740/KAGGLE/DSV/1693952), `waico/SKAB` at commit `b2c0d46c2971dcbfe71e26087b6d231998bb91c2`, each file checked against its SHA-256 in `../data_sources/skab-lgt-anomaly-detection.json`. GPL-3.0.
- Three channels, in the context/response layout of Part 9: context `Volume Flow RateRMS` (the operating variable), responses `Accelerometer1RMS` and `Accelerometer2RMS`. Current and previous readings form the six-dimensional lag vectors of `experiment.py`.
- The three recording days run at three flow levels, so each run is standardised channel by channel with the mean and standard deviation of its own first 400 readings, the training window of the SKAB benchmark protocol. Run `other/2`, whose first labelled anomaly is at reading 104, is excluded. The anomaly-free run is cut into eight consecutive pseudo-runs of 1,175 readings, each standardised on its own first 400 readings.
- Blocks: consecutive, non-overlapping 16-reading blocks from reading 400 onwards. A block is normal if all 16 labels are 0, anomalous if all 16 are 1; blocks that straddle a label change are excluded.

## Cross-fitting and replications

The 41 runs (33 labelled runs and 8 anomaly-free pseudo-runs) are shuffled with `numpy.random.default_rng(s)` for split seeds s in (11, 23, 37, 51, 79) and dealt into three folds. For test fold f, the detectors are fitted on the normal blocks of fold f+1 (mod 3) and calibrated on the normal blocks of fold f+2 (mod 3); every block of fold f is then scored. Each run is tested once per seed. Detector seeds equal the split seed. The five seeds reshuffle the same runs, so they are repeated partitions, not independent replications.

## Detectors and evaluation

The 11 detectors of `experiment.py`, with `Detector.fit` and `Detector.scores` unchanged: lifted BW, Nyström MMD, Gaussian contrast, and robust Mahalanobis, isolation forest, LOF and one-class SVM, each aggregated by block maximum and block mean. Threshold: rank ceil((n+1)·0.95) of the calibration scores, strict exceedance.

By fault family (`valve1`, `valve2`, `other`) and seed: false-positive and true-positive counts pooled over the three folds (normal test blocks are shared across families), Wilson intervals, ROC AUC and average precision reweighted to 5% prevalence averaged over folds, plug-in precision and the illustrative cost 0.95 FPR + 10·0.05·(1 − TPR) of the synthetic benchmark. No anomaly label is used to fit, calibrate or tune anything.

Any deviation from this design is recorded in the README with its reason before results are reported.
