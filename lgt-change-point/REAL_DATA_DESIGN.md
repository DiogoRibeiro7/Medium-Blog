# Real-data validation of Part 3: frozen design

Written on 11 December 2026, before any detector was applied to these data. Before writing it I looked only at the files' structure: the number of readings per run, the positions of the labelled change points, the operating points and the sensor ranges. This design extends the synthetic benchmark in `experiment.py` and leaves its results, `results.csv`, `output.txt` and figures unchanged.

## Question

The synthetic benchmark calibrated every detector on 600 null streams drawn from a known model. On a real machine the null law is unknown, so the question is whether thresholds calibrated on one clean recording keep their false-alarm rate on other recordings, and how the six detectors rank on labelled real changes. In the synthetic benchmark the lifted Bures–Wasserstein statistic beat its matched Nyström MMD on variance and correlation changes, while the Gaussian GLR was stronger still and CUSUM was best for mean shifts.

## Data

- Skoltech Anomaly Benchmark (SKAB) v0.9, Katser and Kozitsin (2020), doi:10.34740/KAGGLE/DSV/1693952, read from `waico/SKAB` at commit `b2c0d46c2971dcbfe71e26087b6d231998bb91c2` and checked against the SHA-256 of each of the 35 files in `../data_sources/skab-lgt-change-point.json`. GPL-3.0.
- Channels: `Accelerometer1RMS` and `Accelerometer2RMS`, the two vibration sensors, chosen because the detectors of Part 3 are bivariate and vibration is the usual pair watched on a pump. The other six sensors are not used. Readings are taken in file order; gaps in the timestamps are ignored, as in `pca-monitoring-pumps`.
- Each stream has 216 readings: 96 reference and 120 monitoring, as in the synthetic design. Every stream is standardised channel by channel with the mean and standard deviation of its own 96 reference readings (floor 1e-8), so the detectors see standardised values, as the synthetic streams were.

## Design, calibration and test streams

- **Design** (bandwidth and Nyström landmarks): lag pairs from readings 0 to 2,159 of the anomaly-free run, cut into ten consecutive 216-reading windows and standardised as above. The bandwidth is the median distance among 512 sampled lag pairs; 20 landmarks are sampled from the same pool; Gram stabiliser 1e-8. Seed `SeedSequence(20261211)`.
- **Calibration**: windows of 216 readings from reading 2,160 of the anomaly-free run onwards, starting every 24 readings. Each window's maximum statistic over the 25 scan times is computed, and the threshold is the order statistic of rank ceil((n+1)·0.95), strict exceedance. The windows overlap, so the finite-sample guarantee of the synthetic design does not hold here; the held-out rates below measure whether the threshold works.
- **Held-out null streams**: in each of the 34 runs with a labelled anomaly, non-overlapping 216-reading windows starting at reading 0 that end at or before c − 144, where c is the run's first labelled change point. They do not overlap the run's change stream. Reported overall and by recording day (8 February, 1 March and 9 March 2020, which are also the three flow levels).
- **Change streams**: for each run with c ≥ 144, the readings from c − 144 to c + 71. The change occurs after monitoring reading 48, as in the synthetic design. Run `other/2` (c = 104) is excluded by this rule.

## Detectors and evaluation

The six detectors of `experiment.py` with unchanged parameters: lifted BW (rank 20, covariance ridge 0.005), Nyström MMD, full MMD, energy, Gaussian GLR (ridge 0.05) and two-sided CUSUM (k = 0.5), window 24 lag pairs, scans every 4 readings. Reported: held-out probability of any false alarm with Wilson intervals; for change streams, early alarms (at or before monitoring reading 48), detection conditional on no early alarm, restricted delay and conditional median delay, overall and by fault family (`valve1`, `valve2`, `other`). The counts are small, about 36 held-out null streams and 33 change streams, and the intervals are reported with every rate.

Any deviation from this design is recorded in the README with its reason before results are reported.
