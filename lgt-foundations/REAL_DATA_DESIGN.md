# Real-data validation of Part 1: frozen design

Written on 14 December 2026, before any generator was fitted to these data. Before writing it I looked only at the files' structure (columns, row counts and value formats). This design extends the synthetic experiment in `experiment.py` and leaves its results, `output.txt` and figures unchanged.

## Question

Does the Bures covariance correction improve the matched means-only kernel flow on two real two-dimensional distributions with non-Gaussian structure, and how do both flows compare with a Gaussian mixture and a kernel density estimate? The synthetic experiment found LGT better than the means-only flow in all three seeds and noted that a Gaussian mixture, which it did not run, was the natural strong baseline. This design adds that baseline.

## Data

Two datasets from the R `datasets` package, read as the Rdatasets CSV conversions at commit `1dcc2bf5f955cc1224a3e1307256e1fe86b68dae` and checked against the SHA-256 pins in `../data_sources/rdatasets-lgt-foundations.json`:

- `faithful`: 272 eruptions of the Old Faithful geyser, eruption duration and waiting time to the next eruption (minutes). Two clusters.
- `quakes`: 1,000 seismic events near Fiji since 1964, latitude and longitude. Two curved bands.

Each dataset is analysed separately, in two dimensions. Rows are used as given, including repeated values.

## Splits

For seeds 11, 23, 37, 51 and 79, rows are permuted with `numpy.random.default_rng(numpy.random.SeedSequence([20261214, dataset index, seed]))` and cut into training 40%, validation 20%, test 20% and a held-out reference 20% (faithful 108/54/54/56, quakes 400/200/200/200; the remainder of the rounding goes to the reference). Coordinates are standardised with the training mean and population standard deviation. The five seeds are repeated partitions of one sample, not independent replications.

## Generators

- **Gaussian:** moment-matched to the standardised training rows; also the source of both flows.
- **Mean-only flow** and **LGT:** the `fit` procedure of `experiment.py` with every setting unchanged: 48 landmarks per step, six bandwidth stages from 2.0 to 0.35 with six attempts each, ridge 1e-4, backtracking by halving up to 12 times, and checkpoint selection by validation energy among checkpoints that pass the copy screen. Source, fitting and release clouds are 600 independent draws from the fitted Gaussian, as in the synthetic experiment. **Correction:** in `experiment.py` the zero-step checkpoint is never a candidate and the ridge is only set when the Gaussian source passes the screen. The real-data runner uses a copy of `fit` in which the ridge is always 1e-4 and the zero-step checkpoint is a candidate when it passes the same screen, as the code comment and the article describe. The synthetic results are not rerun.
- **GMM:** full-covariance Gaussian mixtures with 1, 2, 4 or 8 components, covariance regularisation 1e-5, three initialisations, chosen by validation energy of 600 draws; 600 released draws.
- **KDE:** isotropic Gaussian noise added to resampled training rows, bandwidth 0.10, 0.20, 0.40 or 0.80 (standardised units) chosen by validation energy; 600 released draws.
- **Resample:** 600 training rows drawn with replacement. A positive control for closeness.
- **Held-out:** the held-out reference rows, which no generator saw. Not a generator; the sampling floor.

## Evaluation

For each dataset, seed and generator: energy V-statistic of the released draws against the test rows, in standardised coordinates; and the close share, the fraction of released draws whose nearest training row is closer than the 5th percentile of validation-to-training nearest distances. Selected checkpoints, GMM components and KDE bandwidths are recorded. LGT is compared with each other generator split by split (lower/tied/higher, ties at 1e-12). No significance claims.

Any deviation from this design is recorded in the README with its reason before results are reported.
