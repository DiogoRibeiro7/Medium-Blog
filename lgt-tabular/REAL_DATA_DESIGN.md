# Real-data validation of Part 4: frozen design

Written on 11 December 2026, before any generator was fitted to these data. Before writing it I looked only at the tables' shape, column ranges and number of duplicated rows. This design extends the synthetic benchmark in `experiment.py` and leaves its results, `results.csv`, `output.txt` and figures unchanged.

## Question

Do the Part 4 findings hold on a real continuous table? In the synthetic nonlinear process the Bures term improved energy and structural validity over the matched means-only flow, but an eight-component GMM was better on both, KDE had good fidelity with a strong membership signal, and LGT's membership AUC was near chance.

## Data

- Wine Quality (Cortez, Cerdeira, Almeida, Matos and Reis 2009, Decision Support Systems 47(4), doi:10.1016/j.dss.2009.05.016; UCI doi:10.24432/C56S3T), red and white Vinho Verde, in the PMLB copies `wine_quality_red` and `wine_quality_white` at PMLB commit `7c1f4bdc00136dc2e55c87fa6b8ba6e8af6d1a68`, read through GitHub's LFS media endpoint and checked against the SHA-256 in `../data_sources/pmlb-wine-quality-lgt-tabular.json`. CC BY 4.0.
- Twelve columns: eleven physicochemical measurements and the sensory quality score (`target`, integer 3 to 9), which is the response. The two tables are separate datasets, not pooled.
- Exact duplicate rows are removed before splitting (240 in red, 937 in white), so that a test row cannot be an exact copy of a training row. That leaves 1,359 red and 3,961 white rows.

## Splits and replications

For split seeds s in (11, 23, 37, 51, 79), the deduplicated rows are permuted with `numpy.random.default_rng(SeedSequence([20261211, s, table]))` and cut into training, validation, test and reference sets: 400, 320, 320 and 319 rows for red, and 600 each for white (the other 1,561 white rows are not used). Standardisation uses the training mean and population standard deviation only. Five repeated partitions of one table are not independent replications.

## Generators

The generators and selection rules of `experiment.py`, unchanged in every hyperparameter: Gaussian, Gaussian rank copula, GMM (1, 2, 4 or 8 components by validation energy), KDE (bandwidth by validation energy), Mean-only and LGT (48 landmarks, six bandwidth stages of six attempted steps, step count by validation energy), the beta-VAE (one hidden tanh layer of 32 units, latent dimension 4, beta and epoch by validation energy; its input and output width become 12 instead of 6) and Bootstrap. The fitting and probe clouds have as many particles as the training set, and every generator releases as many rows as the test set. **Reference** replaces the oracle: the held-out reference rows, never used to fit or select.

## Evaluation

The metrics of `experiment.py` on the test rows: energy, mean marginal Wasserstein-1, correlation RMSE over the 66 column pairs, joint-tail error, TSTR RMSE (quadratic ridge, quality from the eleven measurements, in training-standardised units) with TRTR as reference, close copies, exact copies and the distance membership AUC (training rows as members, test rows as non-members).

- Joint tail: the fraction of rows above the training 90th percentiles of both alcohol and quality, the pair with the strongest known association in these data.
- Invalid: the fraction of released rows that break a physical constraint after inverse standardisation: citric acid below 0, any of the other ten measurements at or below 0, free sulphur dioxide above total sulphur dioxide (free SO2 is part of total SO2), or quality outside 0 to 10. No repair or rejection is applied.

Reported per table and seed and as five-seed means, with the selected settings. Any deviation from this design is recorded in the README with its reason before results are reported.
