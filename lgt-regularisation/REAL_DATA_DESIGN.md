# Real-data validation of Part 10: frozen design

Written on 14 December 2026, before any generator was fitted to these data. Before writing it I looked only at the file's structure: its columns, row count and the 207 missing `total_bedrooms` values. This design extends the synthetic benchmark in `experiment.py` and leaves its results and figures unchanged.

## Question

The factorial study varied covariance ridge, landmark rank, bandwidth and stopping budget on two known laws, in two and eight dimensions, with 128 and 512 training rows. Do its main findings hold on a real table: does training fit stop predicting independent fidelity, does validation-selected transport stay close to chance in the distance-based membership attack, and which factors matter?

## Data

The 1990 California housing block groups of Pace and Barry (1997), 20,640 rows, in the copy distributed with Géron's `handson-ml2` repository at commit `7b7e23e7267356f8355580877eff98c43cda1bd0` (`datasets/housing/housing.csv`), checked against the SHA-256 pin in `../data_sources/california-housing-lgt-regularisation.json`. Rows with a missing or non-positive value in any column used below are removed; the remaining rows are the pool.

- **Dimension 2:** longitude and latitude.
- **Dimension 8:** longitude, latitude, log median income, housing median age, log rooms per household, log bedrooms per household, log population and log persons per household (`total_rooms`, `total_bedrooms` and `population` divided by `households`).

The logarithms keep a few extreme block groups from dominating distances. Median income is top-coded at 15 and median age at 52 in the source, which leaves ties at the caps.

## Groups and splits

The groups are dimension 2 or 8, training size 128 or 512, and seeds 11, 23, 37, 51 and 79: 20 groups. In each group the pool is permuted with `numpy.random.default_rng(numpy.random.SeedSequence([20261214, 10, d, n, seed]))` and the training, validation (512), test (512), oracle release (256) and oracle probe (256) rows are consecutive slices of that permutation, so the sets are disjoint within a group. Groups overlap with one another, and the 8-dimensional groups use different rows from the 2-dimensional ones only by chance.

## Everything else

The `run` loop of `experiment.py` with every grid, control, budget, seed derivation of the fitted models (`SeedSequence([20261208, 0, d, n, seed]).spawn(4)` for the source, landmark, KDE and bootstrap streams) and selection policy unchanged. The data are standardised with training moments, as in the synthetic study. The oracle rows are real held-out rows instead of draws from a known law. The mode-mass error, which needs a known law, is replaced by a region-mass error against the test rows: the absolute difference between the shares of released and test rows whose standardised first coordinate (longitude) is positive. All other metrics, the selected-policy table and the factorial effects are computed exactly as before.

Any deviation from this design is recorded in the README with its reason before results are reported.
