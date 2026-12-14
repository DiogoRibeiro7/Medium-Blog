# Real-data validation of Part 11: frozen design

Written on 14 December 2026, before any path, control or discrimination test was run on these data. Before writing it I looked only at the file's structure: its columns, row count and missing values. This design extends the synthetic benchmark in `experiment.py` and leaves its results and figures unchanged.

## Question

On the synthetic laws, choosing the kernel width by the lifting ratio did not reliably improve independent fidelity, the guarded ratio and projected power behaved differently, and a well-aligned representation could still fail to discriminate distributions. Do these findings hold on a real table with curved, multimodal structure?

## Data

The same pool and features as the real-data validation of Part 10 (`../lgt-regularisation/REAL_DATA_DESIGN.md`): the 1990 California housing block groups (Pace and Barry 1997) in the copy of Géron's `handson-ml2` repository at commit `7b7e23e7267356f8355580877eff98c43cda1bd0`, checked against the SHA-256 pin in `../data_sources/california-housing-lgt-representation-geometry.json`; rows with a missing or non-positive value in a used column removed; dimension 2 is longitude and latitude, dimension 8 adds log median income, housing median age, log rooms, log bedrooms and log persons per household, and log population.

## Groups, splits and discrimination blocks

Dimensions 2 and 8, seeds 11, 23, 37, 51 and 79: 10 groups. In each group the pool is permuted with `numpy.random.default_rng(numpy.random.SeedSequence([20261214, 11, d, seed]))`, and consecutive slices give the training (256), validation (512), test (512) and oracle release (256) rows, then the discrimination reference, null and alternative blocks and the independent rows for the alternative (each 24 blocks of 32 rows, 768 rows), then the oracle probe (256). The alternative blocks take their second coordinate (latitude) from the independent rows, which keeps every one-coordinate marginal and removes the dependence between longitude and latitude, as in the synthetic design. All sets are disjoint within a group; groups overlap.

## Everything else

The `run` loop of `experiment.py` unchanged: the ten path policies, widths, budgets, rank, ridges, backtracking, the Gaussian, GMM and KDE controls, the selection rules including Fixed best, the step logs and the initial candidates, with the fitted-model streams derived from `SeedSequence([20261208, 1101, 0, d, seed]).spawn(4)` as for the synthetic first law. The oracle rows are real held-out rows. The mode-mass error is replaced by the region-mass error against the test rows defined for Part 10: the absolute difference between the shares of released and test rows with positive standardised longitude.

Any deviation from this design is recorded in the README with its reason before results are reported.
