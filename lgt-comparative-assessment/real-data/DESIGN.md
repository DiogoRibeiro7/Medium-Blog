# The Part 12 benchmark on three real populations (frozen design)

Frozen on 14 December 2026, before any family was fitted to these tables. The machine-readable version is [design.json](design.json), which pins the Phase B, Phase C and revision C.1 designs by SHA-256 and the reused modules by Git blob.

## Question

Do the conclusions of the Part 12 benchmark, drawn on three known laws, hold when the populations are real tables whose structure nobody designed? The comparison keeps every estimator, candidate grid, setting, selection rule and metric definition of the synthetic benchmark and changes only where the rows come from.

## Populations

Three public tables already recorded in the data registry, each read through a pinned contract (URL, size and SHA-256), with eight features fixed here:

- **California housing**, 20,433 census block groups after the Part 10 rule (rows with a missing value, or a non-positive value in a logged or divisor column, removed): longitude, latitude, log median income, housing median age, log rooms per household, log bedrooms per household, log population, log persons per household. The same rows and features as the real-data checks of Parts 10 and 11.
- **White wine**, 3,961 white Vinho Verde wines after removing exact duplicate rows: density, residual sugar, alcohol, total sulfur dioxide, chlorides, volatile acidity, pH and citric acid. Density and residual sugar are the most strongly correlated pair of the eleven measurements. Fixed acidity, free sulfur dioxide (closely tied to total sulfur dioxide), sulphates and the quality score are left out.
- **Well logs**, 185,417 depth samples of the 20 FORCE 2020 test wells with bulk density (RHOB), neutron porosity (NPHI), gamma ray, compressional sonic, deep and medium resistivity (log10), caliper and photoelectric factor all present and both resistivities positive. Density against neutron porosity is the standard lithology crossplot. The other six are the formation logs present in at least 82% of samples, leaving out DRHO, a density-correction curve. Samples are individual depths, and 2,048 rows at most are drawn from 185,417, so a held-out row seldom has a training neighbour from the adjacent depth.

With *d* = 2 a cell uses the first two features, with *d* = 8 all eight. The first two features are also the structured subspace of the structured energy.

## Groups and splits

Training sizes 128 and 512, dimensions 2 and 8, the five Phase B seed labels: 60 groups. For each group, one permutation of the population's rows, drawn from its own stream, gives the training rows, then 512 validation, 512 test and 512 oracle rows, all disjoint. Standardisation uses the training mean and standard deviation. Groups with the same population share a table, so they are repeated draws from one sample, not independent samples.

## Families

Ten, in two settings (Phase B small and large):

- Gaussian, Bootstrap, GMM, KDE, means-only flow, LGT and the beta-VAE, with the unchanged Phase B code and candidates.
- **Oracle**: held-out rows of the oracle pool, drawn without replacement up to 512 rows and with replacement for the 2,048-row timing release. It is the reference for what real rows from the same table score.
- **Flow**: the Phase C rational-quadratic spline coupling flow, its four candidates and its step budgets (1,000 and 4,000).
- **Diffusion**: the Phase C DDPM training with the clipped clean-sample sampler of revision C.1 (bound 5), its four candidates and step budgets. The clipped sampler is chosen here, in advance, because revision C.1 showed that the frozen Phase C sampler amplifies noise-prediction errors.

Every tuned family has four candidates and the validation energy of a 256-draw probe selects among them. Test rows are used only after selection.

## Metrics

As in Phase B, with one replacement. Primary: energy distance on all coordinates and on the first two. Secondary: mean one-dimensional Wasserstein distance, joint 90% tail error, error in the mean of the worst 5% of the mean of the first two coordinates, and a quadrant-mass error, the absolute difference between release and test in the share of rows above the training medians of both of the first two features. The quadrant error replaces the sign-mass error, which needs a known law. Context: close share, exact copies and release-distance membership AUC.

## Analysis

Primary contrasts, paired by seed within cell and setting: LGT against the means-only flow, Gaussian, GMM, KDE, VAE, Flow and Diffusion, on both primary metrics. Secondary: Flow against Diffusion, and each of them against KDE and GMM. Mean differences, standard deviations, wins, ties and losses. Resources compared only within a cell, which runs on one hosted runner. Descriptive only, no pooled ranks or significance tests.

## Execution

GitHub-hosted runners, one job per (population, *n*, *d*) cell, every family and setting of a cell on the same runner in isolated worker processes. Each cell downloads and verifies its population's files and builds the table once. The evidence leaves the run through its job log with per-file SHA-256 digests, as in Phase C.

## Deviations

Any deviation will be recorded here with its reason before results are reported. Failed candidates are recorded and never replaced.

1. **Aggregation check, 14 December 2026.** The aggregator of the frozen commit required every cell of a population to build a byte-identical table, and the aggregate job of run 49333211145 stopped there; all twelve cells had completed. The check was too strict: each cell builds its table from the same verified files, but the logarithms in the California and well-log features are computed by NumPy's vectorised routines, which can differ in the last bit between processor families, and the twelve cells ran on different processors. A local test confirms the mechanism: disabling NumPy's AVX-512 kernels changes the digests of the California and well-log tables and leaves the white-wine table, which has no logarithms, unchanged. The check now requires one table per cell and the same row count across a population's cells, and the manifest records every cell's table digest with its processor. Nothing in the cells, estimators or metrics changed: the evidence was aggregated again, by a separate workflow, from the same twelve cell artifacts of run 49333211145.
