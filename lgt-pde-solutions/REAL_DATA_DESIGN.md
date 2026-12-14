# Real-data validation of Part 8: frozen design

Written on 14 December 2026, before any material, solution or generator was computed from these data. Before writing it I looked only at the files' structure: columns, wells, depth steps and missing resistivity values, and I counted the windows that the rule below yields (4,021). This design extends the synthetic benchmark in `experiment.py` and leaves its results, `results.csv`, `output.txt` and figures unchanged.

## Question

The synthetic benchmark drew the four log-conductivity coefficients from two laws I wrote down. Does its comparison survive when the material law comes from real rock? In particular: does the Bures covariance term still improve the matched means-only flow, does GMM still beat LGT, and do the solver-based decoders still give physical consistency, when the coefficients come from measured resistivity?

## Data

FORCE 2020 well logs from the Norwegian continental shelf (Bormann, Aursand, Dilib, Manral and Dischington 2020, doi:10.5281/zenodo.4351156; original logs from the Norwegian government under NLOD 2.0), as published in the competition repository `bolgebrygg/Force-2020-Machine-Learning-competition` at commit `c8d01ee92c1c8e1ecba36f96cca6ea7b689338a1`: `lithology_competition/data/leaderboard_test_features.csv` and `lithology_competition/data/hidden_test.csv`, 20 wells in all, checked against the SHA-256 pins in `../data_sources/force-2020-lgt-pde-solutions.json`. Only `WELL`, `DEPTH_MD` and `RDEP` (deep resistivity, ohm m) are used.

## From logs to materials

Within each well, in depth order, a window is 64 consecutive samples whose `RDEP` values are present and positive and whose depth steps all lie within 0.01 m of 0.152 m. Windows are taken greedily from the top of each well without overlap: when a window qualifies the scan moves 64 samples down, otherwise one sample. Sample j of a window is assigned to cell midpoint j of the 64-cell mesh. The conductivity is σ = 1/RDEP (S/m), and the material coefficients θ are the least-squares coefficients of ln σ on the four columns of `BASIS` at the midpoints. The material of a window is therefore the projection of its measured log-conductivity profile on the four-term law of the benchmark, not the full profile. The share of the variance of ln σ explained by the projection, pooled over windows, is reported as a diagnostic.

## Splits and models

For seeds 11, 23, 37, 51 and 79, windows are permuted with `numpy.random.default_rng(numpy.random.SeedSequence([20261214, 8, seed]))`, and the first 400, next 400, next 800 and next 800 are the training, validation, test and oracle materials. Neighbouring windows of the same well can fall in different sets, and the five seeds are repeated partitions of one pool, not independent replications.

Everything after the materials is the `run` loop of `experiment.py`, unchanged: the reference solver, the five-mode POD, coordinate scaling, the eight generators and decoders, the Oracle-POD and Oracle-solve references (here the held-out oracle windows), the release size of 800 and the ten metrics of `evaluate`. The process label is `Real material`, and its seed offset is 20,000,000 (the synthetic laws use 0 and 10,000,000): `base = seed*100000 + 20000000` seeds the Gaussian source draws, the flows (`base+100`), the GMM (`base+200`) and its release (`base+201`), exactly as in `run`.

## Evaluation

The ten metrics of `evaluate` per seed and model, as in the synthetic benchmark, with means over the five seeds and split-level comparisons of LGT-POD against Mean-only-POD and GMM-POD on joint energy, paired relative L2 and residual. No significance claims.

Any deviation from this design is recorded in the README with its reason before results are reported.
