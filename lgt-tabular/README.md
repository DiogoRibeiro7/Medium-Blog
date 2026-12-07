# Synthetic tabular data without deep learning

Public research companion for Part 4 of *Generative Modelling Beyond Neural Networks*. The editorial manuscript belongs in the private research-articles-medium repository. The transport construction is inspired by Raffo, Santoro and Panaretos (2026), [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580), arXiv:2612.06580v1. The experiments here are independent and do not reproduce the original paper's benchmarks.

## Research question and scope

Does the Bures covariance correction improve synthetic tabular data generation over a matched means-only kernel flow, and is it competitive with classical distribution estimators and a small neural generator? We measure joint and marginal fidelity, downstream regression, structural validity, nearest-training proximity and a distance-based membership attack. This is a fixed exploratory synthetic benchmark, not a preregistered study or an assessment of all tabular generators. No external, real personal or hosted data are used. Mixed-type and real-data validation remain follow-up work.

## Experimental design

Two six-dimensional data-generating processes (DGPs), five seeds (11, 23, 37, 51, 79), four independent splits of 600 rows (training, validation, test and oracle). The first five columns are predictors and the sixth is a response. Each column is standardised using the training mean and population standard deviation only. All learned generators work in these original standardised coordinates; there is no constraint repair, rejection or post-hoc filtering. Each generator releases 600 rows. The Gaussian and transport methods share the final source draws; both flows use the same fitting/probe draws and landmark seeds. The oracle draws from the known DGP and is not a fitted competitor. Bootstrap is an intentionally disclosure-prone exact-copy control rather than a privacy-safe generator.

- **Gaussian control:** six independent standard normal innovations; the equations in `simulate` apply a full-rank linear transformation. The response is a linear function of selected predictors with additive Gaussian noise. This control favours models capable of estimating the correct Gaussian family. Structural feasibility is not applicable.
- **Nonlinear:** three Gaussian components in the first column with weights .65, .25, .10, centres -1.2, 1, 3 and standard deviations .55, .4, .45. The second column is a noisy sinusoid of the first; the third is quadratic with heteroskedastic noise. The fourth column is a positive lognormal-like total; the fifth is the total multiplied by a logistic fraction. The response depends on the first, second, third and fifth columns with heteroskedastic noise. The known hard constraint in raw units is `0 < component < total`. The full equations are in `simulate`. The rare mode is not separately labelled in the fitted data.

## Generators and selection

- **Gaussian:** moment-matched joint normal, covariance ridge 1e-5. This is also the starting distribution for both kernel flows.
- **Copula:** Gaussian rank copula using normal scores of empirical ranks, a stabilised correlation matrix and interpolated empirical marginal quantiles. The marginal inverse CDF is clamped at the observed extremes, not extrapolated. It preserves observed marginal ranges but need not preserve cross-column constraints.
- **GMM:** full-covariance Gaussian mixtures with 1, 2, 4 or 8 components, covariance ridge 1e-5, three EM initialisations per candidate. Candidate size is chosen by validation energy. Validation and final draws use separate random seeds.
- **KDE:** isotropic Gaussian kernel density estimator in the standardised coordinates, implemented by adding Gaussian noise to randomly chosen training rows. Bandwidths .10, .20, .35, .55, .80; select by validation energy using common random numbers, then draw independently for the test release.
- **Mean-only and LGT:** matched RBF/Nyström transport with the full RBF metric. Use 48 training landmarks refreshed each step, ridge 1e-4, Gram stabiliser 1e-9, six bandwidth stages geometrically spaced from the training median pairwise distance to .20 times that distance, six attempted steps per stage and backtracking. The Bures covariance map is included only in LGT. The finite-feature objective is checked at each accepted step; changing the landmark set changes that objective. The step count, including zero, is chosen by validation energy. In contrast to Part 1, this experiment does **not** screen out close copies at model selection: it uses the same primary validation criterion across tunable generators and reports privacy diagnostics separately. No copy-avoidance or privacy guarantee is claimed.
- **VAE:** small continuous beta-VAE (encoder and decoder each one hidden tanh layer of 32 units, latent dimension 4, diagonal Gaussian encoder/decoder; decoder log variance clipped to [-6,3]). Optimise Gaussian reconstruction NLL plus beta-weighted KL with Adam (learning rate .003, minibatches 128, float64 CPU). Select beta (.1 or 1) and epoch (30,60,120) by validation energy on independently drawn latent and decoder noise, using common draws across candidates. The final generator samples the decoder likelihood with independent latent and decoder noise, rather than returning decoder means. This is a limited neural baseline, not a tuned CTGAN/TVAE or diffusion comparison.
- **Bootstrap:** sample training rows with replacement, no perturbation. Positive control for exact copying and the membership diagnostic.
- **Oracle:** independent sample from the true DGP, a finite-sample reference rather than a guaranteed lower bound for individual metrics.

Every selection uses validation energy only, not the test data or downstream regression/constraint/privacy metrics. These are exploratory fixed candidate grids; the methods have different tuning and compute budgets. Reported results do not establish an optimally tuned or computationally matched ranking.

## Evaluation

- Energy: empirical energy V-statistic on all six standardised columns, divided by sqrt(6). Marginal W1: mean univariate empirical Wasserstein-1 distance over six columns. Correlation RMSE: root mean squared difference of the 15 unique off-diagonal Pearson correlations.
- Joint-tail error: absolute discrepancy in the fraction of rows above the **training** 90th percentiles in both the first and response columns. This is one observed joint-exceedance diagnostic, not estimation of asymptotic tail dependence or recovery of the latent rare component.
- Invalid: fraction of released rows violating `0 < component < total` after inverse standardisation; NaN for the Gaussian control. No correction is applied. These synthetic business-like constraints are illustrative rather than claims about a specific real population.
- TSTR RMSE: fixed degree-two polynomial ridge regression (alpha=1) trained on the five synthetic predictors and synthetic response, evaluated on the independent test set with the true simulated response. Polynomial features are scaled using only the predictor-training set. TRTR is the same learner trained on actual training rows. Response RMSE is in training-standardised units. This assesses only one downstream supervised task and does not imply utility for other tasks.
- Close: fraction of synthetic rows whose nearest-training Euclidean distance is less than the fifth percentile of validation-to-training distances. Exact: distance at most 1e-10 in standardised space. Low close-copy frequency can also indicate inadequate support coverage; zero exact copies is not evidence of privacy.
- Membership AUC: a fixed attack against the released rows only, with score equal to negative distance from a candidate record to its nearest released row. The 600 training records are members and the 600 independent test records are nonmembers. AUC .5 represents chance discrimination for this score; the bootstrap is a positive control and oracle is a negative control. This assumes the attacker can use the training-standardised metric, has access to full candidate records and the release, and targets the training set only. No formal differential privacy guarantee or comprehensive membership-inference security assessment is made. Test records are used to evaluate the attack, never to fit or select generators.

## Results and limitations

See `output.txt` for five-seed means and selected settings and `results.csv` for every individual run. LGT selects zero transport steps for every Gaussian-control replication. In the nonlinear case the Bures term improves energy versus the matched means-only flow (0.0062 vs 0.0175), and reduces invalid records (4.30% vs 16.07%). It does not beat the eight-component GMM on energy (0.0036), invalid records (2.87%) or the fixed regression task (0.4410 vs 0.4514). Training the regression on real training rows gives RMSE 0.4338. KDE has competitive fidelity, but despite no exact training copies, its membership AUC is 0.7738 and its close-copy rate is 38.63%; LGT's corresponding values are 0.5288 and 6.27%. The bootstrap has 100% exact training copies and strong membership discrimination. The limited VAE performs worse on the nonlinear energy metric than LGT and several classical estimators, but its attack AUC is near chance in this specific setting. Do not infer formal privacy, general superiority, or statistical significance from these five-seed descriptive summaries. The oracle also has finite-sample discrepancy.

Important limitations: two known DGPs, one dimension and sample size, finite candidate grids, limited neural and downstream models, one distance attack, no privacy budget or compute measurements, no categorical or actual sensitive records. Real mixed-type data, constraint-aware representations and repair, larger benchmark suites, stronger neural baselines and uncertainty over complete replications require separate investigations under the canonical data reuse policy. No data registry or platform dependency is applicable for this synthetic phase.

## Reproduction

Run in Python 3.13 (local run: 3.13.5). The pinned CPU PyTorch wheel is installed separately from the official CPU package index; the other pinned packages use the usual Python package index. On Linux/x86-64:

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-neural.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
cp results.csv expected.csv
python experiment.py > reproduced.txt
python verify_results.py expected.csv results.csv
```

The benchmark uses deterministic CPU algorithms and single-threaded linear algebra. The CI workflow compares identifiers and selected settings exactly and numeric values with absolute tolerance 5e-6 (NaN is permitted only for the inapplicable Gaussian validity metric). Different hardware/library builds may affect neural optimisation and validation choices; CI is the cross-runner check, not a guarantee of bitwise portability. The three original figures are regenerated by the script.

- `experiment.py`: DGPs, seven model families (including paired flow ablation), two controls, selection, metrics and plots.
- `tests/test_experiment.py`: seven unit tests of simulator validity, matrix roots and Bures map, identical lifts, descent, energy and distance attack controls, copula marginal support, regression and VAE likelihood sampling.
- `verify_results.py`, `results.csv`, `output.txt`: reference evidence and verification.
- `figures/fidelity-utility.png`, `figures/nonlinear-joint.png`, `figures/constraints-privacy.png`: original figures.
