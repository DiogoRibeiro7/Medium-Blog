# Synthetic tabular data without deep learning

Public research companion for Part 4 of *Generative Modelling Beyond Neural Networks*. The editorial manuscript belongs in the private research-articles-medium repository. The transport construction is inspired by Raffo, Santoro and Panaretos (2026), [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580), arXiv:2612.06580v1. The experiments here are independent and do not reproduce the original paper's benchmarks.

A real-data validation on the Wine Quality tables, with its design frozen before any model was fitted, was added in December 2026; see [Real-data validation](#real-data-validation). The synthetic benchmark and its evidence are unchanged.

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

The benchmark uses deterministic CPU algorithms and single-threaded linear algebra. The CI workflow compares identifiers and selected settings exactly and numeric values with absolute tolerance 5e-5 (NaN is permitted only for the inapplicable Gaussian validity metric). Different hardware/library builds may affect neural optimisation and validation choices; CI is the cross-runner check, not a guarantee of bitwise portability. The tolerance was 5e-6 until December 2026; on runners without AVX-512 the unchanged code drifts by up to 2.1e-5 in two cells, with an identical printed summary, so it is now 5e-5 and the workflow also compares the printed summary exactly. The three original figures are regenerated by the script.

- `experiment.py`: DGPs, seven model families (including paired flow ablation), two controls, selection, metrics and plots.
- `tests/test_experiment.py`: seven unit tests of simulator validity, matrix roots and Bures map, identical lifts, descent, energy and distance attack controls, copula marginal support, regression and VAE likelihood sampling.
- `verify_results.py`, `results.csv`, `output.txt`: reference evidence and verification.
- `figures/fidelity-utility.png`, `figures/nonlinear-joint.png`, `figures/constraints-privacy.png`: original figures.

## Real-data validation

Added in December 2026, after the synthetic benchmark above, which is unchanged. The design was frozen in [REAL_DATA_DESIGN.md](REAL_DATA_DESIGN.md) at commit [28d81d0](https://github.com/DiogoRibeiro7/Medium-Blog/blob/28d81d0f65e91cf50d691e0b8d4429c55dc227f9/lgt-tabular/REAL_DATA_DESIGN.md), before any generator was fitted to the data.

**Data.** Wine Quality (Cortez et al. 2009, doi:[10.1016/j.dss.2009.05.016](https://doi.org/10.1016/j.dss.2009.05.016)), red and white, in the PMLB copies at commit `7c1f4bd`, pinned in [data_sources/pmlb-wine-quality-lgt-tabular.json](../data_sources/pmlb-wine-quality-lgt-tabular.json). CC BY 4.0. Twelve columns: eleven physicochemical measurements and the quality score as the response. Exact duplicates removed first (240 red, 937 white rows). Training/validation/test/reference rows: 400/320/320/319 (red) and 600 each (white), five random splits per table.

**Results** (`real-output.txt`, `real-results.tsv`; means over five splits):

- The Bures term helps its matched ablation, as in the synthetic benchmark: LGT has lower energy than the means-only flow in 5 of 5 red splits (0.0125 against 0.0157) and 3 of 5 white splits (one tie), and breaks fewer constraints (15.2% against 27.3% red, 9.4% against 14.2% white).
- It is not the best generator. On energy the Gaussian copula (0.0103 red, 0.0072 white), KDE and GMM (0.0069 white) are better; LGT beats the copula in 1 of 5 splits per table. The copula breaks almost no constraint (1.3% red, 0.07% white), because it reuses the observed marginal quantiles, against LGT's 15.2% and 9.4%. In red wine, 12.6% of LGT's rows have a measurement at or below zero and 5.9% have more free than total SO2; in white wine 9.3% and 0.1%. The copula's only violations are free SO2 above total SO2 (1.3% red).
- On the downstream regression of quality the picture differs by table: with white wine LGT has the lowest train-on-synthetic RMSE of all generators (0.961, against 1.002 when training on the real training rows), with red wine one of the highest (1.194, against 0.950).
- Unlike the synthetic benchmark, LGT moves towards the training rows: close-copy rate 9.7% red and 4.1% white (a fresh sample gives about 6%), and distance-attack AUC 0.600 red and 0.550 white, against about 0.50 for the Gaussian, copula and VAE and 0.77 to 0.82 for KDE and the exact-copy bootstrap. Validation selects 30 or more transport steps in 6 of the 10 splits.

Five repeated splits of one table are not independent replications; the quality score is an integer that every continuous generator treats as continuous. Deviation from the design: none. One diagnostic was added after the first run, the split of invalid rows by the constraint they break (`invalid_nonpositive`, `invalid_free_total`), to explain the invalid rate; it plays no part in any comparison.

**Reproduce.** Copy the committed tables first (`cp real-results.tsv expected.tsv`, and likewise any other `real-*.tsv`), run `python real_data.py > real-output.txt` (under a minute after the download), then `python verify_real.py expected.tsv real-results.tsv`. `tests/test_real_data.py` checks duplicate removal, the splits, each physical constraint and the 12-column VAE offline. Figures: `figures/real-fidelity-utility.png`, `figures/real-validity-privacy.png` and `figures/real-sulphur-constraint.png`, with print versions in `figures/print/`. `real_data.py` fixes its numerical environment before NumPy loads (NumPy without its AVX-512 kernels, OpenBLAS on its Haswell kernels, PyTorch on AVX2, one thread), so the tables are the same on Intel and AMD machines with AVX2. The committed tables were regenerated this way on 14 December 2026, after the first CI runs showed differences between runner types.

## Print figures

`figures_print.py` draws the original figures again for print, as `figures/print/<name>.pdf` (fidelity-utility, nonlinear-joint and constraints-privacy): 4.6 inches wide, 7 pt type, no title or credit, readable in greyscale. `experiment.py` calls it after the Medium figures, with the same results and draws, so the PNGs in `figures/`, the tables and the printed output are unchanged, and CI checks that each PDF is produced. Added on 17 December 2026 for the book edition of the series.

The real-data stage draws its own print figures in `real_data.py`. On 17 December 2026 the print layout of `real-fidelity-utility` and `real-validity-privacy` was revised: the metric over the top row only, the table as the y label of the first column and the model names under the bottom row only, so that no panel title runs into its neighbour. The "real training rows" label, which sat on the points, is left to the caption. The PDFs were redrawn by a full rerun of `real_data.py`, whose results and printed summary matched the committed ones. The Medium PNGs are unchanged.

