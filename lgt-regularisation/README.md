# Generalisation or memorisation? Regularisation in lifted Gaussian transport

Public research companion for Part 10 of *Generative Modelling Beyond Neural Networks*. The editorial manuscript belongs in the separate private `research-articles-medium` repository. The transport construction is inspired by Raffo, Santoro and Panaretos, [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580), arXiv:2612.06580v1 (2026). The finite-feature implementation in `flow.py` adapts the [Part 8 companion](https://github.com/DiogoRibeiro7/Medium-Blog/tree/lgt-pde-solutions-v1/lgt-pde-solutions); the factorial experiment and findings here are independent of the preprint.

## Questions and scope

How do covariance ridge, landmark rank, kernel bandwidth and stopping budget interact with training size and dimension? Does improving the discrepancy to the training observations necessarily improve independent fidelity? Does validation-selected fidelity prevent a distance-based membership attack from discriminating between training members and independent candidates?

This is a fixed exploratory factorial study of two known iid synthetic distributions, not a preregistered experiment or a differential privacy analysis. The synthetic study needs no external data or credentials. The real-data validation below downloads one pinned public table.

## Distribution and replication design

Two target laws in dimensions 2 and 8, training sizes 128 and 512, and five independent seed replications (11,23,37,51,79) per process/dimension/size cell. The 40 groups use different random substreams; samples across sizes or dimensions are **not nested or paired**. Within each group, all factorial transport settings share the same training, validation and test samples, Gaussian source draws and landmark permutation stream.

- **Gaussian:** independent standard normal coordinates except the second is replaced by `0.65*z1+0.75*z2`. The correctly specified joint normal provides a control.
- **Mixture:** first coordinate is drawn from `0.85*N(-1.5,0.45²)+0.15*N(2.5,0.55²)`. The second is `0.45*x1²+0.30*z2`, where `z2` is an independent standard normal. When dimension is eight the remaining six coordinates are independent standard normal nuisance coordinates. The latent mixture labels are not available to the generators. The population positive-sign mass is `0.85*Phi(-1.5/0.45)+0.15*Phi(2.5/0.55)` (about 0.15036), not exactly the mixture weight. For the Gaussian it is 0.5. This sign statistic is a region-mass diagnostic, not a complete mode-recovery test.

Each group has independent validation and test samples of 512 rows each, independent oracle sample of 256 rows, and training-only coordinate standardisation. The same 256-member release size is used in all groups. The Gaussian source is fitted using a population-normalised sample covariance plus ridge `1e-5` in standardised coordinates. Source fitting particles (192), probe particles (256) and final release particles (256) are independent draws conditional on the source parameters, and are reused across all transport paths and the source baseline. The fields are computed using fitting particles only, not the probe or release. The probe is used for model selection and the final draws for evaluation.

## Crossed design and controls

The full LGT grid within each group has two levels of each factor:

- Covariance ridge: `1e-5` and `1e-2`, added to source and target finite feature covariance matrices. The separate Gram stabiliser `1e-9` and original-space source ridge remain fixed.
- Landmark rank: 12 and 32. For each attempted step an independent training-index permutation is drawn. The rank-12 landmarks are the prefix of the rank-32 landmarks, and all paths share these permutations. Landmarks are refreshed every step.
- RBF bandwidth multiplier: 0.35 and 1.0 times the median training pairwise distance. Bandwidth is held fixed along each path (unlike the shrinking schedules used in earlier companions).
- Attempted-step checkpoint: 4, 8 and 16, with a shared zero-step Gaussian reference. Backtracking checks descent of the current regularised finite-feature objective, not monotonicity of one fixed global objective. Failed attempts consume the budget. The maximum of 16 attempts is common, not equal wall-clock or floating-point-operation cost. Accepted steps, rejected backtracking trials, and the maximum unscaled velocity norm on fitting particles up to each checkpoint are recorded. No global stability theorem is asserted.

The full-feature Bures correction uses the same finite RBF forward-matching formulation as Part 8. The matched means-only ablation uses both ranks and widths, but does not duplicate ridge: its objective and velocity omit the covariance term and hence are independent of covariance ridge (verified by unit test). The recorded placeholder `1e-5` on mean-only rows is not a tuned covariance parameter. Each group has 8 full-LGT paths and 4 means-only paths. There are 24 LGT and 12 means-only checkpoint rows per group, plus four controls:

- **Gaussian:** the fitted source, shared zero-step option.
- **KDE:** isotropic Gaussian noise added to uniformly resampled training rows, with bandwidth selected from 0.10, 0.20, 0.40, 0.80 by independent validation energy; paired candidate probe noise and independent final draws. Its `width` column is the actual isotropic standardised KDE bandwidth, not an RBF multiplier.
- **Bootstrap:** direct resampling of training rows, positive control for exact copying and membership disclosure. No privacy claim.
- **Oracle:** independent draws from the true target distribution, a finite-sample reference rather than a guaranteed empirical lower bound. Independent oracle probe and release.

All settings and target laws are fixed in the implementation. The complete grid contains 480 fitted paths and 1,600 evidence rows. The number of independent groups is 40, not the number of grid rows; the five seeds within each cell are the replication units. Grid rows share data and source noise. No formal inferential significance, optimal tuning or matched-compute claim is made.

## Independent selection and factorial effects

For each fitted family and group, select two policies by minimum validation energy V-statistic (256 probe versus 512 validation rows):

- `early`: choose any of the positive checkpoints or the shared Gaussian zero-step option.
- `terminal`: choose the best hyperparameter configuration among 16-attempt checkpoints only.

Ties favour smaller attempt count, then lower rank, then fixed grid order. The `requested_family` column identifies the intended flow family, while `family=Gaussian` indicates a selected zero-step model. Selected rows duplicate the corresponding grid row, not independent observations. There are 160 selection records (40 groups, two families, two policies). The early policy searches more candidates than terminal. Validation optimisation does not imply a lower independent test score and is not privacy optimisation. Test outcomes for every grid point are released for descriptive sensitivity analysis, not used to select these models.

For each process/dimension/size/seed/checkpoint, the eight LGT cells yield seven balanced high-minus-low contrasts for test energy, training energy, matched-size gap, sign-mass error, proximity, and attack AUC. Encode factor levels as −1 and +1 in their listed order. An effect is the sum of outcome times the relevant sign product divided by four; main effects are the high-minus-low average, and a two-way interaction is half the difference of the corresponding simple effects. Three-way effects use the product of all three signs. `effects.csv` contains 840 within-seed contrasts (40×3×7). These are descriptive factorial contrasts; averaging across seeds does not imply a causal extrapolation outside the tested grid or independent observations across hyperparameter settings.

## Evaluation and diagnostics

All distributional metrics use training-standardised coordinates except the sign-region mass. The energy statistic is the empirical V-statistic (including within-sample diagonals), divided by sqrt(d), as in earlier companions. It is not a likelihood or an unbiased population-distance estimator.

- `test_energy`: 256 generated versus all 512 independent test rows, same comparison sample sizes across cells. `validation_energy` uses probe rather than release draws. Scales and geometries differ across groups; the 8-dimensional energy does not directly measure the two-coordinate structured subspace in isolation. Added nuisance dimensions can dilute errors in that subspace.
- `train_energy`: 256 generated versus all n training rows. `matched_test_energy`: same release versus first n independent test rows. `gap` = matched test minus training energy. Both target sample sizes equal n, avoiding a direct sample-count mismatch in this comparison. This gap is a noisy descriptive diagnostic of training optimism, not a guaranteed nonnegative quantity or a proof of memorisation. Training-based scaling also depends on the training sample. Compare cells carefully.
- `mode_error`: absolute difference between the release fraction with original-coordinate first coordinate positive and the true sign probability. A sign region can have correct mass but incorrect internal geometry or density valleys.
- `close`: fraction of released rows whose nearest training distance is below the fifth percentile of validation-to-training distances; `exact`: fraction at distance <= 1e-10 in standardised coordinates. Very low proximity can also reflect poor fidelity. Exact absence of copies does not establish privacy.
- `mia_auc`: a fixed distance-based membership-inference score: negative nearest distance from a full candidate row to the released table. The n training rows are members, the first n independent test rows are nonmembers. The attacker is assumed to know the training-standardised metric and the release. AUC evaluates ranking, not classification accuracy; 0.5 is chance for this score. It evaluates membership of training only, not the validation sample or repeated releases, fitted fields, other attacks or partial auxiliary information. This is not a differential-privacy guarantee or a general disclosure assessment. All records are simulated. The bootstrap includes exact copies; with 256 draws and n training rows, the expected probability a given training index appears is `1-(1-1/n)^256`. Thus even exact-copy positive controls have different attack strengths at the two training sizes.

## Main findings

The full grid exposes substantial interactions. At 16 attempted steps, raising covariance ridge reduces average test energy and average membership AUC in each of the eight process/dimension/size cells. Increasing rank from 12 to 32 increases both quantities in every cell when averaged over ridge and width. These are balanced descriptive marginal effects over the chosen grid, not monotonicity results or evidence that smaller rank is universally optimal. All paths accept every attempted step without backtracking in this specific grid, so we do not observe a backtracking failure or a numerical-instability regime.

The bandwidth contrast reverses with dimension for the mixture law. In 2D with 512 training rows, increasing the multiplier from 0.35 to 1.0 changes mean terminal test energy from 0.08025 to 0.03127; in 8D with 512 rows it increases energy from 0.01229 to 0.02192. The 8D metric includes nuisance dimensions, so lower overall energy is not a guarantee of correct rare-region mass. The mean-only/LGT selected comparison is likewise mixed: on the 2D mixture with n=512, selected LGT energy is 0.027486 versus mean-only 0.018270 and KDE 0.008074. On the 2D mixture with n=128, LGT improves on mean-only (0.017216 versus 0.020870). The different size cells use independent samples; these averages are not estimates of a paired sample-size intervention.

Disclosure diagnostics are particularly important in 8D with 128 training observations. On the mixture, validation-selected LGT has test energy 0.015649, close fraction 25.55% and attack AUC 0.688550, despite zero exact copies; the Gaussian source has energy 0.015241, close fraction 1.80% and AUC 0.519287. Sign-mass error is improved by the selected LGT (0.074636 versus Gaussian 0.139479), but that improvement is not a privacy certificate. Terminal LGT with narrow bandwidth has mean attack AUC 0.740698 at ridge `1e-5` versus 0.623865 at ridge `1e-2` (averaged over ranks and seeds); at the wider bandwidth the corresponding AUCs are 0.579987 and 0.551428. The difference of these simple ridge effects is about 0.08828, so the coded ridge-by-width interaction is +0.04414. Larger ridge reduces attack AUC more strongly at the narrow width in this cell, but neither a fixed ridge nor a lower attack AUC establishes privacy. All LGT grid releases have zero exact copies at the specified tolerance.

Validation selects zero LGT steps in 12 of 20 Gaussian-control groups, and in one of 20 mixture groups. In each of the eight cells the early LGT policy has lower mean held-out energy than its terminal-only policy, but early selection does not consistently beat the Gaussian, means-only flow or KDE, and is not a guarantee for individual replications. The 2D mixture results show that a more flexible transport or a larger training sample need not produce a better selected empirical score for the fixed candidate grids. Selection among a broader set of hyperparameters/checkpoints should not be confused with improvement of the population law.

## Limitations

Two known distributions, two sample sizes, two dimensions, two levels per transport factor, five seeds, one fixed release size, one distance attack, and a small set of baselines. No causal explanation of the high-dimensional results, asymptotic generalisation theorem, worst-case membership risk, exact-copy avoidance guarantee, privacy budget, runtime comparison or real-data conclusion from the synthetic study (the real-data validation below adds one real table). No formal significance or uncertainty intervals for effects. The normal control and mixture have different geometry, and the eight-dimensional case appends nuisance coordinates rather than introducing a new high-dimensional dependence structure. Sample size also changes the attack candidate count and the bootstrap inclusion probability. Broader factorial grids, larger sample sizes, correlated nuisance variables, adaptive bandwidth schedules, full-kernel and alternative-source comparisons, and stronger privacy assessments remain follow-up work. Part 11 will examine representation geometry and lifting-ratio hypotheses separately; no lifting ratio is measured here.

## Real-data validation

Added in December 2026. The synthetic study above and its results are unchanged. The design was frozen in [REAL_DATA_DESIGN.md](REAL_DATA_DESIGN.md) at commit [49ac2ae](https://github.com/DiogoRibeiro7/Medium-Blog/blob/49ac2ae8b1b8bc18a0698b4b22363bea2eea2dde/lgt-regularisation/REAL_DATA_DESIGN.md), before any generator was fitted to the data.

**Data.** The 1990 California housing block groups (Pace and Barry 1997), in the copy of Géron's `handson-ml2` repository at commit `7b7e23e7267356f8355580877eff98c43cda1bd0`, pinned in [data_sources/california-housing-lgt-regularisation.json](../data_sources/california-housing-lgt-regularisation.json) and registered in the [data registry](https://github.com/DiogoRibeiro7/data) as `external/california-housing-handson-ml2`. Dimension 2 is longitude and latitude, dimension 8 adds log median income, housing median age, log rooms, log bedrooms and log persons per household, and log population. The four cells (dimension 2 or 8, 128 or 512 training rows) times five seeds give 20 groups, each with its own disjoint training, validation, test and oracle rows drawn from the pool. Everything else is the unchanged `run` loop, with real held-out rows as the oracle and a region-mass error (share of rows east of the training mean longitude) in place of the mode-mass error.

**Results** (`real-output.txt`, `real-results.tsv`, `real-selected.tsv`, `real-effects.tsv`):

- Validation-selected LGT beats the validation-selected means-only flow in 4 of 5 groups in every cell. Mean test energy, LGT against means-only: 0.0152 and 0.0175 (d = 2, n = 128), 0.0179 and 0.0196 (d = 2, n = 512), 0.0201 and 0.0221 (d = 8, n = 128), 0.0136 and 0.0154 (d = 8, n = 512).
- The kernel density estimate is better than LGT in 18 of the 20 groups (means 0.0076, 0.0090, 0.0166, 0.0100). The held-out oracle rows are better than every generator.
- Membership AUC of selected LGT: 0.558, 0.505, 0.608 and 0.527 in the same cell order, with no exact copies. The kernel density estimate reaches 0.899 and 0.680 in the eight-dimensional cells, the bootstrap 0.69 to 0.94. With 128 training rows in eight dimensions LGT discloses membership although no row is copied, as in the synthetic study.
- Terminal factorial effects, five-seed means: a larger ridge lowers the attack AUC in three cells (all five seeds in both eight-dimensional cells) and lowers test energy only in the eight-dimensional cells. A larger landmark rank raises the AUC in all four cells, most in d = 8, n = 128 (+0.065). A wider kernel lowers the AUC in all four cells, and its effect on test energy changes sign with the training size: better with 128 rows in two dimensions, worse with 512 rows in both dimensions (worse in all five seeds for d = 8, n = 512).
- Early selection is at least as good as the terminal checkpoint on average in every cell (identical in d = 2, n = 512) and kept the Gaussian source in only one of 20 groups.
- Training energy tracks test energy across the grid in three cells. In d = 8 with 128 training rows, training fit stops ranking the checkpoints by test energy (`figures/real-fit-vs-test.png`).

The synthetic study found that a larger ridge lowered both test energy and AUC in all eight of its cells, and that the bandwidth effect reversed with the dimension. On these data the ridge result holds for disclosure but only partly for fidelity, and the bandwidth effect reverses with the training size instead. Groups overlap, so the five seeds per cell are repeated draws from one table, not independent replications. The census income and age caps leave ties. No significance claims.

**Deviation from the design.** The design removes rows with a missing or non-positive value in any used column. Longitude is negative for every row, so that rule taken literally would remove the whole table. The runner removes rows with a missing value in any used column or a non-positive value in a column that is logged or divides another (rooms, bedrooms, population, households, median income). Only the 207 rows with a missing bedroom count are removed, which leaves 20,433 block groups. Results are written as tab-separated files (`real-*.tsv`), not CSV.

**Reproduce.** Copy the committed tables (`real-results.tsv`, `real-selected.tsv`, `real-effects.tsv`) to `expected-*.tsv`, then `python real_data.py > real-output.txt` and `python verify_real.py expected-results.tsv real-results.tsv expected-selected.tsv real-selected.tsv expected-effects.tsv real-effects.tsv`. `tests/test_real_data.py` checks the pool construction and the region-mass error offline. Figures: `figures/real-policies.png` and `figures/real-fit-vs-test.png`, with print versions in `figures/print/`. `real_data.py` fixes its numerical environment before NumPy loads (NumPy without its AVX-512 kernels, OpenBLAS on its Haswell kernels, one thread), so the tables are the same on Intel and AMD machines with AVX2. Two local runs on 14 December 2026 gave byte-identical tables and printed output.

## Reproduction

Python 3.13 (local run 3.13.5); pinned dependencies in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
mkdir -p expected
cp results.csv selected.csv effects.csv expected/
python experiment.py > reproduced.txt
python verify_results.py expected .
```

On Windows PowerShell use `$env:OPENBLAS_NUM_THREADS = '1'`, `$env:OMP_NUM_THREADS = '1'`, `$env:MKL_NUM_THREADS = '1'`. Eight tests cover simulator properties, Bures identities/descent, means-only ridge irrelevance, independent probe/release and prefix agreement, matched-size gap, exact-copy attack control, validation-only selection and factorial effects. CI checks 1,600 result rows, 160 selection rows, 840 contrast rows, exact identifiers/accepted-step counts and numeric agreement (absolute tolerance 5e-6, relative tolerance 1e-6), and requires all four figures. Local reruns and hosted cross-runner validation are distinct.

- `experiment.py`, `flow.py`: simulators, paired transport paths, selection, diagnostics, factorial effects and plots.
- `tests/test_experiment.py`, `verify_results.py`: numerical and reproducibility checks.
- `results.csv`, `selected.csv`, `effects.csv`, `output.txt`: deterministic evidence and summary.
- `real_data.py`, `tests/test_real_data.py`, `verify_real.py`, `real-results.tsv`, `real-selected.tsv`, `real-effects.tsv`, `real-output.txt`, `figures/real-*.png`: the real-data validation.
- `figures/generalisation-paths.png`: matched-size train and held-out path averages over balanced rank/width cells and five seeds.
- `figures/fidelity-disclosure.png`: terminal grid points, coloured by ridge; points within seed are paired.
- `figures/validation-selection.png`: controls and validation-selected policies, seed-level points.
- `figures/factorial-effects.png`: five-seed mean terminal factorial effects (different scales per panel; numerical values shown).

## Print figures

`figures_print.py` draws the original figures again for print, as `figures/print/<name>.pdf` (generalisation-paths, fidelity-disclosure, validation-selection and factorial-effects): 4.6 inches wide, 7 pt type, no title or credit, readable in greyscale. `experiment.py` calls it after the Medium figures, with the same results and draws, so the PNGs in `figures/`, the tables and the printed output are unchanged, and CI checks that each PDF is produced. Added on 17 December 2026 for the book edition of the series.

The real-data stage draws its own print figures in `real_data.py`. On 17 December 2026 the print layout of `real-policies` and `real-fit-vs-test` was revised: the policies on the vertical axis, so that their names are set horizontally once, and in the second figure one x label and one legend above the panels instead of four labels that ran into each other and a legend over the points. The PDFs were redrawn by a full rerun of `real_data.py`, whose results and printed summary matched the committed ones. The Medium PNGs are unchanged.

