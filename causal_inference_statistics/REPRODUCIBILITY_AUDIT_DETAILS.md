# Detailed numerical reproducibility audits

This document collects the five independently executed primary-experiment audit reports for Parts 1–20. The [consolidated reproducibility audit](REPRODUCIBILITY_AUDIT.md) summarizes the audited coverage, including the separately verified Part 13 nuisance validation. The [archive inventory](SERIES_ARCHIVE_INVENTORY.md) distinguishes those 21 reproduced tables from the full set of 32 archived tables. The historical statements below are retained as written, including the earlier limitations on Part 13 validation.

## Original reports

- [Foundations — original report](https://github.com/DiogoRibeiro7/Medium-Blog/blob/e029cad72a290fa39ffa488c6867f03100bc0006/causal_inference_statistics/FOUNDATIONS_REPRODUCIBILITY_AUDIT.md)
- [Identification — original report](https://github.com/DiogoRibeiro7/Medium-Blog/blob/e029cad72a290fa39ffa488c6867f03100bc0006/causal_inference_statistics/IDENTIFICATION_REPRODUCIBILITY_AUDIT.md)
- [Longitudinal — original report](https://github.com/DiogoRibeiro7/Medium-Blog/blob/e029cad72a290fa39ffa488c6867f03100bc0006/causal_inference_statistics/LONGITUDINAL_REPRODUCIBILITY_AUDIT.md)
- [Advanced — original report](https://github.com/DiogoRibeiro7/Medium-Blog/blob/e029cad72a290fa39ffa488c6867f03100bc0006/causal_inference_statistics/ADVANCED_REPRODUCIBILITY_AUDIT.md)
- [Sensitivity — original report](https://github.com/DiogoRibeiro7/Medium-Blog/blob/e029cad72a290fa39ffa488c6867f03100bc0006/causal_inference_statistics/SENSITIVITY_REPRODUCIBILITY_AUDIT.md)

---

## Foundations audit

<!-- Original file: FOUNDATIONS_REPRODUCIBILITY_AUDIT.md -->

# Computational reproducibility audit — Causal Inference Parts 1–5

Date: 1 November 2026.

## Scope and environment

The committed experiment scripts for Parts 1–5 were run independently with Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Each simulation was run in its own temporary directory, and every regenerated CSV cell matched the corresponding committed `results.csv`, including the published decimal rounding. No experiment scripts or original results were changed.

| Part | Experiment | Replications and sizes | Regenerated rows | Outcome |
| --- | --- | --- | ---: | --- |
| 1 | Unadjusted/adjusted OLS versus randomization | 1,000 at n=100, 1,000, 10,000 | 9 | Exact committed CSV match |
| 2 | Selection and randomization with HC2 errors | 1,000 at n=200, 1,000, 5,000 | 9 | Exact committed CSV match |
| 3 | Propensity-score matching and hidden confounding | 300 per hidden-confounding scenario, n=1,500 | 10 | Exact committed CSV match |
| 4 | IPW, Hájek normalization and propensity clipping | 300 per overlap-strength scenario, n=1,500 | 30 | Exact committed CSV match |
| 5 | Adjustment for confounders, colliders, mediators, irrelevant controls | 1,000 at n=200, 1,000, 5,000 | 24 | Exact committed CSV match |

## Independent verification

From the repository root, run:

```bash
python verify_foundations_results.py
python verify_foundations_results.py --recompute
```

The first command only needs the Python standard library. It checks row counts, combinations of simulation conditions, sample-size metadata, reported bias identities and coverage values where applicable. The second runs all five original experiments with the numerical dependencies installed and checks every CSV field against the committed output. Runs are isolated: the source and published result files are not overwritten.

The comparator explicitly understands the intentional `nan` entries in Part 4, where an RMSE of an effect estimator is not meaningful for diagnostic quantities such as effective sample size or maximum weight. It also preserves rounding tolerance for Parts 1–4, which print four-decimal summaries.

## Scientific interpretation and limits

- Part 1 isolates confounding bias relative to both adjustment and randomized treatment.
- Part 2 demonstrates why treatment selection can reverse the sign of an observational association, while randomization and covariate adjustment recover the simulated effect.
- Part 3 explicitly includes hidden confounding; a close propensity-score match on observed covariates need not remove bias from an unobserved variable.
- Part 4 distinguishes weight instability from trimming-induced bias under deteriorating overlap; the diagnostics are not themselves treatment-effect estimates.
- Part 5 contrasts adjustment sets across distinct causal structures. The total-effect target changes in the mediator scenario, so the conditional direct coefficient should not be treated as the same estimand.

Reproducing the same seeded experiment establishes computational reproducibility in this environment. It does not substitute for evaluating sensitivity to different seeds, data-generating processes, misspecified propensity models, alternative coverage definitions, or finite-sample uncertainty.

---

## Identification audit

<!-- Original file: IDENTIFICATION_REPRODUCIBILITY_AUDIT.md -->

# Computational reproducibility audit — Causal Inference Parts 6–10

Audit performed: 2 November 2026.

The original seeded experiments for Parts 6–10 were independently executed in temporary directories using Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. All 48 regenerated CSV rows agreed with the committed outputs, including individual numeric cells. The original experiment sources and their published results were not modified.

| Part | Method | Experimental conditions | Rows | Check |
| --- | --- | --- | ---: | --- |
| 6 | Difference-in-differences | parallel trend, post-period differential trend, anticipation | 3 | Passed |
| 7 | Instrumental variables | strong, moderate, weak, and exclusion-violating instruments; OLS/IV | 8 | Passed |
| 8 | Regression discontinuity | three data-generating scenarios × four bandwidths | 12 | Passed |
| 9 | Synthetic controls | stable, latent post-shift, anticipation × three estimators | 9 | Passed |
| 10 | Cross-fitted augmented IPW | correct/incorrect propensity and outcome nuisance models × four estimators | 16 | Passed |

## Reproduction commands

From repository root:

```bash
python verify_identification_results.py
python verify_identification_results.py --recompute
```

The default mode validates committed table structure, unique simulation conditions, replication counts, causal targets, bias identities and relevant probability/quantile ranges, using only the standard library. The full mode requires NumPy, SciPy and scikit-learn, executes the complete Monte Carlo experiments, and compares every regenerated CSV field against its committed counterpart to a tolerance of `1e-8`. Each experiment runs from its own temporary copy to avoid overwriting published results.

## Scientific interpretation

- Part 6: A pre-treatment placebo comparison is not a test of the unobserved post-treatment parallel-trends counterfactual. In particular, a differential trend appearing only after treatment can evade a pre-period placebo.
- Part 7: Instrument strength is distinct from the exclusion restriction. Even a strong first stage does not establish instrument validity; weak-instrument finite-sample bias must be interpreted separately.
- Part 8: Numerical stability across bandwidths is evidence about this specific simulation, not proof that continuity or no-sorting assumptions hold for observational data.
- Part 9: A good pre-period synthetic-control fit is necessary but not sufficient to justify the post-treatment counterfactual. Latent shifts and anticipation remain threats.
- Part 10: Double robustness depends on at least one correctly specified nuisance component, positivity, and appropriate estimation conditions. Cross-fitting reduces overfitting-related bias but does not repair violations of identification assumptions.

Exact computational reproduction establishes a dependable baseline for the article's numerical examples. It does not establish external validity or sensitivity robustness across different random seeds, environments, data-generating mechanisms or model specifications.

---

## Longitudinal audit

<!-- Original file: LONGITUDINAL_REPRODUCIBILITY_AUDIT.md -->

# Longitudinal simulation reproducibility audit (Parts 11 and 15)

This audit independently reran the committed experiments on 1 November 2026 using Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0.

## Structural target

The two experiments share a two-decision data-generating model, with the intermediate confounder satisfying `L1 = 0.8 L0 + 1.2 A0 + noise` and the outcome `Y = 1 + 0.5 L0 + 1.3 L1 + 0.7 A0 + 1.1 A1 + noise`. Under the sustained treatment interventions `(A0,A1)=(1,1)` versus `(0,0)`, the total contrast is

`0.7 + 1.1 + 1.3 × 1.2 = 3.36`.

This includes the mediated effect of the first treatment via `L1`. A conditional outcome regression coefficient sum estimates a different quantity and therefore cannot be interpreted as the total sustained-regime effect.

## Independently reproduced summaries

| Estimator | Part 11 (300 × 2,000) | Part 15 (160 × 2,200) |
| --- | ---: | ---: |
| Correct sequential g-formula | 3.3671417288 | 3.3570932694 |
| Inverse-probability weighted sustained regime | — | 3.3539826283 |
| Naive/direct conditional coefficient sum | 1.8065828581 | 1.7973158538 |
| Deliberately misspecified g-formula (omits L1) | 4.1142409288 | — |
| Effective sample size, treated regime (1,1) | — | 503.9524824272 |
| Effective sample size, untreated regime (0,0) | — | 299.4496171163 |

Every numeric cell in both generated tables matched the committed `results.csv` files on the local run. No result was changed as part of this audit.

## How to verify

Run from the repository root:

```bash
python verify_longitudinal_results.py
python verify_longitudinal_results.py --recompute
```

The first command uses only the Python standard library and validates estimator labels, simulation dimensions, the structural truth, bias and RMSE arithmetic, reported empirical quantiles and effective-sample-size fields. The second command additionally requires NumPy, SciPy and scikit-learn; it runs the complete simulations using temporary copies of the scripts and compares the regenerated CSVs to committed results to a numerical tolerance of `1e-8`. Existing committed outputs remain untouched.

## Interpretation and limits

- The deterministic match supports computational reproducibility of the published numbers in the tested environment. It does not, by itself, establish robustness to model misspecification, extreme weights, alternate data-generating processes or other software versions.
- Part 15 estimates the sustained-regime contrast with normalized inverse-probability weights, not a fitted marginal structural model coefficient from a separate weighted regression; the article should preserve that distinction.
- Both experiments employ correctly specified parametric nuisance models for the main estimators. Their relative performance in this demonstration should not be generalized to arbitrary observational studies.

---

## Advanced audit

<!-- Original file: ADVANCED_REPRODUCIBILITY_AUDIT.md -->

# Computational reproducibility audit — Causal Inference Parts 12–14

Audit date: 2 November 2026.

The three main seeded simulations were independently rerun under Python 3.12, NumPy 2.3.5 and scikit-learn 1.8.0. All **37 rows** of the regenerated `results.csv` outputs agreed numerically with their committed versions. The experiment scripts and published tables were left unchanged.

| Part | Model | Rows | Reproduction |
| --- | --- | ---: | --- |
| 12 | Heterogeneous treatment effects, held-out treatment allocation and group effects | 11 | Passed |
| 13 | Cross-fitted partially linear double machine learning | 8 | Passed |
| 14 | Gaussian Bayesian regression under observational adjustment and prior precision variations | 18 | Passed |

## Reproduce independently

```bash
python verify_advanced_results.py
python verify_advanced_results.py --recompute
```

The default mode uses the standard library to validate unique experimental settings, replication counts, stated effects, bias identities and meaningful probability ranges. The full mode requires numerical dependencies, launches every script in an isolated temporary directory and checks every CSV field to numerical tolerance `1e-8`.

## Statistical interpretation

- Part 12 separates predictive fit from treatment-allocation value. Policies are evaluated on held-out simulated subjects at a fixed treatment capacity; good prediction alone is not equivalent to a beneficial policy.
- Part 13's doubly robust orthogonalization and cross-fitting are evaluated under the script's specific nonlinear and linear nuisance designs. The Monte Carlo differences should not be generalized beyond the data-generating process without sensitivity analysis.
- Part 14 studies regularization and the posterior under an assumed Gaussian likelihood with known observation variances. Posterior concentration does not repair omitted confounding or establish causal identification.

## Scope limitation

Part 13 additionally stores `validation_results.csv`, generated by a separate validation workflow. This audit confirms reproducibility of the main `experiment.py` and `results.csv` pair only. The additional validation artifact remains for a separate audit; it is not implicitly claimed as reproduced.

Exact repeated-seed reproduction supports numerical integrity, not robustness to different seeds, alternative prior models, nuisance learners, positivity violations, selection bias or generalization to observational data.

---

## Sensitivity audit

<!-- Original file: SENSITIVITY_REPRODUCIBILITY_AUDIT.md -->

# Computational reproducibility audit — Causal Inference Parts 16–20

Audit date: 2 November 2026.

All five original seeded simulation scripts were independently executed using Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0. Across **40 published CSV rows**, every regenerated numeric cell matched the committed `results.csv` outputs. Each run took place in a temporary directory; the original scripts and committed results were not changed.

| Part | Experiment | Result rows | Reproduction |
| --- | --- | ---: | --- |
| 16 | Omitted-confounder bias sensitivity and oracle adjustment | 8 | Passed |
| 17 | Negative controls and placebo exposure under three confounding structures | 9 | Passed |
| 18 | Complete-case selection and outcome-missingness correction under MCAR, MAR and MNAR | 12 | Passed |
| 19 | Trial-to-target transportability, hidden effect modification and limited support | 7 | Passed |
| 20 | Capacity-constrained treatment targeting with separate train and test populations | 4 | Passed |

## Independent reproduction

From the repository root:

```bash
python verify_sensitivity_results.py
python verify_sensitivity_results.py --recompute
```

The first command checks unique experimental designs, replication counts, bias identities, meaningful probability ranges and Part 16's analytical omitted-confounder bias formula. It also checks Part 20's population-gain identity, `population gain = capacity × mean benefit`. The full mode requires NumPy, SciPy and scikit-learn; it executes each original Monte Carlo in a temporary directory and compares all output columns against the published CSVs to numerical tolerance `1e-8`.

## Scientific scope and cautions

- Part 16's algebraic bias relation is specific to its assumed linear data-generating model. Sensitivity analyses require defensible ranges for unobserved-confounder strength.
- Part 17 negative-control diagnostics can detect some confounding patterns but are not sufficient to prove exchangeability when tests do not reject their nulls.
- Part 18's missingness mechanisms determine whether selection adjustment is identified. Under MNAR, response weighting based only on measured variables is not generally sufficient.
- Part 19's transportability estimates depend on measuring relevant effect modifiers and maintaining support in the target population; limited support requires explicit restrictions or extrapolation assumptions.
- Part 20's ranking exercise is evaluated on independent simulated test subjects with a fixed treatment budget. Comparing policy benefit is different from estimating the population-average treatment effect.

## Series-wide status

The main `experiment.py` → `results.csv` outputs of Parts 1–20 have now been independently regenerated and compared via these audit batches: Parts 1–5, 6–10, 11 and 15, 12–14, and 16–20. This does **not** establish robustness under new random seeds or causal identification in real observational settings.

Part 13 also includes a separate `validation_results.csv` produced outside its main experiment workflow. That additional artifact remains unverified under these main-output audits and should be investigated separately.

