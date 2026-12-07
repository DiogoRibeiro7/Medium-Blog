# Historical numerical and manuscript-to-results audits

This archive preserves nine historical reports verbatim (apart from trailing whitespace), including numerical corrections, earlier failures, limitations and the evidence available at each audit date. The [consolidated reproducibility audit](REPRODUCIBILITY_AUDIT.md) and [series archive inventory](SERIES_ARCHIVE_INVENTORY.md) describe the later numerical and structural verification scope. Manuscript-to-results checks are distinct from computational reproduction and from claims-to-evidence review. References to manuscript files in these historical reports describe their locations at the time of the audit; current manuscripts are maintained in the private editorial repository, as described in the [ledger guide](REFERENCE_LEDGER_README.md).

## Original reports

- [AUDIT_MANUSCRIPT_RESULTS_11_15.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/f8b4bd3cbc6d4df888d1f1546db749f6a577db15/causal_inference_statistics/AUDIT_MANUSCRIPT_RESULTS_11_15.md)
- [AUDIT_MANUSCRIPT_RESULTS_16_20.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/f8b4bd3cbc6d4df888d1f1546db749f6a577db15/causal_inference_statistics/AUDIT_MANUSCRIPT_RESULTS_16_20.md)
- [AUDIT_MANUSCRIPT_RESULTS_1_5.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/f8b4bd3cbc6d4df888d1f1546db749f6a577db15/causal_inference_statistics/AUDIT_MANUSCRIPT_RESULTS_1_5.md)
- [AUDIT_MANUSCRIPT_RESULTS_6_10.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/f8b4bd3cbc6d4df888d1f1546db749f6a577db15/causal_inference_statistics/AUDIT_MANUSCRIPT_RESULTS_6_10.md)
- [AUDIT_PARTS_11_15.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/f8b4bd3cbc6d4df888d1f1546db749f6a577db15/causal_inference_statistics/AUDIT_PARTS_11_15.md)
- [AUDIT_PARTS_16_18_20.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/f8b4bd3cbc6d4df888d1f1546db749f6a577db15/causal_inference_statistics/AUDIT_PARTS_16_18_20.md)
- [AUDIT_PARTS_16_20.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/f8b4bd3cbc6d4df888d1f1546db749f6a577db15/causal_inference_statistics/AUDIT_PARTS_16_20.md)
- [AUDIT_PARTS_6_10.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/f8b4bd3cbc6d4df888d1f1546db749f6a577db15/causal_inference_statistics/AUDIT_PARTS_6_10.md)
- [AUDIT_PARTS_8_10.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/f8b4bd3cbc6d4df888d1f1546db749f6a577db15/causal_inference_statistics/AUDIT_PARTS_8_10.md)

---

<!-- Original file: AUDIT_MANUSCRIPT_RESULTS_11_15.md -->

# Manuscript-to-results audit: Parts 11–15

Audit date: 2026-10-24.

This review compares the displayed manuscript tables and key numerical prose with the committed experiment outputs. Numeric values are assessed at the printed number of decimal places; all results belong to synthetic Monte Carlo studies rather than external datasets.

| Part | Archived evidence | Finding |
| --- | --- | --- |
| 11 — Sequential G-formula | `part11/results.csv` | Mean, bias, SD and RMSE for all three methods agree |
| 12 — Heterogeneous treatment effects | `part12/results.csv` | CATE MSE/bias, selected-policy benefits, SD and subgroup effects agree |
| 13 — Double machine learning | `part13/results.csv` and `part13/validation_results.csv` | Original benchmark prose agrees with 20-replication archive; 1,000-replication addendum table agrees with validation archive |
| 14 — Bayesian causal inference | `part14/results.csv` | Posterior means/SD and interval coverage for the **weak-prior (precision 0.1)** settings displayed in tables agree |
| 15 — Marginal structural models | `part15/results.csv`; MSM audit addendum | Main IPW, G-computation, conventional adjustment, bias, SD, RMSE and ESS values agree |

## Special considerations

Part 13 contains **two distinct numerical investigations**. The original `experiment.py` produces `results.csv` with 20 replications per linear/nonlinear design. The separate `validate_nuisance_basis.py` produces `validation_results.csv` with 1,000 replications per design and different nuisance specifications. The later addendum must not be mistaken for a rerun of boosting. Its tabulated values (linear 1.0017/0.0349; nonlinear correct-basis 1.0001/0.0369; nonlinear oracle 1.0001/0.0359) agree with the validation CSV.

Part 14's displayed posterior tables refer to prior precision 0.1. In particular, at n=5000 unadjusted mean 2.0008 and SD 0.0173, and adjusted mean 1.0011 and SD 0.0141. The archived results for other prior strengths are not omitted errors; they are discussed outside those tables.

Part 15's explicit saturated-MSM audit is an algebraic equivalence demonstration rather than new independent evidence. The main manuscript's effect table agrees with the original simulation, while the addendum documents the separate validation output.

## Scope and limits

No stale numerical cells were found in the **primary Markdown tables inspected**. This is not a mechanical proof that every numerical statement throughout all manuscript prose, mathematical equations and references has been cross-checked. It is also not a full external bibliographic audit, causal-identification review or figure validation. No experiment outputs or scientific claims were changed in this PR.

Next: perform the same structured manuscript-to-CSV check on Parts 16–20; then independently verify citations and generate reproducible figures.

---

<!-- Original file: AUDIT_MANUSCRIPT_RESULTS_16_20.md -->

# Manuscript-to-results audit: Parts 16–20

Audit date: 2026-10-26.

This review checks the primary numerical manuscript tables, key numerical prose, and archived `results.csv` values, with decimal rounding and percentage conversion respected.

| Part | Evidence | Assessment |
| --- | --- | --- |
| 16 — Sensitivity analysis | Four hidden-confounding strengths, observed-only/oracle estimates, model SE and coverage | Consistent |
| 17 — Negative controls and falsification | Target, negative-control outcome, and placebo-exposure means/RMSE/rejection rates | Consistent |
| 18 — Missing outcomes | MCAR/MAR/MNAR effect estimates and RMSE for all approaches | Consistent |
| 19 — External validity and transportability | No Markdown numerical tables; verified corrected key prose numbers against archived CSV | Consistent for inspected claims |
| 20 — Causal decisions | Policy selected benefit, SD, population gain and regret | Consistent |

## Part 19: post-correction figures

The current archive reports transported estimate 2.0040892 for the measured modifier (target 2); 0.9922793 for the omitted modifier (stipulated target 2); 2.5024351 for limited-overlap full target (target 2.5); and 1.7498609 for supported target (target 1.75). Their corresponding rounded prose values 2.0041, 0.9923, 2.5024 and 1.7499 are consistent. The hidden target-modifier shift remains a stipulated causal assumption, not measured target data.

## Part 20: primary benchmark versus pending stress test

The primary policy table reports high-risk selected benefit −1.6003, random 0.5011, estimated benefit 2.5989 and oracle 2.5989, matching the archived results at four decimals. Population gains and regrets agree after rounding. The appended audit note describes a **separate planned nonlinear policy stress test**, but its `validation_results.csv` has not been verified in this review. Therefore the primary benchmark is consistent, while the additional stress test is **not publication-ready evidence** until executed and checked.

## Scope and limitations

This review does not certify all numerals embedded in every prose sentence, formula, bibliographic citation or source-code comment. It does not independently verify causal identification assumptions. No corrections to the primary manuscript tables or archived numerical outputs were required in this batch.

With the preceding audits, all twenty articles have now had their main reported numerical results compared with their stored simulation outputs. Remaining work includes a publication-wide bibliography audit, consistent mathematical notation and generation of figures from executable sources. A clean checkout and CI reproduction test should still be performed before publication.

---

<!-- Original file: AUDIT_MANUSCRIPT_RESULTS_1_5.md -->

# Manuscript-to-results audit: Parts 1–5

Audit date: 2026-10-24.

Inspected each `article.md` and corresponding archived `results.csv` in Parts 1–5. The published primary estimate and RMSE tables agree with the CSV values at their stated precision.

| Part | Main article tables | Assessment |
| --- | --- | --- |
| 1 | Sample-size estimates; estimator RMSE, SE and coverage | Consistent |
| 2 | Observational and randomized estimates; RMSE, SE and coverage | Consistent |
| 3 | Matched and unadjusted estimates; retained fraction and balance | Consistent |
| 4 | IPW/Hájek/clipped means; RMSE and effective sample size | Consistent |
| 5 | Adjusted and unadjusted slopes across causal structures and sample sizes; RMSE | Consistent |

Not every archived diagnostic is printed in the manuscript. For example, some CSVs include simulation SD or bias alongside primary results. Absence of a CSV value from the article is not a numerical disagreement.

The `check_manuscript_tables.py` command provides a *conservative screening check* for four-decimal Markdown table values. It does not understand the mapping between a row and a statistical estimand, does not validate prose values, and cannot replace the manual audit. Formula constants and theoretically defined true effects may not be present among simulated metrics. Do not interpret a screening pass as independent proof of every causal claim.

Next: audit the numerical assertions of Parts 6–20, including prose and derived values, with explicit row/metric matching. After that, check references and figures.

---

<!-- Original file: AUDIT_MANUSCRIPT_RESULTS_6_10.md -->

# Manuscript-to-results consistency audit: Parts 6–10

Date: 2026-10-24.

Compared the main numerical Markdown tables in each article with its committed `results.csv`, accounting for rounding and percentage formatting.

| Part | Finding |
| --- | --- |
| 6 — Difference-in-Differences | Primary DID and placebo tables consistent |
| 7 — Instrumental Variables | Five residual stale table entries corrected after prior IV rerun |
| 8 — Regression Discontinuity | Three bandwidth comparison tables consistent after rounding |
| 9 — Synthetic Controls | Three scenario estimator comparison tables consistent |
| 10 — Doubly Robust Estimation | Four specification tables consistent |

Part 7 retained old ordinary least squares means, a median IV entry, first-stage F and percentile values despite the earlier correction to the IV estimates. They have been aligned with the archived current simulation results:

- Moderate valid OLS: 1.4776 (not 1.4782); IV 95th percentile: 1.2030 (not 1.2227)
- Weak valid OLS: 1.4962 (not 1.4971)
- Strong invalid OLS: 1.4332 (not 1.4326); median IV: 1.3027 (not 1.3018); F: 498.6 (not 499.9); 5th/95th percentiles: 1.2299/1.3639 (not 1.2387/1.3537); IV RMSE: 0.3021 (not 0.3023)

These corrections change tables only and do not alter causal assumptions or simulation code. The historical note recording the old weak-instrument estimates is intentionally retained.

## Scope

This confirms published primary Markdown tables against their matching CSV metrics and checks selected surrounding numerical prose. It is not a proof that every mathematical claim or every number elsewhere in prose is correct. Further prose-wide semantic checks, bibliography validation and figure generation remain.

---

<!-- Original file: AUDIT_PARTS_11_15.md -->

# Numerical reproducibility audit — Parts 11–15

Audit date: 2026-10-22.

The Monte Carlo calculations of Parts 11–15 were independently reproduced locally from the GitHub-connected source definitions, using the same simulation parameters, sampling sequence and random seeds. Calculations were compared with the committed `results.csv` files.

## Results

| Part | Method | Archived mean | Reproduced mean | Status |
| --- | --- | ---: | ---: | --- |
| 11 | Sequential G-formula | 3.3671417288 | 3.3671417288 | PASS |
| 11 | Omit intermediate confounder | 4.1142409288 | 4.1142409288 | PASS |
| 11 | Conventional adjustment | 1.8065828581 | 1.8065828581 | PASS |
| 12 | Random policy | 0.4987221442 | 0.4987221442 | PASS |
| 12 | Baseline-risk policy | -0.7076956626 | -0.7076956626 | PASS |
| 12 | Linear CATE policy | 2.6439433491 | 2.6439433491 | PASS |
| 12 | Quadratic CATE policy | 2.6439911936 | 2.6439911936 | PASS |
| 12 | Oracle policy | 2.6440316114 | 2.6440316114 | PASS |
| 13 | Linear design, linear DML | 0.9953911629 | 0.9953911629 | PASS |
| 13 | Nonlinear design, boosted DML | 1.3601245806 | 1.3601245806 | PASS |
| 13 | Nonlinear design, no cross-fitting | 1.3042915561 | 1.3042915561 | PASS |
| 14 | n=5000, unadjusted, weak prior | 2.0007879807 | 2.0007879807 | PASS |
| 14 | n=5000, adjusted, weak prior | 1.0011447419 | 1.0011447419 | PASS |
| 15 | Sequential IPW | 3.3539826283 | 3.3539826283 | PASS |
| 15 | G-formula | 3.3570932694 | 3.3570932694 | PASS |
| 15 | Conventional adjustment | 1.7973158538 | 1.7973158538 | PASS |

Additional checks: all Part 12 CATE prediction errors and subgroup effects reproduced; Part 14 Gaussian posterior output for all sample sizes and prior strengths reproduced under the factorial simulation; Part 15 effective sample sizes reproduced (503.9524824 and 299.4496171, to floating-point tolerance). All Part 13 methods in both designs were reproduced.

## Scope and limitations

These are independent local reproductions of the statistical calculations represented in the repository scripts; GitHub source was inspected through the connected repository, then the calculations were reconstructed in local standalone scripts. The container could not fetch the repository directly through `raw.githubusercontent.com`. The check is therefore **not** a byte-for-byte execution of the entire checked-out repository or a CI pass.

Numeric matches were checked at the displayed precision; no changes to `experiment.py`, `results.csv`, or manuscript numerical statements are proposed.

This check does not establish validity of causal identification assumptions, verify all citations, audit figures, or certify manuscript prose. The series audit should next reproduce Parts 16–20 and then independently check manuscript tables, references and publication figures.

---

<!-- Original file: AUDIT_PARTS_16_18_20.md -->

# Reproducibility audit — Parts 16–18 and 20

Audit date: 2026-10-23.

These four Monte Carlo experiments have now been independently reproduced using the source equations and seed from the repository, with NumPy 2.3.5, SciPy and scikit-learn in a local Python environment (`OPENBLAS_NUM_THREADS=1`). The archived results were compared at the reported precision.

| Part | Scenarios | Reproductions | Status |
| --- | ---: | ---: | --- |
| 16 — Unmeasured confounding sensitivity | 4 strengths × 2 estimators | 400 datasets per strength | PASS |
| 17 — Negative controls / placebo | 3 causal structures × 3 tests | 500 datasets per structure | PASS |
| 18 — Missing outcomes | 3 observation mechanisms × 4 estimators | 300 datasets per mechanism | PASS |
| 20 — Treatment allocation | 4 policy rules | 500 independent training/test experiments | PASS |

Selected independently verified values:

| Part | Metric | Reproduced mean | Archived mean |
| --- | --- | ---: | ---: |
| 16 | Observed-only, hidden strength 1.0 | 1.7492655921 | 1.7492655921 |
| 16 | Oracle-adjusted, strength 1.0 | 1.0008521670 | 1.0008521670 |
| 17 | Shared confounder, negative control | 0.5010683333 | 0.5010683333 |
| 17 | Outcome-specific confounder, negative control | -0.0001512614 | -0.0001512614 |
| 18 | MAR complete case | 0.9956588372 | 0.9956588372 |
| 18 | MNAR response IPW | 0.9685150427 | 0.9685150427 |
| 20 | Baseline-risk policy value per treated person | -1.6002624802 | -1.6002624802 |
| 20 | Estimated-benefit policy value | 2.5989457476 | 2.5989457476 |

All reported mean and RMSE values for Part 16, all mean/RMSE/rejection values for Part 17, all mean/RMSE combinations for Part 18 and all mean/SD policy rankings for Part 20 matched the stored CSV to displayed precision.

## Scope

The simulations were reconstructed from the current GitHub-connected source definitions and independently run locally. This is not a byte-for-byte execution of an entire repository checkout or a CI certification. The validation checks reproducibility of the specific numerical comparisons, not identification assumptions or bibliography. Part 19 was corrected separately in PR #248 and is outside this four-part numerical rerun.

## Next audit phase

A numerical result matching its archive does not prove that every numeric assertion in the article matches the archive. Audit all 20 manuscripts against their committed CSVs, verify the scholarly references and prepare figures from reproducible source data. In particular, retain the distinction between a mathematically stipulated effect and a measured empirical effect.

---

<!-- Original file: AUDIT_PARTS_16_20.md -->

# Reproducibility audit — Parts 16–20

Audit date: 2026-10-22.

All five committed experiment scripts and archived result schemas were inspected.

## Confirmed problem and correction: Part 19

The exact Part 19 source model was re-executed locally with seed 20261018, 400 repetitions, and the same sample sizes. The previously archived CSV did not match the present script. Its nonoverlap full-target row also labelled the target as 2 rather than 2.5, while calculating a bias inconsistent with that label.

Corrected results include:

| Scenario and estimand | Correct target | Reproduced mean |
| --- | ---: | ---: |
| Measured modifier: transported | 2 | 2.00408922 |
| Omitted modifier: trial | 1 | 0.99575874 |
| Omitted modifier: transported | 2 (stipulated) | 0.99227935 |
| Nonoverlap: full target | 2.5 | 2.50243513 |
| Nonoverlap: support-restricted | 1.75 | 1.74986085 |

The archived Part 19 CSV and manuscript numerical references have been updated accordingly. The unobserved target modifier shift in the omitted-modifier scenario remains an analytical assumption; it is not recovered from measured target covariates.

## Parts 16–18 and 20

The scripts and archived CSVs have been inspected for their structure and causal targets, but **no completed independent Monte Carlo rerun is certified here**. These parts must remain pending until the exact scripts have been executed in a controlled environment and results compared against the archive. Do not report the full-series audit as completed based on this PR.

## Next steps

Run the existing reproduction checker on Parts 16–20, check every generated CSV column, and resolve any discrepancies before publication. Then proceed with manuscript-to-result crosschecks and bibliography verification.

---

<!-- Original file: AUDIT_PARTS_6_10.md -->

# Reproducibility check: Parts 6–7

Date: 2026-10-22. The source scripts and archived CSVs were inspected from `main`. Independent local execution reconstructed their published data-generating logic and used the original NumPy RNG seed and sampling order.

## Part 6: PASS

All three Difference-in-Differences scenarios reproduce the archived Monte Carlo metrics at machine precision (mean, bias, sample SD, mean SE, coverage, placebo mean and placebo rejection rate). In particular: parallel mean -0.9951334883981987 and coverage 0.954; diverging post-trend mean -0.24685915641048692; anticipation mean -0.5977422112290203.

## Part 7: FAIL — investigate before changing results

The first (strong valid) instrument scenario exactly matches the archived mean OLS 1.3323106385483539 and IV 0.9983553815989099. Subsequent scenarios diverge despite preserving a single RNG stream and the published structural formula, suggesting an archived-results/script-history mismatch requiring a fresh run of the exact committed script.

Selected independently reproduced values:

| Design | Method | Archived mean | Independent mean | Archived RMSE | Independent RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| Valid strong | IV | 0.9983554 | 0.9983554 | 0.0434282 | 0.0434282 |
| Valid moderate | IV | 0.9862815 | 0.9910485 | 0.1628468 | 0.1525208 |
| Valid weak | IV | 0.4766103 | 1.1289835 | 8.7481763 | 3.2619814 |
| Invalid strong | IV | 1.2999088 | 1.2993055 | 0.3023362 | 0.3020675 |

Weak-IV mean/RMSE are especially sensitive to extreme sample ratios; this discrepancy is substantive for the numerical discussion. Do **not** treat the stored weak-IV results as independently reproduced until the exact script rerun and package versions have been verified.

## Remaining

Parts 8–10 have not been rerun in this PR. No publication clearance is claimed. Use `causal_inference_statistics/audit_reproducibility.py --parts 6 7 8 9 10` in a pinned environment and investigate rather than silently replacing archived results.

---

<!-- Original file: AUDIT_PARTS_8_10.md -->

# Reproduction audit: Parts 8–10

Date: 2026-10-22. Archived CSVs and experiment scripts were inspected from the connected GitHub repository. The computations were independently executed locally with Python, NumPy 2.3.5, SciPy 1.17.0 and scikit-learn 1.8.0, with `OPENBLAS_NUM_THREADS=1`.

| Part | Rows | Status | Maximum observed difference in numeric fields |
| --- | ---: | --- | ---: |
| 8 — Regression discontinuity | 12 | PASS | 0 |
| 9 — Synthetic controls | 9 | PASS within tolerance | 2.08e-9 |
| 10 — Doubly robust estimation | 16 | PASS | 0 |

## Verification method

For Part 8, the original script in the previously assembled Part 8 package was executed in an isolated directory. For Parts 9 and 10, the current GitHub source was examined and its computations reproduced locally in standalone scripts with the same data-generating steps, estimators, random seeds and replication counts. The resulting CSV columns and all numeric values were compared with the repository's archived CSVs.

Part 9 uses SLSQP numerical optimization; differences at the 1e-9 level are below the series checker tolerance of 1e-8. All nine rows matched within that tolerance. Part 10 matched all 16 rows exactly at the recorded numeric precision.

## Scope

This is a numerical reproduction check of archived tables, not yet a full verification of all prose claims, scientific assumptions, citation metadata or publication figures. Part 9 and 10 checks use faithful reconstructed scripts rather than a byte-for-byte download of the GitHub source into the local runner; clean-environment execution of the exact repository checkout remains useful before final publication.

No experiment definitions or archived outcomes require revision on the basis of these checks. Parts 11–20 remain on the reproduction schedule.

