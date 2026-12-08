# Causal identification and scientific methods review

This document collects two historical scientific reviews covering Parts 1–10. Their findings and proposed follow-ups are retained as originally recorded on 2 November 2026; they are not a current implementation-status tracker. Some recommendations may have been implemented subsequently. See the [archived-results inventory](SERIES_ARCHIVE_INVENTORY.md) for supplemental artifacts and the [claims-to-evidence audit](CLAIM_EVIDENCE_AUDIT.md) for selected claims across Parts 1–20. Numerical reproducibility, identification and scientific validity are distinct.

## Original reports

- [FOUNDATIONS_IDENTIFICATION_REVIEW.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/4ee59b88f3c84f6b74461ede02c4ef71fd24fede/causal_inference_statistics/FOUNDATIONS_IDENTIFICATION_REVIEW.md)
- [IDENTIFICATION_METHODS_REVIEW.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/4ee59b88f3c84f6b74461ede02c4ef71fd24fede/causal_inference_statistics/IDENTIFICATION_METHODS_REVIEW.md)

---

<!-- Original file: FOUNDATIONS_IDENTIFICATION_REVIEW.md -->

# Foundations (Parts 1–5): causal identification and scientific review

Review date: 2026-11-02. Status: **methodological review; recommendations are not yet implemented**.

This complements [the numerical reproducibility audit](REPRODUCIBILITY_AUDIT.md). The underlying CSVs have been reproduced, but agreeing with a fixed-seed simulation is not evidence that the estimand, assumptions, or diagnostics are appropriate for an applied claim.

## Scope and identification ledger

| Part | Claimed estimand / question | What makes the synthetic result identified? | Generalization boundary |
| --- | --- | --- | --- |
| [1 — Omitted-variable bias](part1/article.md) | Effect of a one-unit intervention on continuous treatment X | Structural equations set Y = X + 2U + ε; the effect is exactly 1. Adjusted regression controls the generated common cause U; separately randomized X is independent of U. | U is completely measured for adjustment, disturbances are independent, effect is constant, and the outcome model is linear. The unadjusted slope 2 is an association, not an intervention effect. |
| [2 — Randomization](part2/article.md) | Average binary-treatment effect, −1 | Exactly n/2 assignments are selected without replacement using a random permutation. Assignment is independent of generated baseline prognosis U and errors, establishing exchangeability in the generated study. | No treatment noncompliance, attrition, interference, measurement error, or treatment heterogeneity is simulated. HC2 inference is model-assisted and is not a substitute for a randomization-inference check. |
| [3 — Propensity matching](part3/article.md) | ATT, numerically equal to ATE because effect is constantly 1 | Under observed-only assignment, the model uses measured X for treatment selection and outcome adjustment by matching; under hidden assignment, unmeasured U drives treatment and outcome, violating conditional exchangeability given X. | Measured-variable balance cannot establish absence of hidden confounding; calipers and control reuse change retained population/inference. |
| [4 — IPW and overlap](part4/article.md) | ATE = 1 | In the simulation, treatment follows a logistic function of X and all outcome confounding is observed in X. Both arms have positive theoretical probabilities for finite X. | Near-zero empirical propensity and estimation error create finite-sample instability even with formal positivity. Clipped weights trade variance for bias and may change the effective weighting target. |
| [5 — DAG adjustment](part5/article.md) | Total intervention effect (2 for the mediator scenario; 1 for the other three) | Distinct structural graphs specify confounder, collider, mediator and irrelevant-variable cases. Under those graph assumptions, adjusting for a confounder is appropriate; adjusting for a collider opens a path; adjusting for a mediator excludes an indirect path. | These are constructed DAGs, not graphs learned or validated from observational data. A direct-effect regression coefficient after controlling for a mediator needs separate assumptions to have a general causal interpretation. |

## Concrete findings and follow-up checks

### P1 — Add a balance diagnostic that cannot cancel across replications (Part 3)

**Evidence:** `part3/experiment.py` stores `x_difference`, the *signed* matched-treated-minus-matched-control mean for each replication, and `main()` reports the mean of those signed differences. Positive imbalance in some repetitions can cancel negative imbalance in others. The manuscript describes the post-matching observed-covariate mean difference as approximately zero, which is literally supported by the summary but insufficient as a measure of **typical absolute imbalance**.

**Follow-up:** report mean and upper quantiles of `abs(x_difference)`, preferably standardized by a clearly specified pre-match standard deviation. Add the pre-match standardized difference and the matched treated fraction, and identify whether a caliper changes the ATT target. Compare diagnostics by hidden-confounding scenario. This does not invalidate the unobserved-confounding demonstration, but it makes its measured-balance premise more rigorous.

### P1 — Quantify matching reuse and uncertainty (Part 3)

**Evidence:** nearest-neighbour control matching explicitly uses replacement (`matched_control = sorted_controls[neighbor[keep]]`). The code correctly notes that naïve independent-pair standard errors would be inappropriate, and reports between-replication SD, not a confidence interval for an individual matched estimate.

**Follow-up:** archive the number of distinct controls reused, the maximum multiplicity, treated retention, and empirical replication-level spread; if interval coverage is discussed in future, use an inference procedure appropriate to matching with replacement. Do not label the Monte Carlo between-replication SD as an estimated within-dataset standard error.

### P1 — Separate poor overlap from clipping-induced bias (Part 4)

**Evidence:** `part4/experiment.py` estimates a logistic propensity score from the same data, computes Horvitz–Thompson and Hájek estimates, then clips estimated probabilities to [0.05, 0.95] for a third estimator. The strong-selection scenario exhibits a large clipped-estimator departure from the true ATE.

**Follow-up:** compare estimated versus oracle propensity-weight estimators; report realized tail probabilities and effective sample sizes for both arms; vary clipping levels rather than relying on 0.05 alone. A claim that clipping causes a particular magnitude or direction of bias is specific to this DGP and clipping rule. Distinguish finite-sample performance from a change of target population.

### P2 — Validate uncertainty under the randomization design (Part 2)

**Evidence:** `part2/experiment.py` assigns exactly half the sample via permutation but computes HC2 robust regression standard errors and coverage using a normal 1.96 multiplier.

**Follow-up:** add randomization-based or Neyman variance benchmarks for the unadjusted randomized difference; distinguish conditional finite-population randomization inference from the repeated superpopulation sampling currently simulated. Check that the reported coverage refers to the true constant effect, not a heterogeneous-effect finite-population estimand.

### P2 — Preserve distinctions between total and direct effects (Part 5)

**Evidence:** `part5/experiment.py` sets `y_m = a + m + e_y` and `m = a + e_z`. Under intervention, the total effect is 2. Regression adjustment for m approximately recovers the controlled direct coefficient 1 in this specific additive linear SEM.

**Follow-up:** explicitly state that mediator adjustment estimates the controlled direct coefficient *in this structural model*, not a universally identified natural direct effect. For the collider scenario, include the analytic adjusted coefficient 0.5 as a population benchmark. Mark the DAG arrows as assumptions requiring substantive justification in applications.

### P2 — Interpret precision and coverage for the correct target (Part 1)

**Evidence:** `part1/experiment.py` computes nominal 95% interval coverage around the known causal effect 1. In the confounded unadjusted regression, the estimator is consistent for associational slope 2, not causal effect 1.

**Follow-up:** maintain this distinction whenever discussing “coverage”: causal-effect coverage for the naïve fit is intentionally poor, while an interval could cover its *associational* target accurately. A dual-target table would prevent a reader from interpreting failure to cover 1 as a numerical standard-error defect.

## Prioritized implementation sequence

1. Part 3: absolute standardized mean difference and control-reuse diagnostics; regenerate and independently verify its result table, then adjust the relevant manuscript statements.
2. Part 4: oracle-score versus fitted-score and trimming-sensitivity experiment with separate output artefacts; preserve the original benchmark.
3. Parts 2 and 1: uncertainty/coverage target clarifications and analytic design checks.
4. Part 5: explicit population targets and mediation-identification caveat.

## Review boundary

The audit verifies **logical fit between each script's generated structural model and its causal interpretation** and identifies limitations. It is not a peer review of all cited literature, not an independent validation of a real policy intervention, and not a certification of the full 20-part series. A later review should extend this assumption ledger to Parts 6–20 and check every numerical statement against its cited result row.

---

<!-- Original file: IDENTIFICATION_METHODS_REVIEW.md -->

# Identification methods (Parts 6–10): scientific and implementation review

Review date: 2026-11-02. Status: **findings and follow-up actions; no statistical results changed in this PR**.

The numerical outputs of these articles were independently reproduced in the [identification reproducibility audit](REPRODUCIBILITY_AUDIT_DETAILS.md#identification-audit). Numerical agreement is necessary but does not independently validate identification assumptions, inferential procedures, or manuscript rendering.

## Estimands and design conditions

| Part | Estimand and synthetic design | Identification mechanism | Primary limitation |
| --- | --- | --- | --- |
| [6 — Difference-in-Differences](part6/article.md) | Post-policy ATT of −1; two groups over four periods | In the valid scenario, untreated changes are parallel; the alternative scenarios add a differential post-policy untreated shock (+0.75) or a last-pre-period anticipation effect (−0.4). | A placebo comparison of periods 0→1 cannot test future parallel trends or anticipation in period 2. The placebo is intentionally non-diagnostic for these violations. |
| [7 — Instrumental variables](part7/article.md) | Constant structural effect τ=1 for continuous X; Wald/just-identified IV slope | Z affects X and is independent of unobserved U; valid designs impose no direct Z→Y pathway (δ=0). | Relevance and exclusion are distinct. The weak-instrument ratio has unstable tails, and the F statistic measures relevance, not exogeneity or exclusion. |
| [8 — Regression discontinuity](part8/article.md) | Local cutoff effect of −1 under sharp treatment assignment | Untreated conditional mean must be continuous at the running-variable threshold. Separate-sided local linear regressions approximate the limits. | Bandwidth/curvature trade-off and a constructed untreated-outcome jump at the cutoff; neither shrinking bandwidth nor a precise discontinuity verifies continuity. |
| [9 — Synthetic controls](part9/article.md) | Mean post-treatment effect −2 for one treated unit | The treated unit's untreated path is a stable convex mixture of donors plus noise; weights fitted only on pre-treatment periods. | Stable pre-period fit does not identify a post-period idiosyncratic shock, and anticipation contaminates the training period. One treated unit does not provide conventional independent-unit replication. |
| [10 — Doubly robust AIPW](part10/article.md) | ATE=1 in a nonlinear observed-confounder DGP | Conditional exchangeability and positivity are imposed by the DGP; with adequate nuisance convergence, correct propensity *or* outcome regression supports consistent AIPW. | Double robustness is asymptotic and conditional on identification; cross-fitting alone does not address residual confounding, practically inadequate overlap, or simultaneous misspecification. |

## Specific findings

### P1 — Part 7 has a manuscript math-rendering problem

The retrieved [Part 7 article](part7/article.md) contains displayed equations written as bare bracket lines (`[` and `]`) rather than the escaped math delimiters used elsewhere in the series. Several mathematical commands also appear with missing backslashes, for example `operatorname{Cov}` and `mathrm{OLS}`, and the displayed outcome equation contains an invalid control character before `arepsilon`. This is a rendering/encoding issue independent of the simulation.

**Required follow-up:** inspect the *entire* article for damaged TeX sequences, repair them consistently, validate rendering on the target publication platform (including image alternatives where Medium cannot render LaTeX), and ensure mathematical symbols remain semantically correct. A simple numerical reproduction cannot catch this issue.

### P1 — Part 7: report distributional diagnostics for weak IV

The [simulation](part7/experiment.py) computes the just-identified IV ratio as `Cov(Z,Y)/Cov(Z,X)`. It reports means, medians, quantiles, RMSE and first-stage F, an appropriate starting point. A weak first stage makes the ratio highly non-Gaussian; sample means and RMSE are sensitive to rare near-zero denominators.

**Follow-up:** add first-stage denominator diagnostics, explicitly report the share of replications with small/negative first-stage estimates, and compare weak-IV-robust inference such as Anderson–Rubin with conventional Wald intervals if confidence claims are added. Retain the distinction between instrument relevance and exclusion validity.

### P1 — Part 8: bandwidth selection and inference are a separate question

Part 8 uses predetermined bandwidths. The findings demonstrate the bias–variance trade-off but should not be interpreted as an evaluation of data-driven bandwidth selection. Local-linear confidence intervals under curvature may require bias correction and bandwidth-sensitive inference. The sorting scenario is implemented as an unobserved baseline discontinuity, rather than an observed manipulation process in the running-variable density.

**Follow-up:** distinguish a latent discontinuity from demonstrated manipulation; add density and predetermined-covariate continuity checks as diagnostics only if those data-generating features are explicitly modelled. Consider a bias-corrected interval comparison under curvature.

### P2 — Part 6: placebo timing and anticipation

The [code](part6/experiment.py) checks a placebo change from periods 0→1 while estimation uses the change from periods 2→3. Anticipation is injected at period 2; differential untreated drift is injected at period 3. The placebo's failure to detect either is true by construction. This is a clean *counterexample* to over-interpreting pre-trend tests, not a general power study.

**Follow-up:** add a second diagnostic comparing periods 1→2 to illustrate detection of anticipation, and contrast that with the untestability of a shock first appearing after treatment. Label the second comparison as potentially contaminated, not a clean untreated pre-trend test.

### P2 — Part 9: validation outside the training window

The [synthetic-control implementation](part9/experiment.py) fits simplex-constrained weights on all 24 pre-period observations and computes in-sample pre-treatment RMSPE. It does not report validation-window error or placebo-in-space distributions. The post-treatment shock case demonstrates that even excellent pre-fit cannot exclude a treated-only shock.

**Follow-up:** hold out a pre-treatment validation window for descriptive forecast diagnostics, report pre-fit and holdout errors separately, and consider in-space or in-time placebo distributions. Such checks can challenge extrapolation but cannot prove the stability of the unobserved post-treatment counterfactual.

### P2 — Part 10: robust AIPW claims require careful qualifiers

The [implementation](part10/experiment.py) uses two-fold cross-fitting for both nuisance models and clips estimated propensity to [0.01,0.99]. The “correct” models are correctly specified in functional form in the synthetic DGP. However, finite-sample estimates are not guaranteed unbiased; clipping also modifies the weights where it binds. Simultaneously misspecified models illustrate failure of double robustness, while a near-correct naïve contrast arises from accidental bias cancellation.

**Follow-up:** report clipping frequency and prediction error by nuisance-specification regime, add overlap/small-sample sensitivity, and distinguish orthogonal-score asymptotics from a finite-sample guarantee. If inferential coverage is claimed later, derive appropriate cross-fitted influence-function variance rather than relying on Monte Carlo SD alone.

## Implementation order

1. Correct the Part 7 mathematical source and check Medium-safe rendering.
2. Extend Part 7 with first-stage denominator and weak-IV uncertainty diagnostics.
3. Extend Part 8 with bandwidth and continuity/inference sensitivity, taking care to distinguish an imposed jump from actual sorting.
4. Add timing-aware DID placebos for Part 6.
5. Add synthetic-control pre-treatment holdout diagnostics for Part 9.
6. Add propensity overlap and nuisance-prediction diagnostics for Part 10.

## Scope boundary

This is a code-to-identification review, not a claim of empirical causal validity in employment policy or another real-world setting. The model equations define what can be known in the simulations. The corresponding assumptions remain substantive, generally untestable conditions when working with observational data.

