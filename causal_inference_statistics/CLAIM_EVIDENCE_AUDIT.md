# Causal inference series — selected claims-to-evidence audit

This document collects all four historical claim-evidence reviews across Parts 1–20. These are selected methodological propositions, not exhaustive verification of every manuscript claim, causal assumption or proof. Numerical reproducibility and bibliographic identity checks are separate. The original reports are preserved below with only relative links to the retired files redirected to their immutable original versions, and trailing whitespace normalized.

## Original reports

- [CLAIM_EVIDENCE_AUDIT_PARTS_01_05.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/b51ecf6cfb5778bc6237ff85ac1431945c393a41/causal_inference_statistics/CLAIM_EVIDENCE_AUDIT_PARTS_01_05.md)
- [CLAIM_EVIDENCE_AUDIT_PARTS_06_10.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/b51ecf6cfb5778bc6237ff85ac1431945c393a41/causal_inference_statistics/CLAIM_EVIDENCE_AUDIT_PARTS_06_10.md)
- [CLAIM_EVIDENCE_AUDIT_PARTS_11_15.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/b51ecf6cfb5778bc6237ff85ac1431945c393a41/causal_inference_statistics/CLAIM_EVIDENCE_AUDIT_PARTS_11_15.md)
- [CLAIM_EVIDENCE_AUDIT_PARTS_16_20.md](https://github.com/DiogoRibeiro7/Medium-Blog/blob/b51ecf6cfb5778bc6237ff85ac1431945c393a41/causal_inference_statistics/CLAIM_EVIDENCE_AUDIT_PARTS_16_20.md)

---

<!-- Original file: CLAIM_EVIDENCE_AUDIT_PARTS_01_05.md -->

# Causal inference series: claims-to-evidence audit, Parts 1–5

Date: 2026-10-31.

This is the first **substantive claim audit**, following the 210-reference bibliographic identity check. A reference existing does **not** establish that the article's claim follows from it. The checks below compare a precise methodological proposition in the manuscript with a primary publication's abstract or substantive result. This audit does not claim that the Monte Carlo datasets were regenerated.

## Claim-level evidence matrix

| Part | Manuscript claim / location | Primary source and check | Decision |
| --- | --- | --- | --- |
| 1 | **"Three estimators, three routes through the problem":** random assignment removes systematic confounding by the baseline cause in expectation, conditional on correct implementation. | [Imbens and Rubin (2015)](https://doi.org/10.1017/CBO9781139025751), randomized assignment and potential-outcomes framework. The statement is about the assignment mechanism, not a guarantee of finite-sample balance. | Consistent, with qualification |
| 1 | **"What randomization establishes, and what it does not":** conventional OLS covariate adjustment can worsen precision and conventional standard errors need not provide valid randomization-based uncertainty. | [Freedman (2008)](https://www.sciencedirect.com/science/article/pii/S019688580700005X), original article's findings on bias, precision and standard errors. | Supported |
| 1 | **"What randomization establishes, and what it does not":** fully interacted adjustment can avoid asymptotic precision loss and sandwich uncertainty can be valid under appropriate conditions. | [Lin (2013)](https://doi.org/10.1214/12-AOAS583), original published abstract; specifically asymptotic results. | Supported; asymptotic, not finite-sample guarantee |
| 2 | **"What randomization changes":** random assignment allows intention-to-treat comparisons without assuming a correctly specified outcome regression. | [Imbens and Rubin (2015)](https://doi.org/10.1017/CBO9781139025751), design-based causal inference. This is a design claim conditional on assignment adherence and appropriate measurement. | Consistent, with qualification |
| 2 | **"Adjustment after randomization":** automatic precision gains from un-interacted regression adjustment are not guaranteed. | [Freedman (2008)](https://www.sciencedirect.com/science/article/pii/S019688580700005X). | Supported |
| 2 | **"Adjustment after randomization":** full treatment–covariate interactions and robust uncertainty address key parts of Freedman's critique asymptotically. | [Lin (2013)](https://doi.org/10.1214/12-AOAS583). | Supported; asymptotic limitation essential |
| 3 | **"What a propensity score represents":** true propensity-score adjustment balances observed baseline covariates under the relevant assumptions, not hidden confounders. | [Rosenbaum and Rubin (1983)](https://doi.org/10.1093/biomet/70.1.41), original balancing result. | Supported |
| 3 | **"Why balance must be checked after matching":** propensity-score matching itself is not an automatic guarantee of improved balance or reduced bias. | [King and Nielsen (2019)](https://doi.org/10.1017/pan.2019.11), original critique of commonly used PSM procedures. | Supported; not a universal condemnation of all matching |
| 3 | **"What propensity-score methods can legitimately accomplish":** the ordinary nonparametric bootstrap is not generally valid for nearest-neighbour matching estimators. | [Abadie and Imbens (2008)](https://doi.org/10.3982/ECTA6474), original matching-bootstrap counterexample. | Supported, with estimator-specific scope |
| 4 | **"The causal quantity and the identifying assumptions":** identification with inverse-probability weights requires consistency, conditional exchangeability, positivity and a suitable weight model. | [Cole and Hernán (2008)](https://doi.org/10.1093/aje/kwn164), original overview and assumptions. | Supported |
| 4 | **"Clipping makes the result quieter, not necessarily truer":** weight truncation involves a bias–variance trade-off rather than uniformly improving causal identification. | [Cole and Hernán (2008)](https://doi.org/10.1093/aje/kwn164), discussion of estimated weights and truncation. | Supported; magnitude is simulation-specific |
| 4 | **"Overlap is a feature of the design":** limited overlap can make population-average effects imprecise and motivate analysis in better-supported subpopulations. | [Crump et al. (2009)](https://doi.org/10.1093/biomet/asn055), optimal subsample / overlap treatment. | Supported; target estimand changes on trimming |
| 5 | **"Case two: conditioning on a collider":** conditioning on a common effect can create an otherwise absent association and bias a causal comparison. | [Elwert and Winship (2014)](https://doi.org/10.1146/annurev-soc-071913-043455), original systematic account of endogenous selection bias. | Supported |
| 5 | **"Backdoor paths and adjustment criteria":** admissible controls must be chosen using causal structure; prediction relevance alone does not justify adjustment. | [Pearl (1995)](https://doi.org/10.1093/biomet/82.4.669) and [Cinelli, Forney and Pearl (2024)](https://doi.org/10.1177/00491241221099552), original graphical-control criteria. | Supported |
| 5 | **"Mediators, direct effects and changing the question":** controlling for an intermediate variable may change an estimand from a total to a direct effect, subject to its own assumptions. | [Cinelli, Forney and Pearl (2024)](https://doi.org/10.1177/00491241221099552), distinction among valid and invalid controls. | Consistent; direct-effect identification is not automatic |

**Decision meanings:**

- **Supported:** the cited original publication directly covers the methodological assertion; this does not independently establish numerical results quoted elsewhere in the article.
- **Consistent, with qualification:** the assertion is defensible only with the stated assumptions/scope; not a proof that all readers will interpret those qualifications correctly.
- No record here is labelled "simulation reproduced" or "claim independently derived" without having run the code or worked through a proof.

## Reproducibility claims still open

These quantitative statements are **not closed by the reference audit**. They are synthetic results that need to be compared against the archived experiment scripts, generated data and seeds:

| Part | Article's numerical headline | Verification required |
| --- | --- | --- |
| 1 | At n=10,000: unadjusted coefficient about 2.0005 versus true causal effect 1; adjusted 1.0001, randomized 0.9996. | Re-run the 1,000-replication design for all three sample sizes; reconcile standard errors and tables. |
| 2 | Observational estimate about +1.12 versus true causal effect −1, and randomized estimate near −1. | Re-run all 3,000 simulations; check the estimand and treatment-assignment process. |
| 3 | Matched means 1.0128 (measured-confounding case) versus 2.4294 (hidden confounding), 300 datasets of size 1,500. | Re-run matching, verify caliper/tie handling/replacement policy, and compare balance diagnostics. |
| 4 | Strongest-selection RMSE 0.9013 (ordinary IPW), 0.5892 (Hájek), clipped mean 1.8243. | Re-run weight generation and clipping; confirm normalization and effective-sample-size definitions. |
| 5 | Collider adjustment changes estimate near 1 to near 0.5; mediator adjustment changes total effect near 2 to a direct coefficient near 1. | Re-run four DGPs across three sample sizes, then derive population coefficients algebraically. |

## Editorial follow-up

1. Run the five experiments with the committed code and compare each numerical figure, table and headline to regenerated outputs; record package versions and RNG behavior.
2. Check that all qualifying language (especially *asymptotic*, *given exchangeability*, *under positivity* and *total versus direct effect*) appears next to the relevant prose, not only in a distant limitations section.
3. Extend this claim-level matrix to Parts 6–10 next; do not equate a validated DOI with validated scientific reasoning.
4. After all 20 parts are audited, use the same matrix to prioritize article edits, mathematical derivations and independent computational replications.

## Boundaries

The 15 checks above are an evidence-supported **sample** of the methodological claims in Parts 1–5, not an exhaustive line-by-line review. No source is used to certify the invented-data simulation outputs, and no source is treated as authoritative about a different paper's technical result.

---

<!-- Original file: CLAIM_EVIDENCE_AUDIT_PARTS_06_10.md -->

# Causal inference series: claims-to-evidence audit, Parts 6–10

Date: 2026-10-31.

This is the second batch of the claim audit, extending [the Parts 1–5 review](https://github.com/DiogoRibeiro7/Medium-Blog/blob/b51ecf6cfb5778bc6237ff85ac1431945c393a41/causal_inference_statistics/CLAIM_EVIDENCE_AUDIT_PARTS_01_05.md). It examines 15 **methodological** assertions against the original paper or publisher record. It is not a substitute for checking proofs or independently rerunning the simulations.

## Claim-level evidence matrix

| Part | Claim and manuscript section | Original-source check | Status |
| --- | --- | --- | --- |
| 6 | **The causal estimand:** two-group DID requires parallel evolution of *untreated potential outcomes*, not equal pre-treatment outcome levels. | [Callaway and Sant'Anna (2021)](https://doi.org/10.1016/j.jeconom.2020.12.001) formalizes DID identification for multiple periods, including conditional parallel trends. | Supported under identifying assumptions |
| 6 | **What pre-trend plots can and cannot do:** passing a pre-trend significance test cannot establish future parallel trends. | [Roth (2022)](https://doi.org/10.1257/aeri.20210236) analyzes selection and inference after testing parallel trends. | Supported; an insignificant pre-test is not evidence of equivalence |
| 6 | **Multiple groups and staggered adoption:** a simple two-way-fixed-effects coefficient need not average treatment effects with benign weights under heterogeneous timing/effects. | [Goodman-Bacon (2021)](https://doi.org/10.1016/j.jeconom.2021.03.014), decomposition of timing comparisons; [Callaway and Sant'Anna (2021)](https://doi.org/10.1016/j.jeconom.2020.12.001), group-time estimands. | Supported; not a universal failure of all DID estimators |
| 7 | **Instrument relevance and exclusion are different:** first-stage predictive strength does not establish the exclusion restriction. | [Imbens and Angrist (1994)](https://doi.org/10.2307/2951620) identifies causal effects only under additional instrumental assumptions. | Supported |
| 7 | **Local average treatment effects:** under the IV conditions (including monotonicity), the interpretable effect can apply to instrument-induced compliers rather than the whole population. | [Imbens and Angrist (1994)](https://doi.org/10.2307/2951620), original LATE result. | Supported with monotonicity and exclusion qualifications |
| 7 | **Why the weak instrument produces extreme estimates:** weak first-stage association can make conventional IV coefficient and normal approximation unreliable. | [Staiger and Stock (1997)](https://doi.org/10.2307/2171753), weak-IV asymptotics. | Supported; the particular reported Monte Carlo distribution remains unreplicated |
| 8 | **Potential outcomes at a threshold:** a discontinuity identifies a cutoff-local effect only if the untreated potential-outcome limits satisfy continuity and the design assumptions. | [Hahn, Todd and van der Klaauw (2001)](https://doi.org/10.1111/1468-0262.00183), formal RD identification. | Supported |
| 8 | **Density tests and manipulation:** testing the running-variable density at the cutoff is a diagnostic for sorting, not a proof of continuity or identification. | [McCrary (2008)](https://doi.org/10.1016/j.jeconom.2007.05.005), manipulation density test. | Supported with diagnostic-only scope |
| 8 | **Robust bias correction:** local-polynomial RD inference needs attention to smoothing bias; robust bias-corrected intervals address a well-defined part of the problem. | [Calonico, Cattaneo and Titiunik (2014)](https://doi.org/10.3982/ECTA11757), original robust interval theory. | Supported; no blanket guarantee for misspecified designs |
| 9 | **Why convex combinations are attractive:** synthetic control constructs a treated counterfactual from a weighted donor pool. | [Abadie, Diamond and Hainmueller (2010)](https://doi.org/10.1198/jasa.2009.ap08746), original case-study construction. | Supported |
| 9 | **Why pre-treatment RMSPE is not a validity test:** fit in observed pre-policy periods cannot rule out a treated-specific post-policy shock. | [Abadie (2021)](https://doi.org/10.1257/jel.20191450), requirements, failure modes and feasibility. This is a design-dependent warning, not a mechanical theorem that any low RMSPE is invalid. | Consistent with original framework |
| 9 | **Beyond the classical estimator:** augmenting synthetic controls can address bias from imperfect pre-treatment fit but adds modelling assumptions. | [Ben-Michael, Feller and Rothstein (2021)](https://doi.org/10.1080/01621459.2021.1929245), augmented synthetic control. | Supported with estimator-specific scope |
| 10 | **Augmentation and the doubly robust score:** AIPW-style estimation may remain consistent if either the outcome model or treatment model is correctly specified, under identification and regularity conditions. | [Bang and Robins (2005)](https://doi.org/10.1111/j.1541-0420.2005.00377.x), original doubly robust property. | Supported; not protection against hidden confounding |
| 10 | **AIPW as an orthogonal score:** Neyman orthogonality reduces first-order nuisance-estimation sensitivity. | [Chernozhukov et al. (2018)](https://doi.org/10.1111/ectj.12097), original DML construction. | Supported; nuisance-rate conditions still matter |
| 10 | **Why cross-fitting is used:** sample splitting helps reduce overfitting-related bias when estimating nuisance functions and evaluating scores. | [Chernozhukov et al. (2018)](https://doi.org/10.1111/ectj.12097), orthogonal moments with cross-fitting. | Supported as methodology; code implementation not yet inspected |

## Concrete editorial correction

In Part 8 the section heading previously claimed **"A study with 4,800 datasets"**, while the paragraph immediately underneath correctly specifies **400 independent datasets × 3 scenarios = 1,200 datasets**, with **4 bandwidth fits per dataset = 4,800 fits**. The section heading is corrected to **"A study with 1,200 datasets and 4,800 regression fits"**. No numerical result was changed. This is a terminology/counting correction, not independent reproduction.

## Numerical checks still open

| Part | Numerical result quoted in the manuscript | Required independent check |
| --- | --- | --- |
| 6 | DID means −0.9951, −0.2469 and −0.5977; nominal coverage 95.4%, 0% and 0.2%. | Run 500 replications per DGP and inspect placebo rejection rates; check CI construction and dependence assumptions. |
| 7 | Four IV designs over 2,000 datasets, including a weak first stage and exclusion violation. | Re-run generated structural equations, instrument F statistics, median, RMSE and weak-IV tail behavior. |
| 8 | 1,200 datasets, four bandwidths, 4,800 fits and RMSE around 0.2513 at the narrowest bandwidth in the smooth design. | Re-run 400 datasets for each of three DGPs and reconcile every bandwidth estimate and interval. |
| 9 | One treated unit, eight donors, 24 pre-treatment and 12 post-treatment periods; 900 datasets. | Re-run donor-weight optimization, check constraints, donor composition and each scenario's pre/post RMSPE. |
| 10 | AIPW mean 0.9964 when both models are correct, 1.0182 with only propensity correct, 0.9968 with only outcome correct, and 0.3942 when both are wrong. | Re-run 200 datasets per regime; verify cross-fitting folds are disjoint, nuisance specifications and true ATE. |

## Scope and next steps

- The evidence matrix covers 15 selected theoretical assertions, not every factual statement in the five articles.
- A primary publication supporting a general principle does not establish that a simulated estimator implemented that principle correctly.
- No independent code execution or numerical regeneration was performed in this batch. All five computational checks remain **open**.
- Continue with Parts 11–15, then 16–20, followed by a reproducibility pass across the series and corrections of any demonstrated discrepancies.

---

<!-- Original file: CLAIM_EVIDENCE_AUDIT_PARTS_11_15.md -->

# Causal inference series: claims-to-evidence audit, Parts 11–15

Date: 2026-11-01.

This is the third batch of the claim review. Fifteen selected methodological propositions were checked against primary research sources. **Source support is distinct from reproducing each article's computations.**

## Methodological claims

| Part | Manuscript proposition | Original source and scope | Assessment |
| --- | --- | --- | --- |
| 11 | **"The causal structure":** an intermediate state can be both affected by earlier treatment and a confounder of later treatment–outcome association. | [Naimi, Cole and Kennedy (2017)](https://doi.org/10.1093/ije/dyw323), treatment–confounder feedback. | Supported |
| 11 | **"The two-treatment g-formula":** sequential g-computation integrates over the intervention-dependent intermediate-state distribution. | [Keil et al. (2014)](https://doi.org/10.1097/EDE.0000000000000160), parametric g-formula and worked example. | Supported under sequential exchangeability/positivity |
| 11 | **"Why a conventional adjusted regression answers another question":** conventional adjustment can bias the total effect when a time-dependent confounder is affected by prior treatment. | [Daniel et al. (2013)](https://doi.org/10.1002/sim.5686), time-dependent confounding; [Naimi et al. (2017)](https://doi.org/10.1093/ije/dyw323). | Supported, design-dependent |
| 12 | **"What an average treatment effect leaves out":** heterogeneous effects may call for a different allocation decision from using average effects alone. | [Manski (2004)](https://doi.org/10.1111/j.1468-0262.2004.00530.x), statistical treatment rules. | Supported |
| 12 | **"Evaluating the allocation decision":** a treatment rule should be evaluated by policy value under constraints, not merely by outcome-risk discrimination. | [Athey and Wager (2021)](https://doi.org/10.3982/ECTA15732), policy learning with application constraints. | Supported; observational policy evaluation needs identification |
| 12 | **"Model complexity and targeting":** honest estimation and attention to heterogeneity affect treatment-effect partitioning. | [Athey and Imbens (2016)](https://doi.org/10.1073/pnas.1510489113), original causal-tree method. | Supported; not a validation of this article's simulated rankings |
| 13 | **"Orthogonality and second-order error":** orthogonal scores mitigate first-order sensitivity to nuisance-estimation errors. | [Chernozhukov et al. (2018)](https://doi.org/10.1111/ectj.12097), DML theory. | Supported; rate/regularity conditions apply |
| 13 | **"Why cross-fitting is used":** cross-fitting separates nuisance estimation from score evaluation to mitigate overfitting-related bias. | [Chernozhukov et al. (2018)](https://doi.org/10.1111/ectj.12097), explicit DML ingredient. | Supported as methodology; implementation not rerun |
| 13 | **"Prediction performance is a separate metric":** predictive accuracy of nuisance functions alone does not establish accuracy of the target causal parameter. | [Chernozhukov et al. (2018)](https://doi.org/10.1111/ectj.12097), orthogonal moment and target-parameter inference. | Consistent; quantitative comparisons remain open |
| 14 | **"Why a Bayesian likelihood does not change that difference":** posterior updating alone does not identify an intervention effect when observational assignment assumptions are invalid. | [Rubin (1978)](https://doi.org/10.1214/aos/1176344064), causal effects and the role of assignment; [Dawid (2000)](https://doi.org/10.1080/01621459.2000.10474210), causal identification. | Supported, contingent on causal assumptions |
| 14 | **"Posterior credible intervals and repeated-sampling coverage":** posterior probability and repeated-sampling coverage are different notions. | [Bayarri and Berger (2004)](https://doi.org/10.1214/088342304000000116), Bayesian–frequentist comparison. | Supported |
| 14 | **"Priors over parameters and priors over causal structures":** feedback in a jointly estimated Bayesian propensity model can distort causal estimation. | [Zigler et al. (2013)](https://doi.org/10.1111/j.1541-0420.2012.01830.x), original model-feedback investigation. | Supported for the specific feedback setting |
| 15 | **"Why ordinary adjustment is not enough":** treatment–confounder feedback can invalidate an ordinary conditional-regression interpretation of sustained total effects. | [Mansournia et al. (2017)](https://doi.org/10.1136/bmj.j4587), original practical analysis; [Naimi et al. (2017)](https://doi.org/10.1093/ije/dyw323). | Supported |
| 15 | **"Sequential inverse probability weighting":** properly constructed treatment-history weights can be used for marginal structural models under identifying assumptions. | [Cole and Hernán (2008)](https://doi.org/10.1093/aje/kwn164), weight construction and practical positivity. | Supported, conditional on correct models |
| 15 | **"Parametric G-computation":** g-formula and inverse-probability methods target regime-specific contrasts but can differ in finite samples or under model misspecification. | [Naimi et al. (2017)](https://doi.org/10.1093/ije/dyw323), overview of g-methods. | Supported as distinct estimation routes |

## Concrete correction: Part 12

The Part 12 bibliography contained a purported **Chernozhukov, Demirer, Duflo and Fernández-Val (2023)** article in *Econometrica* **91(1), 1–31**, DOI **10.3982/ECTA19837**. Its ledger entry had been marked verified using an NBER working-paper link, which does not substantiate those journal metadata. The actual final journal article is the **2025 Fisher–Schultz Lecture**, *Econometrica* **93(4), 1121–1164**, DOI [10.3982/ECTA19303](https://onlinelibrary.wiley.com/doi/full/10.3982/ECTA19303), already correctly cited by Part 20.

This PR replaces the false bibliographic entry in Part 12 with the existing 2025 version of record, removes the unsupported duplicate ledger entry, and changes the Part 12 occurrence ID from `dff681c610007233` to the canonical `dd8da7113f2d5e6d`. Consequently, the ledger contains **209 distinct references** (all with a source-backed record) and **300 occurrence mappings**. A working-paper date and a final published journal citation must not be conflated.

## Numerical and implementation checks not yet closed

| Part | Independent reproduction required |
| --- | --- |
| 11 | Re-run 300 datasets; verify the two-treatment g-formula integration against the DGP and contrast with the naive regression. |
| 12 | Re-run 400 train–test replications; verify treatment-rule capacity, oracle value, and estimated policy values without test-set leakage. |
| 13 | Inspect the nuisance-feature basis and existing addendum, then independently rerun three-fold cross-fitting and both DGPs; check the new claims against archived outputs. |
| 14 | Re-run 5,400 conjugate posterior fits, explicitly verifying the prior parameterization, interval coverage and structural truth. |
| 15 | Re-run sustained-regime weighting, parametric g-computation and the saturated MSM addendum; confirm weight denominators and the identified estimand. |

This is a **sampled claim audit**, not proof of every assertion and not a computational reproduction. The next source audit should cover Parts 16–20; afterwards, prioritize full numerical validation and manuscript corrections.

---

<!-- Original file: CLAIM_EVIDENCE_AUDIT_PARTS_16_20.md -->

# Causal inference series: claims-to-evidence audit, Parts 16–20

Date: 2026-11-01.

Fourth and final batch of the **selected methodological-claims review**, after [Parts 1–5](https://github.com/DiogoRibeiro7/Medium-Blog/blob/b51ecf6cfb5778bc6237ff85ac1431945c393a41/causal_inference_statistics/CLAIM_EVIDENCE_AUDIT_PARTS_01_05.md), [6–10](https://github.com/DiogoRibeiro7/Medium-Blog/blob/b51ecf6cfb5778bc6237ff85ac1431945c393a41/causal_inference_statistics/CLAIM_EVIDENCE_AUDIT_PARTS_06_10.md), and [11–15](https://github.com/DiogoRibeiro7/Medium-Blog/blob/b51ecf6cfb5778bc6237ff85ac1431945c393a41/causal_inference_statistics/CLAIM_EVIDENCE_AUDIT_PARTS_11_15.md).

## Claim-level source checks

| Part | Manuscript claim / location | Original publication or authoritative primary source | Result and limitation |
| --- | --- | --- | --- |
| 16 | **"Calibrating against observed covariates":** omitted-variable bias can be parameterized by the strength of unmeasured confounding relative to observed associations. | [Cinelli and Hazlett (2020)](https://doi.org/10.1111/rssb.12348), sensitivity framework. | Supported; bounds depend on substantive calibration assumptions. |
| 16 | **"Sensitivity parameters in practice":** a sensitivity parameter quantifies how strong hidden confounding would need to be to alter an observational result. | [VanderWeele and Ding (2017)](https://doi.org/10.7326/M16-2607), E-value methodology, which is a distinct parameterization from partial-R² sensitivity. | Supported as a general concept; do not interchange E-values and regression robustness values. |
| 16 | **"Why larger samples do not remove hidden bias":** precision is not a substitute for exchangeability when treatment and outcome share an omitted cause. | [Cinelli and Hazlett (2020)](https://doi.org/10.1111/rssb.12348), omitted-variable-bias algebra. | Supported, conditional on the assumed structural problem. |
| 17 | **"Negative-control outcomes and negative-control exposures":** these two categories are diagnostic tools whose validity depends on specific causal relationships. | [Lipsitch, Tchetgen Tchetgen and Cohen (2010)](https://doi.org/10.1097/EDE.0b013e3181d61eeb), original paper. | Supported. |
| 17 | **"What falsification can establish":** a passing negative-control test does not prove absence of all unmeasured confounding. | [Lipsitch et al. (2010)](https://doi.org/10.1097/EDE.0b013e3181d61eeb), conditions and scope of negative controls. | Consistent; absence of detectable control association is not identification. |
| 17 | **"A failed test is not a calibrated estimate of bias":** negative-control associations can flag residual problems without supplying a universal magnitude correction. | [Flanders et al. (2011)](https://doi.org/10.1097/EDE.0b013e3181fdcabe), residual-confounding diagnostic. | Supported as a diagnostic, not as a proof of zero residual bias. |
| 18 | **"What MAR does and does not say":** whether missingness is ignorable depends on the model and observed information; complete-case analysis is not invariably biased. | [Rubin (1976)](https://doi.org/10.1093/biomet/63.3.581), formal missing-data framework. | Consistent under correctly specified conditional model; marginal effects need additional care. |
| 18 | **"MNAR and the identification gap":** an MNAR mechanism cannot generally be identified from the observed-data distribution alone. | [Molenberghs et al. (2008)](https://doi.org/10.1111/j.1467-9868.2007.00640.x), observationally equivalent MAR and MNAR models. | Supported. |
| 18 | **"Missing data and the role of causal diagrams":** selecting complete cases can induce selection bias depending on the observation process. | [Hernán, Hernández-Díaz and Robins (2004)](https://doi.org/10.1097/01.ede.0000135174.63482.43), structural selection-bias account. | Supported; selection mechanism matters. |
| 19 | **"The experimental and target questions":** a randomized-trial ATE need not equal an effect in a population with a different effect-modifier distribution. | [Dahabreh et al. (2020)](https://doi.org/10.1002/sim.8426), extending randomized-trial inference to new populations. | Supported. |
| 19 | **"Why conditioning can support transport":** standardization/weighting can transport treatment effects only under appropriate trial-to-target exchangeability, positivity and measurement assumptions. | [Westreich et al. (2017)](https://doi.org/10.1093/aje/kwx164), inverse odds of sampling weights. | Supported with assumptions. |
| 19 | **"The third simulation: only partial common support":** lack of covariate support limits which target-population effects can be learned from the trial without extrapolation. | [Dahabreh et al. (2020)](https://doi.org/10.1002/sim.8426), transport assumptions and identification. | Supported; numerical scenario unreplicated. |
| 20 | **"A causal estimand and a decision estimand":** maximizing expected policy welfare is a distinct decision problem from estimating a population ATE. | [Kitagawa and Tetenov (2018)](https://doi.org/10.3982/ECTA13288), empirical welfare maximization. | Supported. |
| 20 | **"Off-policy evaluation and identification":** evaluation from historical actions requires assumptions about assignment and outcomes; doubly robust methods can combine outcome and propensity information. | [Dudík, Langford and Li (2011)](https://icml.cc/2011/papers/554_icmlpaper.pdf), original off-policy evaluation and learning. | Supported for the stated estimator class and assumptions. |
| 20 | **"Why a correct risk model can make the wrong decision":** targeting by expected outcome risk is not equivalent to maximizing heterogeneous treatment benefit. | [Athey and Wager (2021)](https://doi.org/10.3982/ECTA15732), observational policy learning; [Kitagawa and Tetenov (2018)](https://doi.org/10.3982/ECTA13288), welfare objective. | Consistent; this article's quantitative policy ranking remains unreplicated. |

## Independent computational verification remains open

| Part | Quantitative or implementation claim to reproduce |
| --- | --- |
| 16 | Four hidden-confounding strengths; 400 datasets each, 3,200 fitted regressions in total; observed-only mean increasing toward 1.749 while oracle remains near one. Check analytical OVB coefficient against simulation. |
| 17 | Three assignment mechanisms and two falsification checks across 1,500 datasets; verify negative-control and placebo rejection frequencies under each DGP. |
| 18 | Three missingness mechanisms, 900 datasets, four estimators; verify MAR/MNAR DGPs, observation weights, conditional versus marginal estimands and error measures. |
| 19 | Re-run the updated reproducibility-correction design and validate population-standardized effects, hidden-modification bias and partial-support labels. |
| 20 | Re-run 500 randomized trials with held-out evaluation; verify the treatment budget, oracle policy value, targeting value, regret and stress-test addendum. |

## Series-wide status and risk boundaries

- **20/20 manuscripts sampled** for claim-to-source support.
- **60 selected methodological propositions** checked (15 in each five-part batch). These are **not all** factual or causal claims in the manuscripts.
- **20 distinct article-level computational replication gates** remain open. The count is an audit worklist, not a claim that none of the repo's existing CI/tests have ever run.
- Bibliography ledger after the Part 12 correction contains **209 distinct source-linked entries and 300 occurrences**. Source links establish publication identity, not passage-level support or implementation correctness.
- This first pass found and corrected a misleading numerical heading in Part 8 and erroneous *Econometrica* metadata in Part 12. It does not rule out further issues.

## Reproduction priorities

1. **Priority 1 — identification/estimand correctness:** Parts 11, 15, 18 and 19 (feedback, missingness and transport), including the already present audit addenda.
2. **Priority 2 — numerical contradictions and fit/variance behavior:** Parts 6–10, 13 and 16–17; verify the script outputs, sample counts and interval construction.
3. **Priority 3 — decision value and external holdouts:** Parts 12 and 20; inspect policy optimization, oracle comparisons and test-set isolation.
4. **Priority 4 — finish all remaining examples:** Parts 1–5 and 14; verify claims in text against regenerated figures/CSV.

Each computational audit should record command, environment, code commit, random seed, output hashes, observed-versus-reported values, and pass/fail thresholds. Do not convert a source-backed literature check into a simulated-result verification by inference.

