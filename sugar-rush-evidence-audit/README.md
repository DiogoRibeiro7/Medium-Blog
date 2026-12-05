# Sugar-rush evidence audit

Research companion for *The Sugar Rush Myth: What the Science Actually Says About Sugar and Children*. The manuscript and protocol are in the private editorial repository. The companion reproduces the observational review, examines Bayesian prior sensitivity, and runs separate synthetic experiments. It is not a reconstruction of the older experimental synthesis.

## Data

The three source files are canonical registered transcriptions of Shi et al. (2026), [DOI 10.3389/fnut.2026.1858738](https://doi.org/10.3389/fnut.2026.1858738), attributed under CC BY 4.0. They are pinned to [data commit 4f111147c1a208434f680a3823ac1633f47f4f59](https://github.com/DiogoRibeiro7/data/tree/4f111147c1a208434f680a3823ac1633f47f4f59/datasets/shi-2026-ssb-adhd-study-estimates) and verified by SHA-256 using the JSON source contract. Do not copy raw data into this repository. Nine independent studies, 461,109 participants and ten effect estimates; Lien's two disjoint sex strata are combined once. The converted Kim 2024 HR-to-OR is retained as published, not converted twice.

## Reproduce

From this directory, using Python 3.13:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python fetch_data.py
python run_analysis.py
python figures.py
python run_sensitivity.py
```

The source cache is untracked. An existing cache with a bad checksum fails closed; remove the corrupt file explicitly before retrieving it again. The analysis rechecks all digests offline before fitting.

## Methods and expected benchmarks

Paule–Mandel solves weighted residual Q = k−1 when common-effect Q exceeds k−1; otherwise tau² is zero. Sampling SEs derive from rounded log confidence limits, retaining the printed OR as the point estimate. Hartung–Knapp uses t_(k−1) and the residual scale q/(k−1); modified HK floors the scale at one. Common-effect and DL fits, leave-one-study-out analyses, and exploratory subsets check sensitivity. Prediction intervals use either a normal critical value or t_(k−2), with sqrt(tau² + HK mean variance). Both are approximate.

An independent SciPy calculation during preparation gives pooled OR 1.227066, HK interval 1.019598–1.476750, I² 63.3049%, tau² 0.0433336. The normal prediction interval 0.792398–1.900170 agrees with the printed 0.79–1.90; t-based interval 0.723987–2.079720 is wider. Removing Kim 2018 yields OR 1.155846, HK interval 0.999451–1.336715. The pipeline checks the primary published benchmarks with explicit tolerances for rounding and records actual differences.

The workflow uploads generated numerical outputs and five figures for review. The reviewed archive from [run 46248169875](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/46248169875) is pinned in `publication_contract.json`: archive ID, SHA-256, byte sizes, member SHA-256 digests, code and data revisions. The staging workflow preserves those exact bytes on a separate review branch, rather than rerunning the analysis.

## Interpretation and limits

- All pooled estimates are observational associations, not causal estimates. Cross-sectional, case-control and cohort designs cannot be treated as one randomized intervention.
- Contrasts are not harmonized: continuous and categorical exposures, instruments and adjustment sets differ. Subset fits are exploratory; no formal subgroup interaction is claimed. No pooling for subsets with fewer than three studies.
- The 2026 review's converted HR and potential overlap between primary cohorts still require primary-source audit. Treat reported intervals and sample counts as review-level data.
- Normal and Student-t prediction intervals are different conventions, not competing measurements of the same empirical truth. Neither is a guarantee of prediction coverage.
- No new publication-bias test is claimed in this phase. With nine studies, asymmetry tests have limited interpretability; follow-up will distinguish review-reported findings from new analyses.
- 1995 experimental study-level data remain unavailable. The synthetic paired experiments demonstrate statistical properties, not empirical effects of sugar; no experimental effect sizes are fabricated.
- Code Apache-2.0; source transcription CC BY 4.0 with attribution. A registry adoption record is required after the implementation is merged.

## Bayesian prior sensitivity (observational evidence)

The independent study log ORs and their sampling variances enter a normal-normal hierarchical likelihood, with a normal prior on the pooled log OR and a half-normal prior on between-study SD tau. The overall mean is integrated analytically conditional on tau; the remaining one-dimensional integral is evaluated on 4,001 and 8,001 trapezoidal nodes. Boundary mass and numerical convergence checks fail closed. No MCMC or random posterior sampling is required. The prior predictive interval describes a new underlying study association; the posterior predictive interval integrates both mean and heterogeneity uncertainty. Neither is an individual's risk.

Nine combinations of mean prior SD (0.25, 0.50, 1.00) and heterogeneity prior scale (0.10, 0.25, 0.50) on the log-OR scale are explored for all nine studies and after excluding Kim 2018. These choices are exploratory, not clinical or prospectively elicited priors. An independent calculation for mean SD 0.50 and tau scale 0.25 gives median OR 1.167, 95% credible interval 1.073–1.360, predictive interval 0.892–1.652, P(mean OR > 1) = 0.9977 and P(new true study OR > 1) = 0.9209. The 95% predictive interval excludes neither direction across the nine full-data prior combinations. Posterior mass in reciprocal OR regions [1/f,f] for f = 1.05, 1.10, 1.20 is an illustrative sensitivity calculation, not evidence of clinical equivalence or causal effects.

See results/bayesian_sensitivity.csv and figures/bayesian_prior_sensitivity.png in the CI artifact.

## Synthetic paired experiments (not clinical evidence)

Generate 10,000 independent simulated experiments per scenario with fixed seeds. The unit is a known population marginal SD, not the paired-difference SD. The base Gaussian pair has correlation 0, 0.5 or 0.8; its difference noise has variance 2(1-rho). Add homogeneous effects 0, 0.10, 0.20 or 0.40 SD, or independently draw a hypothetical mixture: 10% with +0.60 and the rest zero, or equally frequent -0.60 and +0.60 responses. The latter has a zero population mean but nonzero subgroup effects. These mixtures are illustrations, not assumptions about real children.

Sample sizes: 24, 48, 96, 192 and 384 pairs. TOST uses margins ±0.10, ±0.20 and ±0.30 SD; the two one-sided tests at 5% require the 90% interval to lie within the margin. The ordinary two-sided t-test uses 5%, and coverage uses the 95% interval. A small nonzero estimate can be both significant and equivalent. The four joint decisions are recorded alongside rejection, equivalence and coverage rates with Monte Carlo standard errors; exact noncentral-t power is available for homogeneous normal scenarios. For the mixture, t inference is approximate. No period, carryover, nonadherence, missingness or measurement-error effects are simulated.

The output has 90 synthetic scenarios, each with three margins; the actual participant-level arrays are not stored. See results/paired_simulation.csv, results/sensitivity_manifest.json, figures/synthetic_equivalence_power.png and figures/synthetic_heterogeneity.png in the CI artifact. An empirical equivalence test of the 1995 outcomes remains blocked until the estimates and variances are recovered. None of the margins is clinically validated.

## Preserve the reviewed publication evidence

After the staging workflow is merged into main, dispatch **Stage reviewed sugar-rush publication evidence** on main. The workflow downloads the exact reviewed artifact (ID 15304508851), validates the entire ZIP and every member, and writes the six numerical outputs and five figures into a flat `publication/` directory, plus `provenance.json`. It pushes only `publication/sugar-rush-evidence-2026-11-29` for review. It does not merge or overwrite a branch or existing publication directory. Merge the publication review PR before using permanent image links in the manuscript. Artifact expiry or any mismatch must fail rather than substitute a fresh run.

The frozen review snapshot is in [publication/](publication/). The five PNG figures and two JSON numerical outputs are ordinary Git blobs; four numerical CSV files use the repository's existing Git LFS policy. The manifest binds the actual file bytes, not the LFS pointer text.

From this directory, verify committed publication files without retrieving the original ZIP:

```bash
git -C .. lfs pull --include="sugar-rush-evidence-audit/publication/*.csv" --exclude=""
python stage_publication.py --verify
```

The reproducibility workflow repeats this checkout-level verification once the frozen publication snapshot is present. It retrieves only the four publication CSV objects, not all repository LFS assets.

All files are derived analytical outputs; raw evidence remains in the pinned data registry. The observational outputs are associations, and the synthetic outputs are illustrations, not clinical or recovered 1995 experimental evidence.

## Experimental recovery: three-condition crossover contrasts

`crossover_reconstruction.py` is a general-purpose, standard-library
method for a complete-case, three-condition repeated-measures comparison.
It does not contain primary-trial numerical outcomes. In the fixed order
(target, comparator A, comparator B), supply participant-level condition
means, marginal SDs and the number of complete triples (at least four;
smaller samples impose additional sample covariance rank constraints). Supply all three
within-participant correlations explicitly. The module checks positive
semidefiniteness, computes the two raw mean differences and their full
2-by-2 covariance, and enumerates feasible sensitivity scenarios without
assigning them probabilities.

For example, with 25 hypothetical participants, marginal SDs of one and
correlations of 0.5, each difference has SE 0.2 and their covariance is
0.02. Even if the three condition measurements have correlation zero,
the two contrasts remain dependent because they share the target
measurement. `paired_se_bounds` also provides sharp marginal SE
identification bounds when a pair's correlation is unknown.

```bash
python -m unittest discover -s tests -p test_crossover_reconstruction.py -v
```

This is a raw-scale sensitivity method, not the original 1995 standardized
effect estimator or a period/sequence/carryover-adjusted model. No empirical
correlations are supplied by default. A significant or non-significant
three-condition omnibus test does not identify either pairwise difference
or its variance. Enrollment is not proof of endpoint-specific complete
triples, and the same cohort's two contrasts cannot count as independent
studies. The historical dietary trial's outcome table and variance
information remain missing. The existing observational and simulated
publication outputs are unchanged.

## Experimental recovery: direct paired-t equivalence audit

`paired_t_inference.py` reconstructs inference for the population standardized
paired difference, delta_z = mean(D)/SD(D), by inverting the noncentral Student
t distribution (df=n−1, noncentrality=sqrt(n)*delta_z). No assumed correlation
or marginal SD is needed if the original paired t statistic and complete-pair
n are available. This is a different estimand from the marginal-SD standardized
effects in the 1995 review. It is not a new experimental meta-analysis.

The code records conservative signed t rounding bounds from the printed
absolute t and condition means; a valid rounded zero t is distinct from an
undefined all-zero test. Nominal significance, 90% and 95% confidence
interval envelopes and illustrative symmetric equivalence classifications
are exported. Equivalence is evaluated by the central 90% noncentral-t
interval lying strictly inside the margin. The calculation is exact under iid
normal paired differences and unrounded t, conditional on complete-pair n;
rounding envelopes are sensitivity bounds, not sampling confidence levels.
A reported zero t at n complete pairs has a 90% interval of
±1.644854/sqrt(n) for delta_z. No such result alone can demonstrate
equivalence at a narrower margin.

Run the synthetic tests:

```bash
python -m unittest discover -s tests -p test_paired_t_inference.py -v
```

For a lawfully accessible local transcription with the columns
`endpoint_record_id,n_paired_endpoint_assumed,sucrose_mean,aspartame_mean,sucrose_sd,aspartame_sd,t_abs_printed,p_interpretation`,
the optional local CLI is:

```bash
python paired_t_inference.py --source /path/to/authorized-local-transcription.csv \
  --output results/experimental_t_audit.json
```

The two accepted p_interpretation labels are `two-sided-reported` (an ordinary
paired t test) and `all-zero-printed-undefined-test` (a degenerate zero
placeholder, excluded). Input decimal precision is retained for rounding.
The source is hashed, and the output must not already exist. No primary
table, empirical result file or private URL is bundled. Do not upload
restricted local outputs to the public repository or CI artifacts. Ordinary
CI runs only the synthetic unit tests for this module. The frozen observational
and synthetic publication outputs are unchanged.

## Experimental recovery: construct-level covariance sensitivity

`construct_dependence.py` combines only explicitly selected and harmonized
endpoints within each report/cohort/construct using equal weights. It uses
the root-mean-variance standardizer sqrt((s0²+s1²)/2); the result is
uncorrected, not the historical bias-corrected estimator or delta_z.
Under bivariate normal complete-pair data, a first-order delta method
accounts for uncertainty in both the mean difference and its estimated
standardizer. The supplied within-person r interval determines a quadratic
plug-in variance sensitivity range. Neither a reconstructed r nor a
scenario is an independently known population correlation.

For fixed marginal standard errors and endpoint weights, arbitrary PSD
cross-endpoint correlation matrices give sharp algebraic bounds on the
SE of their weighted average (polygon inequality and triangle inequality).
The code reports the independence benchmark, the PSD-only bounds and a
conservative upper envelope over the supplied within-person r ranges.
These are conditional first-order approximations, not exact confidence
coverage guarantees or empirical estimates of cross-endpoint covariance.
Do not interpret the lower SE bound as evidence of precision. The module
does not pool cohorts, mix constructs, compute historical review weights,
or apply clinical equivalence tests.

The optional local CSV columns are
`report_id,cohort_id,construct,endpoint_id,n_complete_assumed,mean_target,sd_target,mean_comparator,sd_comparator,rho_reference,rho_lower,rho_upper`.
The caller must validate cohort linkage, select endpoints without using
their observed direction, harmonize signs, and document complete-case n
and correlation provenance. No default correlations or primary data are
provided. Run locally on authorized inputs only:

```bash
python -m unittest discover -s tests -p test_construct_dependence.py -v
python construct_dependence.py --source /path/to/authorized-local-endpoints.csv \
  --output results/experimental_construct_audit.json
```

The local result includes a source SHA-256 and is created without
overwriting existing evidence. Do not upload restricted results or private
inputs to public CI. Only synthetic tests are run in ordinary CI. The
frozen publication outputs and existing analysis pipeline are unchanged.

## Numerical stability of paired-t inversion

The full-table local verification exposed a non-finite SciPy CDF during inversion for a negative fractional t statistic. The inversion now uses exact sign reflection for negative t and a checked quadrature fallback for a non-finite or out-of-range CDF. The fallback evaluates the expectation of the standard-normal CDF over the chi-square denominator of the noncentral t distribution. It does not replace the noncentral-t distribution by a normal approximation or silently clip probabilities. Two synthetic regression tests cover reflected fractional statistics and an explicitly forced CDF failure. Local private-input verification remains separate from the public CI and frozen publication evidence.
