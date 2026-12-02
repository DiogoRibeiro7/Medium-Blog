# Research protocol: electoral fatigue and economic voting

**Protocol date:** 2026-12-02. **Design status:** registered in Git before
this project's estimation, not third-party preregistration. The motivating
commentary is already known; the hypotheses are not blinded. Record subsequent
changes with reasons before inspecting the affected results.

## Questions and estimands

1. Is continuous tenure associated with lower probability of retaining the
   prime ministership after an election, conditional on observed economic
   conditions and country context?
2. Does that association differ between elections before and since 1990,
   across countries, or by tenure length?
3. On common eligible elections, do real household income growth, inflation,
   unemployment and housing affordability improve prediction beyond real GDP
   growth and tenure?
4. Does tenure add predictive information beyond political and economic
   baselines when the models are evaluated on later, unseen elections?
5. Does the cost of ruling measured in vote-share percentage points agree
   with the story told by office retention? Treat these as separate outcomes.

The reported 462-election, 23-democracy analysis (1952–2025), approximate
13-percentage-point tenure coefficient and approximate 3-percentage-point
economic-growth coefficient are reconstruction targets conveyed by the
motivating commentary. They are **not verified numerical results**. Recover
the original author post, exact sample, definition, regression specification
and data if possible. Without these, label the work an independent
reconstruction rather than an exact replication. Do not assume the country
list or use the reported sample size as an inclusion constraint.

## Population and unit

Primary target: all eligible parliamentary or parliamentary-governed
semi-presidential democracies in REPDEM, elections from 1952 through
31 December 2025, subject to verified democratic-period and source coverage.
Freeze and publish the country inclusion rules and observed roster after
inspecting the codebook but before fitting models. Exclude presidential-only,
upper-house, subnational and non-democratic elections. Use one national
lower-house election per country/date/official election identifier as the
primary unit. Handle legally distinct repeated or rerun elections explicitly
according to the final-result rules and preserve an audit trail. Include
snap elections; test their sensitivity separately. No 2026 event is needed
for this primary analysis; any later case discussion requires independent
official verification.

Maintain separate linked tables: country/election, cabinet episodes,
cabinet-party membership, party/election results, annual/quarterly macro
observations and a reviewed party-lineage/coalition crosswalk. The primary
election key is (country ISO3, stable election ID). Assert unique keys,
chronological order, nonoverlapping substantive cabinet episodes (or
documented source exceptions), and expected join cardinality; never resolve
ambiguous identities by name alone. Cabinet-party tables may be many-to-one
when joined only after aggregation.

## Outcomes and exposure

- Primary binary outcome: party of the substantive pre-election prime
  minister remains the PM party in the first substantive cabinet formed
  following that election. The interim caretaker is not a new incumbent.
  If formation is unresolved before another election or data cutoff, flag
  the outcome unavailable; do not code it as a loss. If a caretaker is the
  only observable government, retain an explicit exception.
- Secondary outcomes: pre-election PM party membership in the first
  substantive post-election cabinet (even as junior partner); change in
  PM-party vote share and seat share (percentage points); incumbent cabinet
  parties' combined vote and seat share changes; cabinet-party overlap
  (descriptive). Coalition measures must use consistently defined party
  sets, and avoid double-counting alliance totals and their members.
- Vote-share changes use comparable national valid-vote denominators and
  reviewed party/alliance lineage across elections. REPDEM 2026.10 election
  data omit parties winning no seats. A missing record is not a zero-vote
  result. Use an independently verified vote record or mark the outcome
  missing; report attrition by party and country. Do not equate loss of all
  seats with loss of all votes.
- Tenure: number of *previous* national lower-house elections contested
  while the same party continuously held the PM office; zero at its first
  election as incumbent. Changes of PM person do not reset party tenure;
  an intervening substantive cabinet with a different PM party does.
  Use pre-1952 cabinet/election history to establish exposure where available.
  Flag left-censored spells and exclude unknown counts from the main
  duration analysis; retain appropriate sensitivity bounds.
- Alternative exposure: elapsed days in uninterrupted PM-party office,
  divided by 365.2425 for years. Separate election count from elapsed time;
  investigate early-election timing rather than interpreting these as
  equivalent measures. Report results for all count categories, pooling
  sparse upper categories only according to a declared rule.

## Economic variables and timing

Use nationally comparable real volume measures, not current USD GDP,
nominal wage growth or annual cross-sectional PPS rankings as temporal
real-growth measures. Primary GDP predictor: annual percent change in real
aggregate GDP for the last completed calendar year preceding election
date. GDP per capita growth is an alternative; compute from real GDP and
population where definitions match. Other prespecified predictors:
CPI inflation (annual %), unemployment rate (% of labour force), change
in unemployment (percentage points), real household disposable income
per capita growth (%), and change in a consistent real housing price-to-income
or rent-to-income measure. Distinguish disposable income, median equivalised
income and wages; never silently substitute one for another.

For annual data, use year t-1 for election year t and t-2 for the prior level
when calculating growth. This avoids full election-year look-ahead but does
not prove data were published before the election or eliminate later revisions.
Record actual release dates/vintages where possible; distinguish retrospective
forward validation with revised inputs from genuine real-time forecasting.
Sensitivity: latest fully available four-quarter GDP and inflation observations
before election date, cumulative term changes using strictly pre-election
measurements, and a t-2 annual lag. No data dated after the information cutoff
may enter a prediction. Do not interpolate across regime changes or missing
country-year observations.

Political covariates known before election: prior incumbent vote/seat share,
majority status, coalition size, prior election result and applicable
institutional/electoral-system indicators. Post-election coalition membership
is an outcome, not a feature. Snap-election timing can be endogenous; show
models with and without that covariate and explicitly label the estimand.

## Estimation and inference

- Descriptive tables: counts, retention fractions by tenure and era, vote
  change distributions and country coverage. Wilson binomial intervals are
  descriptive only; elections within a country are not independent.
- Baseline linear probability model with country fixed effects, era/time
  effects, linear tenure count and aggregate real GDP growth. Report slopes
  in percentage points per additional election or per one percentage point
  of growth. Report predictions outside [0,1] and never use this model as
  an unrestricted probability forecast. Replicate the original specification
  only if documented; otherwise label it as our baseline.
- Pooled and regularized logistic models, country-intercept hierarchical
  logistic model and a nonlinear tenure specification (predefined categories
  0, 1, 2, 3+ or low-degree spline if supported by coverage). Report average
  marginal effects / standardized finite differences, not odds coefficients
  mislabeled as probability changes. Check separation, overlap and sparse
  categories; do not conceal dropped groups or unstable fits.
- Discrete-time election-indexed hazard of loss for continuous governing
  spells; document delayed entry, censoring and repeated spells. Separate
  between-election losses of office from electoral losses; consider a
  calendar-time competing-event sensitivity analysis.
- Test the pre-1990 versus 1990-onward interaction in the same model.
  Report effect and uncertainty rather than comparing one significant
  coefficient to one insignificant coefficient. Exploratory break searches
  must be separately labeled and adjusted or evaluated on held-out data.
- Fit nested economic specifications on identical complete-case rows, and
  also report each model's broader eligible sample. Report country/year
  missingness, sample attrition, and any secondary imputation assumptions.
- Cluster uncertainty by country; assess small-cluster corrections,
  country-cluster wild bootstrap where applicable, leave-one-country-out
  estimates and sensitivity to common period shocks. Resample whole
  country histories, not independent election rows. Report cluster counts
  and distinguish confidence, predictive and descriptive intervals.
- Fit a separate vote-change model using percentage-point changes and
  country-clustered inference. Show prior vote share and ceiling/floor
  effects; avoid confusing mechanical regression to the mean with causality.

## Predictive validation

Forward expanding-window splits use complete chronological years, with a
minimum 15 years of training and a prespecified five-year test-block grid
starting in 1990; report folds with adequate outcomes and all skipped
folds. Within each fold fit preprocessing, scaling, missing-data handling
and all tuning solely on earlier data. Country effects for unseen countries
need explicit fallback or partial pooling; do not leak test outcomes into
country estimates. Compare historical retention-rate, tenure-only,
economy-only and combined models on identical test rows with Brier score,
log loss, calibration and ROC AUC (only where both outcome classes occur).
Use the same folds to compare incremental household predictors and report
paired score differences. A held-out-country test is separate from temporal
validation; neither proves causal identification. Retain row-level out-of-fold
predictions, fold membership, seeds, training periods and uncertainty.
A retrospective historical holdout is not a prospective election forecast.

## Causal limits

Remaining in office is selected by prior electoral successes, governing
ability, institutional factors and shocks; tenure is not randomly assigned.
Election timing may depend on expectations. Economic indicators can be
mediators of past policies and confounders of later decisions; adding controls
changes the estimand. Document a DAG with prior political strength, common
shocks, governing duration, election timing, household conditions and
retention. Assess confounding sensitivity, heterogeneous effects and sample
selection. The observational models estimate associations and predictive
incremental value, not the intervention effect of one additional term.
Do not declare an inevitable defeat or offer a personalized political forecast.

## Planned outputs and acceptance

- Coverage and join audit; source manifest with immutable versions and SHA-256;
  data dictionary; explicit exceptions and exclusions; model/fold specifications.
- Deterministic fixtures testing party transitions, coalition changes,
  caretakers, repeat elections, left-censoring, unresolved formation, missing
  vote records, date alignment, duplicate joins, unseen-country fallback and
  future-information leakage.
- Original figures: coverage, tenure distributions, retention and vote changes
  by tenure/era, country heterogeneity, growth/tenure marginal effects,
  household-economic common-sample comparisons, calibration, out-of-time
  losses and robustness. Generate wide PNG and BOOKFIG_MEDIA=print layouts.
- Pinned dependencies, typed and documented Python, tests, reproducible
  offline inputs and scoped CI; retain machine-readable evidence. No reported
  coefficient or figure may enter the private manuscript until reproduced.
  Do not commit full editorial prose or internal agent instructions here.

## Starting literature

- Martin Paldam (1986), *The distribution of election results and the two
  explanations of the cost of ruling*, European Journal of Political Economy.
  https://doi.org/10.1016/S0176-2680(86)80002-7
- Alfred G. Cuzán (2021), *The first two laws of politics: Nannestad and
  Paldam's “Cost of Ruling” revisited*, Acta Politica.
  https://doi.org/10.1057/s41269-021-00199-3
- Döring and Manow (2024), *Parliaments and Governments Database:
  Release 2024*, Harvard Dataverse. https://doi.org/10.7910/DVN/2VZ5ZC

Expand and verify the literature before manuscript drafting. These are starting
sources, not a completed systematic review.
