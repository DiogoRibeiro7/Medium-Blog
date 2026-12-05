# Baseline econometric models for the reviewed ParlGov pilot

## Frozen empirical evidence

The [successful pilot run 47546574559](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/47546574559)
produced the exact normalized input and panel below. The original source
snapshots are pinned at the merged [registry commit
b05ff640b1cd94121822be4b7b1b8b0322ca3fb0](https://github.com/DiogoRibeiro7/data/tree/b05ff640b1cd94121822be4b7b1b8b0322ca3fb0).

- Normalized SHA-256: `d0a6a42c32047fbc874f62b2522ac1f5679e02d93be914e14f8368c4e96430eb`.
- Panel SHA-256: `1c9a94065b429d7e1ba82d3b881c0716c6617dd67fe85b75866235e5f71367a8`.
- All 571 elections (34 countries), 1952–2023. Known tenure: 493; known
  office retention: 536; both known: 481. GDP-complete: 189.
- Both vote and seat changes are observed for 438 elections. The adjusted
  vote-change model requires known tenure and comparable prior vote share.

The descriptive pilot reproduces the following observed PM-party retention
counts. Zero prior incumbent elections means the first incumbent election.

| Prior incumbent elections | Pre-1990 retained/observed | 1990 onward retained/observed |
| --- | ---: | ---: |
| 0 | 49/91 | 79/158 |
| 1 | 33/46 | 39/74 |
| 2 | 13/26 | 15/33 |
| 3+ | 19/24 | 14/29 |

These are verified descriptive counts, not adjusted or causal estimates.
The GDP snapshot provides growth only from the last two completed calendar
years of elections in 1997–2023. No GDP-adjusted pre-1990 comparison is
possible with this snapshot. The full REPDEM study and household-economic
variables remain pending; do not generalize this source-defined pilot to
the original commentary's undocumented sample.

## Specifications

The [research protocol](PROTOCOL.md) identifies 1990 as the comparison
boundary. The models estimate that interaction; they do not search for or
identify a unique structural-break date.

- Historical retention: pooled and country fixed-effects linear probability
  models, with tenure count, post-1990 indicator and their interaction.
  Restrict to countries observed in both eras as a composition sensitivity
  analysis. Add decade fixed effects instead of the era intercept (which
  would be exactly collinear); retain the tenure–era interaction.
- Historical logistic alternatives: pooled and country dummy logistic models
  on the same 481 observations. Compare standardized probability changes and
  log-odds contrasts separately. Unpenalized country dummy logit may suffer
  incidental-parameter bias.
- Economic models: common complete-case sample for aggregate GDP and real
  GDP per capita. Compare country-adjusted tenure alone, GDP, per-capita GDP,
  and GDP with decade effects, plus pooled linear and logistic alternatives.
  Do not compare coefficients from unmatched economic samples as though the
  inclusion of GDP alone explained differences.
- Economic logistic country effects: two countries (Italy and Slovenia) have
  constant observed outcomes on the 189-row GDP-complete sample. Restrict
  the country-dummy logit to the countries with both outcome classes
  (176 elections, 26 countries); compare pooled logit and country LPM on
  these identical rows. Report the exclusion; do not quietly drop separated
  country indicators or imply the sample is unchanged.
- Secondary outcome: vote-share change (percentage points), conditional on
  prior comparable vote share, tenure, era, interaction and country effects.
  Prior vote share is mechanically related to vote change; this is a
  conditional association, not evidence that prior support causes losses.

The initial fits and additional sensitivities use the already-reviewed
historical panel; this is not a blinded specification search. The
country-overlap restriction was motivated by observed outcome variation.
All model names, formulas and membership hashes are retained. The next
stage must test sensitivity to source coding, influential countries,
nonlinear tenure, small-cluster inference and common time shocks, and
evaluate genuinely out-of-time predictive performance.

## Inference and interpretation

Use country-clustered sandwich covariance with statsmodels finite-sample
and cluster degrees-of-freedom corrections, and two-sided t intervals
with G-1 degrees of freedom. No multiplicity adjustment is performed.
The post-1990 slope is the sum of the tenure and interaction coefficients;
its interval uses their full covariance matrix, not a sum of confidence
bounds. A probability coefficient of -0.10 is -10 percentage points per
additional prior election. GDP coefficients are per one percentage point
of annual real GDP growth. Logistic coefficients are log odds; report
the model-based probability change from a +1 increment, averaged over
observed covariates, with a clustered delta-method interval. These
finite contrasts may extrapolate beyond a country's observed tenure;
they do not identify counterfactual intervention effects.

Rank-deficient models, missing unexpected rows, nonconvergence and
detected separation fail closed. Boundary probabilities are flagged by
a conservative threshold; this is not a proof of absence of
quasi-separation. Linear probability fits can fall outside [0,1];
count these instead of clipping. All fitted values are in-sample, not
forecasts. The clustered intervals do not account for every possible
common period shock, survival selection, endogeneity or multiple testing.

## Reproduce

From the companion folder, install the pinned numerical dependencies:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python fit_baseline.py --pilot /path/to/verified-pilot --output /path/to/new-model-output
```

The [canonical pilot workflow](../.github/workflows/electoral-fatigue-pilot.yml)
rebuilds the normalized and election panels from the existing canonical
registry snapshot, verifies the exact reviewed hashes and coverage,
and runs the baseline fits. The results are retained with the panel in
the workflow artifact:

- model-summary.json: model and sample definitions, clustered estimates,
  confidence intervals, contrasts, diagnostic warnings and source hashes.
- coefficients.csv and contrasts.csv: tidy machine-readable estimates.
- in_sample_fits.csv: fitted values with exact row identities for each model.

No article-ready model evidence is accepted until the workflow run has
been inspected. Subsequent intentional panel changes must undergo a
new review and explicitly update the frozen evidence pins rather than
overwriting the original source or changing the cohort silently.
