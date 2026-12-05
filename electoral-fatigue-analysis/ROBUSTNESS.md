# Robustness and retrospective forward validation

## Reviewed baseline

[Baseline run 47550403511](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/47550403511)
passed 26 tests and reproduced all 16 specifications. Its artifact contains
the frozen 571-election panel and audited model evidence. The following
estimates are verified workflow results (probability effects converted to
percentage points):

| Specification | Post-1990 tenure increment | Country-clustered 95% CI |
| --- | ---: | ---: |
| Historical pooled LPM | -0.51 | -3.36, 2.33 |
| Historical country LPM | -6.80 | -11.05, -2.55 |
| Countries observed in both eras | -7.37 | -12.20, -2.54 |
| Country and decade LPM | -7.15 | -11.57, -2.73 |
| Historical country logit, standardized +1 increment | -6.99 | -11.61, -2.38 |

The economic country LPM on 189 common complete cases estimates -12.09
percentage points per additional prior election and +2.11 percentage points
per one percentage point of real GDP growth. The pooled economic LPM
estimates -3.43 and +1.22, respectively, with intervals crossing zero.
No pre-1990 GDP adjustment is possible with the existing WDI vintage.

## Association sensitivity

- Leave one country out of each historical and economic fixed-effects
  regression. Preserve every resulting estimate and interval, not just
  the most favorable result.
- Replace linear election tenure with categories 0, 1, 2 and 3+ prior
  incumbent elections. Estimate contrasts relative to category zero for
  each historical era and the economic sample. Use the same observed
  model rows and cluster covariance. Separately estimate calendar years
  in office instead of election count.
- Test the post-1990 historical slope, era interaction, economic tenure
  and GDP coefficients with restricted-null wild cluster bootstrap-t.
  Impose the null using the OLS restriction, sign-flip restricted
  residuals at the country level, refit unrestricted OLS, studentize with
  CR1 covariance, and calculate two-sided Monte Carlo p-values using
  (exceedances + 1)/(draws + 1). Use 1,999 Rademacher draws and seed
  20261205. These tests are sensitivities to clustered inference, not
  adjustments for all possible period shocks or causal identification.
- Report all checks and distinguish descriptive, model-based and
  predictive quantities. No multiplicity adjustment.

## Forward validation

Use expanding training windows with nonoverlapping five-year test blocks
starting 1990, 1995, ..., 2020. The final block ends at the available June
2023 cutoff. Require at least a 15-calendar-year training span, 30
training observations with both outcome classes, and five test
observations. Report every skipped fold with reasons.

Only earlier elections whose post-election cabinet has already formed
before the fold start enter training. Obtain formation dates from the
frozen normalized input; those dates are used only for the label embargo,
never as predictive features.

Compare the smoothed historical retention rate, ridge-logistic tenure-only,
country-only and country-plus-tenure models on identical historical test
rows. In the GDP-complete sample additionally compare GDP-only,
tenure-plus-GDP, country-plus-GDP and country-plus-tenure-plus-GDP.
Standardize numerical inputs on the training rows alone. Use fixed
penalties of 1 on standardized coefficients and 4 on symmetric country
offsets; leave the overall intercept unpenalized. An unseen country uses
the overall intercept (zero country offset). These choices were fixed
for this sensitivity exercise, not tuned using the forward test outcomes.

Report Brier loss, log loss, tie-aware ROC AUC, five fixed calibration
bins and row-level out-of-fold predictions. Compare losses on paired
identical test rows. Bootstrap countries (1,999 draws, seed 20261205),
retaining all their test observations, to quantify uncertainty conditional
on the generated predictions; this does not capture refitting uncertainty
or all common time shocks.

This is retrospective forward validation, **not real-time forecasting**.
Revised WDI data, source-defined eligibility, and retrospectively observed
cabinet formation and tenure coding prevent a prospective claim. The
country effects in the prediction model are shrunk and learned only on
past data, unlike the unpenalized fixed-effects association models.

## Reproduction and evidence

Run with the already-pinned dependencies:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python robustness.py --pilot /path/to/verified-pilot --output /path/to/new-output
```

The canonical pilot workflow automatically runs these checks and retains
the following files in its robustness subdirectory:

- country_influence.csv, nonlinear.csv, wild_cluster.csv
- forward_predictions.csv, forward_metrics.csv, calibration.csv
- paired_differences.csv and robustness-summary.json

The existing pilot and original sources are revalidated by SHA-256.
Independent local cross-checks on the downloaded baseline artifact found
post-1990 country-deletion slopes between -8.24 and -6.25 percentage
points, GDP-adjusted tenure slopes between -14.11 and -11.25, and
wild-cluster interaction p=0.0085. In 294 historical test elections the
country-only Brier loss was 0.248498 versus 0.249934 with tenure. In 62
economic test elections, country-plus-GDP Brier loss was 0.248922 versus
0.249432 with tenure added. These are preliminary independently calculated
cross-checks, not accepted evidence from the committed robustness runner
until CI passes and its artifact is reviewed.

The limited economic holdout and possible survivor selection make
statistical association and incremental predictive utility distinct
questions. The article must report uncertainty in paired differences and
avoid treating small observed score differences as proof of equivalence.
