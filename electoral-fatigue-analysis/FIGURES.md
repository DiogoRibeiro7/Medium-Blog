# Publication figures and frozen evidence

The reviewed [robustness run 47552091649](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/47552091649)
completed successfully with 32 tests. It produced artifact 15946103292,
independently downloaded and verified against archive SHA-256
`58e38d9b9443072ca872dce1d3d69a131c1f1fa105d80b5f5b3c73d217b68a64`.
The corresponding implementation was merged in PR #875 at
`bfea044b45abd292368a9b9c8c49b997f74bf3fc`.

[results/publication-summary.json](results/publication-summary.json) preserves
a compact projection of the reviewed descriptive, model and robustness JSON
files, including their original SHA-256 fingerprints, full panel/source audit
pins, and original workflow checkout commit. Numbers are rounded to nine
decimal places only in this publication projection. The original detailed
results are reproducible by the canonical pilot workflow; no source is fetched
again from its provider. The frozen projection is not a new fit.

## Figure inventory

All figures are original visualizations of the source-defined pilot. The
script produces wide Medium PNGs (10.5 inches at 180 dpi), and separately
laid-out 117 mm print figures (7-point base type; 300 dpi PNG and SVG).
Blue circles and orange squares distinguish comparisons without reliance
on color alone where two series share an axis.

| Figure | Source and interpretation |
| --- | --- |
| 01-coverage | Total elections and observed denominators. These are overlapping subsets, not a sequential attrition funnel. |
| 02-retention | Before/after 1990 observed PM-party retention, with each denominator and descriptive Wilson intervals. |
| 03-historical-effects | Pooled, country, both-era country, country/decade LPM and standardized country-logit probability contrasts. Country-clustered 95% intervals. |
| 04-economic-effects | Matched 189-election GDP sample, with aggregate and per-capita real GDP alternatives. Per prior election or per one percentage point of real GDP growth. |
| 05-nonlinear-tenure | Country-adjusted tenure categories compared with zero prior incumbent elections. Country-clustered 95% intervals. |
| 06-country-influence | Full-sample point estimates and min/max leave-one-country-out estimates; endpoint labels identify omitted countries. Ranges are **not** confidence intervals. |
| 07-forward-loss | Held-out Brier losses for all four historical and eight economic prediction models. The two panels have distinct matched cohorts, 294 and 62 elections. |
| 08-paired-loss | Paired incremental Brier loss of adding tenure to the country or country+GDP model, with country-bootstrap intervals conditional on predictions. Negative differences favor adding tenure; both intervals cross zero. |

Use the [publication projection](results/publication-summary.json) for exact
plotted values and the baseline/robustness reports for inference and limitations.
The original source is Döring and Manow, *Parliaments and Governments Database:
Release 2024*, Harvard Dataverse V1, [DOI](https://doi.org/10.7910/DVN/2VZ5ZC).
Economic observations are the reviewed World Bank WDI snapshot in the
[canonical registry](https://github.com/DiogoRibeiro7/data/tree/b05ff640b1cd94121822be4b7b1b8b0322ca3fb0).
These are retrospective associations and historical prediction scores,
not causal effects or prospective election forecasts. No pre-1990 GDP
adjustment is possible with this vintage; no final REPDEM population is claimed.

## Reproduce

From the companion folder:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python render_figures.py --output /path/to/new-wide-figures
BOOKFIG_MEDIA=print python render_figures.py --output /path/to/new-print-figures
python render_figures.py --output /path/to/new-package --media both
```

The optional `--pilot /path/to/verified-pilot` validates regenerated
descriptive/model/robustness summaries against the publication projection:
panel, normalized input and audit hashes must match exactly, as must
membership/counts; numerical estimates must agree within absolute
5e-8 or relative 1e-8 tolerance. The generated manifest records the original
evidence and renderer digests, newly verified summary hashes (if supplied),
Matplotlib version, each image hash, layout dimensions and captions.
Offline rendering does not claim that a fresh analysis was executed.

The [reproduction notebook](publication.ipynb) reads the same frozen
projection and calls the renderer; there is no separate statistical code path.

## Permanent image registration

All 24 publication images and the [figure manifest](figures/figure-manifest.json) were registered in [merged PR #894](https://github.com/DiogoRibeiro7/Medium-Blog/pull/894). The original one-time staging job prepared a dedicated review branch, verified the package inventory and SHA-256 hashes, and never pushed directly to main. Its [historical workflow definition](https://github.com/DiogoRibeiro7/Medium-Blog/blob/cff9753cc886f74b1b7db1249e998c1629833f7e/.github/workflows/electoral-fatigue-pilot.yml) is preserved at an immutable commit.

The staging job and its manual input are now retired. The [canonical pilot workflow](../.github/workflows/electoral-fatigue-pilot.yml) continues to reproduce and validate the analysis, generate both publication layouts, and upload the figure and panel artifacts on relevant runs. For any future publication revision, regenerate into a separate directory and review the changed manifest and assets before committing them in a dedicated pull request. Do not silently overwrite the archived publication evidence.
