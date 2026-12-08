# The Cost of Governing: Is Electoral Defeat a Mathematical Inevitability?

Independent historical reconstruction and predictive audit of the reported
relationship between incumbency, economic performance and electoral outcomes in
parliamentary democracies. This public companion contains the research design;
the eventual long-form manuscript stays in the private editorial repository.

**Status: empirical analysis, robustness and permanent publication figures reproduced.**
[Run 47546574559](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/47546574559)
verified 571 elections, 481 known tenure/outcome rows and 189 complete GDP rows.
[Baseline run 47550403511](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/47550403511)
passed 26 tests and reproduced all 16 baseline specifications.
[Robustness run 47552091649](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/47552091649)
passed 32 tests and reproduced the sensitivity and forward-validation results.
The permanent 24 figure files were registered by merged PR #894. The
frozen publication projection and reference output are the manuscript evidence.

- [Research protocol](PROTOCOL.md): population, estimands, coding rules,
  model comparisons, validation, uncertainty and publication acceptance gates.
- [Data availability audit](DATA_AUDIT.md): existing canonical and external
  registry records, source gaps, coverage and immutable-input requirements.
- [Normalized input contract](INPUT_CONTRACT.md): reviewed history semantics,
  explicit missingness, pre-election feature timing and reproduction commands.
- [Panel builder](build_panel.py) and [offline tests](tests/test_build_panel.py):
  deterministic transformations of reviewed normalized input.
- [ParlGov source adapter](normalize_parlgov.py) and [source-specific decisions](PARLGOV_NORMALIZATION.md): verified release identity, source-coded pilot, existing WDI reuse and execution instructions.

## Reproduction roadmap

1. Confirm upstream electoral source versions, codebooks, licences and actual
   file coverage; inspect the shared archive before requesting new economic data.
2. Pin accepted input snapshots via the shared platform or canonical registry.
3. Build and validate an election/cabinet/party panel with deterministic
   identity and time-alignment tests.
4. Fit the prespecified models; record excluded rows, common-sample
   comparisons, country-level uncertainty and forward-validation predictions.
5. Produce reproducible result tables, original figures (Medium and print
   layouts), and a notebook; add scoped CI with pinned dependencies and
   deterministic fixtures.
6. Only after independent verification, freeze the companion commit and
   dependency manifest for the private manuscript.

The panel builder uses Python 3.12 and the standard library. The baseline
models and their tests use the pinned dependencies in `requirements.txt`;
install them before running the full test suite.
Source acquisition lives in the [data registry](https://github.com/DiogoRibeiro7/data/pull/338).
Run the offline contract tests with `python -m unittest discover -s tests -v`
from this directory. The canonical pilot has passed; the model runner freezes
its reviewed hashes. REPDEM normalization remains pending.
No data are mirrored and no hosted resources are created.

## Empirical pilot and descriptive evidence

The exact merged registry commit is `b05ff640b1cd94121822be4b7b1b8b0322ca3fb0`
([canonical registration PR #350](https://github.com/DiogoRibeiro7/data/pull/350)).
The [pilot workflow](../.github/workflows/electoral-fatigue-pilot.yml) now runs
on relevant PRs and supports manual dispatch without a registry input.
The canonical snapshot and the four WDI pages are checked by SHA-256.

[`describe_pilot.py`](describe_pilot.py) independently reconciles the panel
and normalized-input hashes, election identities, coverage, outcome domains,
tenure censoring and lagged macro timing. It generates `tenure_groups.csv`,
`country_coverage.csv` and `descriptive-summary.json` alongside the pilot
artifact. Retention groups are defined by 0, 1, 2 and 3+ prior incumbent
elections, before and after 1990, with all elections, observed GDP and GDP
growth strictly above 2% reported separately. Vote-share, seat-share, PM
retention and cabinet membership use their own observed denominators.
Wilson intervals are descriptive independent-binomial intervals, not
country-clustered inference. These results remain a source-defined pilot;
missing GDP, unknown tenure and missing outcomes are not zero-filled.

## Baseline econometric models

[Baseline model specification](BASELINE_MODELS.md) and
[implementation](fit_baseline.py) fit pooled and country fixed-effects
linear probability models, the prespecified 1990 interaction,
country/time-effect and common-cohort sensitivities, and pooled and
country-dummy logistic models. GDP specifications use identical complete-case
rows, with an explicit overlap sample for country logistic regression.
Country-clustered inference and standardized logistic probability contrasts
are reported separately; the secondary vote-share outcome has its own sample.

The verified historical panel lacks GDP observations before 1990.
Do not interpret the era interaction as an economic-adjusted structural
break, and do not interpret fitted values as out-of-sample predictions.
The workflow retains machine-readable models and row-level fits;
robustness, predictive validation and publication figures follow review.

## Robustness and forward validation

[Robustness protocol](ROBUSTNESS.md) and [implementation](robustness.py)
evaluate leave-one-country-out influence, nonlinear election tenure,
calendar-duration sensitivity, restricted wild-cluster bootstrap-t, and
expanding-window prediction. Train-only scaling and ridge-logistic country
offsets avoid using future outcomes or estimating country effects from
held-out rows. The comparison records cabinet-formation label embargoes,
skipped folds, unseen countries, calibration and paired loss differences.
All outputs remain retrospective, conditional on the frozen source-defined
pilot and revised GDP observations. Publication figures and the manuscript
follow successful reproduction and review.

## Publication package

See [figure inventory and reproduction instructions](FIGURES.md),
[frozen publication evidence](results/publication-summary.json),
[renderer](render_figures.py) and [notebook](publication.ipynb).
Eight original figures cover sample denominators, descriptive retention,
historical and economic estimates, nonlinear and country-deletion
sensitivity, held-out losses and paired predictive-loss intervals.
Both the Medium and print layouts have been rendered locally using the
reviewed workflow artifact. The canonical pilot CI verifies the projected
numbers before rendering and uploads the reproduced figure package for
review. The one-time publication staging job has been retired because the
permanent assets are already committed; see [figure registration history](FIGURES.md#permanent-image-registration).

## Versioned publication evidence

The permanent [figure manifest](figures/figure-manifest.json) and figures
were merged in [PR #894](https://github.com/DiogoRibeiro7/Medium-Blog/pull/894)
after all four checks passed. The two exact registry contracts are
[ParlGov 2024 V1](../data_sources/parlgov-2024-v1-electoral-fatigue.json)
and [WDI GDP and population](../data_sources/world-bank-wdi-gdp-resilience-2026-11-26-electoral-fatigue.json).
These describe the already-used inputs, not new acquisitions. Verify the
human-readable [reference output](output.txt) against the frozen publication
projection with `python reference_output.py --check`.

The repository's companion-tagging workflow versions this folder when
`output.txt` is present. The private manuscript will link to the tag that
contains the code, output, exact contracts and permanent figures. This
is a ParlGov pilot, not a completed REPDEM or household-income extension.
