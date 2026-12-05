# The Cost of Governing: Is Electoral Defeat a Mathematical Inevitability?

Independent historical reconstruction and predictive audit of the reported
relationship between incumbency, economic performance and electoral outcomes in
parliamentary democracies. This public companion contains the research design;
the eventual long-form manuscript stays in the private editorial repository.

**Status: canonical inputs registered; empirical panel and descriptive validation implemented.**
The workflow executes the pinned source-defined pilot and produces its evidence
as an artifact. Its first successful run and review are required before treating
the tables as accepted empirical results. No econometric model has been fitted.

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

The builder and its tests use the Python 3.12 standard library only.
Source acquisition lives in the [data registry](https://github.com/DiogoRibeiro7/data/pull/338).
Run the offline contract tests with `python -m unittest discover -s tests -v`
from this directory. The ParlGov normalization adapter now exists; execute the pinned canonical pilot
and inspect real outputs before estimation. REPDEM normalization remains pending.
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

