# One CI pipeline on ten providers: which parts port and which parts lock you in

Companion code for a Medium article about CI/CD portability. One small Python package is given the same pipeline on ten CI providers, each written twice, and the files are then measured. Thesis: **the concepts of CI are portable, the YAML that expresses them is not.** Jobs, caches, matrices, services, artifacts, secrets and approvals exist almost everywhere; the keywords, the defaults, the runners, the marketplaces and the settings that live outside the file do not.

The pipeline: lint, unit tests on Python 3.11, 3.12 and 3.13, an integration test against PostgreSQL 16, a wheel and sdist build, and a release to TestPyPI on `v*` tags after a human approval. Triggers: pushes to `main`, pull requests, tags, a nightly run at 03:17 Berlin time and a manual run. Superseded runs on branches are cancelled.

Providers: GitHub Actions, GitLab CI/CD, Azure Pipelines, Bitbucket Pipelines, CircleCI, Buildkite, Jenkins (declarative), Forgejo Actions, Woodpecker CI and Drone.

Two styles per provider, in `pipelines/<style>/<provider>/`:

- **native**: the logic inline, in the idiom each provider's documentation uses, including its marketplace (actions, tasks, orbs, pipes, plugins);
- **thin**: every command moved into [`ci.sh`](ci.sh), a POSIX shell script; the YAML keeps only triggers, matrix, cache, services, artifacts, secrets and gates, and calls `sh ci.sh <step>`.

## What it finds

All numbers are in [`analysis/output.txt`](analysis/output.txt). A line is a non-blank, non-comment line of a CI file.

**Thin files are shorter, but what is left is glue.**
- Native: 965 lines over the ten providers, 96.5 per provider; 82% are the provider's own keywords (glue), 12% the project's commands, 5% marketplace references.
- Thin: 727 lines, 72.7 per provider (−25%); 89% glue. Glue fell by only 19%.
- `ci.sh` has 49 lines and is identical everywhere. In the thin style it is 26% (Drone) to 50% (Buildkite) of the whole pipeline, 42% on average: the larger part of each pipeline is still provider-specific.

**Almost nothing copies line for line.**
- The share of a target file found verbatim in a source file averages 11.6% (native) and 11.5% (thin) over the 90 ordered pairs, and 11.9% and 12.4% when list dashes, quotes and spacing are ignored; 9.8% and 9.6% outside two families.
- The families: GitHub to Forgejo 68% native and 81% thin (Forgejo to GitHub 50% and 76%); Drone to Woodpecker 55% and 38%. Jenkins shares no line with anyone.
- Migrating means writing 85.6 lines of the target on average in the native style and 64.5 in the thin style.

**Even the payload leaks.** The five thin steps are the same five commands everywhere, but in four providers one line needs provider syntax: Azure copies the wheel from `$(Pipeline.Workspace)`, Buildkite fetches the token with `buildkite-agent secret get`, Bitbucket reaches PostgreSQL on `localhost` and Jenkins sets the database URL inline. In the native style there are three spellings of the unit-test command, because CircleCI and Bitbucket look for test reports in their own places.

**Where each concept lives** (figure 3, [`analysis/concepts.py`](analysis/concepts.py), with a source for every cell the files cannot show): of 80 cells (8 concepts by 10 providers), 47 are the provider's own keywords, 9 a marketplace component, 14 settings outside the file and 10 a workaround. No concept is expressed the same way on all ten. Four providers can only schedule in UTC (Azure in YAML, Bitbucket, CircleCI, Drone); a UTC cron for a 03:17 Berlin run is an hour late on 217 days of 2027.

**Outside the file.** Before the thin pipeline behaves as written, each provider needs 2 (GitHub) to 6 (Buildkite, Woodpecker, Drone) settings that no YAML file holds: schedules, secrets, approvals, cancellation, trust, registration and runners. 42 in total.

**Marketplace references.** The native files name 23 components. GitHub's five actions are pinned to commit SHAs; Azure's four tasks and Forgejo's four actions to major versions; CircleCI's orb, Bitbucket's pipe and Buildkite's four plugins to exact tags; Jenkins's four plugins carry no version in the file at all.

## What was checked, and what was not

- Every YAML file validates against its provider's published schema (the SchemaStore copies vendored in `check-jsonschema` 0.40.0); see [`analysis/validation.txt`](analysis/validation.txt). Drone's multi-document file is split; Azure's is read with all scalars as strings, as Azure reads it. Jenkinsfiles have no schema; the tests only check that brackets balance.
- `actionlint` 1.7.12 passes both GitHub files and rejects both Forgejo files with 7 errors: 5 for the runner label `docker` and 2 for the full-URL artifact actions. GitHub's JSON schema accepts them.
- `sh ci.sh ci` (lint, tests, build) runs in this repository's own GitHub workflow, together with the integration test against a PostgreSQL service.
- The pipelines were **not** run on the ten providers. That needs ten accounts, runners and the settings listed above. The claims about behaviour outside the files (time zones, cancellation, approvals, caches) come from the providers' documentation and release notes, linked in `concepts.py`.

## Layout

- `src/tinystats/`, `tests/`: the package the pipelines build (robust statistics: median, MAD, winsorized mean, bootstrap interval) and its tests; `tests/test_integration_db.py` needs `DATABASE_URL`.
- `ci.sh`: the thin pipeline's steps: `setup`, `lint`, `test`, `integration`, `build`, `release` (a dry run unless `PYPI_TOKEN` is set).
- `pipelines/native/<provider>/`, `pipelines/thin/<provider>/`: the CI files, at the paths each provider expects relative to a repository root.
- `analysis/lockin.py`: line classification and the copy matrix. `analysis/concepts.py`: the concept grid and the out-of-file settings, with sources. `analysis/measure.py`: writes `output.txt`. `analysis/validate.py`: writes `validation.txt`. `analysis/figures.py`: draws `publication_figures/`.
- `tests/test_analysis.py`: the classifier on known lines, the thin files calling every step, the grid's completeness, the 2027 summer-time count.

## Reproduce

```sh
sh ci.sh ci                                   # lint, unit tests and build of the package
python -m pip install -r requirements-analysis.txt
python analysis/measure.py                    # analysis/output.txt
python analysis/validate.py                   # analysis/validation.txt
python analysis/figures.py                    # publication_figures/*.png
```

To try a pipeline on a provider, copy this folder to the root of a new repository and copy the contents of one `pipelines/<style>/<provider>/` folder to that root, then create the settings listed for that provider in `concepts.py`.

## Licence

Apache-2.0. Contact: Diogo Ribeiro, dfr@esmad.ipp.pt.
