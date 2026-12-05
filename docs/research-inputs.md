# Shared research data inputs

The canonical registry (`DiogoRibeiro7/data`) remains authoritative for
approved source bytes. Data Platform Lab resolves those exact inputs by
SHA-256 and length, reusing its private R2 mirror and a local
content-addressed cache. The migrated research projects use one shared
adapter, `scripts/research_inputs.py`, instead of independent HTTP
downloaders. Their analysis, tests, figures and output references are
unchanged.

## Migrated projects

| Project | Canonical contracts | Local file destinations |
| --- | ---: | ---: |
| eu-funds-absorption | 4 | 17 |
| house-techno-origins | 1 | 6 |
| detroit-berlin-techno-heritage | 2 | 6 |
| new-york-dance-clubs | 3 | 7 |
| Total | 10 | 36 |

The original contracts and registry commits are retained. The adapter maps
the original local aliases onto each existing analysis directory, including
the shared AMECO contract. Two articles can pin different revisions of the
same source filename; the cache uses the byte hash, not the filename or
dataset name. It never silently upgrades a historical source.

## Install the pinned platform client

Use Python 3.11–3.14 and the reviewed platform commit:

```bash
git clone https://github.com/DiogoRibeiro7/data-platform-lab.git /path/to/data-platform-lab
git -C /path/to/data-platform-lab checkout d7abf65b0cb0a5dd7dfb4aa4e2ee4c7eced96e69
export PYTHONPATH="/path/to/data-platform-lab/python/src"
```

For R2 access use the platform's installed runtime (for example
`python -m pip install /path/to/data-platform-lab/python` in the
research virtual environment). Offline and public bootstrap use only
the platform's standard-library raw resolution modules. Keep the
platform revision pinned; the helper reports the expected client revision.

Configure the **registry mirror**, not the curated archive. Supply the
private read-only credentials through the process environment:
`DPL_MIRROR_BUCKET`, `DPL_MIRROR_ENDPOINT`,
`AWS_ACCESS_KEY_ID`, and `AWS_SECRET_ACCESS_KEY`. Never commit credentials.
See the platform's
[raw mirror guide](https://github.com/DiogoRibeiro7/data-platform-lab/blob/d7abf65b0cb0a5dd7dfb4aa4e2ee4c7eced96e69/docs/raw-registry-mirror.md).

```bash
cd eu-funds-absorption
python fetch.py --backend r2
# Reproduce later without a storage connection:
python fetch.py --backend offline
python analysis.py
```

The default shared cache is `~/.cache/dpl/raw`. Use a private trusted
filesystem supporting hard links; `--cache-root PATH` overrides it.
Each project receives independent verified copies. Existing correct files
are reused; a corrupt workspace file or cache object fails closed. Remove
or quarantine a corrupt file explicitly after investigation. A missing
historical mirror hash needs a controlled registry mirror repair, not
an implicit provider download. No raw bytes or credentials are committed
to this repository.

## Public reproduction CI

The four existing reproduction workflows still run their full unit tests,
compare committed reference output, and check figures. They check out the
platform at the exact reviewed commit and use an explicit
`--backend registry-bootstrap` mode with a **separate public cache** at
`~/.cache/dpl/public-ci-raw`. On cache misses this mode streams only
the pinned public objects from `DiogoRibeiro7/data`, refuses redirects,
and delegates verification and atomic cache population to Data Platform
Lab. This is not R2 access or an upstream source refresh. No private
credentials are provided to public PR jobs. GitHub Actions restores
and saves the public cache, and each reproduction verifies a subsequent
offline request. Cache loss or eviction may require another public
registry bootstrap; no workflow falls back from R2 or offline to GitHub.

To reproduce without private credentials, explicitly select the public
bootstrap and keep that separate cache:

```bash
python fetch.py --backend registry-bootstrap
python fetch.py --backend offline --cache-root "$HOME/.cache/dpl/public-ci-raw"
```

## Next migration

Only the four named consumers have been migrated in this batch.
Other acquisition scripts, external-only contracts, legacy contracts
without exact lengths, private inputs and provider-specific acquisitions
remain to be reviewed. Do not copy external or restricted inputs into
the public CI cache. The private R2 path requires a live operator check
of all historical hashes; a successful public bootstrap does not prove
they exist in R2.
