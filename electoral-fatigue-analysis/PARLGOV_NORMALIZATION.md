# ParlGov normalization and preliminary panel

This adapter is a **source-defined pilot**, not the final REPDEM analysis or
an exact replication of the motivating regression. The acquisition artifact
from [data run 47222718194](https://github.com/DiogoRibeiro7/data/actions/runs/47222718194)
was inspected locally and the database SHA-256 confirmed:
`e7ed3de0d22f31085b09edb1b08de3e74b25b1e0b473706630c6ff4066a2877f`.
The original release codebook describes post-1945 or post-democratization
coverage, experimental earlier data, alliance coding and caretaker conventions.
See the [source review](https://github.com/DiogoRibeiro7/data/tree/main/external/parlgov-2024)
and [release DOI](https://doi.org/10.7910/DVN/2VZ5ZC).

## Source-specific decisions

- Use `info_id` to identify national parliamentary elections; do not assume
  that an election-type foreign key equals the displayed category order.
- Use original `election`, `election_result`, `cabinet`, `cabinet_party`,
  `party` and `country` tables. The expanded `view_cabinet` includes
  parliamentary parties and can duplicate candidate membership keys. The
  original cabinet-party table has no duplicate cabinet-party key groups.
  The original cabinet table contains 1,622 records, compared with 1,621
  cabinet IDs in the view (Romania's Roman I, 26 December 1989, is absent
  from the view). Do not reconstruct cabinet membership from parliamentary seats.
- Source coverage: 845 distinct national elections across 37 countries, 610
  with dates in 1952–2025 before exclusions; the latest is 25 June 2023.
  The pilot uses post-1945 source-coded histories and an exclusive
  1 July 2023 ascertainment cutoff. It excludes Switzerland (collective
  executive), Cyprus (presidential system) and Turkey (regime transitions
  need separate coverage review). These are explicit conservative design
  choices, not estimates of electoral effects. The other 34 countries
  follow the source's democracy and transitional-election coding, pending
  independent country-level review. Do not treat this as the final roster.
- Retain all observed in-segment parliamentary elections, including
  pre-1952 elections, and verify adjacent predecessor links in both election
  and cabinet tables. Truncate pre-1945 spells; mark initial spells
  left-censored. Use explicit unknown intervals before the first observed
  cabinet; do not backfill a governing party.
- Cabinet dates follow source start-date conventions, and the next
  observed cabinet start ends the prior episode. This is not a measure of
  active governing days: brief caretakers may be unrecorded under the
  source's three-month rule. The source's preceding parliamentary election
  ID supplies the formation link; the common panel builder checks it
  against the first substantive post-election cabinet. A missing or
  ambiguous PM flag yields unknown history, not an inferred partisan loss.
  The explicit technical `none` party means no party affiliation, not a
  party spell. Keep defector flags visible in the diagnostic audit; this
  version follows the source's PM flag, not a new affiliation crosswalk.
- Use source party IDs, not name matching or successor/merger imputation.
  Retain raw party-level vote percentages and seat percentages of the
  source seats total. Mark technical, no-family, parliamentary-group,
  alliance member/target and nested-alliance result rows non-comparable
  for both vote and seat changes. This conservative exclusion can reduce
  coverage; it is not a claim that such observations are intrinsically
  invalid. Exact source ID is a working comparability convention; a
  full party-lineage and electoral-system review remains necessary.
- The flags required by the common input contract indicate the reviewed
  source-specific conventions and verified source-chain checks, **not**
  independent historical validation of every election or party. The
  source audit explicitly marks the latter as incomplete.

## Reuse of existing macro snapshots

The adapter accepts the four original WDI observation pages from
`datasets/world-bank-wdi-gdp-resilience-2026-11-26/raw/` in the canonical
[data registry](https://github.com/DiogoRibeiro7/data). SHA-256 values match
the existing [metadata](https://github.com/DiogoRibeiro7/data/blob/main/datasets/world-bank-wdi-gdp-resilience-2026-11-26/metadata.yaml).
No new download from the World Bank is required. The source covers 33
requested geographies, 1995–2025; it lacks the historical coverage for a
full pre-1990 growth interaction. Exact t-1/t-2 joins produce explicit
missingness, not interpolation or zero growth. Revised data are not
real-time election information. Omit the WDI directory for an electoral-only
pilot; do not report an economic model from that output.

## Reproduction

After canonical registration, use the
[manual pilot workflow](../.github/workflows/electoral-fatigue-pilot.yml)
with the exact **merged** registry commit containing both canonical
datasets. The workflow checks the Git checkout and original file hashes,
runs the tests and produces normalized.json, panel.csv, audit.json,
source-audit.json and the exact registry and companion commit IDs. It
does not publish a dataset, fit a regression or generate article claims.

Local equivalent, using a verified canonical checkout or cached original
files with the same hashes:

```bash
cd electoral-fatigue-analysis
python -m unittest discover -s tests -v
python normalize_parlgov.py \
  --database /path/to/verified/parlgov-experimental.db \
  --wdi-dir /path/to/registry/datasets/world-bank-wdi-gdp-resilience-2026-11-26/raw \
  --output /path/to/new-pilot-directory
```

The registry's registration implementation [PR #346](https://github.com/DiogoRibeiro7/data/pull/346)
is merged and passed staged registration validation. At the time of this
adapter PR the actual canonical registration branch was absent; the pilot
workflow therefore remains manually gated on a real registry commit.
The source inspection was performed on the recovered artifact, but no
empirical pilot output or fitted result has been produced by this adapter
yet. Review missingness, formation-link exceptions and institutional/party
coding before treating the output as evidence. Register a canonical
consumer only after a verified run and actual immutable registry commit.
