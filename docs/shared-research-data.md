# Shared research data

Migrated studies use the original canonical contracts in `data_sources/`.
Analytical scripts, local data paths and source vintages are unchanged.
The data platform's resolver checks every byte and materializes independent
local copies, reusing a content-addressed cache across projects. It comes
from two platform packages, pinned at their v0.3.0 commits:
[data-platform-access](https://github.com/DiogoRibeiro7/data-platform-access)
(`data_platform_access.contracts.raw`, the raw contracts) and
[data-platform-lakehouse](https://github.com/DiogoRibeiro7/data-platform-lakehouse)
(`data_platform_lakehouse.raw.mirror`, the verified cache). Until December
2026 the same code ran from the Data Platform Lab at `1312d5f`; it moved to
the packages unchanged.

## Internal research

Use a platform Python environment independently of the pinned analysis
dependencies. Install the access package there (it brings the lakehouse
and the R2 client), and set the path to its interpreter:

```bash
python -m venv /path/to/dpl-venv
/path/to/dpl-venv/bin/python -m pip install \
  "data-platform-access @ git+https://github.com/DiogoRibeiro7/data-platform-access.git@v0.3.0"
export DPL_PLATFORM_PYTHON=/path/to/dpl-venv/bin/python
cd eu-funds-absorption
python fetch.py              # offline/cache-only by default
python fetch.py --backend r2 # populate missing objects from the private mirror
python fetch.py              # reuse verified objects
```

Set `DPL_MIRROR_BUCKET`, `DPL_MIRROR_ENDPOINT`, `DPL_MIRROR_ACCESS_KEY_ID`
and `DPL_MIRROR_SECRET_ACCESS_KEY` privately in the process environment
(`AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` are still accepted there).
Use the registry mirror's bucket-scoped read-only token, not the curated
archive token. See the [mirror runbook](https://github.com/DiogoRibeiro7/data-platform-lakehouse/blob/268caddba8e01b06124a5506d66053c356ec2871/docs/raw-registry-mirror.md).

The default shared cache is `~/.cache/dpl/raw`; override with
`--cache-root PATH`. Matching workspace files are reused, and cache misses
use only the selected backend. Corruption or missing objects fail closed.
After investigating a corrupt local file, remove it explicitly and resolve
again. Keep the cache private. The report preserves original contract
hashes, source and destination paths, object pins and actual transports.

## Public reproduction

Public CI explicitly uses `--backend registry` to resolve the same
immutable canonical snapshots without private credentials. This uses
the platform's standard-library resolver, not the original providers.
CI checks out only the two resolver packages at pinned commits and puts
their sources on `PYTHONPATH`; nothing is installed. For local
reproduction, obtain the pinned sources once:

```bash
git clone https://github.com/DiogoRibeiro7/data-platform-access.git /path/to/dpl-access
git -C /path/to/dpl-access checkout 8e4cd99eb463f722e52be3a1a42aa999a38bc033  # v0.3.0
git clone https://github.com/DiogoRibeiro7/data-platform-lakehouse.git /path/to/dpl-lakehouse
git -C /path/to/dpl-lakehouse checkout 268caddba8e01b06124a5506d66053c356ec2871  # v0.3.0
export PYTHONPATH="/path/to/dpl-access/src:/path/to/dpl-lakehouse/src"
unset DPL_PLATFORM_PYTHON
cd eu-funds-absorption
python -m pip install -r requirements.txt
python fetch.py --backend registry
python analysis.py
```

Public mode permits only validated, pinned registry commit/path pairs,
refuses redirects, and applies the same size and digest checks. An
explicit public read can seed the shared cache. It is not a fallback
for an R2 failure.

## Migrated consumers (first batch)

| Project | Layout | Pinned files |
| --- | --- | ---: |
| `eu-funds-absorption` | data/dataset/raw | 17 |
| `wealth-debt-demand` | data/dataset/raw | 10 |
| `debt-limit-who-pays` | data/dataset/raw | 11 |
| `house-techno-origins` | flat data | 6 |
| `new-york-dance-clubs` | flat data | 7 |

49 unique objects serve 51 local destinations. AMECO is reused by three
studies. Historical pins are unchanged: an older object might not yet be
present in the private mirror. Report that for controlled historical
backfill rather than silently repinning or using an implicit fallback.
This migration does not certify live R2 coverage or migrate external and
restricted inputs.

## Registry-relative Eurostat consumers

| Project | Layout | Pinned files |
| --- | --- | ---: |
| `food-vat-shares` | data/raw | 7 |
| `services-relative-prices` | data/raw | 5 |
| `eu-material-use` | data/raw | 10 |
| `services-energy-time` | data/raw | 7 |

These four studies keep all 29 original file destinations and canonical
contract pins. The services-relative-prices contract is also used by
`portugal-low-wage-trap` under its existing dataset-prefixed layout.
Both layouts can reuse identical objects in the same content-addressed
cache. No live Eurostat queries or private credentials are required for
public reproduction. Private mirror coverage of historical pins remains
subject to the same explicit backfill policy.

## Additional flat-layout music history consumers

| Project | Layout | Pinned files |
| --- | --- | ---: |
| `san-francisco-dance-floor` | flat data | 9 |
| `detroit-berlin-techno-heritage` | flat data | 6 |
| `ibiza-history` | flat data | 11 |
| `portugal-rave-decade` | flat data | 5 |

All 31 original destinations and contract pins are retained. The Ibiza
study can reuse the HICP object from services-relative-prices, and
Detroit/Berlin can reuse the Detroit population object from house-techno-origins.
Cache reuse depends on exact content identity, not dataset name. Public
reproduction requires no original-provider requests or private credentials;
private historical mirror coverage is not certified by this migration.

## Fiscal rules and household consumption consumers

| Project | Layout | Pinned files |
| --- | --- | ---: |
| `golden-rule-fixed-baseline` | data/dataset/raw | 7 |
| `engel-curves-basic-needs` | data/eurostat, data/ameco, data/wages | 21 |

All 28 original destinations and contract pins are retained. The Engel
study preserves its explicitly named subdirectories and reuses the AMECO
archive already selected by other studies. The adapter rejects incomplete
named-layout mappings. No live provider requests or private credentials
are needed for public reproduction; private historical mirror coverage
remains unverified.

## Quality of life, sports and auction consumers

| Project | Layout | Pinned files |
| --- | --- | ---: |
| `portugal-quality-of-life` | flat data | 13 |
| `football-owner-of-last-resort` | flat data | 1 |
| `franchise-relocation` | flat data | 3 |
| `auction-entry-boem` | data/boem and data/case_study | 23 |

All 40 original destinations and contract pins are retained. The BOEM
consumer deliberately omits only the leading registry `raw/` directory,
retaining all nested paths. The adapter verifies its declared destination
against that mapping and rejects other aliases. The bid-table rebuild,
unit tests, exact committed-result checks and figures remain unchanged.
Public reproduction uses the pinned registry objects; no original-provider
requests or private credentials are required. Historical R2 coverage is
not certified by this migration.

## Procurement and bid-screen consumers

| Project | Layout | Pinned files |
| --- | --- | ---: |
| `portugal-procurement-thresholds` | data/dataset/derived or raw | 20 |
| `bid-rigging-screens` | data/raw | 3 |

All 23 original destinations and contract pins are retained. The BASE
extract remains the existing pseudonymised snapshot, with no change to
its content or redistribution policy. Mendeley inputs retain their exact
CRLF bytes. Public reproduction uses the pinned registry objects, and
internal research may reuse verified cache objects or explicitly select
R2. No live provider requests, new redistribution or private credentials
are needed for public reproduction. Historical R2 coverage remains
unverified.

## Wage dynamics and GDP revision consumers

| Project | Layout | Pinned registry files |
| --- | --- | ---: |
| `europe-pay-ratchet` | data/external | 2 |
| `portugal-gdp-population-revision-precision` | data/dataset/raw | 20 |

All 22 canonical destinations and pins are retained. The pay-ratchet
consumer uses exact, reviewed aliases and rejects other destinations;
its former revision override is retired because the contracts are immutable.
The GDP revision consumer also requires one separately pinned forecast
from the study repository. Its fetcher checks the original size and digest,
and contacts that repository only with explicit `--fetch-study` consent.
The forecast is not added to the registry or R2 by this migration.
Public CI explicitly selects registry transport and the frozen forecast
retrieval. Internal offline runs require a verified local forecast file.
Historical R2 coverage remains unverified.

## Mixed finance and macroeconomic consumers

| Project | Canonical files | External files |
| --- | ---: | ---: |
| `long-horizon-stock-risk` | 3 | 1 |
| `rent-or-buy-us` | 30 | 4 |
| `us-germany-gdp-gap` | 5 | 1 |

All 38 canonical and six external file destinations retain their original
pins. Canonical files use the shared resolver with explicit registry,
R2 or offline transport. External references use a separate reviewed
URL and path allowlist and exact size and SHA-256 verification. They
are materialized only in the consumer's existing ignored data directory,
never stored in the shared cache, data registry or R2 by this migration.

`python fetch.py` is offline by default and requires all external files
to be present and valid. For public reproduction use
`python fetch.py --backend registry --fetch-external`; for an internal R2
run use `python fetch.py --backend r2` with verified local external files,
adding `--fetch-external` only if deliberate external retrieval is required.
No external source is an implicit fallback for a canonical failure.
A missing or revised external source can still block reproduction;
do not change pins or redistribute restricted material to bypass this.
Historical R2 coverage remains unverified.

The `rent-or-buy-us` workflow uses routine canonical-only validation and
explicit full reproduction via the `reproduce_external` workflow input.
This prevents a live FRED or archive outage from blocking unrelated routine
checks. Full reproduction still fails closed, retains its exact output
comparison and figure checks, and requires the original external pins.
