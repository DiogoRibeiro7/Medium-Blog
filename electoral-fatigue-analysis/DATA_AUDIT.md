# Data availability audit — 2026-12-02

This is a discovery record, not an accepted dependency contract. The canonical
registry's dataset and external catalogues were inspected on the default branch
along with relevant metadata. Actual R2 catalogue/Parquet fingerprints,
registry commit pins and raw byte verification remain outstanding. No source
was downloaded or mirrored in this phase.

## Reuse candidates already in the registry

| Registry record | Candidate variables | Known coverage / limitations |
| --- | --- | --- |
| [WDI GDP resilience snapshot](https://github.com/DiogoRibeiro7/data/tree/main/datasets/world-bank-wdi-gdp-resilience-2026-11-26) | Real GDP (NY.GDP.MKTP.KD), population (SP.POP.TOTL), derived real GDP per capita | 33 requested countries, 1995–2025; 1995 level gives first within-snapshot growth in 1996. Does not cover the full 1952–2025 population. Metadata reports complete GDP/population; verify bytes and overlap. |
| [Eurostat debt adjustment incidence](https://github.com/DiogoRibeiro7/data/tree/main/datasets/eurostat-debt-adjustment-incidence-2026-12-01) | HICP, income by decile, unemployment | Candidate only; verify exact series, dates, geography, population, units and frequency before selection. |
| [Eurostat quality of life](https://github.com/DiogoRibeiro7/data/tree/main/datasets/eurostat-europe-quality-of-life-2026-12-01) | Median equivalised net income in PPS; price level indices | Income and price-level series from 2015 for European countries. Cross-sectional PPS/price-level indices are not real disposable income growth or CPI inflation. Not a substitute without a compatible temporal measure. |
| [OECD household distribution and debt](https://github.com/DiogoRibeiro7/data/tree/main/datasets/oecd-household-distribution-sector-debt-2026-12-01) | Household distributional accounts | Candidate only: euro area and USA per catalogue; check whether real per-capita disposable-income series are included. |
| [Maddison Project 2023](https://github.com/DiogoRibeiro7/data/tree/main/external/maddison-project-database-2023) | Historical GDP per capita and population | Existing external source record, CC BY 4.0; inspect any exact existing snapshot and historical definitions before use. Not automatically equivalent to official national-accounts aggregate growth. |
| [OECD analytical house prices](https://github.com/DiogoRibeiro7/data/tree/main/external/oecd-analytical-house-price-indicators) | House prices, rent, affordability | Existing external record; redistribution unresolved. Reuse an approved pinned input if available; otherwise review rights, do not mirror. |
| [OECD average annual wages](https://github.com/DiogoRibeiro7/data/tree/main/external/oecd-average-annual-wages) | Real average annual wages | Existing external record; redistribution unresolved. Secondary measure, not disposable income. |

The WDI snapshot metadata identifies the following raw observation-page SHA-256
values. These are discovery evidence from metadata, not independently verified
file bytes or a commit-pinned consumer contract:

| Path relative to WDI dataset | Metadata SHA-256 |
| --- | --- |
| raw/NY.GDP.MKTP.KD.page-1.json | 78a7321e45521c73b724f5f96afc2e8463cb07aa7ee42c53c4ce6b095b02423d |
| raw/NY.GDP.MKTP.KD.page-2.json | b4a3be7d6e0badc482a5ff583f2b10f47396b7e4d1014164fa4fd7b56ebadcbc |
| raw/SP.POP.TOTL.page-1.json | d01d9e54556d0078c6387b0bf1cf2d66546c55178d3d783228833695c0fe9706 |
| raw/SP.POP.TOTL.page-2.json | 89b1116ad1f97d930ba6ecdd92824de29d90ccb7912c168ccdd501edd1140bc6 |

## Genuine source gaps and acquisition candidates

No matching cross-national parliamentary election/cabinet dataset was
identified in the two registry catalogues during discovery. This does not
prove that none exists in another verified archive.

1. **REPDEM 2026.10** — primary candidate. The
   [provider's dataset page](https://repdem.org/index.php/current-dataset/)
   documents basic government and lower-house election data covering 33
   parliamentary democracies from 1945 or democratic transition to
   30 September 2026. The October release first includes only parties and
   alliances with at least one seat; this is a serious limitation for
   vote-share outcomes and party disappearance. Acquire election,
   alliance, party and cabinet/party-membership files with codebooks and
   change log if licensing permits; verify exact schema, party IDs, election
   coverage and historical roster. Cite Hellström, Lindahl and Karlsson
   Gustafsson (2026), REPDEM Basic and Election datasets, version 2026.10.
   [Release announcement](https://repdem.org/index.php/2026/10/16/new-data-release-october-2026/).
   Licence/redistribution and file hashes are not yet established.
2. **ParlGov 2024** — overlapping-source consistency checks and possible historical
   source supplement. [Stable release](https://doi.org/10.7910/DVN/2VZ5ZC)
   covers elections and cabinets through June 2023 according to the
   [provider announcement](https://www.parlgov.org/2024/08/12/parlgov-2024-released/).
   It cannot cover all 2024–2025 outcomes. REPDEM draws on ParlGov, so
   agreement is not independent confirmation; verify selected cases against
   official national election/cabinet records. Inspect exact
   Dataverse version/file terms, identity crosswalk, codebook and hashes.
3. **Historical macro coverage** — WDI snapshot above is insufficient before
   1995 and outside its 33 requested geographies. First inspect any archived
   compatible historical inputs (including existing Maddison source).
   Only then consider missing-year/country national real GDP, population,
   inflation and unemployment from authoritative World Bank/OECD or
   historical macro sources. Retain documented price basis, continuity and
   revisions; do not splice incompatible series without a sensitivity audit.
4. **Household conditions** — check existing Eurostat/OECD sources for
   real per-capita disposable income growth, consumer prices, national
   unemployment and housing price-to-income/rent indicators. Acquire only
   demonstrated gaps after verifying units, temporal coverage and rights.
   Rich household specifications may necessarily have a shorter sample.

## Before acquisition or estimation

From a configured data-platform-lab environment, run the shared research
catalogue search for real GDP, population, inflation, unemployment, household
income, wages, housing affordability and election/cabinet data. Read the
[reuse guide](https://github.com/DiogoRibeiro7/data-platform-lab/blob/main/docs/research-data-reuse.md).
For R2 discovery:

```bash
data-platform-lab research-data search --backend r2 --query "GDP"
data-platform-lab research-data search --backend r2 --query "population"
data-platform-lab research-data search --backend r2 --query "inflation"
data-platform-lab research-data search --backend r2 --query "unemployment"
data-platform-lab research-data search --backend r2 --query "household"
data-platform-lab research-data search --backend r2 --query "housing"
data-platform-lab research-data search --backend r2 --query "election"
```

If unavailable, inspect the verified local archive/cache and canonical registry.
Record candidate dataset ID, exact vintage, units, columns, country/year
coverage, missingness, natural grain, attribution and actual verified hashes.
Use article-data.json only once real catalogue and Parquet identities exist;
otherwise use the exact canonical registry commit, file path and digest.
Do not commit placeholder manifests or register a consumer before it works.
No new cloud deployment or unapproved data redistribution is authorized.
Keep all source review/acquisition in the data registry and shared curation
in the platform; article-specific joins and statistical analysis stay here.

## Blockers to report

- Original commentary regression inputs and exact author specification have
  not been obtained; exact replication cannot yet be claimed.
- Electoral source file bytes and terms are not verified; no empirical panel.
- R2 and verified local archive were inaccessible to this connector-only
  audit; canonical metadata does not establish a deployed analytical vintage.
- Economic coverage, source equivalence, release timing and coalition/party
  lineage remain untested. No causal, predictive or policy result is implied.

## Acquisition progress

[Source registration PR #336](https://github.com/DiogoRibeiro7/data/pull/336)
and [acquisition implementation PR #338](https://github.com/DiogoRibeiro7/data/pull/338)
are merged. The acquisition code supports version-specific capture and
integrity receipts; no completed live capture receipt was observed for
the #338 merge commit. The connector does not expose a workflow-dispatch
action. Run the registry's manual
[Electoral source acquisition — ParlGov workflow](https://github.com/DiogoRibeiro7/data/actions/workflows/electoral-source-acquisition.yml)
and inspect its plan and receipt before accepting source bytes. REPDEM's
local research access gate, exact full-profile inventory and discrepancy
between October release-page and September election-codebook coverage
remain unresolved.

The current companion implements the normalized-history builder and
deterministic tests only. Source-specific normalization, country-roster
decisions, actual source acquisition and verified macro inputs remain
prerequisites for a real panel. No data snapshot or empirical result is
implied by merging the implementation.
