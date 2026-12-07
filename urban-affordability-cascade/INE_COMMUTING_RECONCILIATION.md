# INE 2021 commuting-source reconciliation: operator-controlled audit

**Status (16 November 2026; reconfirmed 5 December 2026): all seventeen independently captured official
municipality slices reproduce all 136 frozen undirected AMP 2021 work/study
interaction pairs.** All **272 off-diagonal source views** match the pinned
third-party counts and all **136 reciprocal links** agree in both directions.
This is a reconciliation assembled from **17 separate `Dim2` responses**, not
an independent download of a single full official matrix. The 136 frozen
undirected pairs remain labelled a third-party extraction attributed to INE.

The temporary PR-triggered source probes have been retired after the complete November reconciliation and December reconfirmation. Their original configurations remain in [Git history](https://github.com/DiogoRibeiro7/Medium-Blog/tree/944c5418af7a727d4ec6e3649a249cea26e959ed/.github/workflows). For new operator-controlled requests, use the [manual source capture](../.github/workflows/ine-0012340-source-capture.yml) or [manual partition capture](../.github/workflows/ine-0012340-partitioned-capture.yml). The archived responses, manifests, offline audit tools, and study reproducibility workflow remain authoritative for the frozen evidence.

## What is being tested

The existing 2021 municipal work/study network was reconstructed from a pinned,
checksummed third-party workbook. Its provenance links to
[INE indicator 0012340](https://www.ine.pt/xurl/indx/0012340/PT), described
as a Census 2021 municipal work/study interaction indicator. This is **not**
Census residential relocation or a directed origin–destination migration
matrix. The aim is to compare exactly the same 17 AMP municipalities and the
same symmetric counts with an *independently downloaded* official response.

A successful match is evidence about the **count reproduction**, not about
causal housing effects, or a certification of the source's classification.

## Obtain and inspect an official export

1. Open INE's [indicator page](https://www.ine.pt/xurl/indx/0012340/PT).
   Inspect metadata, territorial code vintage, all dimension names,
   measurement unit, suppression flags, and the 2021 reference period.
2. Confirm the API endpoint and parameters against the official metadata.
   The **candidate** URL below is not yet verified to return the assumed
   response schema. Do not assert a source reconciliation until it is checked.

   ```text
   https://www.ine.pt/ine/json_indicador/pindica.jsp?op=2&varcd=0012340&Dim1=S7A2021&lang=PT
   ```

3. Download the response yourself through an authorized workflow. Preserve
   **exact downloaded bytes** for SHA-256. This tool does not fetch from the
   internet. Do not put an unlicensed or personal-level export into the repo.
4. Make a CSV mapping of the official geographic dimension codes to the
   **fixed DICO** identities of all 17 AMP municipalities. It must have exactly
   the columns `source_code,dico`, no repeated source codes or DICO entries.
   These source codes are **not assumed identical** to DICO without checking.
5. Prepare a JSON receipt containing the following declarations and the SHA
   of the exact JSON bytes. These declarations are operator-supplied, not
   independent source authentication:

   ```json
   {
     "indicator_id": "0012340",
     "reference_period": "2021",
     "geography": "2021 Census, NUTS 2024 municipal geography",
     "primary_dimension_field": "geocod",
     "secondary_dimension_field": "dim_3",
     "count_field": "valor",
     "source_url": "https://www.ine.pt/ine/json_indicador/pindica.jsp?op=2&varcd=0012340&Dim1=S7A2021&lang=PT",
     "response_sha256": "<lowercase SHA-256 hex digest of exact response>",
     "downloaded_at_utc": "<ISO-8601 UTC timestamp>"
   }
   ```

   **The three named JSON data fields are an intake-schema hypothesis**, not
   a claim about the current INE API payload. If metadata disproves that
   schema, adapt the parser in a separately reviewed PR with fixtures from
   the documented official response. Do not fabricate a successful match.

6. Run from `urban-affordability-cascade/`:

   ```bash
   python ine_commuting_reconciliation.py \
     --source-json /secure/ine-0012340-2021.json \
     --receipt-json /secure/ine-0012340-receipt.json \
     --code-map-csv /secure/ine-geography-to-dico.csv \
     --output-json /tmp/porto-ine-commuting-reconciliation.json
   ```

## What must pass

The parser requires a single 2021 period, explicit declared dimensions and
values, a complete **17×17** local matrix (272 off-diagonal directed
*views* and 17 zero diagonals), integer/nonnegative nonsuppressed counts,
exact pair symmetry, one-to-one geography mapping, matching SHA-256
and complete 136 undirected frozen comparison pairs. Missing, suppressed,
duplicated, asymmetric or mismatched counts are rejected or reported explicitly.

For count discrepancies, the audit JSON records each mismatched unordered
municipal pair and the signed difference. The CLI returns a nonzero exit code
when at least one discrepancy is found. It never overwrites the frozen
analysis matrix, its provenance, or the housing article.

The original **full-matrix** parser tests use explicitly synthetic
INE-shaped JSON constructed from the third-party frozen matrix; they do
not authenticate independent INE data. A separate small PR-triggered
source probe now exists, with an archived first real response and its
own offline regression tests described below.

The 136 frozen pair **counts** now reproduce against all 17 independently
captured official municipality response slices, including both reverse views.
The offline scripts verify the declared geographic codes, indicator, period,
unit, source shape, response checksums and numerical comparisons. They do
**not** independently authenticate the INE publisher or resolve every
substantive question about the statistical population and directional meaning.
Those limits matter before interpreting the network beyond count agreement.

## Scientific boundary

A Census commuting network measures work/study relationships, not previous
residence, reasons for moving or direction of a residential displacement.
Even a perfect 136-pair match cannot validate the latter causal mechanism.
For directed relocation, see [OD_DATA_ACCESS.md](OD_DATA_ACCESS.md).

## Manually capture the official INE JSON before reconciliation

The [manual INE capture workflow](https://github.com/DiogoRibeiro7/Medium-Blog/blob/main/.github/workflows/ine-0012340-source-capture.yml)
requests indicator `0012340` metadata and a **candidate** 2021 data slice.
The candidate period selector `S7A2021` and payload schema are **unverified**
until the downloaded metadata and records are inspected.

Only `workflow_dispatch` can run **this manual capture workflow**; a separate
bounded PR-triggered probe is documented below. In GitHub, select
**Actions → Capture INE Census 2021 commuting
source (manual) → Run workflow**. The capture runner calls
`ine_commuting_capture.py`, saving exact valid JSON response bytes, each
SHA-256 checksum, effective response URL, timestamp, schema hints and any
failure reason in `capture_manifest.json`. An unsuccessful source request
causes a failed job, while any other successful capture and the manifest are
still uploaded as a 30-day workflow artifact.

The script uses HTTPS GET to fixed `www.ine.pt` endpoints, rejects changed
redirects, enforces bounded response sizes and refuses malformed JSON. The
operator must inspect the actual period, dimensions, municipality codes,
measure, privacy flags and meaning. A captured JSON object does **not**
mean an independently verified municipal matrix. Every generated manifest
explicitly marks `semantics_verified=false` and
`frozen_pairs_reconciled=false`. If official dimensions differ from the
previously proposed intake format, update the parser only with reviewed
official examples, then use `ine_commuting_reconciliation.py` to compare all
136 undirected AMP pairs.

The new unit tests are offline and use only synthetic HTTP responses; they
cannot authenticate the source. The capture workflow does **not** overwrite
the pinned commuting dataset or its provenance. It is a first evidence-gathering
step toward that separate reconciliation.


## Offline integrity review of a captured workflow artifact

After running the manual capture workflow, download its
`ine-0012340-2021-unreconciled-source-capture` ZIP from GitHub Actions
and extract it to a local directory. Review the captured evidence without
reaching the network:

```bash
python ine_commuting_capture_review.py \
  --capture-dir /path/to/extracted/ine-0012340 \
  --output-json /tmp/ine-0012340-integrity-review.json
```

The reviewer checks that the declared response URLs still match the fixed
INE endpoints, the raw JSON bytes match their original SHA-256 checksums,
source sizes and structural descriptions are consistent, UTC capture
metadata is present, the expected two entries are accounted for, and
failed downloads are never mistaken for successful source files. It
reports missing or tampered inputs rather than repairing them.

The manual GitHub workflow also runs this review immediately after each
capture attempt and includes `integrity_review.json` in its artifact.
An incomplete capture retains explicit missing-source status. Automated
unit tests use synthetic fixtures only; they never contact INE.

**Integrity is not authenticity or statistical validity.** The report
sets `source_semantics_verified=false`,
`INE_publisher_authenticated_independently=false` and
`frozen_pairs_reconciled=false`. Matching the frozen 136-pair commuting
matrix remains a later step requiring official indicator metadata and
a reviewed geographic-code mapping. The current pinned matrix must not
be upgraded merely because this integrity review succeeds.


## Capturing the 2021 indicator in small municipality slices

The one-shot PR #625 capture on **12 November 2026** obtained valid metadata
from INE indicator `0012340` but the candidate all-municipality 2021
request timed out. The archived official metadata identifies **three**
dimensions: period (2021, `S7A2021`), geographic dimension 2 (residence
or destination), and geographic dimension 3 (destination or residence).
All **17 AMP DICO municipality codes** are present in both dimensions
and agree with the fixed municipal panel.

The [manual partition workflow](../.github/workflows/ine-0012340-partitioned-capture.yml)
attempts a smaller candidate API request with `Dim2=<municipality DICO>`
or `Dim3=<municipality DICO>`. A real Arouca response now supports the
effectiveness of **`Dim2=0104` for that one slice**; other values and the
`Dim3` direction remain hypotheses until separately checked. Select
**Actions → INE 0012340 municipality-slice capture (manual) → Run workflow**.
Specify `start_index` (zero-based among sorted DICO codes), `count` (1–3),
and `dimension` (`Dim2` or `Dim3`). Start with 0 and count 2.
For each requested code, the runner saves raw JSON bytes if returned,
SHA-256, effective URL, observed period-key hints and errors in
`partition_manifest.json`; the artifact is retained for 30 days.

The official metadata is fetched and checked against the 17 expected
municipality names and codes. Its exact SHA-256 is recorded and compared
with the archived November 12 capture, **but a mismatch alone is not a
failure**, because INE includes a varying extraction timestamp. A changed
indicator, period, measurement unit, dimension or municipality identity
does fail validation. The candidate geographic-slice responses are
never silently combined, assigned an official origin/destination
direction, or used to replace the existing commuting matrix.

Only after one or more real data slices have been inspected and their
filter behavior established should the study proceed to the full
136-pair reconciliation. A successful transfer remains
**unverified source-shape evidence, not residential mobility or
causal displacement evidence**.

## Archived official Arouca slice and reproducible partial reconciliation

On **13 November 2026**, the bounded PR-triggered source probe in
[PR #655](https://github.com/DiogoRibeiro7/Medium-Blog/pull/655)
successfully retrieved an official `Dim2=0104` JSON response for Arouca;
the next selected municipality, Espinho (`0107`), timed out. The workflow
run produced a 30-day artifact, but the exact successful bytes and original
provenance are now retained in Git:

- [`data/ine_0012340_2021_dim2_0104_raw.json`](data/ine_0012340_2021_dim2_0104_raw.json):
  57,793 bytes, SHA-256
  `abbe42d2e98dd1522609da8d058663430f9b42fee99591634371379446c22635`.
- [`data/ine_0012340_2021_dim2_first_two_manifest.json`](data/ine_0012340_2021_dim2_first_two_manifest.json):
  the original manifest, including the failed Espinho request, source URL,
  timestamp, raw response digest and separately checked official metadata.
- [`data/ine_0012340_2021_dim2_0104_audit.json`](data/ine_0012340_2021_dim2_0104_audit.json):
  the deterministic, reviewed one-row numerical comparison; regenerate it
  with the command below.

The Arouca response contains **347 distinct `dim_3` codes**, including
geographies outside the AMP municipality set and higher-level aggregates.
It reports `geocod=0104` on **every** record, a single `2021` period and
an explicit successful API status. The audit uses **only the 17 exact AMP
DICO municipality counterparts**. It requires the Arouca diagonal to be
zero and matches each of the other **16 unique** interaction counts to the
checksummed frozen third-party CSV: **16 matches, zero differences**.
It never sums the 347 records as if all were municipalities.

To regenerate the report offline, from `urban-affordability-cascade/`:

```bash
python ine_commuting_partition_reconciliation.py \
  --source-json data/ine_0012340_2021_dim2_0104_raw.json \
  --manifest-json data/ine_0012340_2021_dim2_first_two_manifest.json \
  --municipality-code 0104 \
  --output-json /tmp/ine-0012340-arouca-partial-audit.json
```

The script rejects source checksum/size mismatches, changed API URLs,
incorrect indicator or period, failed filter behavior, duplicate or missing
AMP codes, invalid integer counts, inconsistent municipality names and a
nonzero diagonal. It reports any numerical disagreement without changing
research inputs. Offline tests pin the captured raw hash and independently
check all 16 pair values; mutation tests demonstrate the rejection paths.

The PR source probe also distinguishes **external INE availability** from
validation failures. A timeout or transient HTTP 429/5xx response is
recorded in the uploaded manifest, the job summary and a workflow warning;
it does not invalidate otherwise passing code checks. A missing/corrupt
manifest, changed municipality scope or non-network capture failure still
fails the job. A warning does **not** mean that a missing slice was obtained.

**Scope at this first capture:** it established one-row agreement, contingent
on the recorded GitHub Actions capture and official source metadata. The
original manifest's `captured_unverified` status remains historically accurate;
the separate audit is what establishes numerical reconciliation.

### Second successful probe: Arouca and Espinho

The subsequent GitHub Actions run
[#43404869490](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/43404869490)
returned two successful 2021 `Dim2` municipality slices. Unlike the prior
attempt, neither request timed out. Its **complete artifact** (both exact
raw source files and its original manifest) is preserved under
[`data/ine_0012340_pr_run_43404869490/`](data/ine_0012340_pr_run_43404869490/):

| Raw response | Exact SHA-256 | AMP comparisons |
| --- | --- | --- |
| `ine_0012340_dim2_0104_candidate.json` (Arouca) | `4c209febabc788d01a64121121dea2eff27b792ba4c1fce527d01a471de46de7` | 16/16 match |
| `ine_0012340_dim2_0107_candidate.json` (Espinho) | `69d06467a55030f1ccd681a055c6ef2aaa68c7f82c3bca32201b63879244e37b` | 16/16 match |

Each response includes 347 unique `dim_3` categories and all 17 AMP
municipality identities. Both report only their requested `geocod` as the
first geography, a single 2021 period, zero municipality diagonals and
successful API status. The same offline parser verified each source against
the capture manifest and third-party CSV; its two machine-readable reports
are `audit_0104.json` and `audit_0107.json` in that directory. For example:

```bash
python ine_commuting_partition_reconciliation.py \
  --source-json data/ine_0012340_pr_run_43404869490/ine_0012340_dim2_0107_candidate.json \
  --manifest-json data/ine_0012340_pr_run_43404869490/partition_manifest.json \
  --municipality-code 0107 \
  --output-json /tmp/ine-0012340-espinho-partial-audit.json
```

The two lists of 16 undirected pairs overlap only at Arouca–Espinho:
both source directions report **34** interactions. Therefore the combined
source coverage is **31 distinct pairs out of 136**, not 32. The unobserved
105 pairs must not be inferred from the existing third-party workbook, and
symmetry outside the shared Arouca–Espinho link is untested. Pinned offline
regression tests verify both SHA-256 digests, all 32 source-to-workbook
comparisons, both reports and the single cross-source symmetry check.

Neither raw-byte integrity nor agreement with the third-party workbook
independently authenticates the publisher. The full 136-pair source matrix
is still unverified, and the observations are **2021 work/study interactions,
not migration or causal housing spillovers**.

### Third successful probe: Santa Maria da Feira

The next bounded PR run
[#43412012492](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/43412012492)
selected exactly `start_index=2`, `count=1`, `dimension=Dim2`, corresponding
to DICO **0109 (Santa Maria da Feira)**. The official 2021 response succeeded.
Its exact 62,767-byte JSON, original manifest and deterministic offline audit
are archived together in
[`data/ine_0012340_pr_run_43412012492/`](data/ine_0012340_pr_run_43412012492/).
The source SHA-256 is
`f2062a66f2a3bb9d3f5217c13ecde623c1a76f506374c2516a8b5034a4fd95df`.

The response has 347 distinct `dim_3` codes, a single `2021` period,
`geocod=0109` throughout, official API success, and all 17 AMP counterparts
including a zero diagonal. The separate offline numerical audit matches
**all 16** nonself AMP interactions against the checksummed frozen CSV, with
no differences. The two previously archived reciprocal slices agree:

| Pair | Arouca / Espinho source | Santa Maria da Feira source |
| --- | ---: | ---: |
| Arouca–Santa Maria da Feira | 826 | 826 |
| Espinho–Santa Maria da Feira | 3,910 | 3,910 |

Together with the previously matched Arouca–Espinho count of 34, the three
reciprocal links are symmetric. Three 16-pair slices yield
`3 × 16 − 3 = 45` distinct unordered AMP pairs; **91 of 136 remain**.
This does not establish symmetry of any unobserved link.

Reproduce the third comparison offline from `urban-affordability-cascade/`:

```bash
python ine_commuting_partition_reconciliation.py \
  --source-json data/ine_0012340_pr_run_43412012492/ine_0012340_dim2_0109_candidate.json \
  --manifest-json data/ine_0012340_pr_run_43412012492/partition_manifest.json \
  --municipality-code 0109 \
  --output-json /tmp/ine-0012340-feira-partial-audit.json
```

The committed `audit_0109.json` is checked for exact deterministic equality
in offline tests, alongside the official response hash, all 16 counts,
the two reciprocal links and total unique-pair coverage. As before, this
is **source agreement for 2021 work/study interactions**, not residential
mobility, commuting direction or a causal housing-spillover estimate.

### Fourth successful probe: Oliveira de Azeméis

The fourth bounded PR run
[#43414048813](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/43414048813)
selected exactly `start_index=3`, `count=1`, `dimension=Dim2`, corresponding
to DICO **0113 (Oliveira de Azeméis)**. Its official 2021 response succeeded.
The complete artifact—raw 62,734-byte JSON, original manifest and separately
reproduced audit—is archived under
[`data/ine_0012340_pr_run_43414048813/`](data/ine_0012340_pr_run_43414048813/).
The response's exact SHA-256 is
`57e7b37e81e9190a2edd0aa996318aab26a97ccff0b42f409afaf2dc930ccae8`.

The response includes 347 unique `dim_3` codes, all 17 AMP counterparts,
only `geocod=0113`, a single 2021 period, successful API status and a zero
diagonal. The offline checker verifies the original response hash and
manifest, then matches **all 16** nonself AMP counts to the checksummed
third-party CSV with zero differences. Its three newly observed reciprocal
links also agree with the previously archived source directions:

| Pair | Previous source | Oliveira de Azeméis source |
| --- | ---: | ---: |
| Arouca–Oliveira de Azeméis | 1,194 | 1,194 |
| Espinho–Oliveira de Azeméis | 231 | 231 |
| Santa Maria da Feira–Oliveira de Azeméis | 4,414 | 4,414 |

The four municipal slices yield **64 off-diagonal source views**, covering
`4 × 16 − 6 = 58` unique AMP pairs. The six within-sample reciprocal links
are symmetric; **78 of 136 unique pairs remain unverified** and the complete
official matrix is not yet known. Offline tests verify source byte integrity,
the deterministic `audit_0113.json` report, all 16 counts, all six reciprocal
links and the 58-pair coverage calculation.

Reproduce from `urban-affordability-cascade/`:

```bash
python ine_commuting_partition_reconciliation.py \
  --source-json data/ine_0012340_pr_run_43414048813/ine_0012340_dim2_0113_candidate.json \
  --manifest-json data/ine_0012340_pr_run_43414048813/partition_manifest.json \
  --municipality-code 0113 \
  --output-json /tmp/ine-0012340-oliveira-partial-audit.json
```

This is **source agreement for work/study interactions**, not evidence of
residential migration, involuntary displacement or causal price spillovers.

### Fifth successful probe: São João da Madeira

Two attempts of the fourth-index bounded probe in
[#43417791833](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/43417791833)
timed out after the earlier 35-second per-request limit. Neither produced
official data. A reviewed CLI timeout bound (`>0` and `<=120` seconds) and
the 75-second workflow setting allowed the subsequent bounded run
[#43419199498](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/43419199498)
to capture exactly `start_index=4`, `count=1`, `dimension=Dim2`, corresponding
to DICO **0116 (São João da Madeira)**. The run preserved the raw 63,022-byte
JSON response and original capture manifest. The response SHA-256 is
`0e653d1cfe16d8561baf4be8351c3d8dc057af4448080070b167a908370607bf`.
Those bytes and a separately generated offline audit are archived at
[`data/ine_0012340_pr_run_43419199498/`](data/ine_0012340_pr_run_43419199498/).

The source has a single 2021 period, 347 unique `dim_3` codes, all 17 AMP
counterparts, `geocod=0116`, a zero diagonal and successful API status.
The deterministic checker reconciles **16 of 16** nonself AMP counts to the
frozen, checksummed third-party pairs, with no discrepancies. Each of its four
previously observed reciprocal counts agrees with the earlier official slice:

| Pair | Previous official slice | São João da Madeira slice |
| --- | ---: | ---: |
| Arouca–São João da Madeira | 441 | 441 |
| Espinho–São João da Madeira | 173 | 173 |
| Santa Maria da Feira–São João da Madeira | 6,174 | 6,174 |
| Oliveira de Azeméis–São João da Madeira | 5,443 | 5,443 |

The five municipality captures now supply **80 off-diagonal source views**,
covering `5 × 16 − 10 = 70` distinct AMP pairs. All ten reciprocal links
among captured municipalities agree. **66 of 136 pairs remain unverified**
from independently captured official data, and symmetry of those links and
the full official matrix remain unverified.

Reproduce the fifth comparison offline from `urban-affordability-cascade/`:

```bash
python ine_commuting_partition_reconciliation.py \
  --source-json data/ine_0012340_pr_run_43419199498/ine_0012340_dim2_0116_candidate.json \
  --manifest-json data/ine_0012340_pr_run_43419199498/partition_manifest.json \
  --municipality-code 0116 \
  --output-json /tmp/ine-0012340-sao-joao-partial-audit.json
```

Offline regression tests pin its exact raw SHA-256, deterministic report,
all 16 matches, all ten observed reciprocal links and the 70-pair count.
These work/study interaction counts do **not** observe households changing
residence, displaced tenants, commuting direction or causal housing effects.

### Sixth successful probe: Vale de Cambra

The bounded PR source probe
[#43422198121](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/43422198121)
selected only `start_index=5`, `count=1`, `dimension=Dim2`, for DICO
**0119 (Vale de Cambra)**. The official API returned a 60,575-byte JSON
response with SHA-256
`6714b33cedeb7ce0275b5207d06d05598082cd628f0615d0c858964215b3c73e`.
The unchanged response bytes and original run manifest, together with a
separately reproduced deterministic offline audit, are archived in
[`data/ine_0012340_pr_run_43422198121/`](data/ine_0012340_pr_run_43422198121/).

There are 347 unique `dim_3` codes, all 17 AMP counterparts, a single
2021 period, successful API status, `geocod=0119` throughout and a zero
diagonal. The audit matches **all 16** nonself AMP interactions to the
checksummed frozen third-party CSV without discrepancies. The five new
reciprocal links match their already archived official source directions:

| Pair | Previous official slice | Vale de Cambra slice |
| --- | ---: | ---: |
| Arouca–Vale de Cambra | 1,014 | 1,014 |
| Espinho–Vale de Cambra | 80 | 80 |
| Santa Maria da Feira–Vale de Cambra | 715 | 715 |
| Oliveira de Azeméis–Vale de Cambra | 2,147 | 2,147 |
| São João da Madeira–Vale de Cambra | 497 | 497 |

Six slices provide **96 off-diagonal source views**, covering
`6 × 16 − 15 = 81` distinct AMP municipality pairs. All fifteen
reciprocal links among captured municipalities agree. **55 of 136 pairs**
and full-matrix symmetry still lack direct official verification.

Reproduce the sixth comparison offline from `urban-affordability-cascade/`:

```bash
python ine_commuting_partition_reconciliation.py \
  --source-json data/ine_0012340_pr_run_43422198121/ine_0012340_dim2_0119_candidate.json \
  --manifest-json data/ine_0012340_pr_run_43422198121/partition_manifest.json \
  --municipality-code 0119 \
  --output-json /tmp/ine-0012340-vale-de-cambra-partial-audit.json
```

Offline regression tests pin the exact source hash and audit, all 16
individual comparisons, all fifteen reciprocals and the 81-pair coverage.
The indicator describes 2021 municipal **work/study interactions**; it
cannot identify residential relocation, displaced tenants or a causal
housing-price cascade.

### Seventh successful probe: Gondomar

The bounded PR source probe
[#43513828242](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/43513828242)
selected exactly `start_index=6`, `count=1`, `dimension=Dim2` for DICO
**1304 (Gondomar)**. It captured a 58,594-byte official 2021 JSON response
with SHA-256
`43f69a11760870dd0fab1ef29c62eeb8c2b3057c95a5550e004317a4d8d0ba68`.
The exact source bytes, original workflow manifest and independently produced
offline numerical audit are archived under
[`data/ine_0012340_pr_run_43513828242/`](data/ine_0012340_pr_run_43513828242/).

The captured response has a single 2021 period, 347 unique `dim_3` codes,
all 17 AMP counterparts, `geocod=1304` throughout, successful API status
and a zero diagonal. The offline audit compares all **16** nonself AMP
counts with the frozen, checksummed third-party source without discrepancies.
Each new reciprocal count matches the previously archived official response:

| Pair | Previous official slice | Gondomar slice |
| --- | ---: | ---: |
| Arouca–Gondomar | 158 | 158 |
| Espinho–Gondomar | 242 | 242 |
| Santa Maria da Feira–Gondomar | 1,010 | 1,010 |
| Oliveira de Azeméis–Gondomar | 378 | 378 |
| São João da Madeira–Gondomar | 171 | 171 |
| Vale de Cambra–Gondomar | 176 | 176 |

Seven slices supply **112 off-diagonal source views**, covering
`7 × 16 − 21 = 91` distinct AMP pairs. All twenty-one reciprocal links
among captured municipalities agree in both directions. The remaining
**45 of 136 pairs** and full-matrix symmetry are not independently verified.

Reproduce the seventh audit offline from `urban-affordability-cascade/`:

```bash
python ine_commuting_partition_reconciliation.py \
  --source-json data/ine_0012340_pr_run_43513828242/ine_0012340_dim2_1304_candidate.json \
  --manifest-json data/ine_0012340_pr_run_43513828242/partition_manifest.json \
  --municipality-code 1304 \
  --output-json /tmp/ine-0012340-gondomar-partial-audit.json
```

Offline regression tests pin the raw source SHA-256, deterministic audit,
all 16 matched counts, all 21 reciprocal links and the 91-pair coverage.
This is **2021 municipal work/study connectivity**, not observed relocation,
forced displacement, commuter direction or causal housing-price transmission.

### First three-municipality batch: Maia, Matosinhos and failed Paredes

The bounded PR probe
[#43581552155](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/43581552155)
requested `start_index=7`, `count=3`, `dimension=Dim2`, for DICO
**1306 (Maia), 1308 (Matosinhos) and 1310 (Paredes)**. Maia and Matosinhos
completed successfully, while the INE endpoint returned **HTTP 500 for
Paredes**. The exact two successful raw JSON responses, original three-item
manifest (including Paredes' failure), and separately reproduced offline
audits are preserved under
[`data/ine_0012340_pr_run_43581552155/`](data/ine_0012340_pr_run_43581552155/).

| Official municipality slice | Original bytes | Original response SHA-256 | Audit result |
| --- | ---: | --- | --- |
| Maia, `Dim2=1306` | 57,273 | `17b123803d28e788dceaf4717e79b508384642445bdab41f6bb4cd58df04ab68` | 16/16 matches |
| Matosinhos, `Dim2=1308` | 59,350 | `c570bed15c05300c8c766f3c7c105065b1224a46e7e12e65a319b124f99a96f0` | 16/16 matches |
| Paredes, `Dim2=1310` | Not captured | None: HTTP 500 | Not audited |

Both successful payloads contain a single 2021 period, 347 unique `dim_3`
codes, all 17 AMP counterpart municipalities, a zero diagonal and
the respective fixed `geocod`. Their 32 nonself AMP counts reproduce
the frozen third-party values without mismatches. The reciprocal
Maia–Matosinhos count is **16,154** in both independent responses. All
36 reciprocal counts among the nine captured municipalities agree.

Nine official slices supplied **144 off-diagonal source views** covering
`9 × 16 − 36 = 108` unique undirected pairs. **28 of 136 pairs lacked
an independent official view at that stage**; the failed Paredes response
was not treated as a zero, an observed count, or successful verification.
The following bounded PR source probe retried **only Paredes** using
`start_index=9`, `count=1`, `dimension=Dim2`. The offline tests pin both
exact response hashes, original failed-item manifest, both audit reports,
all 36 reciprocal links and the 108-pair count.

This indicator still measures **work/study interactions**, not residential
moves, housing-related displacement or causal geographical contagion.

### Tenth successful probe: independent Paredes retry

The bounded one-municipality source probe
[#43582490308](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/43582490308)
successfully captured Paredes (`Dim2=1310`) on **14 November 2026** after
the earlier three-municipality batch failed with HTTP 500. The unchanged
**58,237-byte** official JSON, original successful one-item manifest and
separately reproduced offline audit are archived under
[`data/ine_0012340_pr_run_43582490308/`](data/ine_0012340_pr_run_43582490308/).
The raw response SHA-256 is
`8f7b8b757c271b1e7539e4be4511ba1936ba16084abd7c18d105cacb21a4b1be`.

The response contains a single 2021 period, 347 distinct `dim_3` codes,
all 17 AMP municipal counterparts, `geocod=1310` and a zero diagonal.
The independent count audit matches **16 of 16** frozen nonself pairs with
no discrepancy. All nine reverse official views from previously captured
municipalities agree, including Maia–Paredes (**1,562**) and
Matosinhos–Paredes (**1,268**) in both directions.

Ten municipality captures now supply **160 off-diagonal source views**,
covering `10 × 16 − 45 = 115` unique undirected AMP pairs. All **45**
reciprocal links among captured municipalities are symmetric; **21 of
136 pairs** still lack any independently captured official view.
The offline regression pins the Paredes source SHA-256, deterministic audit,
all 16 comparisons, all 45 observed reciprocals and 115-pair coverage.

Reproduce the Paredes audit offline from `urban-affordability-cascade/`:

```bash
python ine_commuting_partition_reconciliation.py \
  --source-json data/ine_0012340_pr_run_43582490308/ine_0012340_dim2_1310_candidate.json \
  --manifest-json data/ine_0012340_pr_run_43582490308/partition_manifest.json \
  --municipality-code 1310 \
  --output-json /tmp/ine-0012340-paredes-partial-audit.json
```

Despite successful reproduction, these are **2021 work/study interaction**
counts. Residential displacement, commuting direction and a causal
housing-affordability cascade are **not** established by this indicator.

### Second three-municipality batch: Porto, Póvoa de Varzim, Santo Tirso

The bounded PR source probe
[#43594835001](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/43594835001)
selected exactly `start_index=10`, `count=3`, `dimension=Dim2` on
**14 November 2026** for DICO **1312 (Porto), 1313 (Póvoa de Varzim), and
1314 (Santo Tirso)**. All three candidate municipality requests succeeded.
The exact original raw JSON responses and three-item capture manifest,
along with independently generated deterministic offline audits, are
archived under
[`data/ine_0012340_pr_run_43594835001/`](data/ine_0012340_pr_run_43594835001/).

| Official municipality slice | Raw bytes | Original response SHA-256 | Frozen comparison |
| --- | ---: | --- | --- |
| Porto, `Dim2=1312` | 57,995 | `bd3f0725ab5fccdb4fb45148db99a2de7da9f147829aaee3fcf8b8950685029f` | 16/16 |
| Póvoa de Varzim, `Dim2=1313` | 61,326 | `3dab97e28bb6b78e9d1e33b8024f5ca1503560d5518f6fc981d9ccf657bae6bc` | 16/16 |
| Santo Tirso, `Dim2=1314` | 59,598 | `8180d9a30d90a7707b98ee251b0f76cb2afae719812b1a459f8c10ad2a808373` | 16/16 |

Each source contains one 2021 reference period, 347 unique `dim_3`
counterpart codes, all 17 AMP municipalities, the requested fixed
`geocod` and a zero diagonal. Their **48 off-diagonal source views** match
the frozen third-party counts without discrepancies. All
**33 newly observable reciprocal links** to previously captured source
directions, including the three mutual links within this batch, match
exactly. Examples include Porto–Matosinhos (**31,142**), Porto–Póvoa de
Varzim (**2,819**), Porto–Santo Tirso (**2,976**) and Póvoa de
Varzim–Santo Tirso (**312**) in both independently captured directions.

Thirteen independent municipal slices now supply **208 observed
off-diagonal source views**, covering `13 × 16 − 78 = 130` unique pairs.
All **78 reciprocal links** among the 13 captured municipalities match.
The remaining **six pairs of 136** lack independent official views; these
are the internal links between the four not-yet-captured municipalities.
Full official matrix symmetry therefore remains unverified.

Reproduce the three new checks offline from `urban-affordability-cascade/`:

```bash
for code in 1312 1313 1314; do
  python ine_commuting_partition_reconciliation.py \
    --source-json "data/ine_0012340_pr_run_43594835001/ine_0012340_dim2_${code}_candidate.json" \
    --manifest-json data/ine_0012340_pr_run_43594835001/partition_manifest.json \
    --municipality-code "$code" \
    --output-json "/tmp/ine-0012340-${code}-partial-audit.json"
done
```

The offline regression pins the three raw SHA-256 hashes, manifest scope,
all 48 matched counts, all 78 reciprocal comparisons and the exact
130-pair unique coverage. The source still measures **2021 municipal
work/study interactions**, not residential moves or displacement. Neither
this batch nor eventual complete count reproduction can establish a causal
housing-price cascade.

### Third three-municipality batch: Valongo, Vila do Conde and Vila Nova de Gaia

The bounded PR source probe
[#43650564745](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/43650564745)
selected exactly `start_index=13`, `count=3`, `dimension=Dim2` on
**14 November 2026** for DICO **1315 (Valongo), 1316 (Vila do Conde) and
1317 (Vila Nova de Gaia)**. All three official requests returned valid
2021 candidate JSON slices. Their original bytes and complete capture
manifest, together with separately computed offline audits, are preserved
under [`data/ine_0012340_pr_run_43650564745/`](data/ine_0012340_pr_run_43650564745/).

| Official municipality slice | Original bytes | Original source SHA-256 | Frozen comparison |
| --- | ---: | --- | --- |
| Valongo, `Dim2=1315` | 58,213 | `a729051b18ef9700adb8770f05887219c8a06c696dfe74a46c81562664c22be3` | 16/16 |
| Vila do Conde, `Dim2=1316` | 60,313 | `53000f8750773b2cf830fb753b2e5f3999db1e5a223efd49da08cc8eae43dc43` | 16/16 |
| Vila Nova de Gaia, `Dim2=1317` | 61,824 | `94d3968f36a2fb0017a57c1f9b4f6cb0006c0bf9d0d24c3211a2319b3e32358b` | 16/16 |

Each response contains one 2021 period, 347 unique `dim_3` codes,
all 17 AMP counterparts, the requested `geocod` and a zero diagonal.
The **48 new off-diagonal source views** all match the frozen third-party
counts. All **42 newly observed reciprocal links** agree with archived
official source views, including Valongo–Vila do Conde (**632**),
Valongo–Vila Nova de Gaia (**2,520**) and Vila do Conde–Vila Nova de Gaia
(**1,484**). Vila Nova de Gaia–Porto is **39,960** in both independent
directions.

Sixteen independent municipality slices now supply **256 off-diagonal
official views**, covering `16 × 16 − 120 = 136` unique undirected pairs.
The offline test confirms the observed set is **exactly** the full 136-pair
universe, not merely a matching total. All **120 reciprocal links** among
captured municipalities are symmetric. No pair lacks an independent
official count view, but **Trofa's `Dim2=1318` slice is still absent**.
Consequently its sixteen reverse views and complete 17×17 official
matrix symmetry remain unverified.

Reproduce the three new partial audits offline from
`urban-affordability-cascade/`:

```bash
for code in 1315 1316 1317; do
  python ine_commuting_partition_reconciliation.py \
    --source-json "data/ine_0012340_pr_run_43650564745/ine_0012340_dim2_${code}_candidate.json" \
    --manifest-json data/ine_0012340_pr_run_43650564745/partition_manifest.json \
    --municipality-code "$code" \
    --output-json "/tmp/ine-0012340-${code}-partial-audit.json"
done
```

The offline regression fixes the three source SHA-256 hashes, original
manifest scope, all 48 matches, all 120 reciprocal agreements and exact
136-pair coverage. These are **2021 municipal work/study interaction**
counts, not observed relocation or causal displacement. Complete numerical
agreement with the frozen counts would still not demonstrate a housing-price
contagion mechanism.

### Final municipality capture: Trofa and 17-slice full count audit

The bounded PR source probe
[#43887818291](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/43887818291)
selected only `start_index=16`, `count=1`, `dimension=Dim2` on
**16 November 2026**, independently capturing Trofa (`DICO=1318`). Its
original **57,479-byte** raw 2021 JSON response and one-item manifest
are archived unchanged under
[`data/ine_0012340_pr_run_43887818291/`](data/ine_0012340_pr_run_43887818291/).
The SHA-256 of those exact source bytes is
`f3dace7790dc74400bf010c8f485c29ffed674a5fca5401955f376588a7e965e`.

The Trofa response contains 347 unique `dim_3` geographic codes, all 17
AMP municipality counterparts, a single 2021 period, the expected
`geocod=1318`, and a zero same-municipality diagonal. All **16/16**
nonself counts independently match the frozen pairs. Its 16 reciprocal
views agree with the corresponding previously archived `Dim2` source
responses. The original source and manifest passed the deterministic
audit [`audit_1318.json`](data/ine_0012340_pr_run_43887818291/audit_1318.json).

The final offline
[`ine_commuting_full_slice_audit.py`](ine_commuting_full_slice_audit.py)
reads and checks all **17 original raw response files** and their original
manifests. It requires all 17 source views per municipality, verifies the
original response digests, validates the exact fixed AMP geography, and
compares both independently captured directions for every unordered pair.
The machine-readable, reproducible
[`full-slice report`](data/ine_0012340_2021_amp_full_slice_audit.json)
lists all 17 source hashes, provenance run IDs and 136 individual pair
comparisons. Its result is:

| Count-level test | Independently checked | Discrepancies |
| --- | ---: | ---: |
| Municipality source slices | 17 of 17 | 0 |
| Off-diagonal source views | 272 of 272 | 0 |
| Unordered AMP frozen pairs | 136 of 136 | 0 |
| Reciprocal pairs with symmetric source counts | 136 of 136 | 0 |
| Pairs where **both** views equal the frozen count | 136 of 136 | 0 |

Reproduce both the final source audit and the complete 17-slice comparison
without fetching data or modifying the frozen study, from
`urban-affordability-cascade/`:

```bash
python ine_commuting_partition_reconciliation.py \
  --source-json data/ine_0012340_pr_run_43887818291/ine_0012340_dim2_1318_candidate.json \
  --manifest-json data/ine_0012340_pr_run_43887818291/partition_manifest.json \
  --municipality-code 1318 \
  --output-json /tmp/ine-0012340-trofa-audit.json

python ine_commuting_full_slice_audit.py \
  --output-json /tmp/ine-0012340-17-slice-count-audit.json
```

The final report checks a **complete set of municipality source slices**;
it does not assert one separately authenticated, all-municipality official
download. INE indicator `0012340` reports **2021 work/study interactions**.
None of the reproduced counts establish which municipality someone moved
from, a residential displacement mechanism, housing-price transmission,
or causality. These questions require independent outcome and mobility data.

## Independent 5 December 2026 count-level reconfirmation

A [five-batch official INE capture](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/47493280383) retrieved the remaining **15** 2021 municipality slices. Together with the [1 December two-municipality capture](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/46627275957), all **17** original official JSON responses were checked for their archived SHA-256 values, requested DICO filter, 2021 period, zero within-municipality diagonal and all 17 AMP counterpart codes. The 347 geographic observations per slice include aggregate geographies and were **not** indiscriminately summed as municipalities.

The complete independent comparison on 5 December again produced **136/136** matching unordered pairs, **272/272** off-diagonal official source views and **136/136** symmetric reciprocal pairs, with **zero count differences**. This **reconfirms**, rather than first establishes, the existing independent full audit of 16 November 2026. A [supplementary December ledger](results/ine_0012340_reconfirmation_2026_12_05.json) records the source response hashes and GitHub workflow artifact references. The initial workflow run failed due to escaped GitHub expressions; the corrected run passed all five capture jobs.

The frozen workbook's historical `source_type` metadata remains unchanged because it accurately describes how the analytical file was *originally extracted*. The separate INE API audits validate work/study interaction counts, **not** residential migration, housing-market contagion or causal displacement.
