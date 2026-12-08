# Manufactured housing credit pricing: 2019 pilot

This project investigates whether manufactured-home lending costs and access to
credit vary by collateral type, lender and market concentration. The planned pilot uses
2019 public loan/application records but remains blocked at acquisition.
Three offline analyses of published aggregates and hypothetical scenarios
are available; the eight-year and individual risk-adjusted analyses are not.

## Inputs and provenance

The [data registry proposal](https://github.com/DiogoRibeiro7/data/blob/5bc185d683594ce71241aba4dadf38275c4066e2/docs/hmda-manufactured-housing-source-proposal.md)
documents the source audit, storage decision and remaining acquisition questions.

* [FFIEC 2019 three-year national LAR](https://ffiec.cfpb.gov/data-publication/three-year-national-loan-level-dataset/2019):
  official pipe-delimited national ZIP, freeze date 2022-12-31. The exact
  [download URL](https://files.ffiec.cfpb.gov/static-data/three-year/2019/2019_public_lar_three_year_pipe.zip)
  is constructed from the current official [production configuration](https://github.com/cfpb/hmda-frontend/blob/74517df860ffe3b8758ddf682a93f112420078b4/src/common/constants/prod-config.json)
  and [three-year release definition](https://github.com/cfpb/hmda-frontend/blob/74517df860ffe3b8758ddf682a93f112420078b4/src/data-publication/constants/three-year-datasets.jsx).
  The [file-serving documentation](https://ffiec.cfpb.gov/documentation/api/file-serving/)
  confirms the new production host. The original archive member name is
  documented in the CFPB's [unzip script](https://github.com/cfpb/HMDA_Data_Science_Kit/blob/master/download_scripts/unzip_and_rename_lar.sh).
  The filtered Data Browser request failed with HTTP 403 in
  [run 46992130367](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/46992130367);
  the legacy direct S3 archive URL also failed with HTTP 403 in
  [run 47099735252](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/47099735252).
  The current official file-server URL likewise returned 403 in
  [run 47147768848](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/47147768848).
  All three routes are blocked from the tested hosted runners. Do not
  interpret this as proof that the dataset was withdrawn or unavailable to
  every authorized user. Retain the current official static URL for an
  explicit live retry, not automatic repeated attempts. Stream the named
  member without extraction; select construction method 2 locally.
* [Philadelphia Fed Avery File](https://www.philadelphiafed.org/surveys-and-data/consumer-finance-data/home-mortgage-disclosure-act-lender-file):
  2018–2025 XLSX, advertised version 2026-07-15. Use YEAR, LEI, NAMET, ORG and
  NAMEOR only; no tax identifiers or address data in outputs. The Fed's ORG
  estimates group common ownership, not necessarily independently verified
  ultimate corporate parents. Unmatched/unknown ORG uses a separate filer-level
  fallback, not one shared "unknown" parent.
* [CFPB May 2021 manufactured housing report](https://www.consumerfinance.gov/archive/newsroom/manufactured-housing-loan-borrowers-face-higher-interest-rates-risks-and-barriers-to-credit/):
  published approximate comparison of 42% chattel among manufactured-home
  purchase originations. The vintage and population differ; this is a
  descriptive comparison, not a formal replication of confidential data.

The registry has no verified compatible HMDA entry as of the source proposal.
Before live acquisition, check the shared/local analytical catalogue where
available. Hosted R2 was not accessible during planning. The workflow below
uses the publisher's documented static archive, not the rejected API endpoint.
No raw LAR records or lender workbook are committed or uploaded as artifacts.
Review provider terms and use authorized storage only.

## Run

Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
ruff check .
# After checking for a compatible verified local/shared snapshot:
python acquire.py --live
python analysis.py
python figures.py
# Subsequent runs on the same cache, without HTTP:
python acquire.py
python analysis.py
```

By default acquisition is offline and verifies both cached files against the
source receipts. For a first acquisition, --live is explicit; verified cached
bytes are reused even with --live. Corrupt or mismatched cache entries fail
closed; move them aside only after reviewing the discrepancy. The CLI writes
bounded, streamed downloads to a temporary file before validating file
structure and publishing the file and receipt. Receipt hashes identify the
actual response bytes, not a publisher-issued immutable identifier. Compare the
hashes and source metadata with the operator's approved source inventory before
using them as article dependency pins. No fake hashes or canonical contracts.

The compressed national LAR download is bounded at 2 GiB and the named
uncompressed member at 16 GiB. Analysis scans the archive in streaming mode
and retains only the aggregate state for manufactured housing. The receipt
pins the original compressed bytes and named member. Full row iteration
checks the member's ZIP CRC; the row-count flow distinguishes all national
rows from the manufactured subset. No automatic alternate host or retries
after access denial. If the public static source is unavailable, obtain an
authorized reviewed copy from the publisher or a documented archive before
running again. A candidate alternative is the
[DataLumos V2 preserved HMDA release](https://doi.org/10.3886/E220146V2),
which lists a 2019 national archive (935.7 MB), but its description says the
2019–2022 files could not be opened by the depositor. A more precisely
identified alternative is [DataLumos E234943V1, 2019_lar.zip](https://www.datalumos.org/datalumos/project/234943/version/V1/view?path=%2Fdatalumos%2F234943%2Ffcr%3Aversions%2FV1%2FHDMA-public-data--starting-in-2017-%2Fdata%2Fdynamic---retrieved-2-27-25%2F2019_lar.zip&type=file)
(939.1 MB, dynamic collection retrieved 2025-02-27). Its DOI is
[10.3886/E234943V1](https://doi.org/10.3886/E234943V1). It is **not** a
verified copy of the static three-year release. The archive's download
route requires its terms-of-use interaction. Do not automate accepting
terms or supply unverified hashes. No archived LAR bytes have been obtained.

### Local, operator-reviewed inputs (recommended while hosted access is blocked)

1. Check the registry and shared catalogue for a verified reusable copy.
   If absent, obtain the official static ZIP in the normal publisher
   interface, or explicitly approve the archived dynamic collection above
   as a *different* source vintage. Read and comply with the applicable
   terms; do not publicly redistribute the raw files. Download the Avery
   workbook from its official landing page and verify its version.
2. Keep the two original files outside the public repository, for example
   under an ignored .cache directory. Use Python's ZIP listing command to
   inspect the LAR member name, and calculate the SHA-256 of both actual
   input files. Retain the downloaded bytes and reviewed hashes together.
3. Run the operator-local route from this project directory. Example shell
   commands for the archived dynamic collection, after legitimately
   obtaining the files:

```bash
python -m zipfile -l .cache/2019_lar.zip
sha256sum .cache/2019_lar.zip .cache/avery-2018-2025.xlsx
# Set the following variables from the reviewed local files and actual dates:
# LAR_MEMBER, LAR_SHA256, LENDER_SHA256, LAR_RETRIEVED, LENDER_RETRIEVED
python local_pilot.py \
  --lar .cache/2019_lar.zip --lar-source datalumos-dynamic \
  --lar-member "$LAR_MEMBER" --lar-format pipe --lar-sha256 "$LAR_SHA256" \
  --lar-retrieved "$LAR_RETRIEVED" \
  --lenders .cache/avery-2018-2025.xlsx --lenders-sha256 "$LENDER_SHA256" \
  --lenders-retrieved "$LENDER_RETRIEVED" \
  --reviewed-inputs
python figures.py
```

Set the dates in YYYY-MM-DD format; they are the operator's retrieval dates,
not the depositor's capture date or the official data freeze date. Confirm the
actual delimiter in the archive and use csv instead of pipe if appropriate.
For the original static archive use --lar-source official-static with the
exact documented member and pipe delimiter. The CLI rejects unknown member
names, mismatched checksums, missing/invalid schemas, non-national-looking
inputs and unsupported formats. The national row-count sanity check is not
proof of completeness. Compare counts to the publisher's matching release
before interpreting results. The explicit reviewed-inputs flag confirms the
operator has reviewed source identity, full coverage, version, rights and
stored checksums. The program performs no network operations. Source receipts
contain the actual hashes and acquisition origin, not local paths. The
archived dynamic source gets a separate source_scope and vintage label;
it cannot masquerade as the original static dataset. Hashes supplied by
the operator pin bytes for reproducibility, not independent publisher proof.

If no valid copy can be obtained, the empirical pilot remains blocked. Never
replace missing records with synthetic data or inferred microdata.

## Published benchmarks (available offline)

The [published benchmark analysis](published-benchmarks/README.md) independently computes descriptive contrasts, rounding-aware partial concentration bounds and standardized amortization scenarios from verified CFPB report table values. It is separate from the blocked loan-level pilot. Run `python published_benchmarks.py --check --figures figures/published-benchmarks` to reproduce the committed numerical results and figures without downloading anything.

## Denial decomposition and later-year evidence

The [denial decomposition](denial-decomposition/README.md) uses exact published UNC counts to separate loan-size and agency composition from within-stratum denial contrasts. It also compares distinct 2019, 2021 and 2022 pricing and market-structure benchmarks without treating them as a harmonized panel. Run `python denial_decomposition.py --check --figures figures/denial-decomposition` offline. The loan-level pilot remains blocked.

## Credit risk and lending-cost sensitivity

The [credit-cost frontier](credit-cost-frontier/README.md) models discounted cash flows at the published 2019 median coupons under explicitly hypothetical default, recovery, prepayment, servicing and required-yield assumptions. It computes the annual conditional default probability producing equal NPV with a standardized mortgage reference, and separate cost sensitivities. Run `python credit_cost_frontier.py --check --figures figures/credit-cost-frontier` offline. These are scenarios, not lender risk or profit estimates.

## Consolidated evidence and publication assets

The [evidence synthesis](EVIDENCE.md) reconciles the three offline analyses,
their source populations, scenario assumptions and interpretation limits.
Build both publication layouts from a clean checkout of this project:

```bash
python publication.py --source-commit "$(git rev-parse HEAD)" --output figures/publication
python publication.py --verify --output figures/publication
```

This checks all three numerical outputs before generating seven PNGs, seven
117 mm PDFs and a SHA-256 manifest. The regular offline CI uploads this
package; the separate, main-only staging job prepares a review branch
`publication/manufactured-housing-assets-v1` after a relevant main push or
explicit `stage_publication=true` dispatch. It never writes to main and
never replaces an existing review branch or committed asset directory.
Inspect both figure layouts before opening or merging the assets PR.
Once merged, `publication-assets/` contains the permanent reviewed package;
CI validates its source and figure hashes. If the underlying inputs change,
regenerate and review a new package deliberately. The existing raw-data
cache and pilot figures remain ignored.

## Population and outcomes

Primary sample: one-unit, first-lien, principal-residence, home-purchase
manufactured housing records. Exclude known reverse, open-end and business
loans; report excluded/exempt flags separately. Purchased loans are not
originations. Unknown collateral codes remain explicit.

Denial is action 3 divided by actions 1, 2 and 3 (originated, approved not
accepted, denied). This is a **decided-application denial rate**, not the share
of all applications denied. Other outcomes remain in the population count.
The loan price medians are from originations with valid reported numbers, with
nonmissing sample counts. The direct-landowner group is a subset, not an
independent sample. Income is in USD thousands; interest rates and APR–APOR
spreads are percentage points. Neither public LAR credit score type nor ORG
identifies default risk or abusive conduct.

The broader home-purchase benchmark is computed separately with construction
method and purpose only (all lien/occupancy/unit categories); compare its
known-collateral chattel fraction against the published approximate benchmark,
not a significance test. Also report the denominator including unknown
collateral to expose selection. HHI is computed from all eligible primary
chattel originations by filer and estimated ORG. Missing mapping uses distinct
filer IDs. Report counts and mapping coverage. Named Vanderbilt/21st
Mortgage candidates are based on normalized lender names, not an independent
ownership verification. Do not equate name matching or HHI with a causal
market-power estimate.

## Outputs

* results/pilot.json: sample flow, median pricing and observed-data counts,
  denial rates, benchmark, concentration and lender-name candidates.
* results/source-receipts.json: URLs, response metadata, byte counts and
  SHA-256 for the two inputs (generated only from verified cache).
* figures/fig1_pilot_pricing.png: observed median interest rates and spreads.
  Set BOOKFIG_MEDIA=print for the 117 mm PDF variant.

Outputs are initially CI artifacts, not yet publication-ready committed results.
The workflow runs offline fixture tests on all relevant PRs and main pushes.
Since three hosted acquisition routes returned 403, live acquisition is now
an explicit main-branch workflow dispatch with run_live=true; it is not
automatically retried on merges. A skipped live job is **not** a successful
pilot. A requested live job still fails visibly on an access or integrity
error. The local operator route supports lawful acquisition outside the
hosted runner and produces the same aggregate output shape. Review and pin
the real source receipts and numerical outputs before claiming empirical
results, regardless of offline CI status. No public raw data artifacts.

Next: inspect live receipts and outputs; independently verify Berkshire
affiliation, register reviewed external sources, then expand coverage, add
site-built comparators, geographic concentration, common-support adjustment
and sensitivity analyses. Public records do not contain individual credit
scores, realized defaults or funding costs; residual differences are not
proof of predation.
