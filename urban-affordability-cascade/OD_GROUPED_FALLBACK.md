# Census 2021 residential OD: disclosure-safe grouped fallback

**Status: schema and validator only. No official grouped origin–destination
release has been received or requested. No residential-movement conclusion is
drawn from hypothetical examples.**

## Why ask for fewer origin categories?

The primary request in [OD_DATA_ACCESS.md](OD_DATA_ACCESS.md) seeks a
17-destination × 18-origin Census 2021 table: the 17 named AMP origins plus all
other Portuguese municipalities grouped as REST_PT. That level of detail
identifies municipality pairs.

If full detail cannot be released for disclosure-control or production
reasons, a smaller **three-origin-group × 17-destination** table may still
identify Porto's aggregate residential exchange with the other 16 AMP
municipalities. A table with 51 cells is an alternative custom request,
not a public dataset discovered in INE indicator 0011631.

The official Portuguese government [statistical-information request
service](https://www2.gov.pt/pt/servicos/pedir-informacao-estatistica)
lists info@ine.pt and telephone +351 21 844 06 95 as user-service
channels, and states that charges are subject to the applicable tariff.
Ask about availability, cost, any academic concession, approval and terms of
redistribution **before authorizing production or submitting anything**.
No contact has been made by this project.

## Statistical universe and required grouping

Count people usually resident in each AMP destination on **19 April 2021**
who were born by **31 December 2019**, and whose municipality of residence on
31 December 2019 was *a different Portuguese municipality*. This is the same
population universe as the archived INE 0011631 category 33, not the
work/study commuting indicator 0012340. Do not include residence abroad,
within-municipality changes, households, or population movements after the
Census reference date.

For each of 17 current destination DICO municipalities, request exactly
three mutually exclusive groups of **previous municipality**:

| Research label | Previous residence on 31 Dec 2019 |
| --- | --- |
| PORTO | Porto municipality, DICO 1312 |
| OTHER_AMP | One of the 16 non-Porto AMP municipalities, **excluding the destination municipality itself** |
| REST_PT | Any Portuguese municipality outside the 17-municipality AMP |

For Porto as destination, PORTO is a structural zero and OTHER_AMP
represents the 16 other AMP origins. For Gaia, Maia, Valongo and every
other non-Porto destination, PORTO remains a distinct potential origin;
OTHER_AMP contains only the **other 15** non-Porto AMP municipalities.
The publisher must confirm that its tabulation excludes same-municipality
residence before the data are eligible for intake.

These labels are **not INE geographic codes** and the grouping is requested
for research delivery. Different response formats must be normalized
*locally*, with original source bytes preserved and the official
crosswalk documented.

## Accepted normalized input

One CSV with exactly this header:

    origin_group,destination_dico,count,disclosure_status

There must be **51 unique rows**, one for each origin-group/destination
combination. A row is either:

- observed, with a canonical nonnegative integer count (including an actual zero);
- suppressed, with the count field empty, never interpreted as zero; or
- structural_zero, with count 0, **only** for PORTO → Porto.

The companion metadata JSON requires these exact contract keys and values;
additional source metadata can be included:

~~~json
{
  "contract_version": "census2021_residential_od_amp_grouped_v1",
  "publisher": "INE",
  "reference_start": "2019-12-31",
  "census_reference": "2021-04-19",
  "population_universe": "2021 usual residents with previous residence in another Portuguese municipality",
  "origin_scope": "PORTO_OTHER_AMP_REST_PT",
  "destination_scope": "AMP17",
  "unit": "persons",
  "domestic_previous_residence_only": true,
  "origin_grouping_excludes_destination_municipality": true,
  "source_title": "<official release title, not a placeholder>",
  "source_citation": "<publisher-approved source identifier or URL>",
  "license": "<publisher-confirmed reuse terms>",
  "disclosure_policy": "<publisher-declared suppression/rounding rules>",
  "source_csv_sha256": "<64-character SHA-256 of exact normalized CSV bytes>"
}
~~~

Placeholder values are documentation, not a valid accepted release. Never
claim a source was issued by INE merely because supplied metadata says
publisher: INE. The investigator must separately verify the release,
licence, population universe, dates, territorial definition and
suppression/perturbation policy. The validator assumes additive exact counts;
independently rounded or perturbed releases require a new documented
disclosure-aware procedure and must not be forced to match observed margins.

## Offline validation

The companion implements the intake contract in
[residential_od_grouped_intake.py](residential_od_grouped_intake.py). Given
an *authorized* normalized release, run from this directory:

~~~bash
python residential_od_grouped_intake.py \
  --source-csv /secure/approved_grouped_residential_od.csv \
  --metadata-json /secure/approved_grouped_residential_od_metadata.json \
  --output-json /tmp/amp-grouped-residential-od-audit.json
~~~

The script performs the following checks, entirely offline:

1. Exact 51-cell schema, 17 official DICO destinations, exactly one
   structural zero and no unexpected personal fields.
2. Unit/period/scope/semantics metadata and SHA-256 of the supplied table.
3. Independent sum constraints for **each of the 17 destinations** using
   source-pinned, already archived INE 0011631 municipal margins. A +1
   in Gaia cannot be cancelled by −1 in Matosinhos.
4. Unknown suppressed cells represented as **sharp integer intervals**
   within each destination. It never transfers an unknown residual between
   destinations or treats suppression as zero.
5. The resulting Porto→other AMP, other AMP→Porto and net-exchange bounds,
   plus 16 destination-specific Porto-origin bounds, with an explicit
   unauthenticated-release flag.

With all three group counts observed per destination, let:

- x = the sum of PORTO-origin residents counted in the other 16 AMP destinations;
- y = OTHER_AMP-origin residents counted in Porto.

The sign of x−y would then be identified **within this Census
retrospective universe**. If disclosure suppression leaves uncertainty,
only the validated intervals may be reported; if the grouped release is
unavailable, the original marginal-only bounds remain
[−15,724, +108,894].

Even an observed sign does **not** show why people moved, how many people
moved more than once, rental-market impact, housing displacement, or causal
price transmission. These questions require additional variables,
time variation and an identification strategy.

## Submission and decision gate

The [primary request draft](OD_DATA_ACCESS.md) remains **unsent**. The
grouped alternative should be offered **only if** INE says that the primary
18-origin version cannot be provided or shared on acceptable terms.
Confirm the researcher's preferred affiliation and signature, permitted
licence, any fee, and the precise grouping before sending a request.
Testing uses synthetic data generated only in temporary test directories;
no grouped OD dataset is bundled or committed as observed evidence.
