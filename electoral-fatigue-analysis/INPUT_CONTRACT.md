# Normalized electoral-history input contract (v1)

The builder accepts **reviewed normalized histories**, not a raw ParlGov or REPDEM export.
It deliberately does not guess upstream column mappings, treat missing party results as
zero votes, or claim that a checksum proves the historical correctness of a dataset.

## Input and provenance gate

A UTF-8 JSON object has these required keys:

| Field | Type | Meaning |
| --- | --- | --- |
| schema_version | integer | 1 |
| source | string | Named electoral source |
| release | string | Exact source release |
| review_note | string | Review reference: source receipts, inclusion rules, crosswalk and normalization revision |
| party_lineage_reviewed | boolean | Must be true; documented comparable party identity |
| date_alignment_reviewed | boolean | Must be true; documented date and formation alignment |
| histories | array | Reviewed democratic observation segments |
| annual_macro | array | Reviewed annual real GDP and population levels; may be empty |

The flags are operator attestations, not automatic evidence of source verification.
Retain the source acquisition receipt, raw hashes, country coverage decisions,
crosswalk, normalization code revision and normalized file SHA-256 separately.
Supply the expected normalized SHA-256 from independently retained evidence.
Do not invent it or use an automatically refreshed latest release.
An empirical run requires actual accepted sources; synthetic tests only check logic.

## History segments

Each history contains:

- country_iso3: reviewed three-letter uppercase country code.
- segment_id: stable identifier for a continuous democratic observation segment.
- start, end_exclusive: ISO dates defining the half-open observation interval.
- coverage_reviewed: true only after verifying that all relevant national
  lower-house elections within the segment are enumerated and cabinet coverage
  is explicitly represented.
- initial_spell_start_known: true only if the first observed substantive
  partisan spell has a documented beginning; false if left-censored.
- elections: one record per election, including relevant pre-1952 history.
- cabinets: a contiguous, nonoverlapping cabinet timeline.

A separate segment is required for a democratic interruption. An unresolved
cabinet-history interval within a segment is represented explicitly as an
unknown episode, not silently filled. Histories for one country may not overlap.
The country roster and boundaries are source-review decisions, not inferred
from the desired sample count. Same-date elections within a country are
rejected until resolved by a reviewed normalization rule.

### Election records

| Field | Type |
| --- | --- |
| election_id | stable string, unique within country |
| date | YYYY-MM-DD |
| type | literal national-lower-house |
| results | array of party observations |

Each result has party_id (stable comparable identifier), vote_share and
seat_share (percentage units, 0 to 100, or null), and comparable (boolean).
Do not include both an alliance total and its members under the same identity.
A non-comparable result or absent row produces a missing change, not zero.
The builder does not aggregate coalition votes or resolve alliance splits.
Vote and seat comparability are conservatively gated together in this version.

### Cabinet records

| Field | Type and semantics |
| --- | --- |
| cabinet_id | unique stable string within segment |
| start | YYYY-MM-DD, inclusive |
| end_exclusive | YYYY-MM-DD, exclusive |
| kind | substantive, caretaker, or unknown |
| pm_party_id | reviewed party identifier, or null for a genuinely nonpartisan substantive cabinet |
| members | full reviewed party-membership array, or null when unavailable |
| formation_election_id | reviewed election ID, or null when linkage not established |

A cabinet with unknown PM identity must not be encoded as a genuinely
nonpartisan substantive cabinet: use an unknown interval pending review.
Unknown episodes have null PM, membership and formation link. A known PM
must occur in the membership list whenever a complete list is supplied.

The source codebook distinguishes substantive and caretaker governments.
For ParlGov, a new cabinet may also be coded for a PM change, a change in
coalition parties, or an election; its treatment of brief caretaker periods
requires review ([codebook](https://parlgov.fly.dev/docs/codebook/)).
Do not treat every new cabinet record as a new party incumbency spell.

## Tenure and outcomes

1. The pre-election reference instant is just before election day.
   A cabinet starting on election day is post-election under this explicit
   convention, which must be reviewed against source events and local timing.
2. Consecutive substantive cabinets with the same PM party form one spell,
   regardless of PM-person or coalition changes. Caretakers carry the last
   observed substantive spell, even when their own PM is different or
   nonpartisan; this is a continuity convention, not a count of active
   partisan governing days. A different substantive PM party or a reviewed
   nonpartisan substantive cabinet terminates the spell.
3. An unknown interval invalidates continuity. The first subsequent partisan
   spell is left-censored unless a known subsequent change establishes its
   start. Left-censored counts and durations are null, not zero. Pre-target
   elections within a reviewed spell count toward tenure.
4. The exposure counts previous national elections faced while holding the
   substantive PM-party incumbency; it does not independently establish that
   the party stood under its own electoral label in every election.
5. The first substantive formation from election day up to, but excluding,
   the next election or observation cutoff is the outcome. It must carry
   the reviewed election ID. An unknown interval, missing link or absent
   formation yields a missing outcome. Do not skip an unlinked first
   substantive cabinet to select a convenient later one.
6. PM-party retention and cabinet membership retention are distinct. A
   government can lose the PM office but remain in the coalition.
   Nonpartisan substantive post-election governments do not retain the
   preceding PM party as PM party.
7. The vote/seat change compares the incumbent PM party's comparable shares
   at the current and immediately previous election in the same segment.
   The first election and absent/non-comparable shares remain missing.

The study cohort defaults to election dates in 1952–2025. All supplied
history is used for tenure and formation linkage. The segment end, not the
cohort year boundary, is the outcome ascertainment cutoff; a formation after
31 December 2025 is allowed for an eligible election only if it is in the
reviewed input. Record the actual source vintage and ascertainment cutoff.
No post-election observation may enter the pre-election predictor set.

## Annual macro rows

Each row contains country_iso3, year (integer), real_gdp (positive real
volume level or null), population (positive count or null), and vintage
(nonempty identifier specifying the reviewed compatible source/price basis).
There is exactly one row per country/year. Do not use nominal GDP, cross-
sectional PPS rankings or incompatible real-price bases.

For an election in year t, GDP growth uses real levels at t-1 and t-2;
per-capita growth uses the corresponding real GDP/population ratios.
Missing years or incompatible vintage identifiers produce missing values;
there is no interpolation or source splicing. The vintage identifier
must incorporate the relevant definition and base-price consistency.
A same-year observation is not used. Revised annual t-1 observations
are not necessarily real-time releases; this module does not claim
real-time availability.

## Run and outputs

```bash
cd electoral-fatigue-analysis
python -m unittest discover -s tests -v
python build_panel.py --input /path/to/reviewed-normalized.json \
  --sha256 <independently-recorded-normalized-sha256> \
  --output /path/to/new-output-directory
```

The program refuses an existing output directory. It writes deterministic
panel.csv and audit.json, recording cohort, coverage, reason-specific
missingness, counts of complete baseline rows and hashes. The output is
not an accepted empirical artifact until the upstream inputs and
normalization are independently reviewed. The audit explicitly does not
claim verification of original source bytes or economic release dates.

## Deferred to source-specific normalization

- Exact ParlGov and REPDEM file/schema mapping, country/party crosswalk and
  democratic coverage roster; compare source overlap only after review.
- Coalition vote/seat changes, cabinet overlap, majority status, snap
  election indicators, household and other economic measures.
- Cross-source discrepancies, independent official election spot checks,
  and compatible pinned economic snapshots.

These are deliberately not filled from assumptions. No real-source panel
or coefficient is produced by the synthetic test suite.
