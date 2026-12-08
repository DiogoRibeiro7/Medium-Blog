# Research protocol: does affordability pressure propagate outward from Porto?

**Status:** proposed next-stage empirical programme, **not preregistered**
and **not yet a causal study**. Frozen descriptive baseline: 31 October 2026.

## Questions and estimands

The first empirical object is *new-contract rental-price pressure* in destination
municipality \(j\) following a change in housing affordability in an origin
municipality \(i\). A secondary object is residential relocation \(M_{ij,t}\)
from \(i\) to \(j\), if a credible and privacy-safe origin–destination data
source can be obtained. A third outcome is the generalized burden
\(C_{hj}=R_{hj}+T_{hj}+v_h\tau_{hj}\) for household type \(h\).

Do **not** conflate these outcomes. A destination price increase without
identified origin–destination moves does not estimate displacement.

### Hypotheses

1. **H1, temporal spillovers:** a plausibly exogenous shock to origin
   affordability changes subsequent destination housing demand and/or prices.
2. **H2, transport-network mediation:** effects are more concentrated among
   accessible substitutes than among geographically nearby but less-connected
   alternatives.
3. **H3, supply moderation:** greater suitable vacant capacity or housing
   supply responsiveness reduces downstream price pressure and onward movement.
4. **H4, total burden:** a subset of households moving outward loses enough
   time or pays enough transport costs that lower rent does not improve its
   generalized economic position.

These are hypotheses, not findings.

## Geographic definitions

- Primary descriptive administrative sample: the 17 municipalities legally
  comprising the Porto Metropolitan Area (AMP).
- Required sensitivity 1: official commuting-based functional urban area,
  if a reproducible crosswalk and observed matrix are available.
- Required sensitivity 2: distance and public-transport accessibility matrices
  constructed from dated, versioned route data.
- Required sensitivity 3: finer freguesia-level geography wherever compatible
  rent, price and denominator data are published.

The AMP administrative perimeter is a governance unit; it is not proof of
residential substitutability. Do not infer residence changes from Census
commuting-to-work flows.

## Source ledger to assemble

| Quantity | Preferred publisher | First-release availability | Next-stage check |
| --- | --- | --- | --- |
| Median sold-price EUR/m² | INE, via pinned housing project | 2019–2025 | Transaction mix and geographic methodology |
| Median new-contract rent EUR/m² | INE, via pinned housing project | 2020–2025 | Contract counts, suppression and vintage |
| Portugal all-items HICP annual average (2025=100) | Eurostat `prc_hicp_ainr`, official frozen JSON-stat | **Observed 2019–2025, source updated 17 Sep 2026** | National inflation normalization; **not** municipal inflation, income or housing burden |
| Annual municipal population | INE | 2019–2025 | Revision status and net vs gross movements |
| Fiscal-household median income | INE / Autoridade Tributária | 2019–2024 | Household concept and tax definition |
| Permits, completions, stock | INE | Existing panel partial | Lags, gross vs net stock, vacancy |
| Residential origin categories (inbound to Porto) | INE Censos 2021 via Município do Porto official open-data archive | **Observed 2021 Porto and seven parishes, referenced to 31 Dec 2019** | Full category/denominator audit; source does not publish origin municipality in this extract |
| True directed intermunicipal residential origin–destination moves | INE Census/administrative, subject to availability | **Missing** | Both origin and destination municipality, scope, privacy and timing |
| Commuting interactions (unordered pairs) | INE Census 2021, indicator 0012340; frozen third-party workbook | **136/136 unique pairs independently reproduced from official INE slices, 16 Nov and reconfirmed 5 Dec 2026** | 272/272 source views, reciprocal symmetry; **not** residential relocations |
| Scheduled and observed travel-time network | Official transport publisher, dated timetable data | **Missing** | Generalized cost, service frequency, reliability |
| Household expenditure / burden distribution | INE and validated surveys | **Missing** | Tenant/owner split; income and time valuation |
| Employment, interest rates and policy changes | INE, Eurostat, Banco de Portugal, municipalities | To assemble | Common-shock controls and event calendar |

All new inputs require exact source URL, indicator identifier, extraction date,
geographic identifiers, original bytes, licence/redistribution review, checksum
and missingness audit. Never fill official suppression with zero.

**Stage B checkpoint (31 October 2026).** The companion now includes a
source-hashed 2021 municipal commuting **interaction** extract and exploratory
permutation tests. The original 17×17 table is symmetric, so no commuting
direction or household moves can be reconstructed from it. The source workbook
is pinned to an external GitHub commit attributed to INE; the direct INE JSON
endpoint returned HTTP 503 at extraction and remains a verification task.
Moran's I tests on 17 endpoint growth rates are hypothesis-generating only;
the 2021 network is not a pretreatment instrument for 2019–2025 changes.

**Residential checkpoint (31 October 2026).** The official Porto municipal
open-data archive includes a fixed INE table of residential provenance from
31 December 2019 to the Census reference date (19 April 2021). We have pinned
the ZIP and member XLS hashes, extracted 11 nested geographies, independently
reconciled all seven parishes against Porto, and created transparent in-mover
rate denominators. The published category "other municipality" does not
identify the actual origin. Therefore this evidence **cannot** test Porto
residents leaving for Gaia, Maia, Valongo, or other suburbs. Nor is its single
retrospective window a longitudinal moving panel or a causal response to
2019–2025 prices. A directed residential OD source remains the priority.

**Partial-identification checkpoint (31 October 2026).** The official
2021 AMP intermunicipal destination margin is 124,618, versus 15,724 in
Porto alone, leaving 108,894 at the other 16 destinations. For the exchange
between Porto and those 16 municipalities, let \(x\) count their 2021
residents who previously lived in Porto and let \(y\) count Porto's 2021
residents who previously lived in the other 16. With no observed
origin-municipality detail, the *sharp identified set* from these two
destination margins alone is

\[
0\leq x\leq 108{,}894,\quad 0\leq y\leq 15{,}724,\quad
-15{,}724\leq x-y\leq108{,}894.
\]

The sign of within-AMP net exchange is **not identified**. The bound is a
logical constraint among **people resident in AMP in 2021**, not a frequentist
interval, a model estimate, an annual net-migration rate, all departures from
Porto or a displacement estimate. The companion's Figure 13 and machine-
readable allocations give an explicit proof by counterexample, including
opposite directions under identical observed margins. Census 2021 individual
question Q10 confirms that previous residence was asked; inspected published
INE indicator 0011631 provides migration *categories*, not municipality pairs;
indicator 0012340 is about *commuting*. INE annual municipal population-
estimation methodology 113 describes *estimated internal migration balances*,
which are also not pair-level residential flows. A published/releasable
municipality×municipality retrospective cross-tabulation remains an open
source-access question; do not substitute a modelled allocation.

**INE access checkpoint (31 October 2026).** Question 10 of the original
Census 2021 individual questionnaire explicitly requests the *municipality
and parish names* for previous residence in a different municipality. INE
documents a user service for custom statistical cross-tabulations, and an
INE–FCT–DGEEC protocol and safe-centre routes for eligible accredited
scientific research. This is a realistic *request route*, not a guarantee of
field availability, approval, price or public redistribution. The independent
April 2026 INE newsletter confirms that research safe centres are active,
including a Porto facility. The public request-form link did not load during
this work session. All access and affiliation requirements must be confirmed
before any submission. See [OD_DATA_ACCESS.md](OD_DATA_ACCESS.md) for a
reviewable request text, the 17-destination×18-origin disclosure-safe grouping,
the expected 15,724/124,618 nested reconciliation and the planned response
checks. The accompanying [residential_od_intake.py](residential_od_intake.py)
requires exact published counts or explicitly suppressed cells. Unit tests
are synthetic and cannot stand in for collected migration data.

**Official 17-municipality residence-category checkpoint (16 November
2026).** Exact read-only INE indicator `0011631` Census 2021 category responses
for **all 17 AMP municipalities** have been archived with the matching
metadata and response checksums; the capture run is documented in
[OD_DATA_ACCESS.md](OD_DATA_ACCESS.md). An offline 24-sex/category-cell audit
per municipality reconciles independently to the Porto municipal archive:
15,724 Porto residents and 124,618 metropolitan-area residents previously
lived in another Portuguese municipality, leaving 108,894 in the other 16
destinations. The derived municipal table gives valid destination-specific
category rates (for example, Porto 6.844646%, Vila Nova de Gaia 6.152721%
and Vale de Cambra 10.023244% of the eligible 2021 population). These are
**not** directed flows, net migration, inferred departures from Porto or a
causal effect. The 17×18 named-origin cross-tab and its unsent request are
still the blocking empirical input for identifying residential exchange.
A subsequent intake safeguard now validates a future authorized OD release
against all 17 pinned destination counts individually, not just Porto/AMP
aggregates; suppressed residuals cannot be reallocated between destinations
to manufacture a broader or narrower direction-of-movement claim.

**Annual timing / rolling-prediction checkpoint (31 October 2026).** The
fixed 2019–2025 sold-price and 2020–2025 new-contract rent medians now
support an audited Stage B first-passage calculation and an exploratory
**2023–2025 one-year-ahead** forecasting exercise. The extra predictor is
the *2021 undirected commuting-weighted* lagged neighbor growth **minus
the preceding-year metropolitan mean growth**; a two-feature baseline
already contains own and metropolitan lagged growth. Fixed
train-standardized ridge regressions are re-estimated in each rolling
origin without using held-out outcomes. In 51 municipality-year forecasts
per outcome, network augmentation changes pooled MAE from **5.257 to
5.188** log-growth points for sold-price medians, but worsens it from
**5.790 to 8.141** for new-contract rents. Alternative network weights
do not reverse the qualitative rent result. The 999 network-label shuffles
are an **informal predictive benchmark**, not calibrated randomization
inference or causal significance. All 17 new-contract rent medians crossed
+25% versus 2020 during the *published year* 2023; this annual nominal
threshold pattern cannot establish a diffusion sequence or mobility.
The OD data request remains **unsent**, and temporal association does not
establish displacement or a directed propagation parameter.

**Retrospective forecast robustness checkpoint (after the annual timing
stage).** We retain the original fixed ridge specifications and score three
unfitted benchmarks on the same held-out years: no annual growth, own
prior-year growth, and the unweighted 17-municipality *prior-year mean*.
The prior metropolitan mean yields pooled **3.855** MAE log-growth
percentage points for new-contract rents, beating both ridge baseline
(5.790) and network augmentation (8.141). All 17 municipalities have a
negative *individual mean* network contribution to rent forecasting across
the three tested years. The small sale gain (+0.069) vanishes (−0.002)
when the 2025 **evaluation year** is omitted and is slightly negative
(−0.010) when Porto and its network links are excluded **and the models
are refitted**. These deletion exercises are descriptive sensitivity
checks, not confidence intervals or treatments. Most critically, the
2023 test fold's sole training target year is 2022: its metropolitan prior
mean feature is constant across rows and collinear with the intercept.
In addition, publication-vintage availability has not been audited; a
lagged calendar year is not guaranteed to be a real-time-available data
release. The evidence strengthens the need to evaluate common metropolitan
factors before interpreting any remaining network correlation. It neither
identifies a causal common shock nor disproves household displacement.

**National consumer inflation checkpoint (1 November 2026).** An official
Eurostat Portugal annual **all-items HICP** 2019–2025 response was
retrieved at an exact five-dimension API selection (`prc_hicp_ainr`,
`A`, `INX_A_AVG`, `TOTAL`, `PT`) and frozen by SHA-256. The 2025=100
index implies **20.38%** general consumer inflation since 2019 and
**20.53%** since 2020. Deflating each municipal median by the national
index changes the observed timing diagnostic: all **17** rent medians
first passed nominal +25% relative to 2020 in **2023**, but only
**one** passed HICP-deflated +25% that year; **ten** first did so in
2024 and **six** in 2025. The unweighted median municipality new-rent
change over 2020–2025 is **+60.48% nominal** versus **+33.15%
HICP-deflated**. No real income, local cost-of-living index, fixed-
quality housing index or housing moves are measured by this conversion.
The appearance of a universal 2023 nominal threshold was partly sensitive
to the inflation convention; this neither identifies a common shock nor
disproves outward displacement. Figures 18–19, frozen input bytes and
source/derived checksum records document the result.

**Matched fiscal-income checkpoint (1 November 2026).** The same fixed
municipal extract also contains annual median gross IRS-declared income
per fiscal household. We joined that *municipal statistic* to the
median EUR/m²/month of newly signed rental contracts only in
**2020–2024** (85 matched municipality-years); 2019 new-rent medians and
2025 fiscal incomes remain missing. For each municipality and a stated
illustrative floor area, the synthetic level
\(Q=100(12A R/Y)\) is the quotient of two separate published medians,
**not an actual tenant burden**. The relative 2020–2024 quotient
increase is independent of floor area and HICP if both numerator and
denominator receive the same HICP adjustment. All **17** municipalities
show a higher 2024 than 2020 quotient; the unweighted median of
municipality relative increases is **+15.17%**, with Porto at **+30.55%**.
These values do not measure household disposable income, tenant-level
affordability, or migration. Source definitions follow the
[INE/AT local-income technical note](https://www.ine.pt/documentos/municipios/rnlocal/ano2022/1B0.pdf)
and the pinned upstream panel. The code-generated table
`results/fiscal_income_rent_annual_municipal_proxy.csv` documents the
50/70/90 m² *assumed* size sensitivity. Figure 20 illustrates the
70 m² level only, and Figure 21 compares area-independent growth.

**Porto-option price-gradient checkpoint (1 November 2026).** For
the 16 other AMP municipalities and published new-contract rent
medians in **2020–2025**, a Porto-relative same-year discount
\(D_{j,t}=100(1-R_{j,t}/R_{\mathrm{Porto},t})\) and a
size-assumed rent-only cash gap \(S_{j,t}(A)=A(R_{\mathrm{Porto},t}-R_{j,t})\)
answer distinct questions. The synthetic cash gap can be reported
in **2020 national-HICP consumer euros** via multiplication by
\(H_{2020}/H_t\). All 16 other municipal new-contract medians were
below Porto's in 2025. Yet **13** offered a *smaller proportional
discount* than in 2020, even as all **16** offered a *larger
HICP-deflated euro gap* for the same assumed dwelling area. The
unweighted median 16-municipality discount changed from **48.22%
to 46.60%**; the median 70 m² monthly cash difference changed from
**€302.75 to €382.45 in 2020 consumer euros**. The annual median
discount was not monotonic (2023: 49.47%). These numbers do not
compare actual homes, measure rental availability, commute costs,
household welfare, population relocation or directional price
transmission. Figures 22–23 and the derived 96-row annual
comparison table document the result. Housing and HICP sources
retain their original pinned checksums.

**Porto-link rent-gradient checkpoint (1 November 2026).** The
2021 symmetric work/study pair matrix supports an exploratory
rank-comparison diagnostic, **not** directional commuting, residential
origin–destination moves or a causal spillover design. For each of
the 16 other AMP municipalities, compare the 2020 Porto-relative
new-rent discount with its 2025 value. The Spearman association
between the resulting percentage-point discount compression and
the municipality's Porto-pair interactions is **−0.179412** raw,
**−0.297059** divided by its 2021 population (per 1,000) and
**−0.270588** divided by its within-AMP interaction strength.
Raw Porto links rank with municipal population at **+0.973529**.
Compare alternative 2021/2022/2023 baselines against 2025; the
three exposure associations all become weakly positive with the
2023 baseline. Recalculate all 16 leave-one-out results rather
than selecting favorable municipalities. A fixed-seed random-label
shuffle benchmark is **not** an inferential p-value: municipalities
are spatially dependent and not exchangeable. The 2021 network
overlaps the rent window, and its frozen third-party workbook counts have since been independently reproduced from official INE API municipality slices. This validates the count input only.
Figures 24–25 and four diagnostic result files preserve these
boundaries. Do not interpret negative correlations as absence of
displacement or positive alternatives as causal evidence.

**Official-geography distance sensitivity checkpoint (1 November
2026).** Obtain the 17 AMP municipal MultiPolygon features from
the DGT CAOP2025 OGC API under CC-BY 4.0, filter NUTS3 code 11A,
and explicitly request projected EPSG:3763 geometry. Freeze
the source-response SHA-256, official request URL and 17-row
area-weighted centroid derivative SHA-256. Subtract holes and
combine disconnected polygon parts; check municipality identities
and each official area. This is a **2025 administrative boundary
reference**, not a reconstructed historical geographic panel.
The 16 straight-line Porto centroid distances are not commuting
times, resident population centres or feasible housing options.

Against 2020–2025 Porto-relative rent-discount compression, distance
has Spearman **+0.176471**, while centroid distance and the
municipal population-normalized 2021 Porto work/study pair count
have Spearman **−0.950000**. Geography and commuting intensity
are therefore nearly rank-collinear. Partial Spearman for the
per-resident pair link, controlling the distance rank, is **−0.421057**;
the 16 leave-one-out values run about −0.56 to −0.29. For raw pair
counts the 2020–2025 adjusted coefficient is only **−0.056232**.
All three exposure conventions and 2020/2021/2022/2023 baselines
are retained in Figure 27 rather than selecting a preferred window.
These partial ranks are *descriptive algebra only*; near collinearity,
shared Porto denominator, unmeasured supply/demand and spatial
dependence prevent causal identification. Official geography alone does not validate the commuter counts or any residential moving claim. A separate 17-slice official INE audit later reproduced the commuter pair counts, **not** a migration mechanism. Figures 26–27 and four
derived files provide the complete provenance and sensitivity audit.

**Construction-flow supply-screen checkpoint (1 November 2026).**
Use the frozen 17×7 municipal panel's new-family-housing dwellings
**completed** (INE indicator 0013248) and **licensed** (0013235)
as separate annual construction-flow series. They are not building
counts or available dwellings for rent. For the 16 non-Porto
municipalities, define cumulative 2020–2023 completed or licensed
dwellings per 1,000 **2020 residents**, with 2020–2024 and
2020–2025 window and 2021-population denominator sensitivity.
Compare ranks to 2020–2025 percentage-point compression in
Porto-relative new-contract rent discounts, plus each municipality's
2020–2025 nominal median new-rent growth.

Primary Spearman against discount compression is **+0.179412**
for completed dwellings and **−0.055882** for licensed dwellings;
against own rent growth it is **+0.161765** and **−0.085294**.
All window alternatives remain weak and do not identify a supply
elasticity. Report each of 36 combinations and 32 primary
one-municipality deletions, not a selected coefficient. The
underlying flags matter: **2021–2025 construction data are
preliminary** (85 municipality-year rows), with **2024–2025
completions estimated** (34 municipality-year rows).

Building may respond to local housing demand, and period windows
overlap 2020–2025 rent outcomes. Neither gross construction flows
nor the number of licenses reveals available rental stock, vacancy,
cohort conversion, household relocation or causal mitigation of
rent pressure. Figures 28–29, the verified 119-row source reader,
and four reproducible derived data files preserve this limit.

**Rent-versus-incremental-commute break-even checkpoint
(2 November 2026).** Use the same pinned 2025 municipal new-contract
rent medians as the Porto alternative analysis, and explicitly
stipulated 50/70/90 m² dwelling sizes. For each of the 16 non-Porto
municipal comparators, the *synthetic* rent-only saving
is \(A(R_{\mathrm{Porto}}-R_j)\) nominal 2025 EUR/month. Model the
additional commuting cost of relocating as
\(M+2ndw\tau/60\), where \(M\) is extra monthly household cash
expense; \(n\) is commuters; \(d\) commuting days/month;
\(w\) assigned hourly time value; and \(\tau\) is **incremental
one-way minutes per workday** versus the current commute. All
inputs except the municipal rent medians and stipulated floor
areas are **declared assumptions**. They are not inferred from
routes, household records, fares or observed wage distributions.

Under a predefined **one-commuter, 20-day, €10/hour, €40-extra-cash**
scenario, the unweighted 16-municipality median of the 70 m²
break-even added one-way travel times is **63.1425 minutes**.
At an assumed 60 added minutes, 8/16 comparisons lose their
synthetic rent-only financial advantage. A low-friction case
(one commuter, 16 days, €5/hour, €0 extra cash) and a two-commuter
higher-cost case (22 days, €15/hour, €80 household cash) span
different household contexts, **not uncertainty bounds**.
At 30 added minutes, all 16 comparisons are exhausted in the
two-commuter case. Compute all 144 municipality/area/scenario
thresholds, 36 duration-grid counts, 16 primary 70 m² rows,
figures 30–31, and a complete assumptions ledger. None of this
establishes an actual feasible housing option, price transmission,
travel-time matrix or residential displacement.

**Administrative rent–distance Pareto-screen checkpoint
(2 November 2026).** Pair the SHA-256-pinned **2020 and 2025**
municipal new-contract median rent (EUR/m²/month) with each of
the 16 comparator municipalities' checksummed DGT CAOP2025
area-weighted centroid separation from Porto (EPSG:3763).
Hold the **2025 administrative geography fixed** for both years.
Municipality `j` is dominated in this *two-summary comparison*
only if another non-Porto municipality `k` has a weakly shorter
centroid distance and weakly lower new-rent median, with at least
one strict gain. This does not compare actual available apartments,
routes, employment access, income or full household welfare.

On the zero-margin criterion, **6/16** municipal summaries are
nondominated in 2020 versus **7/16** in 2025. Santo Tirso leaves
the mathematical frontier and Arouca and Oliveira de Azeméis
enter. Check the complete **3×3** grid of minimum distance
advantages (0/2/5 km) and minimum new-rent advantages
(0/0.5/1 EUR/m²/month) separately in both years. In 2025 the
zero-margin **9/16** dominated count falls to **3/16** when
at least 5 km and €1/m²/month of joint advantage is required.
These thresholds are **declared margins, not uncertainty
intervals**; rent estimates, actual dwellings and centroid choices
are not quality- or access-adjusted. A positive floor-area
multiplier cannot change the rent-level Pareto order. Report all
32 municipal-year observations, every possible dominating
administrative summary, 18 margin cells, 16 year-to-year status
records, figures 32–33 and both independent source checksums.
No number identifies migration, municipality desirability or
epidemic-like price transmission.

**All-reference commuting-link negative-control checkpoint
(2 November 2026).** Reuse the frozen and checksummed **2021**
symmetric AMP work/study pair matrix and the fixed **2020/2025**
municipal new-contract rent medians. For every one of **17**
reference municipalities, form its **16** distinct comparator
nodes. For three declared link normalizations (raw pairs,
per 1,000 comparator residents, and share of the comparator's
observed AMP pair strength), compute Spearman ranks against:
(1) each comparator's **own nominal 2020–2025 new-lease rent
growth**; and (2) the **reference-relative discount compression**
in percentage points. Report all **102** coefficients and the
full **272** link/outcome observations, never one selected node.

The primary Porto-reference per-resident coefficients are
**−0.385294** for own rent growth and **−0.297059** for
reference-relative discount compression; they rank **second**
and **sixth** by absolute magnitude among the 17 choices.
Gondomar's comparable coefficients are **−0.576471** and
**−0.529412** (rounded here). Since each reference excludes
itself, also compute **16 alternative-versus-Porto contrasts
on the same 15 comparator municipalities**, for every link
mode and outcome (**96** contrasts). The own-rent-growth
outcome is unchanged when rotating the reference, whereas
reference-relative compression is *not* unchanged because
the reference rent denominator changes. State this distinction
in the tables and interpretation. For matched own-growth
per-resident comparisons, only Gondomar is more negative
than Porto. Audit all **272 single-comparator deletions**
for the full-reference primary outcome and exposure.

No reference is an observed migration origin. The commuting analytical input remains a pinned third-party Census-derived workbook whose pair counts were subsequently matched against all 17 official INE API municipality slices (136/136 unordered pairs). The 2021 network is not a pretreatment exposure
for 2020 onward. Coefficients from the 17 changing, overlapping
reference groups are dependent and are **not sampling p-values**,
randomized placebos or causal spillover elasticities. Figures
34–35 and five derived files retain source checksums, all
alternative reference names and explicit limits.

**Temporal reference-node negative-control checkpoint
(3 November 2026).** Hold the checksummed **2021** undirected
AMP work/study matrix, all 17 candidate reference nodes, all
three network normalisations and the **2025** rental endpoint
constant, while changing the new-contract median rent baseline
across **2020, 2021, 2022 and 2023**. For each reference and
each of 16 comparators, compute both the comparator's own
nominal rent growth and its reference-relative rent-discount
compression. Report the full **1,088** source-linked
reference/comparator/window observations and **408** Spearman
coefficients (four windows × 17 references × three exposures
× two outcomes). Never select a baseline by the size or
direction of its result.

For Porto in the primary per-1,000-comparator-residents exposure,
the own-growth coefficients across the four windows are
**−0.385, −0.365, −0.565 and −0.221**, respectively;
absolute ranks among the 17 references are **2, 6, 2 and 8**.
The relative-discount compression coefficients are **−0.297,
−0.388, −0.435 and +0.024**, with ranks **6, 4, 6 and 17**.
Preserve the latter near-zero 2023 observation rather than
discarding it. Match every alternative reference to Porto
on exactly the same 15 comparator municipalities, using
**own growth only** so the outcome vector cannot change
when the reference changes. Record **192** matched comparisons
(four windows × 16 alternative references × three exposures).
Under the primary per-resident exposure, alternatives more
negative than Porto on matched support number **1, 5, 0 and 5**;
under a declared **0.05 Spearman-unit** descriptive difference
margin, **1, 2, 0 and 5**. Neither screen supplies a p-value
or an uncertainty interval.

All four rent-change windows are nested and share the same
2025 endpoint. The frozen work/study matrix is neither
strictly prior to the 2020 window nor evidence of an
exogenous shock for post-2021 windows. No directed household
migration, rent contagion, independent replication, causal
elasticity, welfare effect or supply response is observed.
Medians describe new lease contracts of potentially differing
composition. Figures 36–37 and the five derived result files
retain the full grid, named alternative references, source
checksums, and interpretive limits.

**All-reference geography-confounding checkpoint
(3 November 2026).** Reuse the checksum-verified DGT
**CAOP2025 EPSG:3763 polygon centroids** for all 17 AMP
municipalities. Calculate exactly **272** positive and
symmetric reference-to-comparator straight-line distance
values, keeping the official source year and projected CRS
explicit. These area-weighted municipal centres are not
population centroids, homes, measured transport routes,
travel time or a mobility origin–destination table.

On the full **four rent windows × 17 reference municipalities
× three network modes × two rent outcomes = 408** rank grid,
preserve every previously reported unadjusted coefficient
and compute one-covariate **partial Spearman** rank
coefficients conditional on the selected reference's
centroid distance to each comparator. Report the exposure–
distance and outcome–distance rank correlations in all
cells, and flag absolute exposure–distance correlations
of at least **0.90** as a descriptive collinearity warning,
not a statistical threshold or model selection criterion.
Porto's primary per-resident exposure–distance rank
association is **−0.950**, and **4/17** references meet
the warning threshold. Its own-growth conditional coefficients
over the four baselines are **−0.409, −0.120, −0.501 and
−0.440**, versus previous unadjusted **−0.385, −0.365,
−0.565 and −0.221**. Report the 2023 reference-relative
discount compression's change from **+0.024** to
**−0.404** without presenting it as a causal sign reversal.

Retain **192** matched alternative-versus-Porto comparisons
using **the same 15 own-growth rent outcomes**, but make
explicit that Porto and alternative reference partial
correlations each condition on **different distances**.
The primary-mode alternatives with a more negative
conditional correlation number **2, 5, 0 and 4** across
the 2020/2021/2022/2023 starts. At the declared
**−0.05 Spearman-unit descriptive margin**, the numbers
are **1, 4, 0 and 4**. Record all **64** Porto per-resident
own-growth comparator deletions, including the single
sign change in the 2021 window, and **eight** summary
rows. All results are dependent exploratory algebra,
not sampling confidence intervals, causal spillovers
or independent temporal replications. Figures 38–39
and six derived files must retain separate official
CAOP, Census-derived work/study and housing hashes.

**Matched shared-geography comparison checkpoint
(5 November 2026).** The previous 192 matched Porto-versus-
alternative partial rank contrasts held 15 comparator municipalities
and the own-new-rent-growth outcome fixed, but conditioned the Porto
network variable on distance to Porto and the alternative network
variable on **distance to that alternative**. Such a comparison
changes the geographic control at the same time as the reference
node. We now require that the *identical* geographic control
matrix be used for both exposures and the shared outcome for each
matched alternative.

For each of four overlapping rent baselines, 16 alternative
reference nodes and three already declared 2021 work/study-link
normalisations, calculate the two exposure–outcome residual
rank correlations under three declared common-control designs:
(1) CAOP2025 distance to Porto, (2) CAOP2025 distance to the
alternative, and (3) both distances together. Average-rank ties,
an intercept and rank least-squares residuals are required;
reject rank-deficient control columns and exhausted residual
variance. Record the remaining exposure/outcome rank-variance
fractions. Preserve the old unadjusted and different-control
coefficients as benchmarks, not as substitutable estimands.
The resulting grid has exactly **576** rows and **36**
window/mode/control summaries. Only **own municipal new-rent
growth** is admissible as the matched invariant outcome.

In the primary pairs-per-1,000-comparator-residents mode, alternative
references with more-negative conditional correlations than Porto
number **1, 6, 0, 1** when both use Porto distance; **2, 4, 1, 7**
when both use alternative distance; and **2, 4, 0, 4** when both
use the two distances. The prior different-control comparison
counted **2, 5, 0, 4**. The two-control, descriptively at-least-
0.05-more-negative screen gives **2, 4, 0, 4**; it is not
a p-value. Primary two-distance rank projections can leave just
**7.6%** of at least one exposure's initial rank variance.
Report all counts and rows, including inconvenient signs and
small residual fractions; never choose a specification by its
result. Figures 40–41, two CSVs and a provenance JSON must
regenerate from the original three fixed, source-checked inputs.

This solves only the **common-conditioning-matrix** issue within
each 15-municipality contrast. It does not make comparisons
independent across reference nodes, cure high network–distance
collinearity, supply official directed residential movement,
measure access to work or housing, or identify an outward price-
transmission effect. The original causal hypotheses remain untested
without additional defensible data and research design.

## Planned analysis sequence

### Stage 0 — Obtain or document denial of directed residential counts

1. Ask INE whether an **aggregated anonymized custom tabulation** of Census
   2021 question 10 can be made available and whether a no-cost academic
   route applies. Do not submit without the researcher's approval.
2. Request 2019 origin municipality × 2021 AMP destination municipality,
   with all non-AMP Portuguese origins safely aggregated into one category.
   If a named 18-origin table cannot be released, ask about the separately
   specified 3-origin-group × 17-destination alternative in
   [OD_GROUPED_FALLBACK.md](OD_GROUPED_FALLBACK.md). This fallback can
   identify aggregate Porto↔other-AMP exchange, but not individual pairs.
3. Require official geographic version, universe, count status, privacy
   treatment, reference dates, citation, license, and source bytes/checksum.
4. Validate complete scope and Porto/AMP totals. If suppressed, keep residual
   uncertainty as a bound. If unavailable, maintain the original broad
   non-identification result instead of inferring moves from commuting.
5. Distinguish bilateral location change from *causally induced* housing
   displacement; an OD table does not identify move motives.

### Stage A — Source and descriptive validation

1. Confirm the published municipal series against original INE data and
   archived snapshots; reconcile 17 names to stable municipal codes.
2. Document each definition and series break. Do not stitch different
   methodologies into a continuous index without a defensible bridge.
3. Compare levels and changes in sale prices, new-contract rents,
   population, permits, completions and available income measures.
4. Report unweighted and justified weighted summaries separately.
5. Compare nominal outcomes with an explicitly cited deflator.

### Stage B — Spatial and timing diagnostics

1. Construct a defensible geographical adjacency matrix, a travel-time
   matrix and, if available, separate observed commuting and moving matrices.
2. Plot local and neighbouring changes with uncertainty and missingness.
3. Explore contemporaneous and lead–lag associations at resolutions the
   underlying data support. Do not fit many annual lags to seven years.
4. Compare local-only forecasts with network-augmented forecasts using
   rolling-origin validation and a simple benchmark.
5. Assess sensitivity to the definition of the housing market and to
   peripheral municipalities that are poor substitutes for Porto.

### Stage C — Identification, only if a suitable shock exists

1. Specify the treatment, exposure, population at risk and estimand before
   selecting a model.
2. Identify a plausibly exogenous local policy or demand/supply shock, then
   explain why it is not simply responding to expected price appreciation.
3. Construct comparison units and inspect pretreatment trajectories.
4. Use event-study, differences-in-differences, synthetic-control or
   instrumental-variable methods *only when their identification assumptions
   can be defended*.
5. Report spillovers to comparison units, inference under spatial/serial
   dependence, anticipation and the limits of external validity.

If no credible shock and mobility data are found, conclude with
**descriptive and predictive evidence only**, not a causal effect estimate.

### Stage D — Household welfare and policy scenarios

1. Define income-specific and household-type-specific generalized costs.
2. Use realistic transport service and time values with ranges, not a
   unique convenient coefficient.
3. Model supply and accessible affordable-housing alternatives.
4. Evaluate tradeoffs in rents, residential stability, transport burden,
   access to employment, construction timing and public expenditure.
5. Disclose all parameters fitted from observations versus assumed for
   counterfactual scenarios.

## Failure and falsification conditions

- No directional origin–destination movement: the proposed relocation channel
  is unsupported by those data.
- Price co-movement disappears after appropriate common-shock controls:
  a simple spillover interpretation weakens.
- Results depend on arbitrary spatial weights or a hand-picked subset:
  report fragility rather than a selected specification.
- No differential pretrend, no plausible exogenous shock, or serious
  anticipation: do not report a causal treatment effect.
- High capacity and little onward search: cascade attenuates; the proposed
  universal mechanism is rejected.
- Net generalized-cost savings for a household group: acknowledge that
  relocation can improve its welfare.

## Reporting standard

Every table and figure must identify: primary publisher, statistic and units,
geography, period, nominal/real status, sample and missingness, evidence class
(observed / derived / hypothetical / estimated), and uncertainty when relevant.

The article and code must be updated together. Do not turn a diagnostic
correlation, model illustration or hypothetical displacement count into a
Portuguese fact. Preserve the exact source commit and dataset SHA-256 for
reproducing the published version.


## Added sensitivity diagnostic: matched reference deletion influence

In the common-geography reference comparison, use the same 15 municipalities
and identically ranked geographic covariates for Porto and each alternative.
As an influence audit, delete each of those 15 municipalities in turn;
**recompute all average ranks and both geographic residualisations from scratch
on the remaining 14 observations**. Never drop rows from ranks computed on
the original 15 municipalities.

Predeclare all four overlapping rent baseline windows, 16 alternatives and
three network normalisations. Summarise each full matched contrast, the range
of deletion contrasts, any sign reversal, any crossing of the descriptive
−0.05 alternative-minus-Porto margin, the most influential omitted municipality
and the minimum remaining exposure-rank variance fraction. Do not select only
stable specifications or favourable references.

The complete sample remains small, the leave-one-out samples are highly
overlapping and their rank projections can be nearly collinear with geometry.
Treat all results strictly as deterministic sample-influence diagnostics. The
observations do not measure directed residential origin/destination relocations;
therefore neither deletion stability nor instability identifies a migration
channel or a causal housing-price spillover. Source pinning, generation and
provenance are implemented in
`municipal_reference_common_geography_influence.py`.

## Source verification gate: 2021 municipal work/study interactions — completed

The study's **original pinned third-party workbook** remains the computational input and retains its extraction provenance. Independent official INE indicator `0012340` municipality-slice responses were collected and checked on **16 November 2026**, with a fresh independent 17-slice count reconciliation on **5 December 2026**. All **136 unordered AMP municipal pairs** match, both source directions agree, and no discrepancies appear across **272 off-diagonal source views**. The original, reproducible [full-slice source report](data/ine_0012340_2021_amp_full_slice_audit.json) and [December confirmation ledger](results/ine_0012340_reconfirmation_2026_12_05.json) record the two verification events.

These are separately downloaded official *municipality slices*, not a single full-matrix download, and they validate **work/study interaction counts only**. The network is not directed residential movement and does not measure moves, household search or displacement motives. Actual residential origin–destination observations and credible causal identification remain missing.
