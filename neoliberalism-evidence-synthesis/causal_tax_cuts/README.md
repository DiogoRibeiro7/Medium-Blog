# Major tax cuts for the rich: an auditable causal-analysis scaffold

## Research question and current status

Did major reductions in taxes on top incomes and capital raise the pre-tax
national income share of the richest 1%, and did they improve growth or
employment? This is a **falsifiable fiscal-policy hypothesis**, not a causal
estimate for the entire political movement called "neoliberalism".

**No new empirical effect has been estimated in this PR.** The
[authors' data catalogue](https://www.taxrich.uk/data) links their original
[`hope_limberg_reforms_11_2020.csv`](https://drive.google.com/file/d/1FgV9wfFl7FG5cl7PZ7UMzQQ24Wye0VT3/view?usp=sharing),
but its Google Drive preview did not expose the records to our execution
environment. The actual file headings and layout are therefore unknown.
We supply a source-auditing importer and a tested estimator, **not** fake
historical rows or invented causal results. Automated tests use clearly
synthetic countries and known effects.

The source catalogue labels its data as **19 OECD economies, 1965–2015**.
The published paper uses **18 economies and 30 major-cut country-years**.
`prepare.py` explicitly checks the 18-country sample and the 30-event count;
it will fail on an unresolved version discrepancy.

## Published benchmark and our different estimator

[Hope and Limberg (2022)](https://doi.org/10.1093/ser/mwab061) use lagged
treatment-history and covariate matching with a panel difference-in-differences
design. They report a roughly **0.6 percentage-point increase** in the top
1% share three years after a major cut and **more than 0.8 points** after five
years; their GDP and unemployment estimates are not statistically distinct
from zero. Those are the **authors' published estimates**, not ours.

Our code is an **exploratory adaptation**, with these choices:

| Dimension | Operational definition |
| --- | --- |
| Treatment | Annual author-coded tax-cut event, 0/1 (not absorbing treatment) |
| Eligibility | Reform at year `t`, no reform at `t-1`, 5 prior years observed |
| Exact matching | Same treatment-event path from `t-1` through `t-5` |
| Covariate matching | Ridge-regularised Mahalanobis distance on **pre-treatment** trajectories; up to five neighbours |
| No-covariate variant | All eligible control countries, with no arbitrary alphabetic K-selection |
| Donor rule | No new tax cut from `t` to `t+h` at each horizon |
| Treated rule | Later treated-country reforms retained in the observed policy pathway |
| Effect | `(treated[t+h] - treated[t-1]) - mean(donor[t+h] - donor[t-1])` |
| Aggregation | Equal-weight average over successfully matched reform events |
| Audit | Matched donors, event counts, exclusions, distances, two-year pretrend gap |
| Inference | **Not implemented:** no standard errors, p-values or confidence intervals |

The donor rule may select on *future political decisions*, which can bias a
counterfactual. Our shrinkage, matching and weighting rules are **not
claimed to reproduce** the authors' PanelMatch specification. A small
pre-period gap is not proof of parallel trends. These issues require explicit
sensitivity checks before publication.

## Real-data workflow

Work from the parent `neoliberalism-evidence-synthesis/` folder.

### Source retrieval now implemented

The repository includes two independent, network-enabled source commands:

```bash
python -m causal_tax_cuts.event_source --output-dir /tmp/hope-limberg-events
python -m causal_tax_cuts.wid --output-dir /tmp/wid-top1
```

The first checks whether the *original authors' public CSV* is actually
downloadable, validates the CSV format and writes its unmodified bytes only
to the chosen output directory. `author_event_probe.json` records the **true
headings**, observed examples, row count and SHA-256; on a sign-in wall it
records `status=unavailable` and never creates fictional events.

The WID downloader streams the official semicolon-delimited bulk CSV for
each of the paper's 18 countries, selects `sptinc992j` / `p99p100`
(top 1% of pre-tax national income among equal-split adults), and multiplies
WID's 0–1 fractions by 100. It emits `wid_top1_pretax.csv` and
`wid_top1_provenance.json`, with each source's original SHA-256, actual
country-year coverage and missing years. **It neither extrapolates missing
years nor claims to reproduce the WID vintage used in the 2022 paper.**

The separate [source-probe GitHub Action](../../.github/workflows/causal-tax-source-probe.yml)
is manual-only (`workflow_dispatch`), preserving the ability to investigate a new
source vintage without making routine pull requests depend on live endpoints.
The [offline verification workflow](../../.github/workflows/neoliberalism-evidence-synthesis.yml)
continues to test the causal modules and frozen outputs, including changes to the
source-probe workflow. Treat any new acquisition as a distinct reviewed vintage
under the [shared research data reuse policy](../../docs/shared-research-data.md).
The manual probe tests public access and processes the full 18-country WID sample. The live
author file was verified to have **969 rows** (19 countries × 51 years) and
the actual fields `iso3`, `year`, `taxcut_2SD` and `taxcut_1SD`, plus an
unnamed original row-index column. The runner configures the **2-SD** series
without guessing the layout. All 18 country files downloaded successfully
in the extended live probe; coverage differs across countries, as quantified
below. The live source audit must be rerun for each new data vintage.

The Action uploads only author-source **metadata**, not the authors' raw CSV.
It attempts to produce a short-lived, audited joined panel and **exploratory
treatment-history-only** matching output. These are not licensed as published
paper replication and cannot be treated as a full causal result. A failed
live download, paper-sample audit or estimation step is recorded in CI and
must not be described as empirical verification.

### First observed coverage audit (13 November 2026)

The networked workflow successfully downloaded all 18 WID country files and
the authors' 19-country event panel. Its source and join audit found:

| Check | Observed result |
| --- | ---: |
| Original author CSV | 969 country-year rows (19 countries × 51 years) |
| Paper-sample tax-cut events (`taxcut_2SD`) | 30 (as published) |
| Extra author-file country excluded from paper sample | South Korea (`KOR`, 51 rows) |
| Possible paper-sample outcome country-years | 918 (18 × 51) |
| Current-vintage WID top-share country-years present | 853 |
| Missing current-vintage WID values | 65 |
| Tax-cut years lost to outcome missingness | 1 |

The current WID extraction has an **approximately 7.1% missing country-year
rate** in the 1965–2015 paper window. This is not automatically comparable
to the authors' 2022-vintage dataset; the working paper used a documented
interpolation procedure for some top-income observations. Our pipeline does
**not** impute them. Treat this as a real-coverage finding, not an ATT.

The fully completed live run also produced **exploratory** matched contrasts.
The frozen source-provenance manifest, six observed horizon means and limits
of the identification strategy are documented in
[`results/README.md`](results/README.md). The matched comparison is **not**
a replication of the published PanelMatch method or proof of causality.

### Balanced pre-reform placebo diagnostics

[`PRE_TREND_DIAGNOSTICS.md`](PRE_TREND_DIAGNOSTICS.md) describes a separate
event-time audit implemented in `event_study.py`. It holds the reform cohort
and the donor sets fixed across relative times −5 through +5, excluding the
baseline −1. It calculates pre-event contrasts at −5 through −2 relative to
the year before treatment, plus the matching post-event series. Run it on
the same joined panel as above:

```bash
python -m causal_tax_cuts.event_study \
  --panel data/tax-study/panel.csv --outcome top1_share_pct \
  --lags 5 --horizon 5 --min-events 5 \
  --output data/tax-study/placebo
```

These are **descriptive diagnostics**, not an acceptance test for causal
identification. Missing pre-trends do not establish parallel counterfactual
trends, and outcome-window completeness can reduce the matched sample.
The audited first live run and fixed-cohort event-time table are available in
[`results/PRE_TREND_RESULTS_2026-11-13.md`](results/PRE_TREND_RESULTS_2026-11-13.md).

### Whole-country deletion influence

The next diagnostic reruns the entire balanced-cohort event study after
removing **each country in turn**, from both potential treatment and donor
pools. It records the effect of country removal on the matched cohort,
pre-reform leads and post-reform contrasts. A deletion that leaves too few
events is reported as unavailable, never given a zero effect.

[`COUNTRY_INFLUENCE.md`](COUNTRY_INFLUENCE.md) describes the estimand,
outputs and assumptions. From the same joined real-data panel:

```bash
python -m causal_tax_cuts.country_influence \
  --panel data/tax-study/panel.csv --outcome top1_share_pct \
  --lags 5 --horizon 5 --min-events 5 \
  --output data/tax-study/country-influence
```

Leave-one-country-out ranges are **descriptive sensitivity checks**, not
bootstrap confidence intervals or a substitute for economic controls.
The first audited 18-country live result, including the influence of each
omitted country, is preserved in
[`results/COUNTRY_INFLUENCE_RESULTS_2026-11-13.md`](results/COUNTRY_INFLUENCE_RESULTS_2026-11-13.md).

### Real macro controls and missingness audit

[`MACRO_CONTROLS.md`](MACRO_CONTROLS.md) documents the official World Bank WDI
ingestion for GDP-per-capita growth, inflation, trade openness and an
optional unemployment coverage check. This is a **data-availability and
pre-treatment-history audit**, not a revised ATT or a reconstruction of the
original paper's full covariate set. Run it on the existing real-data panel:

```bash
python -m causal_tax_cuts.world_bank \
  --panel data/tax-study/panel.csv \
  --output-dir data/wdi-source
```

It preserves all outcome rows, records exact WDI API response checksums,
reports each indicator's missingness, and counts reforms with five available
pre-reform years of the three core controls. The resulting complete-case
audit must precede any covariate-adjusted estimate.
The first verified World Bank archive vintage and joint coverage figures are
frozen in [`results/WDI_MACRO_COVERAGE_RESULTS_2026-11-14.md`](results/WDI_MACRO_COVERAGE_RESULTS_2026-11-14.md).

### Pre-treatment macro matching and balance (no adjusted ATT)

[`MACRO_MATCHING.md`](MACRO_MATCHING.md) describes a deliberately separate
pre-reform donor-selection audit. It uses the existing balanced WID outcome
windows and treatment histories; tests availability of WDI controls **only
at t-1 through t-5**; and ranks macro-complete donors on their three lagged
means. It reports missingness attrition and standardised pre-reform balance
against the *same donor pool* before ranking. It never conditions on WDI
variables at t or later, and it does not calculate treatment effects.

```bash
python -m causal_tax_cuts.macro_matching \
  --panel data/wdi-source/outcome_panel_with_macro.csv \
  --provenance data/wdi-source/world_bank_provenance.json \
  --output-dir data/tax-study/macro-balance
```

The first real-data results and limitations are documented in
[`results/MACRO_MATCHING_RESULTS_2026-11-14.md`](results/MACRO_MATCHING_RESULTS_2026-11-14.md).

### Matching design sensitivity: fixed cohort and evaluation window

[`MACRO_SENSITIVITY.md`](MACRO_SENSITIVITY.md) records a declared 3×3 grid
of **3/5/7 pre-reform history years × 3/5/7 selected donors**. It uses
the existing macro-matching function without replacing its reference rule.
It reports event eligibility for every specification, the reforms supported
by *all nine* configurations, donor-set overlap with the five/five reference,
and income-share trend and WDI balance measured over the **same final three
pre-reform years**. This is not a model selection or new effect estimation.

```bash
python -m causal_tax_cuts.macro_sensitivity \
  --panel data/wdi-source/outcome_panel_with_macro.csv \
  --provenance data/wdi-source/world_bank_provenance.json \
  --frozen-reference causal_tax_cuts/results/macro_balance_2026-11-14.json \
  --lags 3 5 7 --donor-caps 3 5 7 \
  --output-dir data/tax-study/macro-sensitivity
```

The first source-matched report and frozen machine-readable grid are in
[`results/MACRO_SENSITIVITY_RESULTS_2026-11-14.md`](results/MACRO_SENSITIVITY_RESULTS_2026-11-14.md).

### Future tax cuts among donors and macro support (no adjusted ATT)

[`DONOR_SUPPORT.md`](DONOR_SUPPORT.md) evaluates an identification problem
left unresolved by the matching grid: donors are excluded when they
themselves experience a major cut during follow-up. With the full observed
`t-5..t+5` income-share window and pre-reform WDI histories held fixed,
the audit counts eligible donors before the **future-reform** restriction
and at horizons zero through five. It also tests the treated macro profile
against each donor variable's range and records nearest-donor distances
on one fixed pre-censoring scale. These are limited, descriptive support
checks, not a joint positivity test or new causal effect.

```bash
python -m causal_tax_cuts.donor_support \
  --panel data/wdi-source/outcome_panel_with_macro.csv \
  --provenance data/wdi-source/world_bank_provenance.json \
  --output-dir data/tax-study/donor-support
```

The first source-backed audit and its frozen JSON are in
[`results/DONOR_SUPPORT_RESULTS_2026-11-15.md`](results/DONOR_SUPPORT_RESULTS_2026-11-15.md).
The source-probe Action also uploads event- and donor-level diagnostics as
`tax-cut-donor-support` for seven days.

### Dynamic policy paths and sequential adjustment feasibility (no ATT)

[`DYNAMIC_EXPOSURE.md`](DYNAMIC_EXPOSURE.md) addresses an asymmetry in the
exploratory design: the treated path retains repeat major tax cuts, while
the comparator path excludes them. It defines two distinct *candidate*
comparisons—baseline initiation with natural follow-up in both arms,
and a hypothetical single-coded-cut versus no-cut sustained pathway.
For every supported reform and its baseline donors, it records annual
event histories, path adherence and whether the preceding year's three
WDI controls are observed, without using post-treatment macro data for
matching, estimating causal weights or claiming sequential exchangeability.

```bash
python -m causal_tax_cuts.dynamic_exposure \
  --panel data/wdi-source/outcome_panel_with_macro.csv \
  --provenance data/wdi-source/world_bank_provenance.json \
  --frozen-reference causal_tax_cuts/results/donor_support_2026-11-15.json \
  --output-dir data/tax-study/dynamic-exposure
```

The first source-backed repeat-reform and risk-set counts are in
[`results/DYNAMIC_EXPOSURE_RESULTS_2026-11-16.md`](results/DYNAMIC_EXPOSURE_RESULTS_2026-11-16.md).
The source-probe Action publishes a seven-day `tax-cut-dynamic-exposure`
artifact containing every observed policy path.

### Joint three-dimensional donor support (no causal estimation)

[`JOINT_SUPPORT.md`](JOINT_SUPPORT.md) tests the stronger geometry left
unresolved by the earlier per-variable marginal-range checks. For each
eligible reform, it checks whether its **three WDI pre-reform means** can
be represented by a convex combination of at most four surviving donors,
holding the original macro scale and subsequent-cut censoring rules fixed.
This is an empirical donor-hull diagnostic, not causal positivity, estimated
counterfactual weights or a new ATT.

```bash
python -m causal_tax_cuts.joint_support \
  --panel data/wdi-source/outcome_panel_with_macro.csv \
  --provenance data/wdi-source/world_bank_provenance.json \
  --frozen-reference causal_tax_cuts/results/donor_support_2026-11-15.json \
  --output-dir data/tax-study/joint-support
```

The initial source-backed report shows that **8/20** reforms pass all three
separate marginal ranges at horizon five, but only **2/20** pass the joint
convex-hull check. See
[`results/JOINT_SUPPORT_RESULTS_2026-11-18.md`](results/JOINT_SUPPORT_RESULTS_2026-11-18.md)
and its machine-readable frozen JSON. The networked source-probe Action
publishes `tax-cut-joint-macro-support` for seven days, including all
event/horizon certificate witnesses and full source checksums.



### Distinguishing coded reform onsets from statutory tax periods

[ONSET_PHASEIN.md](ONSET_PHASEIN.md) verifies which original 2-SD author
flag-years start a consecutive run (25 of 30) and reconciles them to the
**unchanged** 20 donor-eligible reform episodes. Of those 20, five have
another major-cut flag within five years: four immediate continuations
and one later separate flagged run. The module also validates narrow
primary-legislation tax-period evidence for USA 1987/1988 and GBR 1988,
without claiming those dates identify the composite tax-cut treatment.
It does not estimate any new ATT or change the existing causal analysis.




### Finnish 1986 and German 2008 source-first tax-component case studies

[POLICY_COMPONENT_CASE_STUDIES.md](POLICY_COMPONENT_CASE_STUDIES.md)
documents eight official-source-backed tax components for the two
originally eligible onsets with strict three-WDI-mean donor-hull support
through year five. Finland's corporate income tax fell from 43% to 33%
but 1986 advances remained at 43%; wealth-tax thresholds rose while
capital-gains base rules tightened. Germany's corporate rate fell from
25% to 15% in 2008, alongside trade-tax and interest deduction changes;
a private capital-income withholding stage followed in 2009.

The new ledger [policy_component_sources.csv](policy_component_sources.csv)
does **not** assert a cause of either Hope–Limberg composite flag.
The original 20-event donor sample, matching and inequality outcomes are
unchanged. Official-source coverage becomes **7/20 eligible onsets**,
including the five previously reviewed cases, but **0/20** have
independently identified flag-to-law attribution or policy-specific ATT.

Read the [source-qualified result](results/POLICY_COMPONENT_RESULTS_2026-11-23.md).
The live source-probe workflow generates three typed files and checks
the frozen JSON snapshot when the source hashes match.

### Identification feasibility for individual documented tax reforms (no ATT)

[IDENTIFICATION_FEASIBILITY.md](IDENTIFICATION_FEASIBILITY.md) joins
the unchanged 20 baseline reform events with five documentary legal
contexts, horizon-by-horizon WDI donor-hull checks, dynamic repeat cuts,
DPI political coverage and earlier observed pretrend slope gaps.
Only **one of the five legally reviewed eligible reforms** passes strict
joint three-variable WDI donor-hull support at h=0 or h=3, and
**none** passes at h=5. The only two events with joint hull support
at h=5—**Finland 1986 and Germany 2008**—lack reviewed statute
contexts. No source proves the causal assignment of the composite flag
to a specific provision or policy-effective day.

The [frozen results](results/IDENTIFICATION_FEASIBILITY_RESULTS_2026-11-23.md)
and [source manifest](results/identification_feasibility_2026-11-23.json)
are generated from the previous, source-hashed audit files; no treatment
or matching rule changes and no new causal effect is estimated. The live
workflow publishes an independently reproducible
`tax-cut-identification-feasibility` artifact with 20 event
rows and 140 event–horizon rows.

### Extended primary-legislation review (source and design feasibility)

[LEGISLATIVE_EXPANSION.md](LEGISLATIVE_EXPANSION.md) adds four independently
sourced statute/provision contexts: UK 1979, US 1982, Germany 2001 and
Netherlands 2001. Together with the original UK 1988 and US 1987/1988
contexts, this gives **7/30 author flag-years with provision-level
evidence** and **5/20 previously eligible run onsets** with reviewed legal
context. The original 30 treatment flags, outcome panel, donor eligibility
and three-case source-provenance snapshot are unchanged. This source
documentation does **not** verify that the named statute caused the
latent composite threshold crossing or establish a causal ATT.

~~~bash
python -m causal_tax_cuts.legislative_expansion \
  --flags data/tax-study/timing/author_flag_years.csv \
  --onsets data/tax-study/onset-phasein/tax_cut_onset_eligibility.csv \
  --legacy causal_tax_cuts/provision_periods.csv \
  --expansion causal_tax_cuts/legislative_expansion.csv \
  --previous data/tax-study/onset-phasein/tax_cut_onset_audit.json \
  --output-dir data/tax-study/legislative-expansion
~~~

See [the 23 November results](results/LEGISLATIVE_EXPANSION_RESULTS_2026-11-23.md)
and [frozen source manifest](results/legislative_coverage_2026-11-23.json).
The official-source workflow uploads `tax-cut-legislative-expansion`
for seven days and checks exact reproduction on matching hashes.

### Audit of annual reform flags versus legislative timing

[TAX_TIMING.md](TAX_TIMING.md) separates the 30 author-coded annual 2-SD
tax-cut flags from independently dated legislative events. The module
groups consecutive flags as **descriptive runs**, not unique laws,
reconciles missing WID outcome years, and records official UK and US
statutes for three flag-years as *context without verified flag-to-law
attribution*. It neither shifts policy years nor changes exploratory
estimates. The live workflow publishes all 30 flag-year observations
and the audit of missingness and timing uncertainty.

### Official political and institutional covariates (coverage only)

[`POLITICAL_INSTITUTIONS.md`](POLITICAL_INSTITUTIONS.md) documents the
Inter-American Development Bank's DPI2023 country-year source, the official
codebook and exact mapping to the paper's 18-country panel. This audit
checks the executive's **nominal** right/center/left party orientation,
political checks and executive election competitiveness strictly at
`t-5..t-1`. It distinguishes unknown from inapplicable classifications,
and it does **not** rematch donors or calculate an effect.

```bash
python -m causal_tax_cuts.political_institutions \
  --panel data/wdi-source/outcome_panel_with_macro.csv \
  --frozen-reference causal_tax_cuts/results/donor_support_2026-11-15.json \
  --output-dir data/tax-study/political-institutions
```

On the frozen source vintage, **17 of 20** baseline reforms have all three
five-year political histories. There are **206 of 239** initial donor–event
pairs with complete three-variable histories; **143 of 174** have them at
year five. Three early reforms precede the source's complete availability.
See [`results/POLITICAL_INSTITUTIONS_RESULTS_2026-11-18.md`](results/POLITICAL_INSTITUTIONS_RESULTS_2026-11-18.md)
and the frozen manifest. The live Action publishes a seven-day
`tax-cut-political-institutions` artifact, not a politically adjusted ATT.


### Political donor comparability (descriptive; no new matching)

The [political comparability audit](POLITICAL_COMPARABILITY.md) compares
DPI2023 executive orientation, EIEC and the CHECKS index for the existing
20 reforms and their 239 pre-censor donor pairs. It requires all three
variables during the **five years before** treatment for both countries;
no new tax-cut estimates or weights are fitted. At year five, 143 of 174
pairs have complete political histories; only 54 of those 143 agree on
executive orientation in the year before reform. See
[results/political_comparability_2026-11-21.json](results/political_comparability_2026-11-21.json).
The official source workflow regenerates the diagnostic and checks the
entire frozen JSON whenever the input hashes match.

1. Download the authors' file via the link above. Inspect the true headings:

   ```bash
   python -c "import csv; p='data/raw/hope_limberg_reforms_11_2020.csv'; print(next(csv.reader(open(p, encoding='utf-8-sig'))))"
   ```

2. Obtain a verified CSV of annual WID **top-1% shares of pre-tax national
   income** for the same countries and years, either using the downloader
   above or a documented WID export. The result needs a `country`, `year`,
   `top1_share_pct` heading. For example, 12.5% must be `12.5`, not `0.125`.
   Record the WID source vintage, interpolation and series metadata.

3. After inspecting the actual author headings, prepare the panel (replace
   heading placeholders; no guesses about author column names):

   ```bash
   python -m causal_tax_cuts.prepare \
     --events data/raw/hope_limberg_reforms_11_2020.csv \
     --outcomes data/raw/wid_top1_audited.csv \
     --event-mode binary-panel \
     --event-country COUNTRY_HEADING --event-year YEAR_HEADING \
     --event-treatment TREATMENT_HEADING \
     --fields top1_share_pct \
     --output data/derived/tax_cut_panel.csv
   ```

   If the authors' source is an **exhaustive positive-event list**, choose
   `--event-mode positive-events` instead. That explicit mode interprets
   absent country-years as non-events only **after** the event-count check.
   Binary-panel mode does not fabricate missing 0 flags. Study the generated
   `tax_cut_panel.audit.json` for dropped country labels, event coverage,
   missing outcomes and event-year attrition before proceeding.

4. Obtain and join documented, pre-treatment covariates from the sources in
   [SOURCES.md](SOURCES.md). A run without covariates is only a sensitivity
   baseline; it is **not** the published adjusted model.

5. Run the exploratory analysis:

   ```bash
   python -m causal_tax_cuts.analysis \
     --panel data/derived/tax_cut_panel.csv \
     --outcome top1_share_pct --lags 5 --horizon 5 \
     --min-events 5 --output results/causal_tax_cuts/history_only
   ```

   For a covariate-adjusted variant, provide an audited panel containing the
   columns listed below, then append:

   ```bash
   --covariates real_gdp_pc capital_open trade_open govt_expenditure left_vote_share
   ```

The results contain `event_effects.csv` (treated country/year, donors,
distances, pretrend and effect), `att_by_horizon.csv` (point estimate and
counts) and `run_metadata.json` (declared settings). Every horizon must have
the minimum number of matched events; otherwise the run fails closed.

## Validation

```bash
python -m unittest discover -s causal_tax_cuts/tests -v
ruff check causal_tax_cuts
ruff format --check causal_tax_cuts
```

The synthetic tests recover known effects, reject duplicate or non-finite
data, enforce the 18-country/30-event audit, and check that missing outcomes
are **not** silently set to zero. No historical estimate, CI or empirical
figure is checked in or asserted.

## What must be resolved before a causal claim

- Endogenous reform timing, anticipation, reporting responses and spillovers.
- A fully source-audited country panel and preregistered measurement units.
- Multiple event-study leads, placebo reforms, covariate balance and donor
  attrition, especially under future-policy censoring.
- Appropriate country-level/block matching inference. Naive country-year
  standard errors would be misleading.
- Direct comparison with the published PanelMatch rules and results, including
  robustness to later reforms and to different country inclusion criteria.

Until these steps are complete, cite the authors' results **as published
research**, not as a new causal replication. A tax-reform ATT must also not be
presented as proof about wages, privatisation or housing financialisation.

### Final two-case design assessment

See [FINAL_FEASIBILITY.md](FINAL_FEASIBILITY.md) for the consolidated descriptive design assessment and stopping rule. No new causal estimate is authorized.
