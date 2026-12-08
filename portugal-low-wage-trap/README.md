# The low-wage trap: Portugal's incomplete convergence

Status: completed descriptive and conditional-association investigation; all numerical layers reproduced by CI. See [the publication evidence register](PUBLICATION_EVIDENCE.md) and [the reviewed snapshot manifest](publication_evidence.sha256). Causal identification is outside this study.

## Question and hypotheses

Can a low-cost labour strategy, useful during catch-up, subsequently reduce incentives for capital deepening, process innovation, firm upgrading and retention of skilled workers? Portugal is the principal case; Poland is the catch-up comparison and Japan is a mature-economy comparison. Japan is not evidence that the Portuguese mechanism caused Japanese stagnation. The US is an international reference, Germany, Spain and Czechia are prespecified European comparisons. Do not select countries based on the estimates.

The direction of causation is open. Test whether (H1) Portugal's relative income and productivity convergence slowed, (H2) low compensation and weak productivity growth coexist within industries rather than solely because of sector mix, (H3) relatively low labour costs predict weaker later investment, innovation or firm upgrading conditional on initial productivity, and (H4) skilled-worker outflows are associated with wage opportunities. H1–H2 are descriptive; H3–H4 need separate identification and data. Low productivity can itself depress wages. Inadequate financing, management, housing, demography, market structure and capital allocation can explain both. Evidence against the wage mechanism must be reported.

## Existing inputs, no upstream acquisition

Reuse these exact contracts, not new copies or live providers:

- [WDI GDP, population and sectoral snapshot](../data_sources/world-bank-wdi-gdp-resilience-2026-11-26.json), registry commit ce3cc0995411c124534408e2086772275ee2c7c8; observation release 2026-11-11.
- [Eurostat convergence and education](../data_sources/eurostat-eu-convergence-education.json), registry commit c5efef4299c409cfd9881317f4166e24ffa40084; GDP and productivity tables updated 2026-11-24T23:00:00+0100.
- [Eurostat services and relative prices](../data_sources/eurostat-services-relative-prices.json), registry commit 61f630990532bd6bcf6793621d6646d50be23d5c; national accounts/hours updated 2026-11-20T11:00:00+0100, HICP updated 2026-02-06T23:00:00+0100.

- [AMECO autumn 2026 reissue](../data_sources/ec-ameco-autumn-2026-2026-11-27-canonical.json), registry commit 572cdcfcfb36cef234c471f33108b89cd1983853; exact archive SHA-256 c7dabc8029bdc69fa56ca67963a83895bbcda0969849eb22b4ef6ec499341dbd. Source: European Commission, DG ECFIN, [AMECO](https://economy-finance.ec.europa.eu/economic-research-and-databases/economic-databases/ameco-database_en).

The registry catalogue and original pinned JSON responses were inspected. No private R2 catalogue/Neon availability is asserted. Use the existing shared raw resolver; it supports offline, private R2, and explicitly selected immutable public-registry transport, with checksum validation and a shared cache. Do not create a curated archive dependency with invented hashes. Register this additional consumer only after the pilot is verified.

## Pilot and measurement

Annual observations, 1995–2025 inclusive, only where observed. Do not silently fill missing values. Report provisional/break flags where present. WDI real GDP per resident (constant 2015 USD divided by population) is used for within-country growth, rebased to 1995. Current PPP GDP per resident is used only for same-year level comparisons, not temporal real growth. For Europe, use fixed EU27 (2020) relative GDP per resident, actual individual consumption and GDP per hour and per worker. Relative PPS index changes describe the gap to a moving benchmark, not real GDP growth. Use no currency-exchange-rate series to infer real living standards. Benchmark years 1995, 2000, 2007, 2013, 2019, 2024, 2025; keep full annual observations.

Sector pilot: total economy and NACE sections C, F, G, I, J, M, N. Compensation per employee-hour = D1 / employee hours. Real GVA per hour = chain-linked GVA / all-worker hours. Real compensation in 2015 consumption prices uses all-items HICP; it is not purchasing-power-adjusted cross-country pay. Compensation includes employer contributions, not take-home salary. Compensation / nominal GVA is an unadjusted employee share, not total labour income. Do not sum chain-linked sector levels, and do not confuse gross output with value added. Use this layer to compare within-industry trends and identify coverage gaps, not to infer the causal direction of wages and productivity.

## Descriptive results

The initial workflow successfully resolved 34 canonical files and produced 217 international country-years, 186 European country/aggregate-years and 1,488 country/aggregate-industry-years. No upstream source was queried. Eighty sector rows have missing real compensation (retained, not imputed).

[output.txt](output.txt) is generated from those verified panels, with a byte-for-byte CI comparison. The main wage endpoint is 2024; the 2025 EU-relative results retain the provider's provisional flags.

- Portugal's GDP per person relative to EU27 moved from 80.9 in 1995 to 82.3 in 2024 (81.4 in provisional 2025). Its hourly productivity moved from 68.3 to 68.0 (66.7 in provisional 2025).
- Poland's GDP per person rose from 43.7 to 78.3 (81.1 in 2025), and GDP per hour from 39.3 to 66.1 (68.4 in provisional 2025).
- Real GDP per person increased by 43.3% in Portugal, 217.4% in Poland and 24.5% in Japan from 1995 to 2024. Current PPP ratios to the US are cross-sectional level measures, not those growth rates.
- From 2000 to 2024, real compensation per employee-hour increased by 17.1% in Portugal and 70.0% in Poland, while real GVA per all-worker hour increased by 21.9% and 100.7%, respectively. Czechia provides an important counterexample to a universal pay-lag claim: its real compensation grew 133.4% against 65.2% hourly output growth.
- Portuguese compensation in nominal EUR per employee-hour was 37.2% of Germany's economy-wide in 2024 and 28.6% in manufacturing. These are nominal employer compensation comparisons, not take-home pay or household purchasing power.

Sector results are descriptive comparisons of the same broad NACE sections. They do not hold occupation, education, firm size, capital intensity or detailed product composition constant. They establish that the broad sector wage differences are not explained by the shares of those sectors alone, but do not identify their causes. HICP-deflated pay and chain-linked GVA use different deflators and employment denominators, so a growth gap is not by itself a measure of labour's share of income.

The four figure scripts produce:

| Figure | Content |
| --- | --- |
| fig1_eu_convergence | European GDP per head and hourly productivity relative to EU27 |
| fig2_international_trajectories | Real per-head growth and same-year current PPP levels relative to US |
| fig3_matched_industries | Real pay and productivity growth in Portugal and Poland |
| fig4_nominal_compensation | Same-industry nominal hourly compensation relative to Germany |

Medium PNG and independently sized print PDF versions are generated and checked in CI, then uploaded with the pilot results. The actual generated images will be pinned for the manuscript after review. Sources: Eurostat; World Bank WDI.

## Capital accumulation and demographic growth accounting

`capital.py` consumes the existing AMECO contract through the shared resolver and checks the raw archive digest again. The unit/series IDs are exact, and the original source metadata for every selected country-series is emitted alongside the results. Annual 1995–2024 observations are used; all years after 2024 are excluded conservatively. Missing observations remain missing. All core series are complete for the seven countries; the US machinery series is unavailable in this vintage. The pilot requires positive GDP, investment, stock, employment and population endpoints for Portugal and Poland.

For each of the seven benchmark countries it produces:

- `capital_panel.csv`: investment as a share of nominal GDP, separate private and public investment shares, real net capital per hour and per worker, investment and machinery per hour, real compensation index, and the demographic components.
- `capital_growth_accounting.csv`: log-point changes over 1995–2007, 2007–2013, 2013–2019, 2019–2024 and 2000–2024. The identity GDP/person = GDP/hour × hours/job × domestic jobs/working-age resident × working-age share is verified wherever the four factors are available.
- `capital_source_metadata.json`: the original series descriptors.
- `capital_report.txt`: the capital and investment summary and country-by-variable coverage.

This is descriptive accounting. Within-country constant-price ratios are valid for temporal comparisons, not cross-country currency levels. The domestic-jobs ratio is not the LFS employment rate: cross-border commuters and employment outside ages 15–64 can affect it. Net capital stock is a proxy, not capital services. Gross fixed investment in metal products and machinery is broader than automation; it is not an innovation measure. A Cobb–Douglas accounting sensitivity uses fixed capital elasticities 0.25, 0.35 and 0.45; its residual is not an estimate of causal TFP. No sector or asset chain-linked levels are summed.

The capital artifact from run 47720585194 was downloaded, checked against its advertised SHA-256 (6bed284c59c3931db1012e34d330817a881c4c4a2f2bab6fdd399f122c4f15b0), and inspected. [capital_output.txt](capital_output.txt) freezes the verified capital report; CI regenerates and compares it exactly. All core series are complete. Portugal's investment share fell from 28.0% in 2000 to 14.8% in 2013, recovering to 20.5% in 2024; Poland's share moved from 23.8% to 17.2% over 2000–2024. Capital per hour grew by 20.8 log points in Portugal and 73.6 in Poland (approximately 23% and 109% in ordinary percentage changes). These differences do not identify the causes of the investment or productivity trajectories.

## Bidirectional wage, investment and productivity dynamics

`dynamics.py` uses that exact AMECO panel. The exposure is current annual log growth of real compensation per employee, real GDP per domestic worker, gross fixed capital formation per domestic worker or net capital per domestic worker. The dependent variable is subsequent one- or three-year annualised log growth. Each regression controls for current growth of the dependent variable and includes country and origin-year fixed effects; pay/investment and pay/capital pairs additionally control for current productivity growth.

Six directed pairs are tested at both horizons (12 main estimates). All specifications are reported, including the five European countries alone, exclusion of any window touching 2020–2021, and leave-one-country-out ranges. The latter are sensitivity diagnostics, not confidence intervals. The seven-country panel is too small to rely on ordinary cluster-asymptotic inference, and overlapping outcomes create additional serial dependence. No p-values are claimed. This is retrospective conditional association, not a forecast validation or a wage-policy experiment. Differencing and fixed effects do not eliminate simultaneity, omitted variables, changes in workforce composition or mechanical associations through common denominators. Pay is per employee, rather than per all workers; national accounts quantities are per domestic worker. These measures are comparable in growth rates within countries, not currency levels across countries.

[dynamics_output.txt](dynamics_output.txt) records every model. The seven-country pay-to-productivity slope is +0.130 at one year and +0.165 for subsequent annualised three-year growth. Both remain positive in every reported leave-one-out fit. The reverse slope is close to zero at one year and negative at three years. Pay-to-net-capital growth is positive at three years (+0.131), but the corresponding gross-investment slope is negative (-0.162). The one-year pay-to-investment slope also changes sign under country exclusion. Thus the results do not support an unconditional claim that faster pay growth always precedes greater investment. These slopes describe conditional associations in growth rates, not the effect of legislated wage increases or the impact of persistently low wage levels.

## Innovation inputs and research activity

The two innovation snapshots are now canonical. No further upstream acquisition is needed for this layer.

- [World Bank WDI innovation](../data_sources/world-bank-wdi-innovation-convergence-2026-12-07.json), registry commit 25915b033bc0b90e7c98df1abc5c22a7d80e18f5, observation release 2026-11-11: GERD, researchers, resident and nonresident patent applications; 811/840 observed cells.
- [OECD MSTI innovation](../data_sources/oecd-msti-innovation-convergence-2026-12-07.json), registry commit 8db7e22791524c8fc4fb698bee87438ed250ae06, schema version 1.3, retrieval 2026-12-07: GERD and BERD, 420/420 observed cells; flags retained.

The shared raw resolver uses these exact snapshots alongside the unchanged earlier dependencies. `innovation.py` checks source bytes again, validates country/year/measure keys and selected units, and uses the already pinned WDI population series for patent filings per million. Both WDI and OECD GERD remain separate; compare them only in matching observed country-years. Retain all three OECD statistical status columns. Do not equate complete coverage with unflagged data.

The output panel contains seven countries × 30 years, benchmark comparisons, source-agreement diagnostics, missingness and the business-performed share of total R&D. The latter is not the share financed by private businesses. Patent filings are not unique inventions, patent quality, commercialisation efficiency or evidence of domestic ownership. R&D expenditure and researcher density are inputs, not economic outcomes.

### Dynamic moderation

The new models extend the existing pay/productivity specifications at horizons of one and three years. They add the lagged OECD GERD or BERD intensity (separate models, centred at 1% of GDP) and its interaction with current log wage or productivity growth. The baseline and interaction fits use identical observations, controlling current outcome growth and country/origin-year fixed effects. Both directions are reported. Sensitivities exclude break/definition flags (B/D in any of the three prior-year status columns), pandemic windows, restrict to five EU countries and drop each country in turn. Missing observations are never imputed. An unidentified sensitivity fit is labelled NA rather than silently discarded; the main fit must be full rank. R&D intensity is endogenous; these interaction slopes are conditional associations, not causal moderation effects. Small-cluster and overlapping-outcome inference limitations remain.

The innovation layer passed all checks in PR #917 (run 47845528461). The downloaded artifact 16070284260 has verified SHA-256 `958862fb8cd6be9a9a36963dd53d795400108eabf06312105a708c792df6fb20`. [innovation_evidence.sha256](innovation_evidence.sha256) freezes the three verified result files, and CI checks their exact bytes after regeneration.

In 2024, OECD GERD was 1.73% of GDP in Portugal, 1.41% in Poland and 3.13% in Germany; BERD was 1.09%, 0.89% and 2.14%, respectively (provisional). Portugal had 5,983.3 researchers per million residents in 2023, versus 3,675.1 in Poland and 5,926.1 in Germany. Recorded resident patent applications per million in 2023 were 68.0, 107.6 and 462.1, respectively. Different filing routes and institutions prevent interpreting those ratios as commercialisation efficiency.

The main wage-to-productivity interaction coefficients were −0.1313 and −0.1412 for prior-year BERD at one and three years; GERD interactions were −0.1247 and −0.1299. All leave-one-country-out fits retained those negative signs. Thus higher R&D intensity did not strengthen this positive conditional wage-growth association in this panel. The estimated R&D main term is evaluated at zero current wage growth, not an unconditional causal effect. No causal inference or claim that research harms productivity follows.

New figures (Medium PNG and independent print PDF):

| Figure | Content |
| --- | --- |
| fig5_rd_intensity | OECD total and business-performed R&D paths |
| fig6_rd_2024 | R&D intensity across countries, including status labels |
| fig7_researchers_patents | WDI research personnel and resident patent applications per million |

Sources: OECD MSTI, joint OECD/Eurostat collection; World Bank WDI, UNESCO UIS and WIPO. See original registry metadata for attribution and limits.

## Remaining innovation measurement gaps

The canonical catalogue was searched before acquisition. Existing foreign-patent-ownership, high-growth enterprise and venture-capital external references used by the UK innovation study are not verified comparable country-year inputs for this study. Machinery expenditure and capital accumulation cannot stand in for innovation or business R&D.

| Required evidence | Candidate official source | Required checks before acquisition |
| --- | --- | --- |
| Gross domestic R&D expenditure / GDP | [World Bank WDI GB.XPD.RSDV.GD.ZS](https://data.worldbank.org/indicator/GB.XPD.RSDV.GD.ZS) (UNESCO UIS) | Annual coverage across seven benchmark countries, provider vintage and flags, redistribution rights |
| Business enterprise R&D, R&D personnel and technology outputs | [OECD Main Science and Technology Indicators](https://www.oecd.org/en/data/datasets/main-science-and-technology-indicators.html) | Distinguish business-performed from business-financed R&D; match numerator, denominator and unit; document release and breaks |
| Patents and domestic value capture | OECD patent statistics, existing external registry entries | Prefer comparable priority-year patent-family measures; distinguish inventor residence from applicant ownership; do not treat raw patent counts as innovation quality |

The two new canonical snapshots address the R&D and research-personnel gaps, but patent quality, ownership, technology adoption and firm-level commercialisation remain unmeasured. Use the actual available evidence rather than treating patent applications as innovation quality.

## Human capital, occupations and emigration

Reuse the existing convergence/education and [debt-adjustment-incidence contract](../data_sources/eurostat-debt-adjustment-incidence-2026-12-01.json), the latter pinned at registry commit 4a19b859e6626be0557fe7013897c4f983b3a101. This does not acquire any new upstream source. The raw resolver retains the full existing contract and can reuse its shared cache.

`human_capital.py` extracts education attainment for ages 25–64, 25–34 and 55–64 (ISCED 0–2 and 5–8), unemployment by education (age 25–64), and employed persons by education and occupation (age 20–64; only 2011 onward for ISCO-08). The ISCO 1–3 share sums managers, professionals, technicians and associate professionals; the complement is **not** a validated overqualification indicator. Survey populations, denominators, and breaks differ; compare within each defined measure.

The emigration data identifies citizenship and age, not educational attainment or skills. Counts are normalized by existing WDI total resident population, not by the number of nationals or members of the relevant age group. The result is a crude annual flow per thousand total residents, not an age-specific or citizenship-specific emigration propensity. The EU27 benchmark is included for counts/education but has no normalized migration rate in this panel. A 20–34 count is produced only when all three disjoint five-year age groups are observed; Portugal's age-specific series has missingness. No imputation, no estimate of skilled-worker outflows, and no causal inference from these totals. Source flags follow all derived values.

CI produces `human_capital_panel.csv` (six geographies × 25 years) and `human_capital_report.txt`, with benchmark years and coverage. The human-capital layer passed all eight checks in merged PR #920 (run 47859405515; artifact 16077581909, verified archive SHA-256 `984b78e2b00c39c637c1a0c755b560f43d8a63a17223e05017f2c80d271d15f3`). The two result files are frozen by `human_capital_evidence.sha256` and checked on regeneration. In Portugal, tertiary attainment among residents aged 25–64 increased from 8.8% in 2000 to 31.4% in 2024; among ages 25–34, from 12.8% to 43.2%. The corresponding 2024 younger-adult EU27 value was 43.9%. Among employed tertiary-educated people aged 20–64 in 2024, 83.48% were in ISCO groups 1–3 in Portugal, versus 77.99% in Poland and 77.56% in the EU27. These occupation groups do not measure skills match, task quality, or wage adequacy. Portugal's national-emigration count is observed for 17 of 25 years; no complete 20–34 age-group sum is observed, so the proposed direct skilled-emigration hypothesis remains untested.

| Figure | Content |
| --- | --- |
| fig8_education_cohorts | Tertiary attainment among younger and older adults |
| fig9_occupational_structure | ISCO 1–3 shares among graduates and all employed people |
| fig10_national_emigration | National emigration per thousand total residents |

Sources: Eurostat LFS and migration statistics, World Bank WDI population. Direct skilled-emigration evidence remains a limitation. Measuring it would require comparable origin-country, education and destination data (for example a carefully reviewed OECD DIOC stock snapshot); immigration by place of birth in Portugal does not measure Portuguese graduates leaving the country.

## Sectoral productivity decomposition

Use all 20 nonoverlapping NACE Rev. 2 sections A–T from the existing Eurostat services/relative-prices contract (registry commit 61f630990532bd6bcf6793621d6646d50be23d5c). Exclude nested subdivisions to avoid double counting. Compare the five European countries and EU27 aggregate, 1995–2024. The two inputs carry the same 2026-11-20T11:00:00+0100 release stamp. The 180 geography-years have complete data. Check reported total hours and nominal GVA against disjoint sector sums (maximum accepted absolute relative discrepancy 0.1%); preserve the original reported total denominator.

For sector i, let p_i be chain-linked real GVA per hour and s_i its share of total hours. The symmetric midpoint identity decomposes the change in s_i × p_i into mean hours share × change in productivity (within) and mean productivity × change in hours share (reallocation). An explicit residual is the change in reported total productivity minus the sum of sector-weighted productivities, because chain-linked volume measures are nonadditive. Sum annual absolute contributions before expressing them as percentage points of initial aggregate hourly GVA; an independent direct-endpoint decomposition tests path sensitivity. The residual is not a causal economic mechanism.

From 2000 to 2024, independently computed from the pinned Eurostat cubes:

| Geography | Hourly GVA growth (%) | Within (pp) | Reallocation (pp) | Residual (pp) |
| --- | ---: | ---: | ---: | ---: |
| Portugal | 21.89 | 5.53 | 15.06 | 1.30 |
| Poland | 100.66 | 84.01 | 10.37 | 6.28 |
| Czechia | 65.16 | 46.17 | 7.95 | 11.04 |
| Spain | 18.52 | 11.15 | 7.12 | 0.25 |
| Germany | 24.52 | 20.56 | 0.99 | 2.97 |
| EU27 | 27.83 | 20.57 | 6.27 | 0.99 |

The direct endpoint method yields 6.97 pp within and 13.62 pp reallocation for Portugal, versus 84.94 pp and 9.44 pp for Poland. Portugal's weak within-sector contribution is not just a result of changing broad industry weights. Manufacturing contributes 6.80 pp within for Portugal and 27.06 pp for Poland in the annual method; Portugal's manufacturing hours-share change contributes −5.69 pp. The large real-estate offset in Portugal (−7.47 pp within, +9.15 pp reallocation) illustrates the dependence of these allocations on capital-intensive activities and imputed rents. Do not equate GVA per hour with pure labour efficiency or reallocation with actual transitions of workers. Relative price weights, reference-year dependence, industry aggregation and the residual constrain interpretation. The accounting identity does not identify a causal effect of cheap labour.

The committed `sector_decomposition_output.txt` was independently calculated from the pinned registry source responses. CI reproduces it with the Python implementation, checks five known-answer tests, and uploads summary, sector contributions, closure diagnostics and two new dual-medium figures. The Python reproduction passed all checks in PR #926, workflow 47875385916. The reviewed artifact is pinned in the publication manifest.

| Figure | Content |
| --- | --- |
| fig11_sector_decomposition | Within-industry, reallocation and chain-link residual contributions |
| fig12_sector_contributions | All 20 sector contributions in Portugal and Poland |

## Reviewed publication snapshot

[PUBLICATION_EVIDENCE.md](PUBLICATION_EVIDENCE.md) records the verified claims and limitations. The durable snapshot consists of 18 derived evidence files under `results/`, 12 PNGs under `publication_figures/`, and 12 independently typeset PDFs under `print_figures/`. The `publication_evidence.sha256` manifest maps the exact artifact members to their permanent destinations through `publication_snapshot.py`. The [historical one-time promotion workflow](https://github.com/DiogoRibeiro7/Medium-Blog/blob/086644838b04183629c489c3f0a5e6bbc84c9438/.github/workflows/freeze-low-wage-publication.yml) copied only these reviewed bytes from the verified artifact; it did not refresh inputs, regenerate a figure, or change results. The snapshot was committed in [merged PR #931](https://github.com/DiogoRibeiro7/Medium-Blog/pull/931), so the transfer workflow has been retired. The regular CI continues to verify the committed snapshot and reproduce the research independently.

Verify the permanent files from a clean checkout:

```bash
python portugal-low-wage-trap/publication_snapshot.py --verify
```

For regenerated figures without overwriting the archival files, set `BOOKFIG_OUTPUT_ROOT` to an independent writable directory. For example, `BOOKFIG_OUTPUT_ROOT=portugal-low-wage-trap/pilot_results/rendered python portugal-low-wage-trap/figures.py` (similarly with `BOOKFIG_MEDIA=print` and the other figure scripts). The default output remains compatible with the book figure builder. PDFs carry render-time metadata, so rerendered PDF bytes need not equal the original reviewed PDFs. CI checks the stored hashes before analysis and figure regeneration; source and numerical checks remain in force.

## Remaining evidence and editorial tasks

1. Direct skilled-emigration data remain unavailable in the current contracts. Limit the Japan comparison to the verified study horizon; do not infer pre-1995 history from current PPP values.
2. Treat firm-level wage shocks, patent quality, ownership, technology adoption and skilled emigration as limitations unless comparable, licensed evidence is already available. No further source acquisition is required for the descriptive manuscript.
3. Pin the final companion tag after the reviewed snapshot merges; register the implemented canonical consumers and retire any temporary adoption exemptions.
4. Distinguish the existing retrospective conditional associations from causal identification. A minimum-wage event study would require predetermined exposure and credible comparison groups; treat it as future research rather than a prerequisite for the descriptive article.
5. Write the 5,000+ word British English manuscript in the private editorial repository with verified literature citations and the pinned companion tag. No further empirical expansion is required.

## Literature to examine

- OECD, [Economic Survey of Portugal 2026](https://www.oecd.org/en/publications/oecd-economic-surveys-portugal-2026_025b3445-en.html); [productivity institutions report](https://www.oecd.org/en/publications/strengthening-pro-productivity-institutions-and-policymaking-in-portugal_82ebc713-en.html).
- IMF, [Portugal firm-level productivity gap, 2026](https://www.imf.org/en/publications/selected-issues-papers/issues/2026/07/17/portugals-productivity-gap-vis-vis-europe-and-the-united-states-a-firm-level-analysis-577835).
- Mergulhão and Azevedo Pereira (2021), [Productivity–wage nexus at the firm level in Portugal](https://doi.org/10.1787/749ac20c-en).
- Alexandre et al. (2022), [Minimum wage and financially distressed firms](https://ideas.repec.org/a/eee/labeco/v74y2022ics0927537121001238.html): firm exit and employment growth, not a proof of net welfare gains.
- Dustmann et al. (2022), [Reallocation effects of the minimum wage](https://doi.org/10.1093/qje/qjab028).
- Hälbig, Mertens and Müller (2023), [Minimum wages, productivity, and reallocation](https://www.iza.org/publications/dp/16160/minimum-wages-productivity-and-reallocation): distinguishes within-firm productivity gains from between-firm reallocation.
- [Induced Automation Innovation: Evidence from Firm-Level Patent Data](https://doi.org/10.1086/734778).
- Reis (2013), [The Portuguese Slump and Crash and the Euro Crisis](https://www.nber.org/papers/w19288): competing/complementary capital-misallocation mechanism.
- OECD, [Poland 2025](https://www.oecd.org/en/publications/oecd-economic-surveys-poland-2025_483d3bb9-en.html), [Japan 2026](https://www.oecd.org/en/publications/oecd-economic-surveys-japan-2026_54cc833d-en.html).

## Run

From the repository root, with the shared platform runtime installed and configured as in [the guide](../docs/shared-research-data.md):

```bash
python scripts/research_data.py portugal-low-wage-trap --backend offline
python portugal-low-wage-trap/baseline.py
python portugal-low-wage-trap/analysis.py
python -m pip install -r portugal-low-wage-trap/requirements.txt
python portugal-low-wage-trap/capital.py
python portugal-low-wage-trap/dynamics.py
python portugal-low-wage-trap/innovation.py
python portugal-low-wage-trap/human_capital.py
python portugal-low-wage-trap/sector_decomposition.py
python portugal-low-wage-trap/sector_decomposition_figures.py
BOOKFIG_MEDIA=print python portugal-low-wage-trap/sector_decomposition_figures.py
python portugal-low-wage-trap/human_capital_figures.py
BOOKFIG_MEDIA=print python portugal-low-wage-trap/human_capital_figures.py
python portugal-low-wage-trap/innovation_figures.py
BOOKFIG_MEDIA=print python portugal-low-wage-trap/innovation_figures.py
python portugal-low-wage-trap/figures.py
BOOKFIG_MEDIA=print python portugal-low-wage-trap/figures.py
python -m unittest discover -s portugal-low-wage-trap/tests -v
```

Use `--backend r2` to populate the shared cache if authorized, or `--backend registry` for explicitly selected public reproduction. CI runs the synthetic tests, regenerates the verified pilot panels, compares the committed descriptive report, and uploads the rendered figures. Source: World Bank, World Development Indicators; Eurostat. Retain the original provider attribution and source contracts.
