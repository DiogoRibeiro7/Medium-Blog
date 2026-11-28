# Independently reproduced evidence

Eurostat, gov_10a_main and nama_10_gdp; customised EU27 extracts retrieved 2026-11-28. Registry revision `09351da319637ac0c5dc40793d707919949fbaf7`. Original manifest SHA-256 `464eabbea0850dfa7d0114901286181fb64f94631cc6bb526b74725915979842`. All four file sizes and hashes are pinned in the consumer contract. Eurostat is not responsible for the derived calculations.

The following numbers were independently recalculated from the audited source bytes and are checked by check_results.py against the main analysis pipeline. CI execution and review of the generated PNGs remain required.

## Cross-section, 2025

All 27 countries have total expenditure and S13 gross value added observations. The spending/GDP minus S13 GVA/GDP gap is positive for all 27; median 32.5 percentage points, range 14.9 (Ireland) to 40.7 (France). France: TE 57.3%, S13 GVA 16.6%, final consumption 24.1%, social benefits other than transfers in kind 19.4%, purchased transfers in kind 6.4%. These measures overlap and are not additive. The 83.4% complement of S13 GVA is not exclusively private production. The 57.3% is a different statistical vintage from INSEE's initial 57.2%.

## Growth associations

Equal-country-year Pearson correlations, unweighted. Within-country estimates demean both variables over the same complete-pair sample within each country. The lagged estimate is not causal; no fiscal shock, year fixed effects or counterfactual is identified.

| Growth horizon | Exclude flagged pairs | N | Pooled | Within-country |
| --- | --- | ---: | ---: | ---: |
| Same year | No | 809 | -0.3944 | -0.3965 |
| Same year | Yes | 787 | -0.3904 | -0.3950 |
| Following year | No | 805 | -0.2143 | -0.0316 |
| Following year | Yes | 782 | -0.2099 | -0.0290 |

## Denominator example: France, 2020

TE/GDP increased from 55.3% in 2019 to 61.7% in 2020. Using the symmetric decomposition and reconstructing nominal expenditure from the rounded ratios and nominal GDP, 3.60 pp is the numerator contribution and 2.80 pp the denominator contribution, summing to 6.40 pp. These are accounting terms, not causal impacts. Eurostat fiscal and GDP vintages differ; nominal spending is reconstructed, not a separately measured fiscal series.

## Coverage

837 country-years, 13 series, 10,849 non-null of 10,881 requested cells; 32 missing, 87 flags. No imputation. The primary comparison includes source-flagged observations; correlations include a sensitivity excluding flagged pairs. GDP growth and nominal GDP for France 2025 are provisional.
