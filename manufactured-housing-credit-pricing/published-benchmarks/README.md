# Published 2019 benchmarks: an offline secondary analysis

## Evidence identity

[CFPB Office of Research, May 27, 2021](https://www.consumerfinance.gov/data-research/research-reports/manufactured-housing-finance-new-insights-hmda/), *Manufactured Housing Finance: New Insights from the Home Mortgage Disclosure Act Data*. The original [PDF report](https://files.consumerfinance.gov/f/documents/cfpb_manufactured-housing-finance-new-insights-hmda_report_2021-05.pdf) is the authoritative input. Numeric values in source.json were manually transcribed and checked against the rendered report pages. The [companion workbook](https://files.consumerfinance.gov/f/documents/cfpb_manufactured-housing-finance-new-insights-hmda_data-table_2021-05.xlsx) is listed by the publisher but has not been downloaded or verified. This is a small, attributed transcription of public federal statistical facts, not a mirror of raw records, report text or workbook. No source-file checksum is claimed for a PDF or workbook that was not acquired as bytes.

All observations describe 2019, not the current lending market. The report's main sample generally uses first-lien, owner-occupied 1–4 unit home-purchase loans, excluding purchased loans, open-end credit and primarily commercial loans (printed p.15, footnote 29). Some figures have additional exclusions: Figure 2 excludes preapprovals and unknown collateral from the split; Figure 13 excludes unknown collateral from its percentages. The primary loan-level pilot uses a different, narrower filter and a separately selected vintage; do not treat these as identical estimates.

## Reproduce offline

From manufactured-housing-credit-pricing:

```bash
python -m pip install -r requirements.txt
python published_benchmarks.py --check --figures figures/published-benchmarks
python -m unittest discover -s tests -v
```

The computation itself needs only the Python standard library. The figures need the pinned matplotlib dependency. Set BOOKFIG_MEDIA=print for 117 mm PDF figures. CI checks the committed numerical results and renders figures without external acquisition, then uploads aggregate figures as a distinct artifact. The live loan-level pilot remains separately opt-in and blocked. Figure files are not yet committed publication assets; review and pin them in a follow-up PR.

## What is new

- Distinguish the all-application denial percentages in Figure 2 from denial among decided applications. For chattel and MH mortgages, use the displayed counts of originations, approvals not accepted and denials. Figure 2 does not label the small site-built approved-not-accepted slice, so its decided denial rate remains null rather than guessed. No sampling uncertainty or individual adjustment can be inferred from these aggregates.
- Compare direct-landowner group medians in Table 8; a three-point credit-score gap does not demonstrate equivalent full credit-risk distributions. The reported direct-owner loan amounts and terms differ substantially. Figure 3's textual super-prime approval rates are descriptive within one broad credit-score bin, not adjusted for every risk factor. Figure 13 shows direct-owner chattel use even among super-prime borrowers; do not infer mortgage eligibility for each borrower.
- Table 10 permits a decomposition by lender specialization: calculate the share of the displayed direct-owner chattel count attributable to specialists, and compare it with their share of displayed lenders and loans. The rate ratio and percentage-point gap compare distinct groups of borrowers; sorting, offerings, collateral and geography may explain some or all of it. It is not a steering effect estimate.
- Figure 17 reports 17.9K and 9.0K chattel originations for 21st Mortgage and Vanderbilt. Section 5.4 identifies both as Clayton subsidiaries. Figure 2 reports 48,029 chattel originations. Assuming the figure's displayed counts are rounded to the nearest 100, bound the two affiliates' combined share and squared contribution by +/-50 per count. The conservative lower endpoint is a partial national parent-level HHI lower bound, conditional on the published denominator and common ownership. The difference between squared combined share and sum of squared individual shares is the arithmetic HHI increase from aggregation, not a merger effect, not an estimate of actual HHI, and not a legal relevant-market finding. Other lenders can add concentration; local market boundaries and ownership may differ.
- Compute fixed-rate monthly payments, total nominal interest and the principal affordable at the same mortgage monthly payment across 10, 15, 20, 25 and 30 years, holding principal at $60,000 and applying Table 6 medians. These are illustrative cash-flow comparisons, not actual observed loan costs, profit margins, causal savings or land-inclusive housing costs. No fees, early repayment, default, tax, insurance or discounting. The principal reduction at equal payment depends on term.

## Interpretation gate

These results can support an article section on the arithmetic of expensive credit and concentration, with explicit attribution to published CFPB aggregates. They cannot establish risk-adjusted residual pricing, causal lender effects, misconduct or changes during 2018–2025. No claims are made about the status of the regulatory litigation in this companion; verify those separately. The loan-level analysis is still outstanding. 
