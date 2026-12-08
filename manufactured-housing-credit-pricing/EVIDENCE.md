# Consolidated evidence and interpretation

This record links the three reproduced analyses supporting the question: can
the higher interest rates on US manufactured-home personal-property (chattel)
loans be explained by risk and costs? Chattel loans secure the home as personal
property; manufactured-home mortgages secure real property. The evidence
shows a pricing and access gap but does not identify its causes or estimate
any particular lender's profitability.

## Evidence inventory

- [Published CFPB benchmarks](published-benchmarks/README.md):
  [input transcription](published-benchmarks/source.json) and
  [derived results](published-benchmarks/results.json). Activity year 2019.
- [Denial decomposition and later benchmarks](denial-decomposition/README.md):
  [source tables](denial-decomposition/source.json) and
  [derived results](denial-decomposition/results.json). Pooled 2018–2019
  completed purchase applications and separate 2019, 2021, 2022 comparisons.
- [Credit-cost frontier](credit-cost-frontier/README.md):
  [hypothetical inputs](credit-cost-frontier/assumptions.json) and
  [scenario results](credit-cost-frontier/results.json). Market-wide 2019
  median coupons are the only observed numerical inputs to the model.
- [PR #953 verification](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/47937255516):
  successful offline CI, source commit
  717907cdef517d402ea203b5cec3570fff0599f9. The live loan-level job did
  not run. Its absence is not empirical verification.

## Descriptive evidence

1. **Pricing:** CFPB's 2019 median coupons are 4.1% for site-built
   mortgages, 4.9% for manufactured-home mortgages and 8.6% for chattel
   loans (3.7 percentage points above MH mortgages). GAO's 2021 values
   give a 4.25 pp chattel premium, and Urban's 2022 values give 2.5 pp.
   These are distinct published populations, not a harmonized time series.
2. **Access:** CFPB's 2019 decided-application rates are 63.26% chattel
   and 45.43% MH mortgage; the decided site-built denominator is not
   recoverable from the published figure. The published all-application
   rates are 50.1%, 32.7% and 7.4%, respectively. Do not mix the denominators.
   UNC's separate 2018–2019 pooled completed-application comparison is
   64.09% chattel versus 39.94% MH mortgage.
3. **Denial decomposition:** The UNC chattel–MH mortgage gap is 24.15 pp.
   The symmetric loan-size decomposition attributes 21.50 pp to the
   within-stratum contrast and 2.65 pp to composition. The separate
   agency decomposition gives 8.82 pp within strata and 15.34 pp
   composition. These are arithmetic decompositions of different marginal
   tables; their components cannot be added or called causal adjustments.
   Government-backed chattel counts are small, particularly USDA (20).
4. **Lender structure:** CFPB's Table 10 direct-owner chattel share is
   51.5 pp higher at specialists than traditional lenders; specialists
   account for 88.96% of the table's direct-owner chattel loans. The
   2019 Clayton affiliate contribution alone implies a conservative
   parent-level HHI contribution of at least 3,113.60, conditional on
   the source's ownership grouping, denominator and rounding assumptions.
   It is a partial national bound, not a complete HHI or market definition.
   Urban's separate 2022 top-ten chattel share is 86.6%. Its conservative
   HHI floor from the top ten is 749.09; it is not comparable as a trend
   to the Clayton-specific bound.
5. **Funding and alternatives:** Urban reports 79.4% of chattel
   originations in the portfolio channel versus 30.4% for MH mortgages;
   the GSE/federal channel shares are 0.9% and 67.5%. CFPB's 2019 refinance
   origination shares are 3.4% and 30.8% respectively. These are neither
   costs of funding nor lifetime prepayment probabilities.
6. **Observed risk proxies:** In CFPB Table 8 the direct-landowner group
   chattel median credit score is three points below the MH mortgage
   median, but the loan size and term differ. Equal or similar medians
   do not establish equal risk distributions. The published super-prime
   approval contrast is not a matched-loan analysis.

## Illustrative arithmetic and model sensitivity

Holding principal at $60,000 and term at 20 years, standard contractual
amortization at the 2019 medians implies monthly payments of $524.50
(chattel) and $392.67 (MH mortgage), with $31,639.49 extra nominal
interest over the full term. These hypothetical loans exclude fees,
default and early payment.

In a distinct expected-NPV model, the assumed MH mortgage reference has
1% annual conditional PD, 20% LGD, 5% annual conditional prepayment,
3.5% nominal required yield, $120 annual servicing and $1,000 upfront
cost. Chattel uses $240 annual servicing and varies PD, LGD and the
incremental required yield. At 40% LGD, equal-NPV conditional PD is 8.02%,
5.86% and 3.65% under incremental required yields of 0, 1 and 2 pp
respectively. Across the 12 combinations the PD thresholds range from
1.95% to 13.87%. The grid is a sensitivity design, not an estimated range
or confidence interval. A required-yield premium is not an observed
funding cost; equal NPV is not a zero-profit condition or a fair-pricing test.

The model produces a range of possible explanations under imposed
assumptions. It does not show which assumptions apply in the actual market.
Denial and refinance origination percentages are never used as default and
prepayment probabilities.

## Claims the manuscript must not make

- That the full 2018–2025 HMDA microdata analysis was completed, or that
  published national figures are firm-specific lending rates.
- That denial decomposition establishes a risk-adjusted causal effect,
  that a concentration bound identifies a causal market-power premium,
  or that observed credit-score medians establish equivalent risk.
- That hypothetical cash-flow differences are observed economic rents,
  realized profits, actual defaults, predatory pricing or legal findings.
  Any separate firm-specific or legal assertions need their own evidence
  and current verification.

## Figure inventory and publication status

The following seven original charts are derived from the committed results.
The first, second, fourth and fifth are descriptive; the third, sixth and
seventh are illustrative scenarios. Each has a Medium PNG and a 117 mm print
PDF, rendered by the existing offline code.

- published_pricing — 2019 CFPB median coupons.
- published_direct_owners — lender specialization, CFPB Table 10.
- published_amortization — fixed-principal contractual interest scenarios.
- denial_decomposition — separate marginal Kitagawa decompositions.
- cross_study_pricing — unconnected, nonharmonized pricing benchmarks.
- equal_npv_frontier — hypothetical equal-NPV annual conditional PD.
- npv_sensitivity — hypothetical NPV differences at +1 pp required yield.

The publication package is verified against an exact 14-file inventory and
SHA-256 manifest covering source transcriptions, outputs, renderer code and
dependency specification. Successful rendering and integrity verification do
not establish visual suitability. Inspect both layouts before merging the
separate asset PR, and link its merged commit from the private manuscript.

## Remaining identification and data gap

The official 2019 archive returned HTTP 403 through three tested hosted
routes. No approved copy has been obtained; the alternative dynamic
DataLumos vintage is not the same static release. The existing operator-local
route remains available for reviewed inputs. Even successful HMDA acquisition
would not supply realized defaults, recovery, borrower-level complete credit
histories or lender costs. Identification needs matched performance, funding,
servicing, borrower risk and collateral information in addition to
originations. The strongest supported conclusion is that a substantial
descriptive premium and concentration exist in the reported samples, while
the fraction attributable to risk, costs or market power is unidentified.
