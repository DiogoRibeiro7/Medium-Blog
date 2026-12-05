# Denial composition, funding channels and cross-study benchmarks

## Question

How much of the observed chattel-versus-mortgage denial gap is associated
with a different loan-amount mix? How much is associated with conventional
versus government-backed loan programs? These are arithmetic decompositions
of published **marginal** tables, not causal estimates, joint regressions or
estimates of loan default risk. No individual records have been acquired.

## Evidence and reproducibility

`source.json` records attributed numeric facts and table/figure locations.
The UNC paper's exact counts were checked against its parsed Tables 2–4
(page screenshots unavailable); the CFPB, GAO and Urban Institute values
were checked against rendered report pages. No PDF images, prose, source
workbook or borrower data are reproduced. The data registry external and
canonical catalogs were searched for the new studies and HMDA; no matching
registered data were found. The earlier registry proposal documents the
blocked microdata. The source documents have not been downloaded and no
source-file hash is claimed. These small transcriptions support offline
reproduction, not an assertion that the full dataset is archived.

- [Riley, Freeman and Dorrance (2021), UNC](https://www.pew.org/-/media/assets/2022/02/is-manufactured-home-financing-hard-to-get-unc-center-for-community-capital.pdf):
  2018–2019 pooled completed purchase applications, national columns of
  Tables 2–4. Each cell stores [applications, denials]. Validate each
  marginal table against its published group total.
- [GAO-23-105615 (2023), Figure 8](https://www.gao.gov/assets/gao-23-105615.pdf):
  2021 published median rates and denial percentages.
- [Gerecke, Goodman and Pang (2023), Urban Institute, Tables 1–2](https://www.urban.org/sites/default/files/2023-08/Manufactured%20Housing%20Personal%20Property%20Loans.pdf):
  2022 originations, top-ten concentration and funding channels. Table 1
  labels the rate row with an APOR parenthesis; report it as the published
  median rate and do not infer a rate spread. The report's prose total
  is inconsistent with Table 1's category counts; use the table, and
  calculate the chattel share among the two known MH categories only.
- [Pew (2022), 2021 update](https://www.pew.org/en/research-and-analysis/articles/2022/12/07/data-shows-lack-of-manufactured-home-financing-shuts-out-many-prospective-buyers):
  completed applications, published rounded denial percentages.
- [CFPB (2021), Tables 2–3](https://files.consumerfinance.gov/f/documents/cfpb_manufactured-housing-finance-new-insights-hmda_report_2021-05.pdf):
  additional 2019 origination purpose and loan/purchaser shares; existing
  published-benchmarks/source.json supplies Table 6 rates.

From manufactured-housing-credit-pricing:

```bash
python -m pip install -r requirements.txt
python denial_decomposition.py --check --figures figures/denial-decomposition
python -m unittest discover -s tests -v
```

The computation uses only the standard library. The figures use matplotlib,
with PDF print mode via BOOKFIG_MEDIA=print. CI checks the committed result
and uploads the figures. Previous benchmark outputs remain unchanged.

## Symmetric decomposition

For two groups A and B, write the raw denial rate difference as the sum of
stratum-weighted rates. Let w denote each group's application share within
a stratum and r its denial rate. The symmetric Kitagawa identity gives

    raw = sum((w_A + w_B)/2 * (r_A - r_B))
        + sum((r_A + r_B)/2 * (w_A - w_B))

The first term is a contrast standardized to the arithmetic average of
the two groups' stratum distributions; the second is the composition
component. Neither is causal. Use each comparison's own symmetric weights,
not the pooled count distribution dominated by site-built mortgages.
Compare chattel separately to manufactured-home mortgages and site-built
mortgages. Decompose once by size (under $150,000 vs at least $150,000),
and separately by agency (conventional, FHA, VA, USDA RHS/FSA). These are
two **different** decompositions of the same raw gap; do not add their
components or interpret either as a fully adjusted result.

Government-backed chattel strata are very small, especially USDA (20
applications), and may select very different borrowers. Their common-weight
contrasts extrapolate a descriptive marginal rate onto a different mix;
report stratum counts and avoid inferring that the result would follow if
a borrower changed programs. Applications are not necessarily unique people,
and published marginals cannot identify interactions or credit score.
Do not use naive independent-binomial p-values for administrative counts
that may include repeated applications and clustering.

## Later-year benchmarks and market structure

Keep 2019 CFPB, 2021 GAO and 2022 Urban pricing estimates separate; the
plot uses unconnected points, not a harmonized time series. All use HMDA
but source-specific filters, releases and rounding may differ. In 2021 GAO
reports lower denial rates than Pew's completed-application analysis;
do not infer a year-to-year change by combining incompatible denominators.
Urban's table does not establish a comparable completed denominator.
Report differences in these source-specific estimates as a sensitivity
warning rather than choosing whichever makes the result larger.

The 2022 top-ten combined share yields a conservative lower bound on
HHI via Cauchy–Schwarz: with S the share in percent and k=10,
HHI >= S^2/k. Subtract 0.05 percentage points from the displayed one-decimal
share before squaring for rounding conservatism. This is a lower bound,
not the HHI itself or a comparison with the 2019 Clayton-specific partial
bound; grouping common owners can increase the HHI. No market definition
or causal market-power claim follows.

Compare the published 2022 portfolio and GSE/federal channel shares.
The 2019 conventional-not-sold category is not identically defined to
the 2022 portfolio channel; same-year reporting can miss later loan sales.
Refinancing plus cash-out shares are shares of **originations**, not
probabilities that an existing borrower refinances. Small balance, collateral,
funding and guarantees are competing explanations for pricing. No actual
cost of capital, PD, LGD or realized profit is measured here.

The original 2019–2025 loan-level pilot is still blocked. These results
advance the empirical article with aggregate evidence, but do not replace
individual-level risk adjustment or verify specific lender misconduct.
