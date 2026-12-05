# EU funds: the fiscal rules or the capacity to spend

Reproduction code for Part 6 of the series *Public Investment, Debt and the Rules*. It puts two explanations of slow EU fund spending against the same data: the fiscal rules (national co-financing and deficits limited by the rules) and the capacity of administrations to select, procure and pay. It uses cohesion payments for the 2007-2013, 2014-2020 and 2021-2027 programmes in all 27 member states, the Recovery and Resilience Facility (RRF) as recorded in government accounts, the World Bank's governance indicators and AMECO, with Italy, Spain, Portugal, Greece and Croatia in detail.

```bash
pip install -r requirements.txt
# Configure the pinned platform client and private mirror (see ../docs/research-inputs.md).
python fetch.py --backend r2  # resolves pinned inputs from the shared platform cache or R2
python analysis.py     # prints every number the article quotes; output.txt is the reference run (about a minute)
python figures.py      # draws publication_figures/fig1 ... fig7
python -m unittest discover -s tests
```

Use the [shared research input setup](../docs/research-inputs.md) before running
`fetch.py`. The default backend is offline; explicit `--backend r2` fills
missing objects from the private registry mirror. Public CI uses its separate
verified public-registry cache, never an upstream provider.

## Inputs

No data is committed here. `fetch.py` reads four contracts in `../data_sources/`, each pinned to a commit of the data registry [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data), and checks every file by size and SHA-256:

* `ec-cohesion-absorption-2026-12-01`: six responses from the Commission's [Cohesion Open Data Platform](https://cohesiondata.ec.europa.eu/), payments for the three programme periods and planned, selected and spent amounts for the last two.
* `eurostat-rrf-government-flows-2026-12-01`: Eurostat `gov_rrf_fa` (funds received) and `gov_rrf_use` (expenditure financed).
* `world-bank-wgi-2026-12-01`: Worldwide Governance Indicators, government effectiveness (estimate and standard error), regulatory quality, rule of law, control of corruption.
* `ec-ameco-autumn-2026-2026-11-27`: AMECO, for government debt, the budget balance and GDP in euros.

## Files

* `panel.py` reads the inputs, keys countries by the Eurostat two-letter code (Greece EL), builds the absorption curves, selection and spending shares, the RRF grant flows, and the rules-pressure measure.
* `measures.py` holds the pure functions: relative positions, the between-country share of variance, OLS with clustered errors, the wild cluster bootstrap, leave-one-country-out, OLS with HC3 errors, the Freedman-Lane permutation test, and the reliability of a noisy measure.
* `analysis.py` prints eight sections: the common slowdown, the southern five, persistence, capacity or fiscal space, selection and spending, the RRF, crowding, and the fiscal positions of the southern five.
* `figures.py` draws the seven figures from the same functions.
* `tests/test_methods.py` checks the functions on hand-built inputs.

## Method notes

* **Absorption.** Cumulative EU interim payments (reimbursed expenditure, advances excluded) as a share of the planned EU amount, for the ERDF, the Cohesion Fund and the ESF, plus the Youth Employment Initiative in 2014-2020 and the Just Transition Fund in 2021-2027. Cross-border programmes, rural development and fisheries are left out. The 2007-2013 plan is the initially planned amount, the later ones the plan in force in each year. A robustness line counts advances too.
* **Age.** Years since the first year of the period. Age 4 is the end of 2011, 2018 and 2025, the latest full year for 2021-2027. The 2026 rows are the year to date (1 December 2026) and are shown separately.
* **Position.** A country's absorption at age 4 minus the unweighted mean of the member states in that period, so the common slowdown is taken out.
* **Capacity or fiscal space.** Position regressed on government effectiveness (mean of the three years up to the first year of the period), debt (year before the period) and rules pressure (share of the first four years in which the rules applied and the previous deficit exceeded 3% of GDP, with 2020-2023 counted as suspended). Regressors standardised over the pooled sample, period effects, errors clustered by country, p-values from a wild cluster bootstrap with 9,999 Rademacher draws, and leave-one-country-out ranges. Robustness lines: country effects, the national co-financing share, advances included, the top-up countries of 2007-2013 left out, ages 3 and 5, and the other three WGI series.
* **RRF.** Grant expenditure (gov_rrf_use, total uses financed by grants) cumulated to 2025 as a share of the grant allocation, against government effectiveness (2019-2021), the allocation as a share of 2021 GDP and debt in 2020. HC3 errors and Freedman-Lane permutation p-values (20,000 draws).
* **Crowding.** Change in position at age 4 from 2014-2020 to 2021-2027 against the RRF grant allocation as a share of GDP.

## Limitations

The governance indicators are perception-based and noisy: in 2021 their reliability across the EU27 is 0.84, so the estimated effect of capacity is attenuated. The country-effects estimate uses only changes within countries across three periods and is imprecise. The RRF cannot separate administrative capacity from the strain of a large plan, because the two are correlated at -0.79 across member states. Payments to the seven countries under financial assistance were topped up by ten percentage points of co-financing in 2007-2013, which raises their payment rates (a robustness line leaves them out). National money spent to pre-finance or complete EU-funded projects, the second objection in the brief, is not measured.

Licence: code MIT. Data: Commission and Eurostat reuse policies, World Bank CC BY 4.0 (attribution).
