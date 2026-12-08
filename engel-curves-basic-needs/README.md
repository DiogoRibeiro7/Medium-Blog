# Engel curves for basic needs in the EU: food, housing and the poorest fifth's budget, 1988–2020

Companion code for a Medium article arguing that the cost-of-living debate, framed around a basket of food, is biased against the needs that grew. The article measures first (how the budgets of Europe's poorest households moved between food and housing, and what a price index and a poverty rate do and do not see of that move) and then states, as a conjecture, why policy keeps answering the food basket. A later section sets wages against the prices of food, rent, energy and houses since 2000, without a thesis.

## What it finds

All numbers are from `output.txt`. Shares are on a cash basis: the rent owner-occupiers are imputed to pay themselves (COICOP CP042) is taken out of the budget. "Housing" is the housing division without imputed rent: actual rent, repairs, water and other services, and household energy.

- **Engel curves, 1999–2020** (Working–Leser, 537 country-fifth-wave cells, 27 member states, country levels, errors clustered by country; real spending is cash consumption per adult equivalent in PPS at 2020 EU prices).
  - A doubling of real spending lowers the food share by 8.3 points and the cash housing share by 9.1 points.
  - At the same real spending, the 2020 budget holds 1.6 points less food and 5.0 points more housing than the 1999 budget (rent +3.2, energy +0.8, communications +0.65, transport −0.8).
  - The shifts hold without the 1999 wave (2005 to 2020: food −1.0, housing +4.1), in a balanced panel of 18 countries (−1.0, +4.5), with a quadratic term (−1.2, +4.5), without country levels (−1.3, +3.5) and leaving out any one country (food −1.9 to −1.3, housing +4.4 to +5.3).
- **The poorest fifth in every wave (27 countries, first wave 1988 to 2010, last 2015 or 2020).**
  - The food share fell in 25 countries and the cash housing share rose in 24. Housing took more of the budget than food in 7 countries in their first wave and in 15 in their last.
  - The food multiplier (cash budget ÷ food spending, the quantity the 1963 U.S. poverty line fixed at 3) rose in 25 of 27: median 3.29 in the first wave, 4.03 in the last. Portugal 2.02 (1988) to 4.54 (2015), Spain 2.59 to 4.03, Ireland 3.33 (1994) to 6.24, the Netherlands 5.46 to 8.13.
  - A food-times-multiplier line fixed at the first wave would cover a median 80.4% of the poorest fifth's cash budget in the last wave (44.6% to 118.3%).
- **Along the curve or a shift of the curve (poorest fifth, 2005 or first later wave to the last, 26 countries).** Median change: food −3.3 points, housing +7.3. Higher real spending predicts −0.9 for housing; the common shift is +4.1 and the country-specific rest +4.4. Where food fell, higher real spending explains a median 50% of the fall.
- **Rent is quantity more than price.** From the first wave since 1999 to the last, the poorest fifth's rent share grew faster than the relative price of rent in the HICP in 26 of 27 countries: median share ratio 1.74 against a median relative-price ratio 1.04. Energy shares moved with energy prices (both medians 1.13). Hungary, where the relative price of household energy fell to 0.72 of its 2010 level, is where the poorest fifth's housing share fell most (energy 21.8% to 13.5% of the budget). It also fell, by about a point, in Czechia and Poland.
- **The price index's weights.** In 25 of 26 countries the poorest fifth's cash rent share is larger than the HICP weight of rent (median ratio 2.94); EU27 2025 weights: food 16.5%, actual rent 5.3%, energy 5.7%. Imputed rent is outside the HICP.
- **EU-SILC 2025.**
  - Poverty rate before housing costs and after (both against the standard threshold): EU27 16.3% and 29.4%. Rank correlation across member states 0.42; six countries move 10 or more places. Denmark goes from 3rd lowest to 26th, Czechia from 1st to 12th, Croatia from 21st to 6th. Across member states the gap ranks with the share of people below the line who rent at market price (rank correlation 0.58): 68.3% in Denmark, 1.5% in Croatia.
  - People below the poverty line spend 36.3% of disposable income on housing (EU27; others 15.5%), down from 41.7% in 2015; 29.0% are overburdened (above 40%).
  - Below the line, the share that cannot afford a meal with meat, fish or a vegetarian equivalent every second day (20.3%) is close to the share that cannot keep the home warm (19.6%) and in arrears on utility bills (16.8%). Warmth exceeds the meal item in 11 of 27 countries, and at least one housing item exceeds it in 14 of 27. In Portugal: 5.5% against 30.6%.
- **Wages against the prices of needs** (change in what a wage buys of each good, (wage growth) / (price growth) − 1, median across member states with both ends).
  - Net wage of a single worker at 67% of the average wage, 2000–2023: all items +30.2% (up in 20 of 22), food +14.8% (16 of 22), actual rent in the HICP +27.1% (18 of 21), household energy −17.5% (4 of 21). At the average wage: +25.2%, +15.0%, +22.0%, −18.7%.
  - Without Estonia, Latvia and Lithuania, whose figures before 2005 are national estimates rather than the OECD's: all items +17.9% (17 of 19), food +6.8% (13 of 19), rent +22.0%, energy −20.7%.
  - The same low net wage, 2010–2023: all items +9.7% (22 of 25), food −4.5% (10 of 25), rent +14.3% (18 of 25), energy −4.6% (9 of 25), house prices −5.8% (8 of 24).
  - By period: 2000–2008 food +19.4%, 2008–2019 food +9.0%, 2019–2023 food −7.1% (up in 5 of 27) and energy −12.9%, while rent was +9.0% (up in 24 of 27).
  - The rent index and house prices disagree: house prices rose faster than the HICP rent index in 17 of 24 member states, and the low wage bought more rent but fewer houses in 10 of 24.
  - Gross minimum wage, 2010–2025: all items +46.9% (19 of 20), food +38.4%, rent +40.0%, energy +23.8%, house prices +4.7% (12 of 19).
  - Portugal, low net wage 2010–2023: all items −2.5%, food −11.8%, rent −6.6%, energy −14.9%, house prices −35.0%. Minimum wage 2010–2025: all items +36.8%, house prices −25.5%.

## Data

Nothing is stored here. Three contracts in [`../data_sources`](../data_sources) pin each file by URL, size and SHA-256 to records in the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)):

- `eurostat-engel-basic-needs-2026-12-06.json`: seventeen Eurostat API responses retrieved on 6 December 2026: `hbs_str_t223` (budget structure by income fifth and COICOP, every wave 1988–2020), `hbs_exp_t133` (consumption per adult equivalent in PPS by fifth), `prc_hicp_aind` and `prc_hicp_inw` (HICP indices and weights for food, rent and energy), and EU-SILC `ilc_li02`, `ilc_li45`, `ilc_mded01`, `ilc_lvho07a`, `ilc_lvho02`, `ilc_mdes01`, `ilc_mdes03`, `ilc_mdes04`, `ilc_mdes06`, `ilc_mdes07`, `ilc_mddu06a`, `ilc_mddu07a`, `ilc_mdes10a`. The registry's earlier snapshot of `hbs_str_t223` (`eurostat-food-vat-incidence`) covers only 2010, 2015 and 2020 and no split of housing, so it could not be reused.
- `ec-ameco-autumn-2026-2026-11-27-canonical.json`: the AMECO autumn 2026 file, for the EU27 price deflator of private consumption (`EU27.3.1.0.0.PCPH`), which puts the surveys' PPS on the 2020 price level. It starts in 1995, so real spending (and every Engel curve) starts with the 1999 wave; budget shares go back to 1988.
- `eurostat-wages-house-prices-2026-12-07.json`: three Eurostat API responses retrieved on 7 December 2026: `earn_nt_net` (annual net earnings of a single worker without children at 50%, 67% and 100% of the average wage, national currency), `earn_mw_cur` (monthly gross minimum wages, January and July) and `prc_hpi_a` (house price index, all dwellings).

## Reproduce

Set up the pinned resolver using the [shared research data instructions](../docs/shared-research-data.md). Internal research uses `python fetch.py` (offline/cache-only) or `python fetch.py --backend r2` (private mirror). Public reproduction explicitly selects the immutable registry backend, without cloud credentials or live provider requests.

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v   # the methods on constructed data with known answers
python fetch.py --backend registry        # verified pinned files in original data paths
python engel_numbers.py > output.txt      # every number in the article; writes results/
python figures.py                         # publication_figures/fig1 ... fig9
```

The workflow `.github/workflows/engel-curves-basic-needs.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Method notes

- **Cells.** One cell is one income fifth of one member state in one survey wave. Cyprus, France and Malta are left out of 2020, where Eurostat repriced their 2015 surveys; Italy has no fifths after 2005; Portugal's 2020 wave has no imputed rent and so no cash basis.
- **Engel curve.** *w* = *a*(*t*) + *g*(*c*) + *b* · ln *x*, with *w* the cash budget share, *x* cash consumption per adult equivalent in PPS at 2020 prices, *a*(*t*) a shift for each wave (1999 = 0) and *g*(*c*) a level for each country. Least squares with CR1 standard errors clustered by country. The shift is the change in the share at the same real spending.
- **Decomposition.** For the poorest fifth of a country between two waves, the change in a share is *b* · Δln *x* (moving along the curve) plus Δ*a* (the shift) plus a rest. The three add up to the observed change by construction.
- **Multiplier.** Cash budget ÷ food spending of the poorest fifth, 1 / *w*. A line fixed at the first wave as food × multiplier covers *w*₁ / *w*₀ of the last wave's budget.
- **Quantity and price of rent.** The ratio of the poorest fifth's rent shares between two waves against the ratio of the HICP rent index to the all-items index over the same years. A share that grows faster than the relative price means more rent per unit of budget: more households renting, or rents the index does not record.
- **Poverty after housing costs.** Eurostat's `ilc_li45` compares income after housing costs with the standard threshold, computed before housing costs, so its level is high by construction. The article uses it for ranks and gaps, not as a level of poverty.
- **Wages against prices.** For a wage *W* and a price index *P*, the change in what the wage buys between years 0 and 1 is (*W*₁ / *W*₀) / (*P*₁ / *P*₀) − 1, in national currency on both sides. The "low wage" is Eurostat's hypothetical single worker at 67% of the average wage: it grows with the average wage and moves apart from it only through taxes and benefits, so it is not the bottom of the actual wage distribution. Net earnings break in 2024, when Eurostat moved the calculation from the OECD to the JRC (flag "b" for every country), so no growth is computed across 2023 and 2024. Before 2005 the figures for Estonia, Latvia, Lithuania, Malta and Cyprus, before 2008 for Bulgaria and Romania and before 2013 for Croatia are national estimates, not the OECD's, so 2000–2023 is also shown without the three Baltic states. The minimum wage is gross and has no break; its 2000 base covers only the 18 member states with data for both halves of 2000, ten of them in central and eastern Europe. Medians in the paths are taken each year across a fixed set of states, so a year's median can be a different country from the next year's.

## Files

- `fetch.py`: resolve and verify the pinned files through the shared cache.
- `jsonstat.py`: read a JSON-stat 2.0 response into a table.
- `engel_core.py`: cells, cash shares, real spending, least squares with clustered errors, the Engel fit, the decomposition, rank correlation, wages and prices.
- `engel_numbers.py`: every number, in order, and the tables in `results/`.
- `figures.py`: the nine figures.
- `tests/test_core.py`: 15 checks.

## Licence

Code: Apache-2.0. Data: Eurostat and the European Commission (AMECO), reused under the Commission's reuse policy (Decision 2011/833/EU), with acknowledgement of the source.
