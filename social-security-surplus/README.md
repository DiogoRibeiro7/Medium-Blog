# The Social Security surplus behind Portugal's headline surplus

Companion code for Part 3 of the series *Public Investment, Debt and the Rules*. It splits the general government balance of the 27 EU member states into its subsectors (central, state and local government, social security funds) for 1995-2025 and asks how much of each headline surplus is produced by the social security funds, with Portugal as the case in detail.

## Questions and methods

1. **Who produces the headline balance.** `regimes.classify` puts every country-year in one of four regimes from the general government balance *b* and the social security balance *s* (both in % of GDP): a surplus with the rest of government also in surplus (*b* >= 0, *b* - *s* >= 0), a surplus only because of social security (*b* >= 0, *b* - *s* < 0), a deficit made smaller by social security (*b* < 0, *s* > 0), and a deficit with social security not in surplus.
2. **Where a social security surplus comes from.** `decompose.components` splits the balance of the social security funds into contributions, transfers received from the rest of government, property income, other revenue, benefits, transfers paid and other expenditure. The pieces reproduce the published balance in every year; `decompose.change` splits the change between two years.
3. **The flows between the State and Social Security.** Current transfers, capital transfers and property income paid by central government to the social security funds, and the old-age benefits paid by central government itself (the closed civil service scheme).
4. **What drove the surplus.** Contributions against the economy's wage bill and GDP, benefits and transfers, 2015-2025.
5. **How long it lasts.** `scenario.path` carries the 2025 balance forward with stated growth rates for contributions, benefits and transfers. Arithmetic, not a forecast.

## Data

No data are committed here. `fetch.py` downloads one pinned dataset of the registry [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data), checked by size and SHA-256 against `../data_sources/eurostat-government-subsector-accounts-2026-12-01.json`: four exact Eurostat responses, gov_10a_main (million euro and % of GDP, 25 items, 1995-2025), gov_10q_ggnfa (quarterly net lending, not seasonally adjusted) and nama_10_gdp (GDP and compensation of employees), releases of 21 October and 30 November 2026.

## Files

* `panel.py`: reads the JSON-stat responses into tables.
* `regimes.py`, `decompose.py`, `scenario.py`: the classification, the decomposition and the scenario arithmetic, each tested on hand-built cases in `tests/`.
* `analysis.py`: prints every number of the article (`output.txt` is the reference) and writes `results/results.json`.
* `figures.py`: the five figures in `publication_figures/`.

## Reproduce

```bash
pip install -r requirements.txt
python fetch.py
python -m unittest discover -s tests
python analysis.py > output.txt   # a few seconds; must match the committed file
python figures.py
```

The workflow `.github/workflows/social-security-surplus.yml` runs the same steps on every change and fails if `output.txt` differs.

## Main results

* Portugal recorded a general government surplus or balance in 2019, 2023, 2024 and 2025 (+0.1, +1.1, +0.7 and +0.7% of GDP). Without the social security funds the balance was negative in each of them (-1.3, -1.0, -1.4 and -1.6%) and in all 31 years since 1995. Central government was in deficit in all 31 years.
* In euros, 2023-2025: general government EUR 7.2 bn in surplus, social security EUR 18.9 bn, the rest of government EUR -11.7 bn.
* Across the EU27, 46 of 173 country-years with a surplus or balance (27%) had it only because of social security. Portugal is the only member state in which every surplus year since 1995 was of that kind (4 of 4), and in 2025 the only one.
* The social security surplus of 2.3% of GDP in 2025 is the highest in the Portuguese series and the second in the EU after Cyprus (3.5%).
* From 2015 to 2025 the social security balance rose by EUR 6.0 bn: contributions +EUR 16.3 bn, benefits +EUR 12.9 bn, transfers from the rest of government +EUR 3.7 bn. Contributions grew 115%, the economy's wage bill 89%, benefits 65%; contributions rose from 18.0% to 20.5% of the wage bill.
* Central government transferred EUR 12.8 bn to social security in 2025 and paid EUR 11.1 bn of old-age benefits itself.
* With benefits growing at their 2015-2025 pace (5.1% a year), contributions need to grow about 4.0% a year to keep the 2025 surplus constant in euros. At 3% the surplus falls below what keeps the headline at zero in 2031 and below zero in 2037.

Diogo Ribeiro, ESMAD, Politécnico do Porto (dfr@esmad.ipp.pt).
