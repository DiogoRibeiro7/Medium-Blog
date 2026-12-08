# A golden rule for public investment with a fixed baseline, EU27, 1995-2025

Reproduction code for Part 1 of the series *Public Investment, Debt and the Rules*.

The article compares four fiscal-rule designs on the same EU budgets: the 3% deficit ceiling, a golden rule on gross investment, a golden rule on net investment, and a rule that keeps the ceiling but moves it one for one with net investment above or below a fixed baseline. It measures what the 2010-2014 consolidations cut, how much of the improvement in balances came from investment, what each design would have allowed in 2014 and in 2025, the debt each converges to, and how much the perimeter (general government with or without social security funds) changes the verdict.

## Run

Set up the pinned resolver using the [shared research data instructions](../docs/shared-research-data.md). Internal research uses `python fetch.py` (offline/cache-only) or `python fetch.py --backend r2` (private mirror). Public reproduction explicitly selects the immutable registry backend, without cloud credentials or live provider requests.

```
pip install -r requirements.txt
python fetch.py --backend registry        # verified pinned files in original data paths
python -m unittest discover -s tests -v
python analysis.py > output.txt       # a few seconds
python figures.py                     # publication_figures/fig1 ... fig6
```

`output.txt` is the committed reference output; every number in the article is in it. The workflow `.github/workflows/golden-rule-fixed-baseline.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. Two contracts in [`../data_sources`](../data_sources) pin each file by URL, size and SHA-256; both point to canonical records in the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)), where the exact Eurostat responses are kept:

- `eurostat-government-spending-gdp-golden-rule-fixed-baseline.json`: dataset `eurostat-government-spending-gdp-2026-11-28` (gov_10a_main for general government in percent of GDP, release of 21 October 2026, with nominal and real GDP from nama_10_gdp), EU27, 1995-2025.
- `eurostat-government-capital-subsectors-2026-12-01.json`: consumption of fixed capital and capital transfers for general government, and net lending of central, state and local government and social security funds, same release, EU27, 1995-2025.

## Scripts

- `panel.py`: reads the JSON-stat files and builds the country-year panel; derives net investment (P51G - P51C), net capital transfers and nominal growth.
- `rules.py`: the four designs as the deficit each allows, the slack, what an investment cut buys under each, and the steady-state debt d(1 + g)/g.
- `analysis.py`: prints `output.txt` in eight sections and writes `results/results.json`.
- `figures.py`: draws the six figures in `publication_figures/`.
- `tests/test_rules.py`: unit tests for the designs (an investment cut buys slack only under the ceiling; moving investment between budgets frees nothing; reclassifying current spending as investment frees room under every golden design), the steady-state formula against a long simulation, and the JSON-stat reader.

## Choices that matter

- **Deficit.** Minus net lending (B9), including interest and capital transfers. Only investment is exempt in the golden-rule designs; bank recapitalisations and other capital transfers are not.
- **Consolidation.** Changes between 2010 and 2014 in euros (ratio times nominal GDP), as a share of 2010 GDP, so that a component that merely failed to grow with GDP is not counted as a cut. Revenue excludes capital transfers received; other primary spending is total expenditure minus investment, interest and capital transfers paid. The published percentages are rounded to 0.1, so the components add up to the change in the balance within 0.2 points.
- **Fixed baseline.** Average net investment over a window fixed before the rule applies: 2000-2007 for the 2014 replay, 2015-2019 for 2025 (2022-2024 as a check).
- **Perimeter.** Without social security funds means the general government balance minus the S1314 balance; subsector balances are not consolidated with each other, so it is an approximation.
- **Steady state.** Debt follows b(t) = b(t-1)/(1 + g) + d, so a constant deficit d converges to d(1 + g)/g; growth is each country's geometric mean nominal growth over 2015-2025.

Contact: dfr@esmad.ipp.pt
