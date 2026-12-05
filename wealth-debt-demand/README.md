# Wealth, consumption and debt in the euro area, with the United States as benchmark

Companion code for Part 4 of the series *Public Investment, Debt and the Rules*. It follows the chain of the author's thesis, wages, the concentration of wealth, consumption and the debt that fills the gap, through the euro area's national and distributional accounts, with the United States as the reference.

## Questions and methods

1. **Wages and consumption.** AMECO's adjusted wage share and private consumption as a share of GDP, euro area (its first 12 members, with West Germany before 1991, spliced in 1991) and United States, 1960-2025.
2. **Wealth.** Shares of household net wealth held by the top 10%, top 5% and bottom 50% from the ECB's Distributional Wealth Accounts, euro area (21) and 21 countries, 2009-Q1 to 2026-Q2. The US reference is the OECD Wealth Distribution Database (Survey of Consumer Finances, 2010-2022).
3. **Who consumes.** Eurostat's aggregate propensity to consume by income quintile (euro area, 2015 and 2020) and the OECD distributional household accounts: saving by income quintile and the propensity to consume a euro of wages and a euro of property income (`measures.propensities`).
4. **Who holds the claims.** Deposits, debt securities, equity, housing and loans by wealth group (`measures.group_shares`).
5. **Who borrowed the saving.** Net lending of households, corporations, government and the rest of the world (AMECO).
6. **Debt by sector.** Household, corporate and government debt in % of GDP (OECD financial dashboard; the euro area is the GDP-weighted aggregate of its 17 OECD members, `measures.weighted_ratio`).
7. **The limit.** `panelreg.fit` regresses real GDP growth over the next three years on the change in household, corporate and government debt over the previous three, with country fixed effects and errors clustered by country (Mian, Sufi and Verner, 2017); `panelreg.wild_cluster_p` gives a wild cluster bootstrap p-value, `panelreg.leave_one_out` the stability across countries.

## Data

No data are committed here. `fetch.py` resolves four pinned datasets of the registry [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data), each checked by size and SHA-256 against the contracts in `../data_sources/`:

* `ecb-distributional-wealth-accounts-2026-12-01`: ECB DWA, households by wealth group.
* `oecd-household-distribution-sector-debt-2026-12-01`: OECD financial dashboard, distributional household accounts by income quintile, wealth distribution database.
* `eurostat-income-consumption-wealth-2026-12-01`: Eurostat icw_sr_10 and icw_res_01.
* `ec-ameco-autumn-2026-2026-11-27`: AMECO autumn 2026 bulk file (contract `ec-ameco-autumn-2026-2026-11-27-canonical.json`).

## Files

* `panel.py`: reads the inputs.
* `measures.py`, `panelreg.py`: splicing, aggregation, group shares, propensities and the panel regression, tested on hand-built cases in `tests/`.
* `analysis.py`: prints every number of the article (`output.txt` is the reference) and writes `results/results.json`.
* `figures.py`: the six figures in `publication_figures/`.

## Reproduce

```bash
pip install -r requirements.txt
python fetch.py --backend r2  # verified shared cache / private registry mirror
python -m unittest discover -s tests
python analysis.py > output.txt   # about ten seconds; must match the committed file
python figures.py
```

Configure the shared platform interpreter and private mirror using the
[shared research data guide](../docs/shared-research-data.md). The default
`python fetch.py` is offline/cache-only. Public reproduction uses the
explicit `python fetch.py --backend registry` option with the pinned platform
checkout documented in that guide.

The workflow `.github/workflows/wealth-debt-demand.yml` runs the same steps on every change and fails if `output.txt` differs.

## Main results

* The adjusted wage share fell from 72.4% (1975) to 61.2% (2007) in the euro area and recovered to 63.5% in 2025; in the United States it fell from 66.2% (1975) to 58.0% in 2025, the lowest since 1960. Private consumption fell from 56.1% to 52.8% of GDP in the euro area (1991-2025) and rose from 61.1% to 67.6% in the United States (1960-2025).
* The top 10% held 54.5% of euro area household net wealth in 2009-Q1, 57.9% in 2015-Q1 and 57.8% in 2026-Q2; they took 61.7% of the increase in net wealth since 2009. The share rose in 9 of the 20 euro area countries and fell in 11.
* The richest income fifth consumes 58% of its disposable income (2020) against 131% for the poorest; in Belgium, Ireland, the Netherlands and Slovenia the top fifth accounts for all net household saving (99% to 130%), in France for 74% (2016). A euro of property income is consumed about 9 cents less than a euro of wages.
* The top 10% hold 79% of household debt securities and 86% of equity and fund shares; the bottom 90% owe 71.5% of household liabilities.
* From 2009 to 2025, euro area households and corporations lent EUR 10.4 tn net; governments borrowed EUR 6.6 tn and the rest of the world EUR 5.0 tn. In the United States households were net borrowers in 7 of the 14 years 1995-2008.
* A rise of 10 points of GDP in household debt over three years goes with real GDP growth 2.3 points lower over the next three (coefficient -0.227, clustered s.e. 0.064, wild cluster bootstrap p = 0.045); corporate and government debt show no such relation.

Diogo Ribeiro, ESMAD, Politécnico do Porto (dfr@esmad.ipp.pt).
