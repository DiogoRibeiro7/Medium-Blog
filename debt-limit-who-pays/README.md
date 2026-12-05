# Who pays when debt reaches its limit

Reproduction code for Part 5 of the series *Public Investment, Debt and the Rules*: five euro members that lost market access or needed a programme (Greece, Portugal, Ireland, Spain, Cyprus) against three countries with their own currency (Iceland, the United Kingdom, Sweden), 2008-2015, with a cross-section of 37 EU and OECD countries as the test.

```bash
pip install -r requirements.txt
python fetch.py --backend r2  # verified shared cache / private registry mirror
python analysis.py     # prints every number the article quotes; output.txt is the reference run
python figures.py      # draws publication_figures/fig1 ... fig8
python -m unittest discover -s tests
```

Configure the shared platform interpreter and private mirror using the
[shared research data guide](../docs/shared-research-data.md). The default
`python fetch.py` is offline/cache-only. Public reproduction uses the
explicit `python fetch.py --backend registry` option with the pinned platform
checkout documented in that guide.

## Inputs

No data is committed here. `fetch.py` reads two contracts in `../data_sources/`, each pinned to a commit of the data registry [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data), and checks every file by size and SHA-256:

* `eurostat-debt-adjustment-incidence-2026-12-01`: nine Eurostat JSON-stat responses, every reporting country. EU-SILC income by decile (`ilc_di01`), mean income (`ilc_di03`), Gini (`ilc_di12`), poverty anchored at 2008 (`ilc_li22b`), severe material deprivation (`ilc_mddd11`), EU-LFS unemployment by age and education (`lfsa_urgaed`) and by duration (`lfsa_ugad`), emigration by citizenship (`migr_emi1ctz`) and the HICP (`prc_hicp_aind`).
* `ec-ameco-autumn-2026-2026-11-27`: the AMECO bulk file of the European Commission (output, unemployment, pay, employees, prices, exchange rates, current account, government debt, balance, interest, stock-flow adjustment, real interest rates).

## Files

* `panel.py` reads the inputs into tables, maps Eurostat codes (EL, UK) to AMECO codes (GRC, GBR), and holds the country groups.
* `measures.py` holds the pure functions: changes, the split of the real wage bill into pay per employee and employees, the debt arithmetic, OLS with HC3 errors, the permutation test and leave-one-out.
* `analysis.py` prints ten sections: size of the shock, pay in euros, price or quantity, the cross-section, who lost jobs, income by decile, poverty and deprivation, emigration, debt arithmetic, real interest rates.
* `figures.py` draws the eight figures from the same functions.
* `tests/test_methods.py` checks the functions on hand-built inputs.

## Method notes

* **Groups.** "No currency of its own" in the cross-section means the euro (members by 2009), the currency boards of Bulgaria, Estonia and Lithuania, and Latvia's peg. Denmark and Croatia are counted as own currency, and a robustness line moves them.
* **Price or quantity.** The real wage bill is real compensation per employee (AMECO, deflated by the private consumption deflator) times the number of employees. In log points the two parts add up exactly. A rise in average pay while employment falls (Ireland) partly reflects who lost their jobs, since lower-paid jobs went first.
* **Income by decile.** Decile mean = decile share x 10 x mean equivalised income. EU-SILC asks about the previous calendar year, so each survey is deflated by the HICP of the year before. Euro members in euros (Cyprus reported pounds before 2008), Iceland, the UK and Sweden in national currency. The low point is the survey year with the lowest real mean, 2009-2016, without crossing a break in series (the UK stops at 2011). Shares are published to one decimal, so a decile change carries a rounding error of about 2%.
* **Debt arithmetic.** d_t - d_{t-1} = primary deficit + interest - real growth term - inflation term + stock-flow adjustment, with interest as AMECO reports it (% of GDP) and the stock-flow adjustment as the residual. The window is 2007-2014, because Irish GDP jumped 25% in 2015 for reasons unrelated to the debt. Iceland records the indexation of CPI-linked debt as interest, and its general government includes the state loan funds.
* **Cross-section.** One observation per country: the rise in unemployment (peak 2008-2015 minus 2007) on the lowest current-account balance of 2006-2008 and the peg indicator. HC3 standard errors, a permutation p-value from 20,000 reshuffles of the peg labels, leave-one-out, and six robustness checks.

## Limitations

The eight-country comparison describes, it does not identify a cause: the euro programme countries entered the crisis with different banks, debts and housing booms. The cross-section holds the size of the external deficit fixed, but not everything else. The UK SILC series breaks in 2012, Cyprus emigration figures before 2012 are not comparable, and Iceland's general government includes the state housing and student loan funds, whose indexed borrowing raises both its debt and its interest bill.

Licence: code MIT. Data: Eurostat and European Commission reuse policies (attribution).
