# The wild cluster bootstrap with few treated countries: placebo reforms on fifty years of Penn World Table data

Companion code for a Medium article that tests five ways of getting a *p*-value from a two-way fixed-effects country panel: conventional standard errors, cluster-robust (CR1) standard errors with *t*(*G* − 1), the restricted and unrestricted wild cluster bootstrap (WCR, WCU) and randomization inference. The tests are run on fake reforms assigned to real growth data from Penn World Table 10.01, then on two real cases.

Thesis: **the number of treated countries, not the number of countries, decides which method can be trusted.** With one to three treated countries the cluster-robust test finds effects that do not exist, more countries make it worse, the two wild bootstraps fail in opposite directions and only randomization inference holds its size, at a large cost in power.

## What it finds

All numbers are from `output.txt`.

- **Conventional standard errors** call 20% to 30% of fake reforms significant at 5% in every design (serial correlation within countries).
- **CR1 with one treated country** rejects 43.5% of fake reforms among 10 countries, 61.6% among 21 and 84.2% among 84. It reaches the nominal rate at about six treated countries of 21 (6.1%) and about 25 of 84 (4.9%).
- **WCU** behaves like CR1 with one treated country (44.5%, 62.0%, 84.0%). **WCR** never rejects with one or two treated countries (0.0% in 4,000 draws among 21) and holds its size from about four to five treated countries.
- **Randomization inference** holds its size everywhere (3.6% to 5.9%) except one treated country among 10, where the smallest attainable *p*-value is 1/10 and it never rejects.
- **Spread against CR1.** With one treated country the placebo estimates vary 3.09, 4.58 and 9.45 times as much as the average CR1 standard error says (10, 21 and 84 countries). The treated country holds 0.900, 0.952 and 0.988 of the demeaned regressor's sum of squares.
- **Power.** A true effect of one point of growth a year among 21 countries is detected 0.0% (WCR) and 11.9% (RI) of the time with one treated country, 75.7% and 76.8% with ten. Half a point: 27.5% and 28.0% with ten.
- **Germany from 2005** (employment rate, 1991–2019, one treated country): *b* = 1.51, CR1 *p* = 0.0017, WCU 0.003, WCR 0.429, randomization 0.571 (exact over 21 placements). Given the same step, 16 of the 21 countries have CR1 *p* below 0.05, and Germany ranks twelfth by |*t*|.
- **Euro entry** (growth, 1970–2019, eleven treated): *b* = −0.55, conventional *p* = 0.020, CR1 0.136, WCR 0.125, WCU 0.118, randomization 0.153.

## Data

- **Source.** Penn World Table 10.01 (Feenstra, Inklaar and Timmer, Groningen Growth and Development Centre), CC BY 4.0, read from `pwt10.01.rda` of the CRAN package pwt10 10.01-0 at a pinned commit of the GitHub mirror of CRAN. Variables: `rgdpna`, `pop` and `emp`.
- **Contract.** `../data_sources/penn-world-table-10-01.json`, shared with `estado-novo-legacy`, pins the registry commit, the URL, the size and the SHA-256. `fetch.py` downloads the file into `data/` (not committed) and checks it.
- **Registry.** [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data) records the source as the external reference `penn-world-table-10-01`.

## Reproduce

```
python -m pip install -r requirements.txt
python fetch.py                             # pwt10.01.rda at the pinned commit, checked against the contract
python -m unittest discover -s tests -v     # the fast formulas against brute-force refits
python wcb_numbers.py > output.txt          # every number in the article; about three minutes
python figures.py                           # publication_figures/fig1 to fig3
```

Python 3.13. `wcb_numbers.py` also writes `results/summary.json`, which `figures.py` reads. All randomness (placebo draws, bootstrap weights and reassignments) comes from one generator seeded with 20261206, so a rerun with the pinned versions reproduces `output.txt`, and the workflow checks that it does.

## Files

- `wcb_core.py`: two-way demeaning, the CR1 and conventional standard errors, the restricted and unrestricted wild cluster bootstrap with Webb's six-point weights, and randomization inference (exact when there are at most 5,000 placements). The bootstrap and the reassignments use cluster-level cross-products, so a draw costs a few matrix products instead of a refit.
- `wcb_numbers.py`: the samples (21 OECD countries, 10 drawn from them, and the 84 countries with complete data for 1969–2019 and at least a million people in 1969), the placebo and power scenarios, leverage, and the euro and German cases.
- `figures.py`: Figure 1 placebo rejection rates (`fig1_placebo_rejections`), Figure 2 Germany with one treated country (`fig2_germany_one_treated`), Figure 3 spread against CR1 and power (`fig3_spread_and_power`).
- `fetch.py`: download and check of the data.
- `tests/test_core.py`: the demeaned estimate against a dummy-variable regression, Webb weight moments, the fast bootstrap and reassignment *t* statistics against refits, and the one-treated limits.

## Assumptions

- Growth is 100 times the log difference of `rgdpna` / `pop`. The employment rate is 100 times `emp` / `pop`, persons engaged per 100 people of the whole population.
- CR1 uses the factor *G* / (*G* − 1) × (*N* − 1) / (*N* − *K*) with *K* = *T* (the slope and the year effects, country effects nested in the clusters) and *t*(*G* − 1). The conventional test uses *N* − *G* − *T* degrees of freedom.
- Placebo adoption years are uniform on 1980–2010 and reforms are never reversed. Each placebo design uses 2,000 draws (1,000 among 84 countries) and 999 bootstrap samples. The real cases use 9,999.
- *p*-values are two-sided and symmetric. A draw rejects when *p* < 0.05.
- Neither real case is offered as a causal estimate. They show how the methods behave on one and on eleven treated countries.
