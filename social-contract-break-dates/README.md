# Dating the end of the postwar social contract: trend breaks in American, British and European data

Reproduction code for the article *Dating the End of the Postwar Social Contract: Trend Breaks in American, British and European Data, 1952–2019*.

The article tests a two-stage conjecture: the postwar social contract started to come apart around the 1964 Civil Rights Act and came apart much faster under Thatcher (from 1979) and Reagan (from 1981). With windows set around those dates (fixed after a first look at the data, not registered in advance), it predicts that (P1) American measures of political cohesion turn in 1964-1970; (P2) measures of the economic settlement do not turn then but do turn in 1977-1985, measured as the gap between the United States or Britain and continental and Nordic Europe; and (P3) after the turn, both countries drift away from a synthetic Europe by more than placebo treatments of the European countries themselves.

## Run

```
pip install -r requirements.txt
python fetch.py                  # downloads and checks the seven pinned input files into data/
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 python analysis.py > output.txt
python figures.py                # publication_figures/fig1 ... fig7
```

`output.txt` is the committed reference output; every number in the article is in it. `analysis.py --quick` uses 99 bootstrap draws instead of 999, for development only.

## Data

Nothing is stored here. Four contracts in [`../data_sources`](../data_sources) pin each file by URL, size and SHA-256, and point to records in the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)):

- `owid-datasets-inequality-and-trust.json`: WID pre-tax top 1% income shares, the 2018 World Wealth and Income Database fiscal-income shares (a check) and the GSS interpersonal-trust series, from the Our World in Data datasets repository at one commit.
- `ec-ameco-autumn-2026-2026-11-27.json`: AMECO (European Commission), autumn 2026 release as re-issued on 27 November 2026; adjusted wage share `ALCD0` and unemployment rate `ZUTN`, West Germany up to 1990. (The folder first pinned the 24 November re-issue, which the Commission no longer serves; the two series are identical in both.)
- `oecd-union-density-life-expectancy.json`: OECD trade union density (`DF_TUD`) and life expectancy at birth (`DF_LE`), retrieved 28 November 2026.
- `anes-time-series-cumulative-1948-2016.json`: the ANES cumulative file 1948-2016, as packaged in the `anesr` R package at one commit.

AMECO is read from a snapshot stored in the data registry at a fixed commit, so a new Commission release changes nothing here. The OECD serves only its current vintage. When it changes, `fetch.py` stops; `fetch.py --accept-revision` keeps the new file, and the numbers will then differ from `output.txt`.

## Scripts

- `core.py`: kinked trends with unknown kink dates (least squares over a grid, BIC for 0, 1 or 2 kinks), a sieve bootstrap with AR errors for the kink dates and for a no-kink p-value, and synthetic control with permutation (placebo) p-values.
- `panel.py`: builds the country-year panel (United States, United Kingdom and eleven continental and Nordic countries) and the ANES series.
- `analysis.py`: runs the three tests and prints `output.txt`; writes `results/results.json` for the figures.
- `figures.py`: draws the seven figures in `publication_figures/`.
- `tests/test_core.py`: unit tests on simulated data.

## Choices that matter

- Gaps are country minus the unweighted average of the European countries with a complete series over the window, after filling interior gaps of up to three years by linear interpolation; longer gaps stay missing (so the United Kingdom has no life-expectancy test).
- Windows: top 1% share 1960-2017, unemployment 1971-2019, the others 1960-2019. Kink dates are searched in the middle 70% of each window (15% trimmed at each end) for the economic series and the middle 90% for the ANES series, with at least six years between two kinks.
- The ANES intervals come from resampling respondents within each survey year (weight `VCF0009z`); the economic intervals from a sieve bootstrap that keeps the serial correlation of the residuals.
- With five to ten donor countries, the smallest attainable placebo p-value is 0.09 to 0.17. The placebo test can rank a divergence, not establish it.

Contact: dfr@esmad.ipp.pt
