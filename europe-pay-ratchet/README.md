# Asymmetric responses of pay to unemployment in twelve EU countries, 1970-2025

Reproduction code for the article *Asymmetric Responses of Pay to Unemployment in Twelve EU Countries, 1970–2025*.

The article tests a conjecture about European pay: when unemployment rises, pay loses ground to productivity; when unemployment falls, it does not win that ground back. Pay is real compensation per employee deflated by consumer prices, productivity is real GDP per person employed, and their difference (the pay-productivity gap) splits exactly into the adjusted wage share and a price wedge between the GDP deflator and the consumer deflator. The twelve countries are the EU members of 1995 without the United Kingdom, Ireland and Luxembourg.

## Run

Set up the pinned resolver using the [shared research data instructions](../docs/shared-research-data.md). Internal research uses `python fetch.py` (offline/cache-only) or `python fetch.py --backend r2` (private mirror). Public reproduction uses the immutable registry backend. The old `--accept-revision` flag is retired: immutable source mismatches are errors, and a new vintage requires a reviewed contract rather than accepting different bytes.

```
pip install -r requirements.txt
python fetch.py --backend registry  # verifies the two pinned inputs
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 python analysis.py > output.txt     # about 90 seconds
python figures.py                # publication_figures/fig1 ... fig5
```

`output.txt` is the committed reference output; every number in the article is in it. `analysis.py --quick` uses 99 bootstrap draws instead of 999, for development only. The workflow `.github/workflows/europe-pay-ratchet.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. Two contracts in [`../data_sources`](../data_sources) pin each file by URL, size and SHA-256, and point to records in the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)):

- `ec-ameco-autumn-2026-2026-11-27.json`: AMECO (European Commission), autumn 2026 release as re-issued on 27 November 2026. Series: `RWCDC` (real compensation per employee, private consumption deflator), `RVGDE` (real GDP per person employed), `ALCD0` (adjusted wage share), `ZUTN` (unemployment rate), `PVGD` and `PCPH` (GDP and private consumption deflators), 1960-2025, for the twelve countries and West Germany.
- `oecd-trade-union-density-eu12.json`: OECD trade union density (`DF_TUD`), the twelve countries, 1960-2025, retrieved 30 November 2026 and read from the stored snapshot `datasets/oecd-trade-union-density-eu12-2026-12-02`.

AMECO and the OECD file are read from snapshots stored in the data registry at fixed commits, so a new Commission or OECD release changes nothing here.

## Scripts

- `panel.py`: reads AMECO and the OECD file and builds the country-year panel; chains West German changes (to 1991) with German changes (from 1992); checks the identity gap = wage share + price wedge.
- `methods.py`: turning points of unemployment (zigzag with a one-point threshold), local projections with separate terms for rises and falls in unemployment and country fixed effects, a moving-block bootstrap over years, country resampling, and a distributed-lag test of symmetry with Newey-West errors.
- `analysis.py`: prints `output.txt` in nine sections and writes `results/results.json` for the figures.
- `figures.py`: draws the five figures in `publication_figures/`.
- `tests/test_methods.py`: unit tests on simulated data (the estimators recover known asymmetric and symmetric responses).

## Choices that matter

- **Gap.** 100 x ln(real pay) - 100 x ln(productivity), in log points. Pay is per employee, productivity per person employed (employees and self-employed); the adjusted wage share corrects for that by imputing the average employee's pay to the self-employed.
- **Europe.** The unweighted average of the twelve countries' yearly changes, cumulated from 1970; each country counts once, whatever its size.
- **Responses.** For each horizon h = 0 to 8, x(t+h) - x(t-1) is regressed on the rise max(du, 0) and the fall min(du, 0) of unemployment in year t, two lags of du and two lags of the change in x, with country fixed effects. Shock years 1973-2019 with outcomes up to 2019, so the pandemic years never enter. A rise and a fall are compared per point-year of extra unemployment, because rises fade within eight years while falls keep going.
- **Uncertainty.** Main intervals come from a moving-block bootstrap over years (blocks of six years, all countries resampled together), which keeps both the serial correlation and the common European cycle. Blocks of four and ten years and resampling countries instead are reported as checks.
- **Country estimates.** Each country's yearly change in the gap is regressed on the current and four lagged rises and falls (1975-2019); the sums give the change five years after a lasting one-point step up or down.

Contact: dfr@esmad.ipp.pt
