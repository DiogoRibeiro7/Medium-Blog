# The owner of last resort: who controls Europe's football clubs, and how members lose them

Reproduction code for the article *The Owner of Last Resort: How Europe's Football Clubs Pass From Members to Funds*.

The article argues that European football does not go bankrupt as a system; its clubs do, one at a time, and the losses are absorbed by whoever is willing to recapitalise them. Each rescue moves control a step away from the members. Three pieces of evidence are computed here: a club-by-club panel of who controls the 114 first-division clubs of 2026/27 in the big five leagues and Liga Portugal, and since when; a simulation of what recurring losses do to a members' majority in a club company; and the equilibrium of a contest between clubs for a Champions League place.

## Run

Set up the pinned resolver using the [shared research data instructions](../docs/shared-research-data.md). Internal research uses `python fetch.py` (offline/cache-only) or `python fetch.py --backend r2` (private mirror). Public reproduction explicitly selects the immutable registry backend, without cloud credentials or live provider requests.

```
pip install -r requirements.txt
python fetch.py --backend registry  # verifies pinned inputs into data/
python -m unittest discover -s tests -v
python analysis.py > output.txt  # about two seconds
python figures.py                # publication_figures/fig1 ... fig3
```

`output.txt` is the committed reference output; every number in the article is in it. The workflow `.github/workflows/football-owner-of-last-resort.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. The contract [`../data_sources/european-football-club-control-2026-27.json`](../data_sources/european-football-club-control-2026-27.json) pins one file by URL, size and SHA-256 at a fixed commit of the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data), dataset `european-football-club-control-2026-27`). The panel was compiled by hand on 1 December 2026: one row per club with the controller, the kind of controller, nationality, the year and route of control, multi-club links and a source URL. 78 rows were checked against 2025-2026 sources; 36 rest on long-standing public record. The registry README explains the classification choices.

## Scripts

- `model.py`: the members'-majority model (recapitalisation by reduction and re-issue at par, members subscribing up to the cash they have) and the symmetric Tullock contest.
- `analysis.py`: prints `output.txt` in seven sections and writes `results/results.json` for the figures.
- `figures.py`: draws the three figures in `publication_figures/`.
- `tests/test_model.py`: unit tests (a full subscription keeps the members' share; the majority rule; the share never rises; the Tullock closed form is a best reply).

## Choices that matter

- **Who counts as a financial investor.** Vehicles pooling money from unrelated outside investors (Fenway Sports Group, BlueCo, Black Knight, Velocity, investor consortia) are counted with funds; a billionaire's or family's own holding (V Sports, Friedkin, INEOS, Quantum Pacific) is counted as private. Moving the line shifts a few clubs between two bars of Figure 1; it does not move the timing in Figure 2.
- **The recapitalisation rule.** When book equity falls below half the share capital, capital is reduced to the equity left and re-issued at par until equity is back at its starting level. The members subscribe up to EUR 5m; an investor takes the rest. `theta = 0` (act only when equity is negative) is reported as a check.
- **Calibration.** Benfica SAD's capital (EUR 115m), the club's share (66.98%) and its equity at 30 June 2025 (EUR 116.3m) set the starting point; a Champions League season is worth EUR 50m; the noise of player trading is EUR 35m a year (20 and 50 as checks). The result without Champions League money is the free parameter: the article reports a club that loses EUR 15m a year on average, one that breaks even and one that earns EUR 15m.
- **The contest.** n clubs, one prize, Tullock success function with decisiveness r. For r up to n/(n-1) the symmetric equilibrium spends r(n-1)/n of the prize; beyond, the whole prize.

Contact: dfr@esmad.ipp.pt
