# Votes, seats and who drew the map: U.S. House elections, 1972–2026

Companion to the Medium article *Votes, Seats and Who Drew the Map: Partisan Bias in U.S. House Elections, 1972–2026*. It checks a widely shared post about the 2026 midterms ("Texas: 53% of the vote, 37% of the seats"), measures the votes-to-seats relationship in every House election since 1972, and estimates whether the party that controls redistricting causes the bias.

Every number in the article is written by `summarize.py` to [`output.txt`](output.txt).

## What is here

| Step | Script | Output (not committed) |
| --- | --- | --- |
| Download the pinned inputs | `fetch.py` | `data/raw/`, about 130 MB |
| District table, 1972–2024 | `build_returns.py` | `data/derived/house_districts_raw_1972_2024.csv` |
| State-by-election panel | `state_panel.py` | `data/derived/state_panel.csv`, imputed district table |
| Votes–seats curves, bias | `votes_seats.py` | `results/curves_by_year.csv`, `national_bias.csv`, `post_check_2026.csv`, `national_symmetry.csv` |
| Who drew the map: causal estimates | `causal.py` | `results/causal_summary.json`, event-study files |
| 2026: old maps at the 2026 swing | `counterfactual_2026.py` | `results/old_map_projection_2026.csv`, `counterfactual_2026.json` |
| Sensitivity | `sensitivity.py` | `results/sensitivity.json` |
| Every quoted number | `summarize.py` | `output.txt` (committed) |
| Figures | `figures.py` | `figures/` (committed) |

## Data

All inputs are recorded in the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)) and pinned, with URL, size and SHA-256, by five contracts in [`../data_sources/`](../data_sources). `fetch.py` downloads them and stops if any byte differs; every table is rebuilt from them at each run.

* **1976–2022:** MIT Election Data and Science Lab, *U.S. House 1976–2022* (CC0), via the TidyTuesday mirror of 7 November 2023 (registry `external/medsl-us-house-1976-2022`).
* **1972 and 1974:** ICPSR 6311 as distributed in the `JudgeIt` R package 1.5.1 (two-party Democratic share and turnout by district; registry `external/judgeit-house6311`).
* **2024:** MIT Election Data and Science Lab, 2024 precinct returns (`MEDSL/2024-elections-official`, 51 state files), aggregated to districts (registry `external/medsl-2024-precinct-returns`). Fixes for the precinct files are documented in `build_returns.py` (bookkeeping rows, TOTAL rows next to by-mode rows, Bergen County municipal totals, spelling variants, NJ-3 party labels, TX-18 flagged as special, two unopposed seats not on the ballot).
* **2026:** statewide House vote totals and seat counts for the 37 states with three or more seats, final count of 15 December 2026, and the national vote (registry dataset `us-house-2026-statewide-results`, transcribed from each state's Wikipedia page; Texas checked against the Secretary of State's county canvass, certification dates recorded for eight states). The unofficial count of 17 November used by the first draft is kept in the same dataset; `output.txt` lists what moved between the two. District-level 2026 returns were not available in machine-readable form; 2026 enters only through statewide totals.
* **Who drew each map:** registry dataset `us-house-map-drawers-1972-2026`, coded by hand for every plan in states with five or more seats, 1972–2026, plus Utah's 2026 plan. *R* or *D* means one party could enact the plan without the other (trifecta, or a legislature able to override or not subject to a veto); courts, commissions and split governments are neutral. Each code carries a confidence level; the 1970s and 1980s codes are the least certain, and every estimate is also reported without the low-confidence codes.

The rebuilt district table reproduces the official party division of the House at every election from 1972 to 2024 (checked in `tests/`), and is byte-identical to the table of the first version of this companion.

## Measures

* **Uniform-swing partisan bias** (district data, 1972–2024): shift every district in a state by the same amount until the statewide vote is 50/50; bias is the Democratic seat share at that point minus one half. Unopposed winners are given 75% of the two-party vote (70% and 80% in the sensitivity file).
* **Seat bonus against the cube law** (statewide totals, 1972–2026): the Democratic seat share minus the share a symmetric curve with responsiveness ρ gives at the state's vote; ρ is estimated from all states and years at 3.000.
* **Old-map projection** (2026): the 2024 district results moved by each state's 2024-to-2026 statewide swing.

## Reproduce

Python 3.12 or later with the versions in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python fetch.py
python build_returns.py
python state_panel.py
python votes_seats.py
python causal.py
python counterfactual_2026.py
python sensitivity.py
python summarize.py
python figures.py
python -m unittest discover -s tests -v
```

The workflow `.github/workflows/house-votes-seats-gerrymandering.yml` runs all of it from the pinned sources and fails if `output.txt` changes.

## Limits

The 2026 figures are final counts as published on 15 December 2026; the certification of 29 of the 37 states was not checked one by one, and Louisiana's votes are those of its 3 November open primary. The map-drawer codes are judgements, documented row by row. The uniform-swing measures assume that a statewide shift moves every district alike; the 2016–2018 and 2022–2024 projections in `output.txt` show how far that assumption missed in a wave year and in a normal one.
