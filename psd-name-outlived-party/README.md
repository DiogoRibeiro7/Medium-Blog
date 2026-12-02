# The PSD: the name and the position

Research companion for the Medium article *Portugal's PSD from 1974 to 2026: A Social Democratic Name on a Centre-Right Party* (manuscript in the private editorial repository `research-articles-medium`, `themes/economics-and-society/psd-name-outlived-party`).

The article is a history essay with three figures. The numbers come from two places:

1. **Expert placements of parties.** The Chapel Hill Expert Survey (CHES) Europe trend file, 1999–2024, CSV V2: 1,441 party-wave records, 28 countries, seven waves. `psd_positions.py` reports where the experts put the PSD and the other Portuguese parties on economic left–right, GAL-TAN and immigration, which CHES party family they file it in, how it compares with the main centre-right party of thirteen Western European countries in 2024, and how far the centre-right sits from the largest radical-right party on immigration in Portugal, Spain, Sweden, the Netherlands, Germany and Austria.
2. **Documented events.** `timeline.py` holds the dated facts drawn in the first figure (name, international family, partners in national government, and the legislative record with Chega since 2023), each with the public source it was checked against.

## Data

- **Source:** CHES Europe trend file 1999–2024, CSV V2, <https://www.chesdata.eu/ches-europe/>, file served from the CHES GitHub release <https://github.com/chesdata/chesdata.github.io/releases/download/ches-trend/1999-2024_CHES_dataset_meansV2.csv>.
- **Identity:** 634,466 bytes, SHA-256 `254384ab9f542bbaa62ec7e0dc36f2d0cc0471629c2c9587d0ecaed34914a033`, the same file and digest as the registry record [`ches-europe-trend-1999-2024`](https://github.com/DiogoRibeiro7/data/tree/main/external/ches-europe-trend-1999-2024) and the earlier consumer `llm-spending-centre`. No new acquisition: this study reuses that exact vintage.
- **Rights:** dataset-specific redistribution terms are unresolved, so the CSV is downloaded into the ignored `.cache/` folder, verified, and never committed or uploaded. Only aggregate numbers (`output.txt`) and the figures are committed.
- **Citation:** Rovny, J., Polk, J., Bakker, R., Hooghe, L., Jolly, S., Marks, G., Steenbergen, M. and Vachudova, M. A. (2025), "The 2024 Chapel Hill Expert Survey on political party positioning in Europe: Twenty-five years of party positional data", *Electoral Studies* 97, <https://doi.org/10.1016/j.electstud.2025.102981>; and Jolly, S. et al. (2022), "Chapel Hill Expert Survey trend file, 1999–2019", *Electoral Studies* 75.

## Measurement choices

- CHES scores are averages of expert placements on 0–10 scales. `lrecon`: 0 economic left, 10 economic right. `galtan`: 0 green-alternative-libertarian, 10 traditional-authoritarian-nationalist. `immigrate_policy`: 0 strongly opposes, 10 strongly favours a restrictive immigration policy; asked from 2006 on. The seven waves are not annual data. The 2024 wave was fielded between October and December 2024, before the Portuguese foreigners and nationality laws of 2025–26.
- **Main centre-right party** of each country is fixed by hand and held constant across waves: ÖVP, Venstre, CDU, ND, PP, LR, Fine Gael, Forza Italia, VVD, Conservatives, PSD, Kokoomus, Moderates. Belgium is left out because its party system is split by language.
- **Sensitivity of the comparison** (section 7 of `output.txt`): the hand-picked list is checked against (B) the largest-vote party per country among those CHES files as conservative, liberal or Christian democratic with an economic score right of the midpoint, and (C) every such party with at least 5% of the vote in the same thirteen countries.
- **Largest radical-right party** in a country-wave is computed: the party CHES codes in family 1 (radical right) with the largest reported vote. In Germany in 2014 that is the NPD, because CHES had not yet coded the AfD as radical right.
- Party family codes named in the text are CHES's own: 1 radical right, 2 conservative, 3 liberal, 4 Christian democratic, 5 socialist/social democratic.

## Reproduce

Python 3.13; the analysis uses the standard library, the figures use the pinned Matplotlib and NumPy.

```bash
cd psd-name-outlived-party
python -m pip install -r requirements.txt
ruff check . && ruff format --check .
python -m unittest discover -s tests -v
python psd_positions.py > reproduced-output.txt
diff -u output.txt reproduced-output.txt
python figures.py
```

`psd_positions.py` downloads the pinned file on first use, checks its SHA-256 and fails on any other bytes, an unknown wave, a duplicate party-wave or a missing column. It writes `.cache/results.json` for `figures.py`. The tests use synthetic CHES-shaped rows and need no network.

## Files

- `ches.py`: acquisition, verification and parsing of the pinned CHES file.
- `psd_positions.py`: the analysis; prints every number used in the article (`output.txt`).
- `timeline.py`: dated, sourced events for the first figure.
- `figures.py`: the three figures in `publication_figures/`.
- `tests/`: offline tests.

## Figures

- `fig1_psd_timeline.png`: the PPD/PSD 1974–2026 (name, international family, partners in national government), and the legislative record with and without Chega since 2023.
- `fig2_portugal_positions.png`: Portuguese parties on economic left–right (1999–2024) and immigration (2006–2024).
- `fig3_centre_right_radical_right.png`: main centre-right party against the largest radical-right party on immigration in six countries, 2006–2024.
