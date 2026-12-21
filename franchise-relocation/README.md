# Franchise relocation: US major leagues vs European football

Reproduction code for the article *Fifty-Five Moves to One: How Often Sports Teams Change City in the US and in Europe, and the Guardrails That Explain the Gap*.

The article compares how often a top-tier team relocates to another metropolitan area in the five North American major leagues and in European top-division football, and asks whether the US franchise model could come to Europe. Four pieces of evidence are computed here from an author-compiled panel: a relocation rate (events per 1,000 franchise-seasons); its timeline; a guardrail index of the structural features that block relocation; and a stylized model of when relocation would start to pay in Europe.

## Run

Set up the pinned resolver using the [shared research data instructions](../docs/shared-research-data.md). Internal research uses `python fetch.py` (offline/cache-only) or `python fetch.py --backend r2` (private mirror). Public reproduction explicitly selects the immutable registry backend, without cloud credentials or live provider requests.

```
pip install -r requirements.txt
python fetch.py --backend registry  # verifies pinned inputs into data/
python -m unittest discover -s tests -v
python analysis.py > output.txt  # about one second
python figures.py                # publication_figures/fig1 ... fig4
python print_figures.py          # figures/print/fig1 ... fig4, the book's print versions (PDF)
```

`output.txt` is the committed reference output; every number in the article is in it. The workflow `.github/workflows/franchise-relocation.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. The contract [`../data_sources/sports-franchise-relocation-1950-2025.json`](../data_sources/sports-franchise-relocation-1950-2025.json) pins three files by URL, size and SHA-256 at a fixed commit of the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data), dataset `sports-franchise-relocation-1950-2025`): the relocation list, the league-size segments and the guardrail scores. The registry record explains the inclusion rules and the classification.

## Scripts

- `panel.py`: loads the three files, sums franchise-seasons from the size segments, counts relocations, sums the guardrail index, and evaluates the stylized relocation surplus.
- `analysis.py`: prints `output.txt` in seven sections and writes `results/results.json` for the figures.
- `figures.py`: draws the four figures in `publication_figures/`.
- `print_figures.py`: draws the four figures again for the book in `figures/print/`, from the same results: 117 mm wide, without titles, with UltraPlot in the house style of [medium-research-lab](https://github.com/DiogoRibeiro7/medium-research-lab) (pinned in `requirements.txt`). The Medium PNGs are unchanged.
- `tests/test_panel.py`: unit tests (franchise-season accounting clips to the window and to a league's founding; the counts match the CSV; US leagues score 0 guardrails and European countries 5-6; the erosion model pays only with a closed league and no veto, and its threshold is the fan-equity share).

## Choices that matter

- **What counts as a relocation.** A top-tier franchise moving its home games to a different metropolitan area, 1950 on. Temporary moves (a stadium being rebuilt), mergers and phoenix refoundings are excluded. The Browns/Ravens split and the Coyotes/Utah deactivation are counted but flagged. The one European case, Wimbledon to Milton Keynes (2003), is in the panel but counted at the second-tier level, so the European top-flight rate is zero.
- **The exposure.** The rate is relocations divided by franchise-seasons, summed from team-count segments per league (`league_sizes.csv`). Pre-merger AFL, ABA and WHA teams are folded in. The denominator is approximate at segment ends; the rate is not sensitive to it.
- **The guardrail index** is the sum of six 0/1 features in `guardrails.csv` (promotion/relegation, no protected territory, open membership, local licensing, member or 50+1 ownership, identity bound to the town). The classification is the author's; a reader who scores a feature differently can re-run and see the index change.
- **The erosion model** is a transparent, stylized decision rule, not an estimate. A destination city funds a package worth a franchise premium to land a guaranteed top-tier team; under an open pyramid the package scales to the guaranteed-top-flight share *g*; moving severs a fan-equity loss; member or 50+1 ownership adds a veto. Relocation pays when *g* exceeds the fan-equity share. The parameters are illustrative and set in `analysis.py`.

Contact: dfr@esmad.ipp.pt
