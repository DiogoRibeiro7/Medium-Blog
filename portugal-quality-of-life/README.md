# Portugal against 29 European countries, beyond GDP per head

Reproduction code for the article *Portugal Ranks Twenty-First in Europe on GDP per Head and First for Anyone Who Brings an Income: Seventeen Eurostat Measures and 200,000 Weightings*.

The article makes the case that Portugal, near the bottom of western Europe on GDP per head, comes first on the measures that matter most to someone whose income does not depend on the Portuguese labour market, and that people already behave as if they knew it. Four pieces of evidence are computed here from thirteen Eurostat datasets for the EU 27, Norway, Switzerland and Iceland: Portugal's rank on seventeen measures; what a fixed euro income buys there; how life satisfaction moved between 2013 and 2025; and which country comes first under every possible weighting of five or six measures, for someone living on a local income and for someone bringing an income from elsewhere.

## Run

Set up the pinned resolver using the [shared research data instructions](../docs/shared-research-data.md). Internal research uses `python fetch.py` (offline/cache-only) or `python fetch.py --backend r2` (private mirror). Public reproduction explicitly selects the immutable registry backend, without cloud credentials or live provider requests.

```
pip install -r requirements.txt
python fetch.py --backend registry  # verifies pinned inputs into data/
python -m unittest discover -s tests -v
python analysis.py > output.txt  # about ten seconds
python figures.py                # publication_figures/fig1 ... fig5
```

`output.txt` is the committed reference output; every number in the article is in it. The workflow `.github/workflows/portugal-quality-of-life.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. The contract [`../data_sources/eurostat-europe-quality-of-life-2026-12-01.json`](../data_sources/eurostat-europe-quality-of-life-2026-12-01.json) pins thirteen Eurostat API responses by URL, size and SHA-256 at a fixed commit of the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data), dataset `eurostat-europe-quality-of-life-2026-12-01`), retrieved on 1 December 2026. The registry record gives the exact query of each file.

## Scripts

- `indicators.py`: reads the JSON-stat files and builds one row per country (year choices below); signs and logs for scoring.
- `weights.py`: ranks countries under 200,000 weight vectors drawn uniformly from the simplex.
- `analysis.py`: prints `output.txt` in eleven sections and writes `results/results.json` for the figures.
- `figures.py`: draws the five figures in `publication_figures/`.
- `tests/test_companion.py`: unit tests (JSON-stat indexing, sign alignment, rank counting, a dominant country wins every weighting, a specialist wins exactly the share of the simplex the algebra predicts).

## Choices that matter

- **Years.** Prices, volumes, life expectancy and healthy life years: 2024. Income, life satisfaction and trust: latest EU-SILC year (2025; Switzerland 2024). Fine-particle deaths: 2023. Homicide: average of 2019-2024 (counts are small). Net migration: average of 2019-2024. Degree days: average of the last ten years, 2016-2025, so one mild or cold winter does not decide the climate.
- **Two frames.** *Living on a local income*: consumption per head in purchasing power, life expectancy, homicide, heating plus cooling degree days, fine-particle deaths and life satisfaction. *Bringing an income from elsewhere* (a pension, a remote salary, savings): the same, with the price level of household consumption in place of consumption per head and without life satisfaction, which mostly measures the residents' own situation. Both are reported; the article does not hide the first.
- **Scaling.** Indicators are standardised across the countries that have all of them (z-scores; logs first for prices, income, homicide and fine-particle deaths). Min-max scaling and percentile ranks are reported as checks, with nine other variants of the incomer frame.
- **Weights.** No weighting is privileged. Weights are drawn uniformly from the simplex; a country's share of first places is the share of all priorities under which it comes first. Equal weights are reported as one point of that space.

Contact: dfr@esmad.ipp.pt
