# Detroit and Berlin: techno's visitors, money and recognition

Reproduction code for the data section of the essay *Detroit Made Techno, Berlin Holds Its Heritage: Visitors, Tax Rulings and Recognition, 1988-2026*.

The essay argues that techno was made in Detroit, that Berlin built a culture, an economy and a national heritage listing on it after 1989, and that the recognition with money or legal force attached went to Berlin while Detroit received proclamations. Six pieces of evidence are computed here: Detroit's census population, 1950-2020; Love Parade attendance as listed, 1989-2010, against Detroit's population; guests in Berlin accommodation, 1996-2025; the headline figures of the Club Culture Berlin 2019 and Clubkultur Berlin 2026 studies, with the 2019 study's own arithmetic checked; the Movement festival's attendance and economic estimate set beside Berlin's figures; and a dated list of public acts in both places, coded by whether they changed a tax rate or committed public money.

## Run

```
pip install -r requirements.txt
# Configure the pinned platform client and private mirror (see ../docs/research-inputs.md).
python fetch.py --backend r2  # resolves pinned inputs from the shared platform cache or R2
python -m unittest discover -s tests -v
python analysis.py > output.txt  # well under a second
python figures.py                # publication_figures/fig1 ... fig3
```

Use the [shared research input setup](../docs/research-inputs.md) before running
`fetch.py`. The default backend is offline; explicit `--backend r2` fills
missing objects from the private registry mirror. Public CI uses its separate
verified public-registry cache, never an upstream provider.

`output.txt` is the committed reference output; every number in the article is in it. The workflow `.github/workflows/detroit-berlin-techno-heritage.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. Two contracts pin six files by URL, size and SHA-256 at fixed commits of the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)):

- [`../data_sources/detroit-berlin-techno-heritage-2026-12-02.json`](../data_sources/detroit-berlin-techno-heritage-2026-12-02.json): five tables compiled by hand on 2 December 2026 (dataset `detroit-berlin-techno-heritage-2026-12-02`, commit `2dc3af8`), every row with its source URL;
- [`../data_sources/house-techno-origins-and-earnings-2026-12-01-detroit-population.json`](../data_sources/house-techno-origins-and-earnings-2026-12-01-detroit-population.json): Detroit's census population, reused from the house-and-techno dataset at registry commit `7efa169` (after its source-URL corrections) instead of being compiled again.

## Scripts

- `fetch.py`: downloads the pinned tables and stops on any mismatch.
- `analysis.py`: prints `output.txt` in six sections and writes `results/results.json` for the figures.
- `figures.py`: draws the three figures in `publication_figures/`.
- `tests/test_data.py`: checks on the tables (the study's spending equals tourists x days x daily spend, its 23% share matches the Senate's 2017 guests, one Love Parade row per year with the 1999 record, money rows carry an amount, the counts quoted in the article).

## Choices that matter

- **Nothing is attributed to techno.** Berlin's visitor numbers grew for many reasons. The series is shown for scale, and the only figure about visitors who came for the clubs is the Club Culture Berlin study's own.
- **Currencies are not converted.** Where Berlin's club-tourist spending (EUR) is set against Movement's estimate (USD), one euro is counted as one dollar and the output says so. The euro was worth more than a dollar through 2025 and 2026 (ECB reference rates, 2025 average USD 1.13), so parity understates the gap at recent rates.
- **Different kinds of figure.** Love Parade numbers are mostly organisers' figures for a free event; Movement's USD 20 million is the organisers' estimate with no published method; the club study is a survey. The comparisons are of orders of magnitude.
- **The recognition list is a documented list, not a census.** `binding_or_monetary` is `yes` when a court ruling changed a tax rate or a public body committed money. The heritage listing, studies, proclamations, honours, exhibitions and the Bundestag's non-binding motion are `no`. The 2020 Berlin grants were open to all private cultural businesses. A Detroit act with money attached that is missing here would change the comparison.
- **City limits** for Detroit's population, as in the house-and-techno companion.

Contact: dfr@esmad.ipp.pt
