# House and techno: the cities, the machines and who earns now

Reproduction code for the data section of the essay *Who Built House and Techno, and Who Earns From Them Now*.

The essay argues that house and techno were built by Black and Latino DJs and producers, many of them gay, in clubs that served as institutions for communities the city had no other place for, in cities that were losing their industry, on machines the market had discarded; and that the industry which grew from their work pays and honours other people. Three pieces of evidence are computed here: how much of their population Detroit and Chicago had lost by the time the music was made; when the Roland TR-808, TB-303 and TR-909 went out of production relative to the records that made them famous, and what a TB-303 cost; and who earns and who is voted first now (Forbes' ten highest-paid DJs, 2012-2019, and the DJ Mag Top 100 number one, 1997-2026), checked against a reference list of nineteen founding-generation figures.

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

`output.txt` is the committed reference output; every number in the article is in it. The workflow `.github/workflows/house-techno-origins.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. The contract [`../data_sources/house-techno-origins-and-earnings-2026-12-01.json`](../data_sources/house-techno-origins-and-earnings-2026-12-01.json) pins six files by URL, size and SHA-256 at a fixed commit of the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data), dataset `house-techno-origins-and-earnings-2026-12-01`). The tables were compiled by hand on 1 December 2026 and every row carries its source URL. Forbes' lists are taken from press outlets that reproduced them; two published totals (2014 and 2016) check the transcription.

## Scripts

- `fetch.py`: downloads the pinned tables and stops on any mismatch.
- `analysis.py`: prints `output.txt` in four sections and writes `results/results.json` for the figures.
- `figures.py`: draws the three figures in `publication_figures/`.
- `tests/test_data.py`: checks on the tables (ten Forbes places per year, published totals, one DJ Mag number one per poll, no founder in either list, population peaks in 1950).

## Choices that matter

- **No race or ethnicity is coded.** The presence checks are exact name matches against `founding_figures.csv`, a list defined by role and scene from the sources cited. The essay's claims about who built the music rest on the historical sources, not on a coded variable.
- **Country of the act.** Nationality as usually given (Zedd German, born in Russia; Carl Cox British, born in Oldham to Barbadian parents). "Europe" is NLD, GBR, SWE, FRA, DEU, BEL; "North America" is USA and CAN.
- **Forbes is an estimate** of pre-tax earnings for twelve months to June, before fees. Only the top ten is used each year, because not every press reproduction gives more.
- **City limits, not metro areas.** Detroit's suburbs grew while the city emptied.

Contact: dfr@esmad.ipp.pt
