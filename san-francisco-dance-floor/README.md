# San Francisco dance floors, 1977-2025: AIDS deaths, rents, Ellis Act evictions and the desert

Reproduction code for the data section of the essay *From Hi-NRG to the Desert: AIDS, Raves and Two Tech Booms on San Francisco's Dance Floors, 1977-2019*.

The essay tells the history of San Francisco dance culture as one arc: the gay disco and Hi-NRG clubs of the late 1970s and early 1980s (the Trocadero Transfer, the I-Beam, the EndUp, Sylvester, Patrick Cowley and Megatone Records), the AIDS years, the raves of the 1990s and their move to the beaches and the desert (Wicked's Full Moon parties, Toon Town, Burning Man), and the two technology booms, with the closures, evictions and the Ghost Ship fire that followed. Its thesis is that three forces acted together and overlapped in time: the epidemic took the people, the rave took the floor outdoors, and the booms took the rooms. Four pieces of evidence are computed here: AIDS deaths in San Francisco by year, rents in San Francisco and the U.S. in real terms, Ellis Act eviction notices, and the population of Burning Man, with a small table of venues and a dated record of events.

## Run

Set up the pinned resolver using the [shared research data instructions](../docs/shared-research-data.md). Internal research uses `python fetch.py` (offline/cache-only) or `python fetch.py --backend r2` (private mirror). Public reproduction explicitly selects the immutable registry backend, without cloud credentials or live provider requests.

```
pip install -r requirements.txt
python fetch.py --backend registry  # verifies pinned files into data/
python -m unittest discover -s tests -v
python analysis.py > output.txt  # well under a second
python figures.py                # publication_figures/fig1 and fig2
```

`output.txt` is the committed reference output, and every number in the article is in it. The workflow `.github/workflows/san-francisco-dance-floor.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. Four contracts pin nine files by URL, size and SHA-256 at fixed commits of the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)):

- [`../data_sources/sfdph-aids-cases-deaths-1980-2025-2026-12-04.json`](../data_sources/sfdph-aids-cases-deaths-1980-2025-2026-12-04.json): Table 10 of the San Francisco Department of Public Health preliminary HIV surveillance annual report for 2025, AIDS diagnoses, deaths and persons living with AIDS by year, 1980-2025, transcribed by hand (commit `d0b18df`).
- [`../data_sources/sf-rent-board-ellis-notices-1997-2026-2026-12-04.json`](../data_sources/sf-rent-board-ellis-notices-1997-2026-2026-12-04.json): Ellis Act eviction notices by Rent Board year, 1997-98 to 2025-26, from the Rent Board annual reports and a Budget and Legislative Analyst memo of 2013 (commit `d0b18df`).
- [`../data_sources/san-francisco-dance-floor-1966-2025-2026-12-04.json`](../data_sources/san-francisco-dance-floor-1966-2025-2026-12-04.json): four tables compiled by hand on 4 December 2026, twelve venues and parties with the coded cause of each closing, thirty-nine dated events, the population of Burning Man 1986-2025 and thirteen reported figures, every row with its source URL (commit `d0b18df`).
- [`../data_sources/san-francisco-dance-floor-bls-rent.json`](../data_sources/san-francisco-dance-floor-bls-rent.json): three files reused from the `bls-cpi-rent-us-metros` snapshot at the commit Medium-Blog already pins for it (`547c25d`), the CPI-U rent of primary residence for San Francisco-Oakland-Hayward (semiannual, from 1984) and for the U.S. city average, and the all-items CPI-U.

The original providers are the San Francisco Department of Public Health, the San Francisco Rent Board and the Board of Supervisors' Budget and Legislative Analyst, the U.S. Bureau of Labor Statistics (through FRED) and, for the compiled tables, the sources cited row by row: Wikipedia, Red Bull Music Academy, the San Francisco Bay Guardian archive, Mission Local, KQED, NBC News, Pollstar, Burning Man Journal, the Online Archive of California, Cornell University Library and San Francisco government pages, among others.

## Scripts

- `fetch.py`: resolves the pinned files through the shared cache and stops on any mismatch.
- `analysis.py`: prints `output.txt` in seven sections and writes `results/results.json` for the figures.
- `figures.py`: draws the two figures in `publication_figures/`.
- `tests/test_data.py`: checks on the files (the AIDS table against its printed totals and its own stock-and-flow identity, the eviction exhibit's totals and missing years, the venue codes and sources, the Burning Man series and the coverage of the price indexes).

## Choices that matter

- **AIDS deaths are deaths among residents diagnosed with AIDS.** The SFDPH table counts deaths from any cause among people who lived in San Francisco when they were diagnosed. It is not a count of dancers, and it misses people who moved to the city after diagnosis. The 2025 row is incomplete, and each annual vintage revises earlier years slightly.
- **The transcription is checked by the table's own arithmetic.** Every year satisfies living(t) = living(t-1) + diagnoses(t) - deaths(t), and the column sums equal the printed totals.
- **Rents are tenants' rents.** The CPI rent index for San Francisco-Oakland-Hayward covers what renting households pay across the metropolitan area, rent-controlled units included, not the commercial leases clubs sign. It is deflated by the U.S. all-items CPI-U, so the San Francisco line also carries the difference between local and national inflation.
- **Ellis Act notices count units, not people.** A building emptied under the Ellis Act files one notice per unit. Buyouts are not notices. Two Rent Board years (2017-18 and 2018-19) are missing, and 2013-14 is derived from news reports of the annual report.
- **The Burning Man series is an estimate before the late 1990s.** It is copied from the Wikipedia event table, and sources differ for 1986, 1988 and 1990.
- **The venue table is a selection.** It holds the places the essay names, so the counts of closing causes describe that list, not San Francisco nightlife.
- **Nothing here is causal.** The series show when each pressure rose and fell, not why the clubs and parties ended.

Contact: dfr@esmad.ipp.pt
