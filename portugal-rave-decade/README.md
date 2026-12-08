# Portugal's rave decade, 1993-2001: births, young adults and the dated record

Reproduction code for the data section of the essay *Portugal's Rave Decade, 1993-2001: Kaos Records, the Castle Raves and the Generation That Filled Them*.

The essay tells the history of electronic dance music in Portugal from Frágil and the Kremlin through Kaos Records, the Underground Sound of Lisbon, the castle raves and the headline "a new paradise called Portugal", to Touch Me at the top of the UK chart in 2001, and then the revival of 2016-2025 (the Paraíso label, its compilations and the film *Paraíso*). Its data section asks a narrower question: how large was the generation that was young during the rave decade, and how large are the generations that came after it. Six pieces of evidence are computed here: live births, 1960-2025, and the two birth cohorts compared in the essay, the population aged 20-29, 1960-2025, as a level and as a share, the age profile on 1 January 1995 and 1 January 2025 with the same birth years followed across thirty years, the dated timeline of the scene and its revival, the reported figures with the basis of each, and the pace of the Kaos Records catalogue numbers.

## Run

Set up the pinned resolver using the [shared research data instructions](../docs/shared-research-data.md). Internal research uses `python fetch.py` (offline/cache-only) or `python fetch.py --backend r2` (private mirror). Public reproduction explicitly selects the immutable registry backend, without cloud credentials or live provider requests.

```
pip install -r requirements.txt
python fetch.py --backend registry  # verifies pinned files into data/
python -m unittest discover -s tests -v
python analysis.py > output.txt  # well under a second
python figures.py                # publication_figures/fig1 ... fig4
```

`output.txt` is the committed reference output, and every number in the article is in it. The workflow `.github/workflows/portugal-rave-decade.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. Two contracts pin five files by URL, size and SHA-256 at a fixed commit of the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data), commit `d34e2bc`):

- [`../data_sources/eurostat-portugal-births-age-groups-2026-12-02.json`](../data_sources/eurostat-portugal-births-age-groups-2026-12-02.json): Eurostat's live births (`demo_gind`, indicator `LBIRTH`) and population on 1 January by five-year age group (`demo_pjangroup`, ages 15-64 and the total), Portugal, 1960-2025, retrieved on 2 December 2026.
- [`../data_sources/portugal-electronic-music-1990s-2026-12-02.json`](../data_sources/portugal-electronic-music-1990s-2026-12-02.json): three tables compiled by hand on 2 December 2026, a dated timeline (28 rows), reported figures (14 rows) and Kaos Records catalogue milestones (7 rows), every row with its source URL.

The original providers are Eurostat (from Statistics Portugal) for births and population, and for the music tables the press and listings cited row by row: Time Out Lisboa, Sábado, Observador, Diário de Notícias, DJ Mag, FACT, Bandcamp Daily, MusicBrainz, Deezer, Box Office Mojo, the artist biographies on Partyflock and Bandsintown, and the Portuguese Ombudsman's file on the Kremlin.

## Scripts

- `fetch.py`: resolves the pinned files through the shared cache and stops on any mismatch.
- `analysis.py`: prints `output.txt` in six sections and writes `results/results.json` for the figures.
- `figures.py`: draws the four figures in `publication_figures/`.
- `tests/test_data.py`: checks on the files (births for every year from 1960 to 2025 with the 1962 peak, the break-in-series flag only on 2022 and on every age group, the age bands below the total, each five-year band followed five years later within a few percent of its size between 1990 and 2016, the music tables' shapes, sources, dates and catalogue order).

## Choices that matter

- **The cohorts are defined by the decades, not by the music.** The rave cohort is everyone who was aged 20-29 at some point between 1993 (Rave On in Coimbra) and 2001 (Touch Me at UK number one), so born 1964-1981. The revival cohort is everyone aged 20-29 at some point between 2016 (the Paraíso label) and 2025 (the film), so born 1987-2005. Births are an indicator of cohort size, not a count of who went to raves.
- **The 2022 break is printed with every comparison that crosses it.** Eurostat flags 1 January 2022 for every age group (the 2021 census and a revision of migration). The output gives the 20-29 low before the break, the jump across it and the growth after it separately, and the figures draw the post-break years as dots.
- **The same birth years thirty years apart include migration.** The 1960-1974 cohort counted at 20-34 in 1995 and at 50-64 in 2025 changes by deaths, emigration, returns and the 2022 revision together. A second comparison, 1991 to 2021, stays before the break.
- **The music tables are a documented list.** The timeline is not a census of clubs or raves, so counts of rows by period describe the record that survives, not the activity. Sales and attendance figures come with their basis, and the artist-biography claims are not audited.
- **Catalogue numbers are positions, not counts.** The K-sequence pace is an upper bound on releases, and the year-coded numbers (K 93102, KCD9815) are excluded from it.
- **Nothing here is causal.** The demographic series are the background of the essay's conjecture that the size of the generation helped make the decade, not a test of it.

Contact: dfr@esmad.ipp.pt
