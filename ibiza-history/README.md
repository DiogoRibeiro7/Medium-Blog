# Ibiza from 1900 to 2025: population, beds, flights and club tickets

Reproduction code for the data section of the essay *Ibiza from 1960 to 2025, Measured in Beds, Flights and Club Tickets*.

The essay tells the history of Ibiza from the hippie years of the 1960s through the Balearic beat, the superclubs, the closing of Space in 2016 and the hyperclub of 2025. Seven pieces of evidence are computed here: the island's population, 1900-2025, implied from Ibiza town's share before 1978 and from official counts after it; tourist lodgings and beds in Ibiza and Formentera, 1960-2000; who held the hotel beds, with the share of Fiesta (the Matutes group) and of the five largest firms checked against the source's own Herfindahl index; airport passengers, 2000-2025, and by month in 2025; tourists, spending and human pressure in 2023-2024; club ticket revenue, 2019-2025, in current euros and in 2025 euros, against events per venue; and a dated timeline of venues, owners and public measures.

## Run

Set up the pinned resolver using the [shared research data instructions](../docs/shared-research-data.md). Internal research uses `python fetch.py` (offline/cache-only) or `python fetch.py --backend r2` (private mirror). Public reproduction explicitly selects the immutable registry backend, without cloud credentials or live provider requests.

```
pip install -r requirements.txt
python fetch.py --backend registry  # verifies pinned files into data/
python -m unittest discover -s tests -v
python analysis.py > output.txt  # well under a second
python figures.py                # publication_figures/fig1 ... fig5
```

`output.txt` is the committed reference output, and every number in the article is in it. The workflow `.github/workflows/ibiza-history.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. Two contracts pin eleven files by URL, size and SHA-256 at fixed commits of the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)):

- [`../data_sources/ibiza-tourism-clubs-history-2026-12-02.json`](../data_sources/ibiza-tourism-clubs-history-2026-12-02.json): ten tables compiled by hand on 2 December 2026 (dataset `ibiza-tourism-clubs-history-2026-12-02`, commit `745bf0b`), every row with its source URL.
- [`../data_sources/ibiza-tourism-clubs-history-2026-12-02-spain-hicp.json`](../data_sources/ibiza-tourism-clubs-history-2026-12-02-spain-hicp.json): Eurostat's annual HICP (`prc_hicp_aind`), reused from the `eurostat-services-relative-prices` snapshot at registry commit `61f6309` instead of being downloaded again. Only Spain's all-items index is read.

The original providers are the INE and the island press for population, Joan Vilà Valentí and Rosa Vallès (1979) for Ibiza town's share of the island, Joan Carles Cirer Costa (2010, *Cuadernos de Turismo* 26) for lodgings and hotel concentration, Aena for airport traffic, AETIB, IBESTAT and IbizaPreservation for tourism and human pressure, the IMS Business Reports by MIDiA Research for club ticketing, and Eurostat for prices.

## Scripts

- `fetch.py`: resolves the pinned files through the shared cache and stops on any mismatch.
- `analysis.py`: prints `output.txt` in seven sections and writes `results/results.json` for the figures.
- `figures.py`: draws the five figures in `publication_figures/`.
- `tests/test_data.py`: checks on the tables (the implied 1978 population matches the source's own estimate, lodging types add up to the printed totals and the implied beds reproduce the printed averages, Fiesta is first in every year, the top-five shares are consistent with the hotel Herfindahl index and not with the all-lodgings one, the 2025 monthly airport figures add up to Aena's printed cumulative totals, the IMS growth rates match the reports, spending per tourist matches AETIB).

## Choices that matter

- **Population counts change kind.** Before 1978 the island's population is implied as Ibiza town divided by its printed share, first population present, then resident population from 1960. After 1978 the sources are censuses, the municipal register and INE's annual census. The output prints the kind with every figure and compares only long spans across kinds. For 1 January 2023 the register and INE differ by 1,375 people.
- **Beds are implied.** Cirer Costa prints lodgings and average beds per lodging, not beds, so beds are their product. The figures cover Ibiza and Formentera together. The apartment row is placed in 1970-2000 because that is the only placement under which the lodging types add up to the printed totals.
- **The concentration shares are of hotel beds.** The squared top-five shares exceed the all-lodgings Herfindahl index in every year, so they cannot be shares of all lodgings.
- **Club ticketing is tickets only.** VIP tables and drinks are excluded by IMS, so the clubs' share of visitor spending computed here is a lower bound. Events per venue are an average over a set of venues that changes. The 2022 ticket count and average price do not multiply to the revenue printed, and the output says so.
- **Constant euros use Spain's all-items HICP**, annual average, 2025 = base. No other series is deflated.
- **Nothing here is causal.** The airport series is not attributed to clubs, and the timeline is a documented list, not a census of venues.

Contact: dfr@esmad.ipp.pt
