# New York dance clubs, 1987-2001: venues, murders and rents

Reproduction code for the data section of the essay *Licences, Leases and Parties: New York's Dance Clubs from the Paradise Garage to Twilo, 1987-2001*.

The essay tells the history of New York club culture from the closing of the Paradise Garage in 1987 to the closing of Twilo in 2001: the Sound Factory and Junior Vasquez, Shelter, the Limelight, Tunnel, Palladium and Club USA of Peter Gatien, the club kids, Body & Soul, and the city's campaign against the clubs under Mayor Giuliani. Its thesis is that three things ended the decade together: the city closed the dance floors through licences and raids, the land under them became too valuable, and the spectacle burned out while the underground survived as parties that moved from room to room. Four pieces of evidence are computed here: the lifetimes and closing causes of sixteen venues and parties, a dated record of licensing, policing and real estate events, New York City murders before and during the crackdown, and rents in the New York metropolitan area in real terms.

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

`output.txt` is the committed reference output, and every number in the article is in it. The workflow `.github/workflows/new-york-dance-clubs.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. Three contracts pin seven files by URL, size and SHA-256 at fixed commits of the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)):

- [`../data_sources/new-york-dance-clubs-1977-2018-2026-12-03.json`](../data_sources/new-york-dance-clubs-1977-2018-2026-12-03.json): three tables compiled by hand on 3 December 2026, sixteen venues and parties with the coded cause of each closing, twenty-two dated events and seventeen reported figures, every row with its source URL (commit `83ac6af`).
- [`../data_sources/nypd-murders-1939-2017-2026-12-03.json`](../data_sources/nypd-murders-1939-2017-2026-12-03.json): the NYPD historical murder table, 1939-2017, transcribed from the press release of 5 January 2018 (commit `83ac6af`).
- [`../data_sources/new-york-dance-clubs-bls-rent.json`](../data_sources/new-york-dance-clubs-bls-rent.json): three files reused from the `bls-cpi-rent-us-metros` snapshot at the commit Medium-Blog already pins for it (`547c25d`), the CPI-U rent of primary residence for New York-Newark-Jersey City (semiannual, from 1984) and for the U.S. city average, and the all-items CPI-U.

The original providers are the New York City Police Department, the U.S. Bureau of Labor Statistics (through FRED) and, for the compiled tables, the sources cited row by row: Wikipedia, DJ History, the Village Voice, Gotham Gazette, VICE, Resident Advisor, Time Out New York, Literary Hub, Pollstar, The Real Deal, CityLand, CityRealty, NPR, the NYC Department of City Planning and NYC government press releases, among others.

## Scripts

- `fetch.py`: downloads the pinned files and stops on any mismatch.
- `analysis.py`: prints `output.txt` in five sections and writes `results/results.json` for the figures.
- `figures.py`: draws the three figures in `publication_figures/`.
- `tests/test_data.py`: checks on the files (the venue codes and years, the events' dates, the murder table's printed rates against its counts, the coverage and frequency of the price indexes).

## Choices that matter

- **The venue table is a selection.** It holds the clubs and parties the essay names, so shares of closings by period describe that selection, which is weighted towards the 1990s. It is not a census of New York nightlife.
- **Causes are a reading of the sources.** Each closing gets a primary and, where the source gives one, a secondary cause: policing or licensing, a lease, sale or conversion, or rent arrears, business reasons or no reason given. Tunnel's rent arrears and the quality-of-life campaign, for example, are coded as business with policing second.
- **Murders are counts, not rates.** The NYPD table's rates move in steps when the population basis changes, so the comparisons use counts. The table is preliminary by the NYPD's own note, and other NYPD publications give slightly different totals for some years.
- **Rents are tenants' rents.** The CPI rent index for the New York metropolitan area measures what renting households pay, rent-regulated apartments included, not the price of the warehouses and lofts the clubs used. It is deflated by the all-items CPI-U and averaged by year (two observations a year for New York). 2025 has eleven months of the all-items CPI.
- **Nothing here is causal.** The murder series shows when crime fell relative to the crackdown on clubs, and the rent series shows when the pressure on space rose, not why either happened.

Contact: dfr@esmad.ipp.pt
