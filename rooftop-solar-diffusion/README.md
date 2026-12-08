# Bass diffusion models on two solar registers: the Marktstammdatenregister and Tracking the Sun

Companion code for Part 12 of the energy-methods series: what the Bass diffusion model and its relatives (logistic, Gompertz, generalised Bass, two waves) say about rooftop solar in Germany and the United States, and how far they can be trusted to say where adoption will stop. Germany has a census, the Bundesnetzagentur's Marktstammdatenregister, where every unit must be registered. The United States has a sample, Berkeley Lab's Tracking the Sun, assembled from state and utility programmes, whose coverage is measured here against the EIA-861 net-metering counts.

## What it finds

All numbers are from `output.txt`.

- **Two registers.** The German export of 1 October 2026 holds 6,535,547 solar units, of which 3,832,142 are household rooftop units (median 8.00 kW) and 1,605,657 plug-in "balcony" units (median 0.80 kW). Tracking the Sun holds 3,995,665 systems, 3,654,676 of them residential once 217,439 expansions are left out, from 27 states, and California has 55.1% of them.
- **A sample with drifting coverage.** By the end of 2025 Tracking the Sun holds 0.66 times the 5,513,622 residential photovoltaic net-metering count of Form EIA-861. Only five states stay between 0.8 and 1.2 of the EIA count in every year from 2013 to 2025: Arizona, California, New Jersey, New Mexico and Wisconsin, with 52.2% of the national count. The US series uses those five.
- **Two waves on both sides.** German household rooftop units peaked at 160,745 in 2011, fell to 36,152 in 2015 and rose to 709,371 in 2023, and 2025 is 0.58 of that peak. The five US states peaked at 311,522 in 2023, after a fall of 23% in California from 2016 to 2017 and before one of 41% from 2023 to 2024.
- **One curve.** Fitted to 2000-2025, the single Bass curve sets the German ceiling on the 3,502,240 units already installed: it reads the fall after 2023 as a full market. For the five US states the ceiling is 3,640,000 (standard error 370,000), 1.38 times the systems installed. Two Bass curves cut the sum of squares to 0.22 (Germany, second wave from 2017) and 0.17 (United States, from 2018) of the single curve, and lower the BIC from 594.5 to 568.1 and from 546.8 to 513.3. The German second launch is not pinned down: any year from 2015 to 2019 fits as well.
- **The ceiling as the data arrive.** Refitting with data to each year from 2005 to 2025, the German ceiling is unbounded at 5 cut-offs, equal to the units already seen at 6 and inside its bounds at 10. With data to 2015 it is 951,083, the units seen, and 0.27 of what was installed by 2025. Of the bounded ceilings before 2025, 11 of 15 in Germany and 9 of 12 in the United States were later passed.
- **Forecasts.** Cutting the data at every year from 2009, repeating last year's adopters forecasts Germany one year ahead with a median absolute error of 32%, against 61% for Bass, which beats it in 4 of 16 cut-offs. In the United States the naive forecast errs by 24%, Bass by 27% and Gompertz by 17%, and two years ahead the curves do better (Bass 31%, Gompertz 26%, naive 39%).
- **Price.** In California the median nominal price of host-owned systems fell 50% from 2000 to 2025, but by only 3% from 2016 to 2017 and it rose 4% from 2023 to 2024, the two years installations fell. The generalised Bass model with that price keeps 0.99 of the Bass sum of squares, with a price coefficient of the wrong sign (0.49).
- **A second product.** For German plug-in units, the Bass ceiling is 2.48 times the units seen with data to 2023, 1.29 with data to 2024 and 1.28 (1,610,000) with data to 2025.
- **Regions.** In 397 German Kreise the Bass ceiling is unbounded in 127 and equal to the units seen in 38, and 231 of the other 232 fits put the coefficient of innovation on its floor, with q between 0.636 and 0.646 for the middle half. In 53 Californian three-digit zip areas, 51 fits are inside their bounds, with q from 0.226 to 0.275 for the middle half. From data to 2021, repeating 2021 forecast 2022 with a weighted absolute error of 34% across Kreise and 28% across zip areas, against 59% and 48% for regional Bass curves and 52% and 49% for the national curve shared out.
- **Late registration.** Of the German household rooftop units commissioned from 2020 to 2024, 55.0% were registered by the end of their commissioning month, 77.7% within one month and 97.2% within twelve. The count for 2023 known at the end of January 2024 grew by 10.3% by September 2026.
- **A complement.** 72% of the German household rooftop units commissioned in 2025 have a storage unit at the same place. In California 73% of the 2025 residential systems have a battery, against 14% in 2023.

Limitations: the German counts are registrations, and units never registered cannot be seen. The US series is five states, chosen by their coverage, not by their market. Prices are nominal. The two-wave model is fitted after seeing both waves.

## Method

- **Units.** Germany: units on a building with household use (kind 853, use 713), and plug-in units (kind 2961), in the year of their commissioning month, whatever their status today. United States: residential segments of Tracking the Sun, without expansions, in the year of installation.
- **Coverage.** For each state, Tracking the Sun's residential systems to the end of each year over the residential photovoltaic count of the utility-level net-metering sheet of Form EIA-861 (headed Customers until 2020 and Installations from 2021). The sheets reported by third-party owners are not added: they appear to overlap with the utility counts.
- **Curves** (`diffusion.py`). Bass in the continuous-time form of Srinivasan and Mason (1986), logistic and Gompertz, fitted by nonlinear least squares to the adopters of each year (fitted values reported to three significant digits), with the ceiling between the adopters seen and 1,000 times that, from sixteen starting points. A ceiling on its upper bound is reported as unbounded, one on its lower bound as equal to the adopters seen. Generalised Bass (Bass, Krishnan and Jain 1994) replaces time by t + beta ln(P(t)/P(0)). Two waves add a second Bass curve launched at the start of a year chosen by the sum of squares.
- **Forecasts.** For every cut-off from 2009, each curve is fitted to the years up to the cut-off and forecasts the next three, scored by the absolute percentage error against the years that followed and against repeating the last year seen.
- **Regions.** Bass by Kreis (household rooftop units) and by Californian three-digit zip area (at least 1,000 units from 2000 to 2025), from four starting points. Forecasts for 2022-2025 from data to 2021: a Bass curve per region, the national curve shared out by the regions' adopters in 2019-2021, and 2021 repeated, scored by the weighted absolute percentage error across regions.
- **Registration.** Months from commissioning to registration, among units registered by 1 October 2026. Each cohort's curve stops at the longest lag all of its units could have had.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # curves, forecasts and readers on synthetic data
python fetch.py                             # download and verify the files, reduce Tracking the Sun
python solar_numbers.py > output.txt        # every number in the article, results/
python figures.py                           # publication_figures/ (Medium) and figures/print/ (book)
```

Run with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, as the workflow does. `fetch.py` downloads the 252 MB Tracking the Sun zip from the Google Drive file Berkeley Lab links (compressed with Deflate64 and read with Info-ZIP's `unzip`), checks its SHA-256 and keeps ten columns of every system in a Parquet file, which the workflow caches with the MaStR extract and the EIA zips. `python fetch.py --upstream` also downloads the Bundesnetzagentur's 3.2 GB export (40 to 70 minutes) and rebuilds the MaStR extract with the registry's script, to show that the stored files are what it gives. The workflow `.github/workflows/rooftop-solar-diffusion.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Data

Pinned by URL, size and SHA-256 in [`../data_sources/rooftop-solar-diffusion.json`](../data_sources/rooftop-solar-diffusion.json) and registered in the [data registry](https://github.com/DiogoRibeiro7/data). Nothing is committed here.

- **Marktstammdatenregister**: Bundesnetzagentur, Gesamtdatenexport of 1 October 2026, Datenlizenz Deutschland Namensnennung 2.0. Read from the registry dataset `mastr-solar-units-extract-2026-10-01`: every solar unit, fourteen fields, dates cut to the month, no identifiers or addresses.
- **Tracking the Sun**: Lawrence Berkeley National Laboratory, public data file of 28 July 2026, CC BY 4.0 (registry record `external/lbnl-tracking-the-sun`, with a private copy).
- **Form EIA-861**: U.S. Energy Information Administration, detailed data files 2013-2025, net-metering table, public domain (registry record `external/eia-861-annual-electric-power-industry-report`, the same files as `outage-extreme-days`).

## Files

- **`fetch.py`**: download and verification, the reduction of Tracking the Sun, the upstream rebuild of the MaStR extract.
- **`data.py`**: the loaders, the yearly series and the coverage against EIA-861.
- **`diffusion.py`**: the curves, their fits and the rolling forecasts.
- **`solar_numbers.py`**: every number in the article, in order.
- **`figures.py`**: six figures, each in a Medium version and a print version.
- **`tests/test_core.py`**: 10 checks: Bass recovers its parameters, early growth leaves the ceiling unbounded, a flat price adds nothing to Bass, two waves find their second launch, forecasts use only the years before the cut-off, the BIC penalty, the net-metering reader for both column headings, the coverage band, empty years and the zip codes.

## Licence

Code: Apache-2.0. Data: Bundesnetzagentur (dl-de/by-2-0), Lawrence Berkeley National Laboratory (CC BY 4.0), U.S. EIA (public domain).
