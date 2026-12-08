# Wind-farm ageing in Denmark and the United States: mixed-effects models

Companion code for Part 2 of the energy-methods series: how fast wind turbines and wind plants lose output as they age, estimated on two panels that see the problem from opposite sides. One is every Danish turbine that has been decommissioned, followed from commissioning to removal. The other is the US wind plants still running in 2020, each measured against a simulation of its own weather.

## What it finds

All numbers are from `output.txt`. Slopes are changes in annual output per year of age, net of the weather.

- **The slope.** A mixed model with a random intercept and a random age slope for every unit gives −1.10% a year for Danish turbines (95% interval −1.15% to −1.05%, 2,995 turbines, 50,552 turbine-years) and −1.70% a year for US plants (−1.92% to −1.48%, 862 plants, 8,037 plant-years).
- **What the weather does to it.** Without the weather index, the Danish slope is −1.34% within turbines and −1.43% pooled. For the US, −1.96% and −2.49%.
- **The weather itself.** Year-to-year changes in mean output and in the weather index move together (correlation 0.93 in Denmark, 0.87 in the US). Plant by plant, the US index explains only 4% of the within-plant variance of output, and its fitted elasticity is 0.58, against 1.23 for the Danish index.
- **Partial pooling.** Fitting every turbine separately gives slopes with an SD of 1.79 points. The mixed model's slopes have an SD of 1.04 points, and 96% of turbines decline. For the US the SDs are 3.12 and 2.21 points, and 92% of plants decline.
- **Cohorts.** US plants built before 2008 lose 2.56% a year, those built in 2008–2012 lose 1.64% and those built from 2013 on lose 0.76% (with every plant kept, −1.81%, −1.26% and −0.69%). The four Danish cohorts lie between −1.02% and −1.19%.
- **Age, period and cohort.** With unit and calendar-year effects, a linear age term is not identified: the design has rank one less than its column count. Assuming no change over ages 3–5 instead of using the weather index gives −1.07% a year for Denmark (ages 5–25) and −2.03% for the US (ages 5–18). Moving the band to ages 2–4 or 4–6 moves the slopes by up to about a quarter of a point.
- **The tenth year.** A US mixed model with a break at 10 years shows a step of −2.41% (se 0.62 points), with a slope of −0.81% a year before it and −5.42% after. With calendar-year effects the step at 10 is −0.65% (se 1.01 points), and −0.81% (se 1.27 points) with every plant kept.
- **Turbines on their way out.** Danish turbines produce 3.85%, 4.66% and 7.73% below their own trend in the third, second and last full year before they are taken down.
- **Over a lifetime.** At the Danish slope a turbine loses 9.8% of its output over 20 years against one that kept its first-year output, which raises the levelised cost by 8.9% at a 5% real discount rate. At the US slope the figures are 14.6% and 14.0%.

## Data

Sources are pinned by URL, size and SHA-256 in [`../data_sources/wind-farm-ageing.json`](../data_sources/wind-farm-ageing.json), plus the two archives already pinned for wind-solar-droughts in [`../data_sources/wind-solar-droughts.json`](../data_sources/wind-solar-droughts.json). Nothing is committed here. `fetch.py build` downloads everything, checks every file and writes the tables to `derived/`.

- **Denmark.** Energistyrelsen (Danish Energy Agency), *Stamdataregister for vindkraftanlæg*, the master data register of wind turbines. The register of decommissioned turbines gives yearly metered production from 1977 to 2022, with the date of grid connection, the date of decommissioning, capacity, rotor, hub height and location. The current register only has monthly production for the last four years, and only for turbines owned by companies, so it is not used for the panel.
- **Weather, Denmark.** The national simulated wind capacity factor (ERA5, 2017 fleet) of Bloomfield, Brayshaw and Charlton-Perez (2020), University of Reading, [doi:10.17864/1947.272](https://doi.org/10.17864/1947.272), averaged by year. It ends in 2019, so the Danish panel does too.
- **United States.** EIA-923 (EIA-906/920 before 2008) net generation by plant, 2001–2025, and EIA-860 2025 generators, operable and retired.
- **Weather, United States.** The simulated capacity factor of each plant from PNNL, v1.2.0, [doi:10.5281/zenodo.16414713](https://doi.org/10.5281/zenodo.16414713), CC0. It uses the plant's 2020 turbines and hub height, so it measures the weather alone.

The Danish files are replaced by the agency every two months (the historical file once a year), and EIA moves the current year's files to its archive, so the pinned hashes stop matching the live URLs. The three Danish files and the EIA-923 and EIA-860 files for 2025 are therefore read from the copies stored in the [data registry](https://github.com/DiogoRibeiro7/data) (datasets `ens-stamdataregister-vindkraftanlaeg-2026-12-08`, `eia-923-generation-2025-2026-12-08` and `eia-860-generators-2025-2026-12-08`). The EIA-923 files for 2001 to 2024 come from the EIA archive.

## Samples

- **Denmark.** Decommissioned onshore turbines, years strictly between the year of connection and the year of decommissioning, 1979–2019. 251 turbines whose yearly production repeats exactly from one year to the next are left out, because those values are estimates, not meter readings.
- **United States.** Plants in PNNL's 2020 fleet, 2001–2022, built in one phase, in years when every generator was on line for the whole year and plant capacity matches the 2020 configuration within 2%. Years after 2022 are dropped before anything else, because PNNL's 2023–2024 files give near-zero output for about a third of the plants. 165 of 1,027 plants show a sustained rise of more than 0.15 in log output relative to their simulation (three years after against three years before), which is the signature of repowering with the same nameplate. The rises fall between 2005 and 2020, 48 of them in 2020, the last year the three-year window can test. These plants are left out of the main sample. The rule is one-sided, so it selects on the outcome: 315 plants show a sustained fall of the same size, and noise around each plant's own straight line would flag about 108 rises and 240 falls among the 804 plants with six or more years. The slope with every plant kept (−1.48% a year), and the cohort and tenth-year results with every plant kept, are printed alongside.

Every exclusion is counted in `output.txt`.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # the methods on panels simulated with a known answer
python fetch.py build                       # needs ../wind-solar-droughts/.cache (see that folder's fetch.py)
python ageing_numbers.py > output.txt       # every number in the article; tables in results/
python figures.py                           # publication_figures/ (Medium) and figures/print/ (book)
```

Run with `OPENBLAS_NUM_THREADS=1`, as the workflow does, so floating-point sums run in a fixed order. The workflow `.github/workflows/wind-farm-ageing.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Files

- **`fetch.py`**: download and verify, read the Danish register, extract wind plants from EIA-923 and EIA-860, average the PNNL plant profiles by year, build the Danish weather index.
- **`panels.py`**: the two panels, with every exclusion counted.
- **`ageing_core.py`**: capacity factors, mixed models (statsmodels, REML), within estimators, unit-by-unit slopes, the age-period-cohort rank check, anchored age profiles, steps at a given age, lifetime output and cost, and the panel simulator.
- **`ageing_numbers.py`**: every number in the article, in order.
- **`figures.py`**: six figures, each in a Medium version and a print version.
- **`tests/test_core.py`**: 10 checks on simulated panels, including that a period trend is read as ageing without year effects, and that the anchored profile is not fooled by it.

## Licence

Code: Apache-2.0. Data: Danish Energy Agency register data are public. EIA data are in the public domain. The PNNL profiles are CC0 1.0. The University of Reading dataset is open data from the University of Reading; cite Bloomfield, Brayshaw and Charlton-Perez (2020).
