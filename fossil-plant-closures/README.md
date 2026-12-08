# Coal and gas plant closures in the United States and Germany: survival analysis with left truncation

Companion code for Part 3 of the energy-methods series: how long coal and gas generating units run before they close, and what decides when they go, estimated on every US generator in EIA-860 and every German unit in the Bundesnetzagentur's power plant list, for closures in 2012 to 2025.

## What it finds

All numbers are from `output.txt`, for units of 25 MW or more.

- **One file is not enough.** Of the 543 US coal units (132.2 GW) that retired in 2012-2025, the 2025 EIA-860 file lists 409 (98.2 GW). A plant whose last generator retires drops out of later files, so a quarter of the retired capacity is visible only in the annual file of its own year.
- **Left truncation.** Every unit in a register that starts in 2012 has survived to 2012. Ignoring that, the median age at closure of US coal units open at 40 is 58; with each unit entering at its age in 2012 it is 50, and the share still open at 60 falls from 38.7% to 13.3%. A simulated fleet with a known answer (true median 45 years) gives 44 with delayed entry and 56 without.
- **Closure rates by age.** US coal: 2.6% a year at 30-39, 5.8% at 40-49, 11.6% at 50-59 and 17.0% at 60 or more. German hard coal: 5.3%, 12.0% and 14.7% over the same first three bands. German lignite: 4.2%, 4.2% and 20.4%. US combined-cycle gas units close at 0.7% to 2.4% a year at any age up to 59.
- **Calendar years.** US coal closures peak in 2015 (13.7% of units), the year of the mercury rule's compliance deadline, and fall to 2.8% in 2025. German coal closures peak in 2021 (10.1%) and 2024 (23.6%).
- **Hazard models.** A discrete-time (complementary log-log) model with age bands and calendar years, and a Cox model on the age scale with delayed entry, agree: each doubling of capacity lowers the closure hazard to 0.74 (US) and 0.81 (Germany) times its value, and US units burning bituminous coal close 1.64 times as fast as the rest.
- **Routes out.** Of US coal units open at 40, 63.8% retire and 22.6% convert to another fuel (mostly gas) by 60. Of German coal units open at 40, 22.6% close under the coal phase-out law (KVBG), 39.2% after a closure notice under § 13b EnWG and 33.0% by other final closures by 60.
- **What recent rates imply.** Owners have announced retirement dates for 17.5% of the US coal capacity open at the end of 2025 by 2030 and 25.0% by 2035. At the 2012-2025 closure rates for units of each age, 28.7% and 52.8% would close. For German coal the same rates close 49.9% of today's capacity by 2038, the year by which the law requires all of it to close.

## Data

Sources are pinned by URL, size and SHA-256 in [`../data_sources/fossil-plant-closures.json`](../data_sources/fossil-plant-closures.json). Nothing is committed here. `fetch.py build` downloads everything, checks every file and writes the tables to `derived/`.

- **United States.** EIA-860, Annual Electric Generator Report, every year from 2011 to 2025: the operable generators and the retired ones in each year's file. 2011 fixes each unit's fuel at the start of the window.
- **Germany.** Bundesnetzagentur, Kraftwerksliste, 5 November 2026 (from the Marktstammdatenregister): every unit at a site of 10 MW or more, in operation, in a reserve, temporarily closed or finally closed since 2011, with the year of commissioning, the year of final closure and the legal route of closure.

EIA moves the current year to its archive when the next year is released, and the Bundesnetzagentur replaces its list several times a year, so those pins stop matching the live URLs. The EIA-860 file for 2025 and the power plant list are therefore read from the copies stored in the [data registry](https://github.com/DiogoRibeiro7/data) (datasets `eia-860-generators-2025-2026-12-08` and `bnetza-kraftwerksliste-2026-12-08`). The files for 2011 to 2024 come from the EIA archive.

## Units and events

- **United States.** A unit is a generator burning coal or natural gas when first seen operable, identified by plant code and generator ID. It enters the risk set the year after it is first seen and leaves by retirement (the year EIA reports), by conversion away from coal (the first year its main fuel is no longer coal) or by dropping out of the files with neither (the year after it was last seen). A unit that drops out while a unit at the same plant, with the same first year and a capacity within 10%, appears the next year is a renamed unit, and is not counted as closed.
- **Germany.** A unit enters in 2012 or the year after commissioning and leaves at its year of final closure. Units in a reserve or temporarily closed still exist and count as open. Closures in 2026 count as open at the end of 2025.

Every exclusion is counted in `output.txt`.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # the methods on simulated fleets with a known answer
python fetch.py build                       # download, verify and extract (about 260 MB of EIA files)
python closures_numbers.py > output.txt     # every number in the article; tables in results/
python figures.py                           # publication_figures/ (Medium) and figures/print/ (book)
```

Run with `OPENBLAS_NUM_THREADS=1`, as the workflow does, so floating-point sums run in a fixed order. The workflow `.github/workflows/fossil-plant-closures.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Files

- **`fetch.py`**: download and verify, read every year's EIA-860 generator workbook into common columns, read the BNetzA list.
- **`panels.py`**: the US and German unit tables, the renamed-unit rule and every exclusion.
- **`closures_core.py`**: product-limit survival with delayed entry (unweighted and capacity-weighted), conditional survival, Aalen-Johansen cumulative incidence, unit-year expansion, the discrete-time hazard model, the Cox model with delayed entry and its proportional-hazards check, closure probabilities from age-specific rates, and the fleet simulator.
- **`closures_numbers.py`**: every number in the article, in order.
- **`figures.py`**: seven figures, each in a Medium version and a print version.
- **`tests/test_core.py`**: 8 checks, including that delayed entry recovers a known survival curve that a naive estimate misses, that cumulative incidences add up to one minus survival, and that both hazard models recover a known hazard ratio with delayed entry.

## Licence

Code: Apache-2.0. Data: EIA data are in the public domain. The Bundesnetzagentur's power plant list is published for reuse; cite the Bundesnetzagentur and the Marktstammdatenregister.
