# Difference in differences on a dynamic-pricing trial: Low Carbon London, 2013

Companion code for Part 11 of the energy-methods series: how much London households changed their electricity use when a dynamic time-of-use tariff told them, a day ahead, that the next hours would be expensive or cheap. In 2013, 1,123 of the 5,566 households of UK Power Networks' Low Carbon London trial paid 67.20 p/kWh in High hours, 3.99 p in Low hours and 11.76 p otherwise, and the rest stayed on a flat 14.228 p. The households chose the tariff themselves, but the timing of most price events was drawn at random, and the analysis is built on that.

## What it finds

All numbers are from `output.txt`.

- **The response to randomly timed events.** During the 44 supply-following High events, the dynamic-tariff households used 6.7% less than on reference days, net of the flat-rate group (95% household-bootstrap interval 5.9% to 7.5%). During the 48 Low events they used 12.0% more (10.4% to 13.6%). Moving each event to one of its own reference days, a placebo test never produced effects that large (p = 0.001).
- **It starts and stops with the price.** Half hour by half hour, the response begins in the first half hour of the event and ends in its last. Three hours either side, it is within a few percent of zero: 0.4% before and 1.0% after High events, -1.9% before and 0.7% after Low events.
- **Small in watts, small as an elasticity.** The High-event cut is about 29 W per household, from about 394 W. Against the Normal price, the implied arc elasticities are -0.049 (High) and -0.115 (Low).
- **Length and time of day.** High events cut 6.4% to 7.0% at 3, 6 and 12 hours, and 3.4% when they start at night against 9.3% at midday. Three-hour Low events raise use by 14.1%, 12- and 24-hour ones by about 8%.
- **Events on peaks.** The 25 constraint-management High events, placed on network peaks, cut use by 5.4% net of the flat group. The dynamic group alone shows 3.9%, because the flat group used 1.6% more on those days. In the Low-price hours before them, the dynamic group used 6.1% more net of the flat group (8.9% alone).
- **Households.** Ranked on half of the High events, the most responsive quarter cuts 23.5% (median) on those events and 18.6% on the other half, and the least responsive quarter goes from +5.9% to -2.2%. 26.3% of dynamic households respond more strongly than the flat group's 5th percentile.
- **Being on the tariff.** Before it, the dynamic group already used 5.8% less than the flat group. Relative to July-December 2012, its monthly consumption was 2.5% lower in 2013 (1.1% to 3.8%) and 1.0% lower in January-February 2014, after the tariff ended (interval -3.6% to 1.7%).

## Method

- **Clock.** The price schedule is in London time, labelled at the start of each half hour. The readings are labelled in GMT at the end of the half hour: as labelled, the response appears one reading late in winter and one reading early in summer. Each local half hour is matched to the reading 30 minutes after its start, in GMT (`prep.reading_columns`).
- **Events** (`prep.find_events`). A High block with Low blocks on both sides is constraint management (placed on network peaks), and so are those Low blocks. Every other block is supply following, whose timing the trial randomised.
- **Reference days.** For each event, the same clock times on days within four weeks that share its day type (weekday, or weekend, bank holiday and Christmas week) and have no event in the window from three hours before to three hours after.
- **Difference in differences.** For each event, the log change in the dynamic group's mean consumption between the event and its reference days, minus the flat group's, over households with readings for 90% of 2013. Events are averaged with equal weight. Intervals: 999 bootstrap samples of households within each group. Placebo: each supply-following event moved to one of its own reference days, 999 times.
- **Being on the tariff.** The monthly mean log consumption of each household (months with 80% of half hours), the difference between the groups, relative to July-December 2012, for households with 80% of that period and 90% of 2013. Bootstrap over households.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # events, clock, reference days and estimators on synthetic data
python prep.py                              # download and verify the files, reduce the readings, build the tables
python dtou_numbers.py > output.txt         # every number in the article, results/
python figures.py                           # publication_figures/ (Medium) and figures/print/ (book)
```

Run with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, as the workflow does. `fetch.py` downloads the 801.7 MB archive from the London Datastore (compressed with Deflate64 and read with Info-ZIP's `unzip`), checks its SHA-256 and reduces 167.9 million readings to monthly Parquet files, which the workflow caches. The workflow `.github/workflows/dynamic-pricing-london.yml` runs all of this from a clean checkout and fails if `output.txt` changes.

## Data

Pinned by URL, size and SHA-256 in [`../data_sources/dynamic-pricing-london.json`](../data_sources/dynamic-pricing-london.json) and registered in the [data registry](https://github.com/DiogoRibeiro7/data) (`external/low-carbon-london-smart-meters`), which keeps a private copy of the archive and stores the price schedule. Nothing is committed here. Both files were replaced by the provider in October 2025, and the readings no longer carry the ACORN group.

- **Readings**: UK Power Networks, Low Carbon London, *SmartMeter Energy Consumption Data in London Households*, London Datastore, CC BY 4.0.
- **Price schedule**: the same data set, `Tariffs.xlsx`. The price levels (p/kWh) are those stated on the data set's page.

## Files

- **`fetch.py`**: download and verification, the reduction of the readings.
- **`prep.py`**: the clock alignment, the events, reference days and the analysis tables.
- **`dtou_numbers.py`**: every number in the article, in order.
- **`figures.py`**: five figures, each in a Medium version and a print version.
- **`tests/test_core.py`**: 5 checks: the split of the events, the mapping of local half hours to GMT readings, the exclusions of the reference days, the recovery of a known cut by the difference in differences, and the arc elasticity.

## Licence

Code: Apache-2.0. Data: UK Power Networks, Low Carbon London (CC BY 4.0).
