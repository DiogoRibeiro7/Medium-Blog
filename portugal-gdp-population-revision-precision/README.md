# Portugal's GDP per capita after the 2026 population revision: five estimates and their precision

Reproduction code for the article *Portugal's GDP per Capita After the Population Revision: An Audit of Five Estimates and Their Precision*.

In June 2026 INE added about 600,000 residents to Portugal's population for 2022 to 2025. The national accounts have not yet moved onto the new population, so every published GDP per head still divides by the old one. Dividing by the new one instead takes the 2025 index from about 81 to about 77, but only if GDP already records the output of the residents it had not counted. This folder reruns, on pinned data, the five ways the public study [DiogoRibeiro7/portugal-gdp-bayesian-revision](https://github.com/DiogoRibeiro7/portugal-gdp-bayesian-revision) estimated that share (*φ*), the back-test of its GDP nowcast, and its pre-registered forecast of the March 2027 rebenchmark. The article's argument is about how precise each answer looked against how much evidence it had.

## Run

Set up the pinned resolver using the [shared research data instructions](../docs/shared-research-data.md). Internal research uses `python fetch.py` (offline/cache-only) or `python fetch.py --backend r2` (private mirror) for the twenty canonical inputs. The frozen forecast remains separately pinned at the original study commit. Put a verified copy at `data/portugal-gdp-bayesian-revision/forecast_2027-03.json`, or explicitly add `--fetch-study` to retrieve it from that commit. An invalid existing copy is never silently replaced. Public reproduction explicitly selects registry transport and forecast retrieval, without querying the original statistical providers.

```
pip install -r requirements.txt
pip install --no-deps "git+https://github.com/DiogoRibeiro7/portugal-gdp-bayesian-revision@aa85afce3b60145b1c2aecd2ad3743bb3a9236a5"
python fetch.py --backend registry --fetch-study  # verifies all 21 original input pins
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 python analysis.py > output.txt     # about two minutes
python figures.py                # publication_figures/fig1 ... fig5
```

`output.txt` is the committed reference output; every number in the article is in it. The workflow `.github/workflows/portugal-gdp-population-revision-precision.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. Four contracts in [`../data_sources`](../data_sources) pin each file by URL, size and SHA-256 to records in the data registry ([DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data)), all retrieved on 5 December 2026:

- `eurostat-portugal-population-revision-2026-12-05.json`: eight Eurostat API responses. `nama_10_pe` (population inside the national accounts), `demo_gind` (the revised demographic population), `nama_10_gdp` (GDP and wages and salaries, D11), `nama_10_a10_e` (employment and employees), `nama_10_pc` (GDP per head in euro and PPS, Portugal and the EU27), `tec00114` (the headline index), `prc_ppp_ind` (price level index) and `lfsi_emp_a` (LFS employment rates for Portugal, Spain, Ireland and the EU27).
- `oecd-migration-employment-portugal-2026-12-05.json`: OECD employment by place of birth, Portugal.
- `world-bank-portugal-gdp-history-2026-12-05.json`: eight World Development Indicators for Portugal (the long GDP and deflator history for the nowcast).
- `portugal-gdp-population-revision-anchors-2026-12-05.json`: three hand-compiled tables, a source per row: INE's mean remuneration per job declared to Social Security and the CGA, the official anchors (revised population, foreign residents, the 81.3 and 77.0 of the claim, the growth of registered employees from the Banco de Portugal), and five rebenchmarking episodes.

The frozen forecast is read from the study at commit `aa85afc` and checked against the SHA-256 recorded in its `preregistration/SHA256SUMS`.

## Scripts

- `inputs.py`: builds `work/`, the study's project layout, from the pinned files: the curated tables in `work/data/` and one cached CSV per series in `work/data/raw/` under the names the study's fetch functions look for. It replaces the study's HTTP function with one that raises, so a missing file cannot silently pull a newer vintage. The rebuilt cache was checked file by file against the study's own cache of 4 December 2026: identical.
- `analysis.py`: runs the study's pipeline and capture methods on `work/` and prints `output.txt` in nine sections; writes `results/results.json`. Section 9 reruns the study's rebenchmark simulation under three rules for how the revision values the newly counted residents (own output at 0.8 of output per worker, output per head, average output per worker), then follows INE's published labour-gap method, with every job the recalibrated Labour Force Survey adds entering the gap and a grid for the unpublished value of a gap job.
- `figures.py`: draws the five figures in `publication_figures/`.
- `tests/test_inputs.py`: the JSON-stat reader, series selection and cache names, on constructed data.

## Choices that matter

- **Two populations.** The national-accounts population (`nama_10_pe`, 10,804,160 in 2025) is the one inside every published per-head figure. The demographic population (`demo_gind`, annual average 11,405,627) is the revised one. They are kept apart by name throughout.
- **The index.** Computed from `nama_10_pc` (PPS per head, EU27 = 100), which carries INE's September 2026 revision of GDP. `tec00114` was last updated in July 2026 and lags it.
- **Capture (*φ*).** The share of the uncounted residents' output the accounts already record. The wage-drift test measures the share of their *wages* in the accounts' wage bill and uses it for output. The trend model is the default because the ratio drifted before the population gap opened; the level model is reported beside it.
- **Nowcast back-test.** Each year from 2010 to 2024 predicted from earlier years only, without that year's real growth, with the population known. Two estimation windows: the full World Bank history and the euro era from 1999.
- **Vintages.** The nowcast's history comes from the World Bank, whose 2024 and 2025 GDP (289.8 and 306.8 bn) predate INE's September 2026 revision. Eurostat's current series has 291.2 and 308.5 bn. The nowcast is scored against the World Bank outturn, and everything else, the forecast inputs included, uses Eurostat. The two series are never mixed in one comparison, and `inputs.require_one_release` enforces it: the contracts carry each file's provider release stamp (`source_updated`), and the analysis stops if a growth rate or a scored comparison would combine files with different stamps.
- **Fixed assumptions.** Relative productivity and relative wage of the uncounted workers 0.80 (an assumption, varied to 0.7 and 0.9), employee share 0.845, routine revision noise 0.5% in the forecast.

Contact: dfr@esmad.ipp.pt
