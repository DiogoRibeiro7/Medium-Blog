# Heat and cold deaths under warming: a specification curve over accounting boundaries

Reproduction code for the article *Heat Deaths, Cold Deaths and the Accounting Boundary: A Specification Curve Across 854 European Cities*.

Lomborg (2026, *Risk Analysis* 46:e70441) takes the model behind Barnes et al. (2026, *Nature Health*), which counts only summer heat deaths caused by warming, and widens it to the whole year and to cold deaths: the sign of the result turns from more deaths to fewer. This folder rebuilds the same model from the published exposure-response functions of Masselot et al. (2023) and asks which accounting boundaries decide the sign: the season counted, the side of the curve counted, how much of the moderate-cold segment of the curve is taken as causal, which cities, which year, how much further warming and its shape over the year, deaths or years of life, and a curve that moves with the climate. Each of these is a sum over a mask of the same day-by-day computation, and the specification curve puts 288 of them side by side.

## Run

```
pip install -r requirements.txt
python fetch.py                  # downloads and checks the four pinned Zenodo files into data/ (about 51 MB)
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 python analysis.py > output.txt     # about two minutes
python figures.py                # publication_figures/fig1 ... fig6
```

`output.txt` is the committed reference output; every number in the article is in it. The workflow `.github/workflows/heat-cold-accounting-boundaries.yml` reruns everything and checks that `output.txt` is unchanged.

## Data

Nothing is stored here. The contract [`../data_sources/masselot-gasparrini-2023-eu-city-erf.json`](../data_sources/masselot-gasparrini-2023-eu-city-erf.json) pins four files of Masselot and Gasparrini's Zenodo record [10.5281/zenodo.10288665](https://doi.org/10.5281/zenodo.10288665) (version 2.0.0, 7 December 2023, CC BY 4.0) by URL, size and SHA-256:

- `coefs.csv`: five B-spline coefficients for each of 854 cities and five adult age groups (20-44, 45-64, 65-74, 75-84, 85+).
- `metadata.csv`: city name, country, region, population and life expectancy by age.
- `results.zip`: the authors' health impact assessment by city and age (`cityage.csv`): minimum mortality temperature, annual deaths and the published heat and cold excess deaths.
- `additional_data.zip`: daily ERA5-Land mean temperature for every city, 1990-2019 (`era5series.csv`).

The 1,000 simulated coefficient draws (`coef_simu.csv`, 491 MB) are not used: every number here is a point estimate.

## Scripts

- `inputs.py`: reads the four files into arrays (cities x age groups x coefficients, cities x days of temperature, annual deaths, published minimum temperatures, remaining life expectancy at the mean age of death).
- `boundaries.py`: the B-spline basis of R's `splines::bs` (extrapolation outside the boundary knots included), the city curves, attributable deaths day by day, the moderate-cold reweighting and the warming counterfactual.
- `analysis.py`: prints `output.txt` in twelve sections and writes `results/results.json` for the figures.
- `figures.py`: draws the six figures in `publication_figures/`.
- `tests/test_boundaries.py`: unit tests on constructed series (the basis against SciPy's B-splines, flat curves attribute nothing, full adaptation cancels a shift, partial adaptation equals a smaller shift, the moderate-cold weight does what it says).

## Choices that matter

- **Reconstruction.** Knots at the 10th, 75th and 90th percentiles of each city's 1990-2019 series, boundary knots at its range, quadratic B-splines; attributable fraction 1 - exp(-log RR) relative to the published minimum mortality temperature; annual deaths times the mean daily fraction. This reproduces every published city and age group heat and cold result to a relative difference below 1e-12, and the minimum search on the authors' percentile grid reproduces their minimum temperatures exactly.
- **Counterfactual.** Every day of the 1990-2019 series cooled by the same amount, 1.5 C in the central case (0.5 to 2.5 C as checks), with the curves held fixed. Barnes et al. and Lomborg use 2025 temperatures and a shift for each city and calendar month scaled to 1.3 C of global warming, so the levels here are not theirs; the boundaries are the object.
- **Moderate cold.** Days are extreme when colder than the city's 2.5th percentile. The moderate-cold weight multiplies the log relative risk between that cut and the minimum; below the cut the curve keeps its own increment, so it stays continuous. Weight 1 is the published curve, weight 0 keeps only the cold effect below the cut.
- **Years of life.** Each death counts the remaining life expectancy (from the metadata, by five-year age) at the age group's mean age of death; for 85+ the value at 85 is held, which overstates years for the oldest and so favours cold.
- **Further warming.** The factual series plus 0 to 4 C, against the same counterfactual: uniform over the year, or shaped (June-August 1.5 times, December-February 0.5 times the annual mean, and the reverse). Curves, population and death rates are held fixed: a mechanism, not a projection.
- **Adaptation.** A population adapted to the cooler counterfactual faces it with a curve moved down by a fraction of the shift; this is exactly a smaller shift, and full adaptation is no effect.
- **Out of scope.** Mortality displacement, children, causes other than temperature (floods, storms, drought, wildfire, crop losses, coastal damage) and every economic cost. The article discusses them; nothing here computes them.

Contact: dfr@esmad.ipp.pt
