# What research means in data science: structural breaks and the reliability of forecasting methods

Companion code for a Medium article on what makes data work research. The article's case study starts from a question, not from an algorithm: **how does a structural break change the reliability of commonly used one-step forecasting methods?** "Reliability" is split into three questions that can have different answers: point accuracy, the reliability of choosing a method from a single backtest, and the calibration of prediction intervals.

The study was designed before it was run. [`DESIGN.md`](DESIGN.md) states the question, four competing hypotheses and what each predicts, the scenarios, estimands, methods and performance measures (the ADEMP structure of Morris, White and Crowther 2019), and lists the two changes made after the first run. It was committed with the code and the tests before `output.txt` existed; the git history of this folder shows the order.

## What it finds

All numbers are from `output.txt`. Relative MSFE is a method's mean squared one-step error divided by that of the oracle forecast, which knows the process; 2,000 replications per scenario, 60 forecasts each.

- **The simulation matches theory where theory is exact.** Without a break the naive forecast's relative MSFE is 1.2485 (theory 2/(1+phi) = 1.25), the historical mean's 1.5736 (1/(1-phi²) = 1.5625, plus the error of estimating the mean), and the oracle's 90% intervals cover 90.16%. The sup-F break test, with a simulated 5% critical value of 5.997, rejects in 4.3% and 5.3% of no-break replications at the first and last origin, and at one or more of the 60 origins in 13.7%.
- **H1 ("a break is just more noise") fails**: the best method changes with the break. **H2 ("adaptivity always wins") fails**: after a level shift of 0.5, or a break in the variance, the expanding-window AR(1) stays best.
- **H3 (a bias-variance trade-off) fits.** The rolling AR(1) is best after recent level shifts of 1 and 2 (relative MSFE 1.060 and 1.065, against 1.100 and 1.267 for the expanding window). For a shift of 1 inside the evaluation window the expanding window is narrowly best over all 60 targets (1.094 against 1.104), while the rolling window is better after the break (1.146 against 1.172).
- **H4 (detect, then truncate) holds only in part.** The AR(1) after a break test is best after old shifts (1.017 for a shift of 2 at index 120, where the test rejects in 99.8% of replications), costs little without a break (1.013) and does not help when the break is too recent to be located: with 15% trimming no break after observation 255 can be dated from data ending at 299.
- **One backtest is a poor judge of which method is better, and a cheap one.** The method with the lowest expected error wins between 32.1% and 72.9% of single 60-step backtests. After a recent level shift of 1, the rolling window beats the expanding window in 69.1% of backtests, and a Diebold-Mariano test detects the difference in 3.8% of them. The expected cost of choosing by one backtest is 0.012 to 0.035 in relative MSFE.
- **A variance break is invisible to MSFE and ruinous for intervals.** After the innovation standard deviation doubles at index 270, the expanding AR(1)'s relative MSFE is 1.005 at post-break targets, yet its nominal 90% intervals cover 61.9% of them; the rolling window's cover 72.8%.
- **Mechanism.** An unmodelled level shift inflates the expanding-window AR(1) slope (0.589 without a break, 0.642 and 0.747 after old shifts of 1 and 2), which absorbs part of the shift; that is why its bias is smaller than the historical mean's.
- **Robustness.** With persistence 0.3, heavy-tailed innovations and rolling windows of 20 or 80, H1 and H2 still fail; which method is best after a shift of 1 changes with persistence and window length, as H3 predicts. With persistence 0.9 the expanding window is best in every robustness scenario, and the break test, calibrated at 0.6, rejects 12.4% of no-break replications at the first origin.

## Data

The data are simulated, so the truth is known. The first 100 replications of each of the 13 main scenarios are the canonical dataset **`structural-break-ar1-benchmark-2026`** of the data registry [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data) (CC BY 4.0), with the ground truth and seed of each scenario. The files are not committed here: `generate_data.py` writes them to `data/` (ignored), and `python generate_data.py --check` regenerates them and compares their byte counts and SHA-256 with the contract [`../data_sources/structural-break-ar1-benchmark-2026.json`](../data_sources/structural-break-ar1-benchmark-2026.json), which pins the registry commit.

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # the methods on cases with a known answer
python generate_data.py --check             # the registered benchmark, byte for byte
python breaks_numbers.py > output.txt       # every number in the article; about 90 seconds
python figures.py                           # figures/fig1 to fig8
```

The workflow `.github/workflows/research-in-data-science.yml` runs all of this and fails if `output.txt` changes or the benchmark bytes differ from the registry.

## Files

- **`DESIGN.md`**: question, hypotheses, design and measures, written before the first run; changes after it.
- **`breaks_core.py`**: the data-generating process, the oracle, the six forecasting methods (naive, historical mean, AR(1) on expanding and rolling windows, simple exponential smoothing, AR(1) after a sup-F break test), and the evaluation (relative MSFE with bootstrap intervals, win shares, selection regret, coverage, Diebold-Mariano). Typed, documented, with input validation.
- **`breaks_numbers.py`**: every number, printed in order; the arrays for the figures go to `results/` (not committed).
- **`generate_data.py`**: the registered benchmark and its byte check.
- **`figures.py`**: the eight figures.
- **`tests/test_core.py`**: OLS, exponential smoothing and the sup-F statistic against plain-loop references; simulation moments; the oracle; the stable-world theory; the null rejection rate; the evaluation helpers.

## Licence

Code: Apache-2.0. Benchmark data: CC BY 4.0 (see the registry record).
