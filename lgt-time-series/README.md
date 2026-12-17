# Lifted Gaussian Transport for multivariate time series

Public research companion for Part 2 of *Generative Modelling Beyond Neural Networks*. The editorial manuscript belongs in the separate private editorial repository. This experiment extends the method in Raffo, Santoro and Panaretos (2026), [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580), arXiv:2612.06580v1. It is not a result of the original paper.

A real-data validation on daily French and German electricity load, with its design frozen before any model was fitted, was added in December 2026; see [Real-data validation](#real-data-validation). The synthetic benchmark and its evidence are unchanged.

## Research question and scope

Does a temporal/spectral kernel improve the fidelity of unconditional joint trajectory generation relative to a level-only kernel, and do either outperform simple statistical generators? The first benchmark uses two fully specified synthetic data-generating processes (DGPs). There is no external dataset or hosted data dependency. The planned real-data validation remains a separate follow-up: select its population, observation period, units, variables and frequency, then inspect the canonical registry and verified data-platform catalogue before acquisition. This experiment does not address conditional forecasting, which is Part 5.

## Controlled design

- Five seeds (11, 23, 37, 51, 79); per DGP and seed, independent samples of 240 training, 240 validation, 240 test and 240 oracle paths. Each path is bivariate, 24 steps long, after a 120-step burn-in. Standardisation uses pooled training channel means and standard deviations only.
- VAR: stable linear recurrence with coefficient matrix `[[.72,.24],[-.18,.62]]` and Gaussian innovation covariance `[[.55,.22],[.22,.45]]`. Nonlinear switching: symmetric Markov regimes with switch probability .075, centres `[-1.4,-.7]` and `[1.4,.7]`, regime-dependent matrix times `tanh(x-centre)`, and correlated Gaussian innovations. The hidden regime itself is not part of generated trajectories or evaluation.
- Gaussian: moment-matched joint 48-dimensional normal (small covariance ridge 1e-5), also the common source of both LGT variants. VAR-residual: pooled least-squares VAR(1) with intercept, resampling centred joint residual pairs and burning in 80 steps. Block bootstrap: resample joint contiguous training blocks of lengths 4, 8 or 12, selected by validation energy. Blocks are drawn independently and may have discontinuities at joins. Oracle: an independent draw from the known DGP; a finite-sample reference, not a learned competitor or guaranteed lower bound for individual metrics.
- LGT-level: RBF kernel on the flattened, ordered trajectory scaled by sqrt(48). LGT-temporal: RBF on a feature transform concatenating scaled levels, .7 times first differences scaled by sqrt(46), and log(1 + Fourier power) at each nonzero rFFT frequency for each channel scaled by sqrt(24). Fourier coefficients use orthonormal normalisation. The raw-level block makes the feature transform injective and its Jacobian full column rank. The difference and power terms change the geometry; the spectral term represents individual channel power, not cross-spectral phase explicitly.
- Both LGT variants use Nyström features with 32 training landmarks refreshed each step, ridge 1e-4, Gram stabiliser 1e-9, five bandwidth stages geometrically spaced from the training feature-distance median to .30 times it, five steps per stage and backtracking. The exact full-kernel metric is used: for k(x,y)=RBF(psi(x),psi(y)), G=J(psi)^T J(psi)/sigma^2. The velocity is the pullback of the feature-space Bures displacement via this metric, using the full kernel rather than inverting the projected Nyström metric. The finite-feature objective is checked at each accepted step; different landmark draws change that objective.
- Fit, validation probe and final Gaussian source draws are independent, but paired across the two transport variants. Both receive the same landmark indices and schedule multipliers. Candidate checkpoint zero (no transport) is eligible under the same copy rule as subsequent checkpoints. Select the eligible checkpoint with lowest validation energy. Eligibility: median nearest-training distance at least .95 times the held-out validation median and at most 10% of samples below the fifth percentile of held-out distances. This screen is not a privacy guarantee. The block length uses validation energy only. The Gaussian and VAR have no tuned settings. No model selection uses test results.

## Evaluation and interpretation

All quantities in `output.txt` are computed in `experiment.py`. Energy is the empirical V-statistic (Euclidean path energy divided by sqrt(48)), not a squared MMD or a log likelihood. ACF is RMSE across lags 1, 2, 4 and 8 and both channels, using pooled centring and variance within each sample. Cross is RMSE of corr(channel 1 at t, channel 2 at t+lag), for signed lags -4, -2, -1, 0, 1, 2, 4, using pooled moments. Spectrum is RMSE of log(1+ensemble mean periodogram), over channels and nonzero frequencies, with global pooled centring. Coherence is RMSE of squared magnitude coherence across frequencies, estimated across independent paths (not across time segments of a single path). Occupancy is the absolute difference in time spent above the original zero threshold in channel 1, and dwell is total variation of the distribution of observable sign-run lengths in bins [1,2), [2,3), [3,5), [5,9), [9,17), [17,25). Runs truncated by trajectory boundaries are included; this is a proxy for observable persistence, not a measure of the true unobserved Markov-state durations. Close is the proportion below the validation fifth-percentile nearest-training distance; values near 5% are expected for an independent sample, and lower is not automatically better.

The five-seed primary energy comparison favours the fitted VAR over both LGT variants on the linear DGP. The moment-matched Gaussian is already competitive, and validation selects zero or very few transport steps in most runs. On the switching DGP, the block bootstrap captures observed persistence much better than the Gaussian, VAR or either LGT variant, while it loses some correlation structure at block joins. The temporal/spectral representation does not consistently improve the separate temporal metrics over the level-only representation. These are negative or mixed findings, not claims that one algorithm is generally superior. See `results.csv` for every seed, selected checkpoint/block length and metric, and the figures for diagnostic plots. There are only five seeds, one path length, one sample size and a fixed kernel configuration. The path Gaussian is a strong starting model; longer trajectories, other source distributions, stronger nonlinear/state-space or neural baselines, independent real-data validation and different validation objectives remain open. No timing or memory claims are made. The fixed protocol was used for the reported run; it was not formally preregistered.

## Reproduction

Python 3.13; dependencies in `requirements.txt`. Run from this folder:

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
cp results.csv expected.csv
python experiment.py > reproduced.txt
python verify_results.py expected.csv results.csv
```

On Windows PowerShell, set `$env:OPENBLAS_NUM_THREADS = '1'` and `$env:OMP_NUM_THREADS = '1'`. The benchmark generates `results.csv`, the printed summary and three original PNGs in `figures/`. The CI job checks per-seed numeric reproduction to absolute tolerance 5e-6, exact seed/model order and exact selected settings. It also checks that the figure files were generated. No external data or credentials are required.

## Files

- `experiment.py`: DGPs, differentiable feature map, closed-form Bures transport, baselines, validation, metrics and plotting.
- `tests/test_experiment.py`: six tests, including matrix roots, analytic feature Jacobian, full-metric positivity, local objective descent, VAR coefficient recovery, joint block continuity and metric identities.
- `verify_results.py`: comparison of per-seed results with the committed reference.
- `results.csv`, `output.txt`: local run, Python 3.13.5 and pinned package versions.
- `figures/example-paths.png`: uncurated first paths (not matched pairs).
- `figures/benchmark.png`: five independent seeds and their means for energy, ACF and spectral discrepancies.
- `figures/temporal-diagnostics.png`: first-seed ACF, cross-correlation and coherence diagnostics.

## Real-data validation

Added in December 2026, after the synthetic benchmark above, which is unchanged. The design was frozen in [REAL_DATA_DESIGN.md](REAL_DATA_DESIGN.md) at commit [28d81d0](https://github.com/DiogoRibeiro7/Medium-Blog/blob/28d81d0f65e91cf50d691e0b8d4429c55dc227f9/lgt-time-series/REAL_DATA_DESIGN.md), before any generator was fitted to the data.

**Data.** Energy-Charts (Fraunhofer ISE) hourly load of France and Germany, UTC days of 2016 to 2019, read from the data registry's snapshot `energy-charts-public-power-fr-es-it-de-2016-2025-2026-12-07` and pinned in [data_sources/energy-charts-lgt-time-series.json](../data_sources/energy-charts-lgt-time-series.json). CC BY 4.0. 1,439 complete days; each path is one UTC day of 24 hours for the two countries. Whole ISO weeks go to training, validation, test and held-out reference (.4/.2/.2/.2), five times with different split seeds.

**Results** (`real-output.txt`, `real-results.tsv`; means over five splits, lower is better):

- Unlike the synthetic benchmark, the VAR and the block bootstrap are the worst generators here: test energy 0.396 for both, against 0.063 for the Gaussian, 0.043 for both LGT variants and 0.035 for the held-out reference days. Both assume stationary paths and lose the daily cycle; the block bootstrap also joins blocks taken from different hours.
- Both LGT variants beat the moment-matched Gaussian on energy in all five splits, and on dwell and weekend share in four of five, but not on the autocorrelation (1 of 5) or the spectrum (2 of 5): the Gaussian already reproduces the mean daily shape and the covariance across hours.
- The temporal/spectral kernel beats the level kernel on energy in 5 of 5 splits and on the spectrum in 4 of 5, by small margins (0.0429 against 0.0432; 0.0175 against 0.0182), and not on autocorrelation (1 of 5). Both flows select the same checkpoints (25, 23, 9, 24, 25 accepted steps).
- No generator copies training days: close-copy rates are below 0.4%, against 7.6% for the held-out reference days.

These are five repeated partitions of one four-year dataset, not independent replications, and the result is specific to daily paths of a strongly seasonal process. Deviation from the design: the design named one shared contract file for Parts 2 and 5; contracts in this repository name a single folder, so each part has its own file with the same pins.

**Reproduce.** Copy the committed tables first (`cp real-results.tsv expected.tsv`, and likewise any other `real-*.tsv`), run `python real_data.py > real-output.txt` (about 15 s after the download; the eight files are fetched to `.cache/` and checked against the contract), then `python verify_real.py expected.tsv real-results.tsv`. `tests/test_real_data.py` checks the hourly aggregation and error floor, the whole-week split and the weekend-share diagnostic offline. Figures: `figures/real-benchmark.png` and `figures/real-daily-paths.png` for Medium, the same in `figures/print/*.pdf` for print. `real_data.py` fixes its numerical environment before NumPy loads (NumPy without its AVX-512 kernels, OpenBLAS on its Haswell kernels, PyTorch on AVX2, one thread), so the tables are the same on Intel and AMD machines with AVX2. The committed tables were regenerated this way on 14 December 2026, after the first CI runs showed differences between runner types.

## Print figures

`figures_print.py` draws the original figures again for print, as `figures/print/<name>.pdf` (example-paths, benchmark and temporal-diagnostics): 4.6 inches wide, 7 pt type, no title or credit, readable in greyscale. `experiment.py` calls it after the Medium figures, with the same results and draws, so the PNGs in `figures/`, the tables and the printed output are unchanged, and CI checks that each PDF is produced. Added on 17 December 2026 for the book edition of the series.

The real-data stage draws its own print figures in `real_data.py`. On 17 December 2026 the print layout of `real-daily-paths` was revised: two hour ticks per panel instead of four, which ran together at 0.6 inches. The PDFs were redrawn by a full rerun of `real_data.py`, whose results and printed summary matched the committed ones. The Medium PNGs are unchanged.

