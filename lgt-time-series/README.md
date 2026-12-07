# Lifted Gaussian Transport for multivariate time series

Public research companion for Part 2 of *Generative Modelling Beyond Neural Networks*. The editorial manuscript belongs in the separate private editorial repository. This experiment extends the method in Raffo, Santoro and Panaretos (2026), [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580), arXiv:2612.06580v1. It is not a result of the original paper.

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
