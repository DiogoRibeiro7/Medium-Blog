# Conditional lifted Gaussian transport for probabilistic forecasting

Public research companion for Part 5 of *Generative Modelling Beyond Neural Networks*. The editorial manuscript belongs in the private research-articles-medium repository. This is an independently specified conditional extension inspired by Raffo, Santoro and Panaretos (2026), [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580), arXiv:2612.06580v1. The source paper does not establish this conditional method or its forecasting performance.

A real-data validation on hourly electricity load of two country pairs, with its design frozen before any model was fitted, was added in December 2026; see [Real-data validation](#real-data-validation). The synthetic benchmark and its evidence are unchanged.

## Research question and scope

Does a context-weighted Bures covariance correction improve four-step bivariate probabilistic forecasts over a matched means-only flow or its local Gaussian source? Compare with a recursive fitted VAR, analytic conditional Gaussian mixture and weighted empirical resampling. This is a fixed exploratory synthetic benchmark, not a preregistered study or a complete forecasting comparison. No external data or credentials are required.

## Data and rolling-origin design

Two bivariate Markov data-generating processes (DGPs), with five independent seed replications (11, 23, 37, 51, 79), distinct random-number substreams for the two DGPs and each replication. Each split consists of independently simulated paths following a 100-step burn-in. Training: 12 paths of length 161; validation: eight paths of length 33; test: 12 paths of length 49. Extract forecast origins every four time steps, with context the current observed two-channel state and target the subsequent four bivariate observations in chronological order. This gives 480/64/144 origins per seed and process. Future blocks do not overlap within a split, but successive origins within each path remain dependent. Standardise both channels using the pooled training paths only. Models and hyperparameters are frozen before the test split; the context is updated to the actual observed state at each held-out origin, without refitting on the test futures. The method is a fixed-training rolling-origin evaluation, not an expanding-window retraining experiment. The seed, not the individual origin, is the replication unit.

- **VAR:** stable linear Gaussian VAR(1), coefficient matrix `[[.72,.24],[-.18,.62]]` and innovation covariance `[[.55,.22],[.22,.45]]`.
- **Nonlinear:** for current state `(u,v)`, draw sign `s` in {-1,+1} with probability of +1 equal to logistic(1.4u-0.5v). Next state is `(.55*tanh(u)+.30*sin(v), -.35*tanh(u)+.50*tanh(v)) + (1.05s,.80s) + (.22+.20*logistic(u))*epsilon`, where epsilon is centred bivariate Gaussian with unit variances and correlation .35. This is an observed-state Markov process with state-dependent mixture weights and heteroskedasticity; no hidden-state labels are provided to fitted models. The oracle uses the known transition, and its finite ensemble is a reference rather than a guaranteed empirical lower bound.

## Conditional extension and baselines

Let training context/future pairs be (c_i,y_i), with two-dimensional c_i and eight-dimensional y_i. For a query c, set h(c) to the distance to its kth closest training context (positive floor 1e-6) and normalise w_i(c) proportional to exp(-||c-c_i||^2/(2h(c)^2)). The conditional target is the weighted empirical distribution of training futures. For each landmark system, calculate its feature mean and population-normalised covariance using these weights. The source is a Gaussian with the weighted original-coordinate future mean and covariance plus ridge 1e-4; the fitted particles have uniform weights. The Bures map between regularised finite feature covariances and full RBF-metric pullback are as in the unconditional construction; only the future coordinates are moved. This does not train a globally amortised conditional velocity field. It reconstructs a local flow at each origin.

Both flows share independent fitted/probe clouds of 96 particles, training-future landmarks sampled without replacement with context weights (a 1e-15 probability floor before normalisation only for landmark sampling), Gram stabiliser 1e-9, covariance ridge 1e-4, rank 24, and identical landmark seeds. Three bandwidths geometrically span the interval from sqrt(2 trace(S)) to 0.30 times that value, with S the weighted future covariance with ridge 1e-5. Attempt four steps per stage; backtrack until the current landmark objective decreases within tolerance, skipping a step if it fails. Checkpoints 0,4,8,12 count **attempted**, not accepted, steps. The mean-only ablation omits the Bures covariance contribution. Zero is the original local Gaussian. The locality k is selected from 12,32,80 by mean validation fair energy of local Gaussian forecasts and then shared by all four local methods. Each flow separately selects one global checkpoint by mean validation energy, not by inspecting the future at each test origin. This staged selection favours the local Gaussian's locality; no claim of independently optimal tuning or matched compute is made. The effective weight concentration diagnostic is 1/sum(w_i^2); it is not an independence-adjusted effective sample size.

All models release 96 equally weighted future paths per origin:

- Unconditional Gaussian: fitted marginal law of training future vectors, deliberately ignoring current context.
- VAR-residual: pooled least-squares VAR(1) with intercept fitted to all within-training-path transitions; resample centred joint residual pairs recursively from the observed state. It uses all raw training transitions, whereas direct-horizon methods use the 480 non-overlapping target blocks; all see the same training paths.
- Conditional GMM: fit joint context/future full-covariance mixtures of 1,3,6 components (ridge 1e-4, three EM initialisations, 400 iterations maximum, convergence required). Select component count by conditional validation energy. For a query, compute posterior component weights from the context Gaussian densities and sample futures using the conditional Gaussian mean and Schur-complement covariance of each component (additional ridge 1e-9).
- Local resampling: draw complete training future blocks with the context weights. This can copy training trajectories and is not a privacy-preserving mechanism.
- Local Gaussian: weighted Gaussian source, no transport.
- Mean-only / Conditional LGT: apply the selected number of attempted local transport steps to independent source particles. Paired source draws isolate incremental effects; final test-origin random streams are independent of validation and fitting noise. No privacy claim or explicit copy screen.
- Oracle: independent draws from the true conditional simulator using the observed context and training standardisation. The DGP is unavailable to the fitted models.

## Evaluation

At each test origin, evaluate the joint four-step bivariate future vector. Fair ensemble energy score = mean Euclidean distance to truth minus half the mean pairwise distance between distinct ensemble members, divided by sqrt(8). Fair CRPS uses the same off-diagonal correction in each marginal, averaged across eight coordinates. The correction removes the diagonal finite-ensemble bias for iid draws conditional on the fitted model; all ensembles have the same size. Variogram score uses exponent .5, equal weights over the 28 distinct coordinate pairs, and the empirical ensemble mean of absolute differences raised to .5 (no finite-ensemble correction). The central 80% interval coverage and width are averaged over coordinates/origins; pooled marginal coverage is not simultaneous or conditional calibration. Mean forecast RMSE is square root of the mean squared errors pooled over the eight coordinates and all origins within each seed. Joint Brier score uses the event that **both** channels at horizon four exceed their respective training 80th percentiles. Probabilities are ensemble event frequencies (ordinary plug-in Brier, no finite-ensemble correction). Report per-seed rows and means across five seeds. Lower is preferable for the scores/RMSE; width must be interpreted jointly with coverage.

## Results

The primary energy score for the fitted VAR is 0.5754 on the linear process, versus 0.5906 for both local Gaussian and conditional LGT; validation selects zero LGT steps in all five VAR replications, so these two forecasts are identical there. In the nonlinear process, mean energy is 0.5085 for the local Gaussian, 0.5000 for the means-only flow, 0.4977 for conditional LGT, 0.4929 for local empirical resampling and 0.4839 for the oracle. Conditional LGT improves the local source energy in every nonlinear seed and the means-only score in four of five, but resampling is better in four of five. Nonlinear mean CRPS is 0.4187 for LGT, versus 0.4383 for the local source and 0.4122 for resampling. The LGT coverage is 80.69% with width 2.0464, compared with the means-only flow's 79.55% and width 1.8274. Pooled coverage is descriptive, not a simultaneous calibration guarantee. The nonlinear LGT variogram score (0.1213) is worse than the means-only flow (0.1198) and resampling (0.1192). Mean-only and full transport improve some scores without improving every aspect of the forecast. These comparisons do not establish significance or superiority. The positive resampling result is an important classical baseline, not a privacy or extrapolation claim.

## Limitations

Two simulated Markov mechanisms, one horizon and sample size, finite candidate grids, no expanding-window adaptation, and no real data, marginal-only quantile regression, state-space, neural or foundation-model baselines. No inferential significance claims, coverage guarantees, runtime or privacy claims. The direct conditional estimator can be noisy in sparse contexts and a separate flow must be fitted at every origin; higher-dimensional histories and larger horizons may change results. The fixed-grid study compares a specific local conditional extension, not all possible conditional transports. Real-data validation and stronger probabilistic comparisons remain follow-up work under the canonical data reuse policy.

## Reproduction

Python 3.13 (local run: 3.13.5), pinned scientific dependencies in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
cp results.csv expected.csv
python experiment.py > reproduced.txt
python verify_results.py expected.csv results.csv
```

On Windows PowerShell, use `$env:OPENBLAS_NUM_THREADS = '1'`, `$env:OMP_NUM_THREADS = '1'` and `$env:MKL_NUM_THREADS = '1'`. The CI workflow regenerates the outputs and checks 80 result rows: exact identifiers and selected settings, numeric values to absolute tolerance 5e-6. No external datasets or credentials are needed.

- `experiment.py`: DGPs, rolling origins, weighted lifts, conditional generators, validation, scores and figures.
- `tests/test_experiment.py`: eight numerical/protocol tests.
- `verify_results.py`, `results.csv`, `output.txt`: reference evidence and verification.
- `figures/proper-scores.png`, `figures/calibration-sharpness.png`, `figures/forecast-example.png`: original figures.

## Real-data validation

Added in December 2026, after the synthetic benchmark above, which is unchanged. The design was frozen in [REAL_DATA_DESIGN.md](REAL_DATA_DESIGN.md) at commit [28d81d0](https://github.com/DiogoRibeiro7/Medium-Blog/blob/28d81d0f65e91cf50d691e0b8d4429c55dc227f9/lgt-conditional-forecasting/REAL_DATA_DESIGN.md), before any forecaster was fitted to the data.

**Data.** Energy-Charts (Fraunhofer ISE) hourly load (UTC), France with Germany and Spain with Italy, from the registry snapshot `energy-charts-public-power-fr-es-it-de-2016-2025-2026-12-07`, pinned in [data_sources/energy-charts-lgt-conditional-forecasting.json](../data_sources/energy-charts-lgt-conditional-forecasting.json). CC BY 4.0. Training 2016 to 2018, validation January to March 2019, test April to December 2019; context the current hour, target the next four hours of both countries. About 6,560 training, 539 validation and 1,650 test origins per pair.

**Results** (`real-output.txt`, `real-results.tsv`; means over the nine test months, lower is better for the scores):

- France–Germany: validation chose zero transport steps for both flows, so conditional LGT and the means-only flow are the local Gaussian (energy 0.2552). Local resampling is slightly better (0.2548, lower in 6 of 9 months); LGT beats the conditional GMM (0.2816) in 6 of 9 months and the VAR (0.2954) in 9 of 9.
- Spain–Italy: validation chose 8 steps for LGT and 12 for the means-only flow. LGT improves on its local Gaussian source (0.2955 against 0.3077, lower in 7 of 9 months), ties local resampling and the means-only flow on average (0.2956 both) and beats the VAR in 8 of 9 months.
- Coverage of the 80% intervals is 77.7% (France–Germany) and 78.5% (Spain–Italy) for LGT, close to the nominal level; the VAR's intervals are too narrow (68.1% and 63.2%).
- The clock alone is worse than the current load: hour-matched resampling scores 0.602 and 0.412, against about 0.255 and 0.296 for the local methods.

The real data reproduce the synthetic pattern: the Bures correction can improve the local source, but plain local resampling of training futures is as good. The nine test months are dependent units of one test period, not independent replications. Deviation from the design: the contract file is named per folder (see Part 2).

**Reproduce.** Copy the committed tables first (`cp real-results.tsv expected.tsv`, and likewise any other `real-*.tsv`), run `python real_data.py > real-output.txt` (about eight minutes after the download, mostly the local flow refitted at each origin), then `python verify_real.py expected.tsv real-results.tsv`. `tests/test_real_data.py` checks that runs break at missing hours, that origins never cross a gap and the VAR fit on runs offline. Figures: `figures/real-scores.png` and `figures/real-first-origin.png`, with print versions in `figures/print/`. `real_data.py` fixes its numerical environment before NumPy loads (NumPy without its AVX-512 kernels, OpenBLAS on its Haswell kernels, PyTorch on AVX2, one thread), so the tables are the same on Intel and AMD machines with AVX2. The committed tables were regenerated this way on 14 December 2026, after the first CI runs showed differences between runner types.

## Print figures

`figures_print.py` draws the original figures again for print, as `figures/print/<name>.pdf` (proper-scores, calibration-sharpness and forecast-example): 4.6 inches wide, 7 pt type, no title or credit, readable in greyscale. `experiment.py` calls it after the Medium figures, with the same results and draws, so the PNGs in `figures/`, the tables and the printed output are unchanged, and CI checks that each PDF is produced. Added on 17 December 2026 for the book edition of the series.

The real-data stage draws its own print figures in `real_data.py`. On 17 December 2026 the print layout of `real-scores` was revised: the score over the top row only, the pair of countries as the y label of the first column and the forecasters under the bottom row only, so that no panel title runs into its neighbour. The PDFs were redrawn by a full rerun of `real_data.py`, whose results and printed summary matched the committed ones. The Medium PNGs are unchanged.

