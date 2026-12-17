# Financial risk scenarios with lifted Gaussian transport

Public research companion for Part 6 of *Generative Modelling Beyond Neural Networks*. The editorial manuscript belongs in the separate private `research-articles-medium` repository. The transport construction is inspired by Raffo, Santoro and Panaretos (2026), [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580), arXiv:2612.06580v1. The risk benchmark and checkpoint comparison are independent of that paper.

A real-data validation, a rolling 1980–2025 backtest on four equity markets with its design frozen before any model was fitted, was added in December 2026; see [Real-data validation](#real-data-validation). The synthetic benchmark and its evidence are unchanged.

## Research question and scope

Does the covariance term in the lifted Gaussian transport objective improve one-period portfolio tail-risk estimation over a matched means-only kernel flow? Does selecting the checkpoint by a joint VaR/ES score rather than a global energy discrepancy improve the estimates? Compare against historical simulation, a joint Gaussian and Gaussian/Student-t copulas with fitted Student margins. The two processes are fully synthetic iid loss vectors, not actual returns or time-varying volatility models. No investment recommendation or regulatory backtest is made.

## Controlled design and exact risk reference

Four loss coordinates in arbitrary units (positive = loss). The fixed portfolio loss is the dot product with weights (0.4, 0.3, 0.2, 0.1); these weights are an experimental definition, not an investment allocation recommendation. The two data-generating processes (DGPs) are:

- **Student:** centred multivariate t with 4.5 degrees of freedom, standard deviations (1, 1.3, .8, 1.5), and correlation matrix with upper off-diagonal entries .55, .35, .25, .45, .30, .50 in row order. Its scatter is the covariance multiplied by (df-2)/df. This common-scale mixture has asymptotic upper and lower tail dependence.
- **Stress mixture:** with probability .96, the centred Gaussian with the same covariance as the Student DGP; with probability .04, a multivariate t with df=3.5, mean (3.2, 4, 2.8, 4.8), standard deviations (1.5, 1.9, 1.2, 2.1), and equicorrelation .65. The mixture labels are not available to the fitted models. The stress component introduces asymmetric overall losses and common extremes. The independent sampling is not a persistent volatility regime.

For both DGPs, a linear portfolio projection of each component has a known univariate Gaussian or Student-t law. We compute the population VaR at 95% and 99% by solving the mixture CDF with a scalar root finder (absolute root tolerance 1e-12). ES is the weighted sum of the component truncated first moments above that quantile divided by (1-alpha). For a standard t with degrees of freedom nu>1, the upper partial first moment above z is (nu+z^2)/(nu-1) times its density at z; the Gaussian counterpart is the standard normal density. Numerical integration tests verify both population references independently. This reference avoids treating a finite oracle sample as exact risk.

Five independently seeded replications (11,23,37,51,79) for each process, separate random streams across processes/replications. Per replication: 1,200 independent training records, 1,200 independent validation records, 30,000 independent test records, and 20,000 independent oracle records. Each fitted model generates 20,000 scenarios. Column means and standard deviations are estimated from training only; all fits and energy scores use those standardised coordinates. Portfolio losses and risk metrics are computed after inverse standardisation. The test data do not fit or select models. The replication, rather than individual scenarios, is the unit of comparison.

## Scenario generators

- **Gaussian:** moment-matched joint Gaussian with a 1e-5 covariance ridge in standardised coordinates, also the source of the flows.
- **Historical:** iid row resampling from the training records. Preserves their observed joint structure but does not extrapolate their support. It is not a private synthetic release.
- **Gaussian copula / Student copula:** identical per-column Student-t margins fitted by constrained maximum likelihood (df in [2.05,80], bounded location and log scale). Dependence correlation estimated using sin(pi*Kendall tau/2) and stabilised by flooring eigenvalues at 1e-5 and normalising the diagonal. The Gaussian and t copulas use this same estimated matrix and fitted margins. The t copula selects df in {3,4.5,6,10,20,40} by validation copula log density with the fitted margins; independent final samples use a common normal RNG stream across the two copulas. Symmetric margins and elliptical dependence are misspecified for the stress mixture. The Gaussian copula has no asymptotic upper tail dependence for nondegenerate correlations even with heavy-tailed margins; the t copula does.
- **Mean-only / LGT-energy:** matched RBF/Nyström transport with 48 landmarks refreshed uniformly from training each attempted step, 1e-9 Gram stabiliser and 1e-4 feature covariance ridge. Five bandwidth stages from the median training pairwise distance to 0.20 times that value, six attempted steps per stage; backtracking accepts local finite-feature objective descent within tolerance. The mean-only ablation omits the Bures covariance term. Landmarks change, so the descent check is not monotonicity of a fixed global objective. Each method uses a shared 600-particle fitting cloud, 4,096 independent probe particles and paired final Gaussian source draws. Energy-selected checkpoint minimises validation energy on the first 600 probe and validation records, evaluated at zero steps and the five stage boundaries. A checkpoint counts accepted steps. The fitted fields are stored and applied to fresh 20,000-particle samples.
- **LGT-tail:** uses the *same* full LGT fitted fields and candidate checkpoints, but selects by the mean of the joint upper-tail VaR/ES scores at 95% and 99%, calculated on all 1,200 validation losses using risk estimates from the full 4,096-member probe. For loss y, quantile q and positive ES e>=q, the upper-tail FZ0 score is (q + max(y-q,0)/(1-alpha))/e + log(e) - 1. Its population expectation is minimised at the true quantile and ES for continuous integrable losses with positive upper-tail ES. This is a risk-specific *selection* rule, not a change to the transport loss, kernel or fields. Comparing energy-selected versus tail-selected LGT isolates the selection criterion, although they use different probe/validation sample sizes appropriate to the respective metrics.
- **Oracle:** draws fresh scenarios from the true DGP, a finite-sample reference and not a fitted competitor.

The candidate grids are fixed but do not imply individually optimal tuning or matched compute. This is an exploratory benchmark, not a preregistered study. No GARCH comparison is claimed: the DGPs are iid and contain no conditional volatility dynamics. Historical returns, GARCH, filtered historical simulation, multi-period drawdowns, more flexible asymmetric copulas and stronger neural baselines require additional work.

## Evaluation and evidence

All quantities are computed in `experiment.py` and recorded in `results.csv` (80 model/seed/process rows) and `output.txt`.

- Energy: empirical energy V-statistic on the first 600 generated and held-out records, divided by sqrt(4). This measures overall distributional fidelity, not specifically the tails.
- Portfolio VaR and ES at 95% and 99%: empirical inverse CDF and quantile-integral ES of the generated losses (including fractional tail mass if necessary). Errors are signed relative to the population references; absolute relative errors can be computed per seed, avoiding cancellation when averaging signed errors. Both risk levels use 20,000 generated scenarios, but their uncertainty also depends on the much smaller training sample.
- Held-out exceedance frequency: fraction of 30,000 test losses strictly above the generated VaR. Compare to 5% or 1%, not to zero. This is an iid coverage diagnostic for a fixed fitted quantile, not a temporal VaR independence test or regulatory validation. Test joint FZ0 scores measure VaR and ES jointly at each level.
- Joint95: fraction of generated records exceeding the training 95th percentiles in both of the first two loss coordinates; its absolute error compares to the held-out frequency using those same thresholds. This is one finite-threshold joint event, not an estimator of asymptotic tail dependence.

## Main findings

The population 99% VaR/ES are 2.23358/3.02152 (Student) and 4.21198/5.11164 (stress mixture). The Student copula performs strongly on the Student DGP (mean absolute 99% ES relative error 3.50% versus 11.15% for energy-selected LGT and 8.25% for tail-selected LGT). Historical simulation has mean signed ES99 error +0.20% there but mean absolute error 6.98%, demonstrating cancellation across replications.

On the stress mixture, mean energy is 0.0043 for LGT-energy, 0.0046 for mean-only and 0.0063 for historical simulation. Nevertheless, LGT-energy underestimates ES99 in all five replications (mean signed error -12.79%), as does the tail-selected version (-12.31%). Mean-only underestimates by 34.01%; joint Gaussian by 37.45%; Student copula by 28.16%. Historical simulation's mean signed ES99 error is +4.78%, with a mean absolute error of 9.58%. It is closer than LGT on ES99 by this latter measure. Tail-selected LGT reduces mean absolute VaR99 error from 3.22% to 2.51% but only modestly improves mean absolute ES99 error; it does not eliminate the far-tail deficit. Its mean held-out 99% exceedance frequency is 1.10% (LGT-energy 1.15%), illustrating that near-nominal VaR coverage does not guarantee accurate ES. These are descriptive five-seed comparisons, not significant or general rankings.

The lower global energy discrepancy and residual ES bias are the main result. A flow can improve ordinary joint fidelity while still underrepresenting the largest losses, particularly because RBF forces decay at distant locations and the source is Gaussian. This is a plausible explanation, not a proof of the observed bias. The finite target sample, source and regularisation are all possible contributors. Selecting a checkpoint by a tail score is not a guarantee of correct tail extrapolation. Stronger heavy-tailed sources, asymmetric models and separate EVT tail modelling remain research questions.

No real financial data, credentials, data contracts, GARCH dynamics or multi-period path risk are used in this synthetic phase. No performance guarantee, timing comparison, real-market, privacy or investment claim is made. Real historical returns need a separate source registry and analytical catalogue check, appropriately defined loss units, point-in-time adjustment and missing-data policies, and rolling-origin evaluation.

## Reproduction

Python 3.13 (local run 3.13.5); pinned dependencies in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
cp results.csv expected.csv
python experiment.py > reproduced.txt
python verify_results.py expected.csv results.csv
```

On PowerShell set `$env:OPENBLAS_NUM_THREADS = '1'`, `$env:OMP_NUM_THREADS = '1'`, and `$env:MKL_NUM_THREADS = '1'`. The CI workflow regenerates all three original figures and compares 80 rows with exact identifiers and selection settings and numeric tolerance 5e-5, and the printed summary exactly. The tolerance was 5e-6 until December 2026; on runners without AVX-512 the unchanged code drifts by up to 2.1e-5 in 17 cells, with an identical printed summary. No external data or credentials are required.

- `experiment.py`: DGPs, analytic risk references, scenario generators, checkpoint selection, risk diagnostics and plots.
- `tests/test_experiment.py`: eight numerical tests of fractional empirical ES, both population risk references, joint scoring, Student covariance, copula margins/rank correlation, Bures identities and local descent.
- `verify_results.py`, `results.csv`, `output.txt`: reference evidence and verification.
- `figures/fidelity-tail-risk.png`, `figures/tail-calibration.png`, `figures/loss-survival.png`: original figures.

## Real-data validation

Added in December 2026, after the synthetic benchmark above, which is unchanged. The design was frozen in [REAL_DATA_DESIGN.md](REAL_DATA_DESIGN.md) at commit [28d81d0](https://github.com/DiogoRibeiro7/Medium-Blog/blob/28d81d0f65e91cf50d691e0b8d4429c55dc227f9/lgt-financial-risk/REAL_DATA_DESIGN.md), before any generator was fitted to the data.

**Data.** OECD monthly share price indices (monthly averages, 2015 = 100, no dividends) for the United States, United Kingdom, Germany and Japan, 1960 to 2025, from the registry's canonical snapshot `oecd-share-prices-bond-yields-cpi`, pinned in [data_sources/oecd-share-prices-lgt-financial-risk.json](../data_sources/oecd-share-prices-lgt-financial-risk.json). CC BY 4.0. Monthly losses −100 log(P_t/P_t−1), portfolio weights .4/.3/.2/.1. Each January from 1980 to 2025 every model is selected on a 180/60-month split of the previous 240 months, refitted on all 240 and used for the twelve months of the year: 552 one-month VaR and ES forecasts per model. Two volatility-filtered models are added: filtered historical simulation (FHS, EWMA λ = 0.94) and LGT on the same filtered residuals.

**Results** (`real-output.txt`, `real-results.tsv`, every monthly forecast in `real-forecasts.tsv`):

- At 99%, historical simulation and FHS are breached in 7 of 552 months (1.27%, Kupiec p = 0.54). LGT-energy and the Student copula are breached 13 times (2.36%, p = 0.006), the Gaussian 17 times: the unfiltered parametric and transport models understate the monthly tail.
- Filtering volatility first helps LGT: LGT-filtered is breached 10 times (1.81%, p = 0.085), with mean FZ0 score 3.253 against 3.417 for LGT-energy. FHS has the best FZ0 score of all (2.959), then historical simulation (3.042).
- The tail-selected checkpoint (LGT-tail) does not help: 13 breaches and FZ0 3.564. LGT-energy kept zero or six of its 30 accepted steps in 37 of the 46 years; the tail score chose more varied checkpoints.
- At 95% every model is within reach of 5% (5.3% to 7.3%), but only FHS (p = 0.14) passes the Christoffersen independence test at the 5% level; breaches of unfiltered models cluster in time.
- In the three years with the largest portfolio loss (2008, 2002 and 2001), FHS is breached 2 times at 99% in 36 months, LGT-filtered 4, historical simulation 3, LGT-energy 6 and the Gaussian 9.

The EWMA constant λ = 0.94 is the RiskMetrics value for daily data. The RiskMetrics technical document (1996) recommends 0.97 for monthly data. The design fixed 0.94 and the results above keep it. A sensitivity analysis with 0.97 follows. Monthly averages smooth the indices; prices exclude dividends and are in local currency. With 552 months the 99% tests have little power. No investment recommendation. Deviation from the design: the first window has 239 losses, because the first loss is February 1960; all later windows have 240.

**Sensitivity to the EWMA constant.** Added on 14 December 2026, with the design frozen in [REAL_DATA_SENSITIVITY.md](REAL_DATA_SENSITIVITY.md) at commit [49ac2ae](https://github.com/DiogoRibeiro7/Medium-Blog/blob/49ac2ae8b1b8bc18a0698b4b22363bea2eea2dde/lgt-financial-risk/REAL_DATA_SENSITIVITY.md) before the backtest was rerun. `real_sensitivity.py` reruns the whole backtest with λ = 0.97, checks that the seven unfiltered models reproduce `real-results.tsv` exactly, and writes the two filtered models at both constants to `real-sensitivity.tsv` (printed comparison in `real-sensitivity-output.txt`).

- FHS at 99% is unchanged in breaches (7 of 552, Kupiec p = 0.54) and in the stress years (2 of 36), but its FZ0 score rises from 2.959 to 3.051 and is now level with historical simulation (3.042) rather than the best.
- LGT-filtered at 99% goes from 10 to 11 breaches: Kupiec p falls from 0.085 to 0.039 and Christoffersen p from 0.166 to 0.015, with FZ0 3.351 against 3.253. In the stress years it stays at 4 of 36.
- At 95% both filtered models are breached less often with 0.97 (FHS 32 to 29, LGT-filtered 31 to 28), and their breaches cluster more: Christoffersen p 0.141 to 0.072 for FHS, 0.029 to 0.002 for LGT-filtered.

The conclusions that depend on the constant are therefore the narrow ones: with the monthly value, LGT on filtered residuals no longer passes the 99% coverage test, and FHS loses its small FZ0 lead. Three conclusions hold at both constants: filtering helps LGT against unfiltered LGT, FHS is tied with historical simulation for the fewest 99% breaches and has the fewest in the stress years, and no LGT variant beats FHS at 99%. FHS also still passes the 95% independence test (p = 0.072). The published λ = 0.94 tables are unchanged. No deviations from the sensitivity design. Reproduce with `cp real-sensitivity.tsv expected-sensitivity.tsv`, `python real_sensitivity.py > real-sensitivity-output.txt` and `python verify_real.py expected-sensitivity.tsv real-sensitivity.tsv`.

**Reproduce.** Copy the committed tables first (`cp real-results.tsv expected.tsv`, and likewise any other `real-*.tsv`), run `python real_data.py > real-output.txt` (about 90 s after the download), then `python verify_real.py expected.tsv real-results.tsv expected-forecasts.tsv real-forecasts.tsv`. `tests/test_real_data.py` checks that the EWMA volatility uses only past losses, the Kupiec and Christoffersen tests and the VaR/ES ordering offline. Figures: `figures/real-backtest.png` and `figures/real-var-path.png`, with print versions in `figures/print/`. `real_data.py` fixes its numerical environment before NumPy loads (NumPy without its AVX-512 kernels, OpenBLAS on its Haswell kernels, PyTorch on AVX2, one thread), so the tables are the same on Intel and AMD machines with AVX2. The committed tables were regenerated this way on 14 December 2026, after the first CI runs showed differences between runner types.

## Print figures

`figures_print.py` draws the original figures again for print, as `figures/print/<name>.pdf` (fidelity-tail-risk, tail-calibration and loss-survival): 4.6 inches wide, 7 pt type, no title or credit, readable in greyscale. `experiment.py` calls it after the Medium figures, with the same results and draws, so the PNGs in `figures/`, the tables and the printed output are unchanged, and CI checks that each PDF is produced. Added on 17 December 2026 for the book edition of the series.

The real-data stage draws its own print figures in `real_data.py`. On 17 December 2026 the print layout of `real-backtest` was revised: upright model names and shorter panel titles, so that the names no longer touch and the third title no longer runs past the 4.6-inch width. The PDFs were redrawn by a full rerun of `real_data.py`, whose results and printed summary matched the committed ones. The Medium PNGs are unchanged.

