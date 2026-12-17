# Reusable Bayesian posterior samplers with lifted Gaussian transport

Public research companion for Part 7 of *Generative Modelling Beyond Neural Networks*. The editorial manuscript belongs in the separate private `research-articles-medium` repository. The transport construction is inspired by Raffo, Santoro and Panaretos (2026), [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580), arXiv:2612.06580v1. The Bayesian benchmark is independent of the paper. These learned generators approximate an **already sampled, fixed posterior**; they do not solve inference directly from an unnormalised density, and do not amortise across different datasets.

A real-data validation on two real GLMM posteriors (cbpp and toenail), with its design frozen before any model was fitted, was added in December 2026; see [Real-data validation](#real-data-validation). The synthetic benchmark and its evidence are unchanged.

## Research design

Two parameters, independent N(0, 1.5²) priors. Both problems condition on the observation 0.6 from theta1 + theta2 + N(0, 0.5²). The Gaussian case has an analytic correlated normal posterior. The nonlinear case also conditions on the independent observation 2.25 from theta1² + N(0, 0.35²), yielding two modes with unequal sign probabilities. No real data or external services are used.

- **Gaussian-iid:** independent posterior samples from the conjugate Gaussian.
- **Nonlinear-iid:** independent draws from the nonlinear posterior, via exact rejection sampling in mathematical arithmetic: propose from the Gaussian posterior given the linear observation, accept with probability exp(-0.5*((theta1²-2.25)/0.35)²). This is a bounded likelihood ratio, not MCMC.
- **Nonlinear-MCMC:** same nonlinear target but training draws from four Metropolis–Hastings chains. Initial states (-1.5,2.1), (1.5,-0.9), (-0.5,1.1), (0.5,0.1); each chain discards 500 transitions, then keeps every fifth of 750 subsequent transitions (150 per chain, 600 total). Proposal is a 90% symmetric Gaussian random walk (coordinate standard deviation 0.30) and 10% deterministic involution (theta1,theta2) -> (-theta1,theta2+2theta1), with absolute Jacobian determinant one. Both likelihoods are preserved by the involution; its acceptance still uses the posterior-density ratio, including the prior. This is a problem-specific mode-jump proposal, not a generic MCMC strategy. Chain diagnostics include acceptance, reflection acceptance, classical split R-hat and per-chain range of positive-sign frequencies. Neither these diagnostics nor thinning establish independence or exact convergence.

Five independently seeded replications (11,23,37,51,79) for each case. Per replication: 600 training draws, 600 independent validation draws, 8,000 independent test draws, 2,400 independent oracle draws. All validation/test/oracle draws are obtained by the independent Gaussian or rejection sampler even when training uses MCMC. This is a controlled benchmark with reference information that may be unavailable in harder Bayesian problems. The nonlinear cases share validation/test/oracle draws and predictive noise for a given seed; the training procedures differ. These cases are paired, not ten independent nonlinear replications. Generators output 2,400 draws each. Training-only coordinate means and standard deviations define the parameter scaling; the predictive scaling is estimated from noisy training-posterior predictive draws only. The energy scales therefore vary slightly by replication and training case. The exact posterior moments and credible interval reference values are computed separately for evaluation, not used to fit or tune models.

## Population references and predictive quantities

The conjugate posterior has mean (0.28421053,0.28421053) and correlation -0.9. Its marginal 90% equal-tailed intervals are approximately [-1.505743,2.074164] for both coordinates.

For the nonlinear posterior, the marginal density of theta1 is proportional to its conjugate Gaussian marginal times the squared-observation likelihood. The conditional Gaussian law of theta2 given theta1 is unchanged by that additional likelihood. One-dimensional quadrature therefore gives normalisation, marginal CDFs, moments and sign mass; scalar root finding gives the 5th and 95th percentiles. The posterior mean is approximately (0.500229,0.089794), correlation -0.934746, and P(theta1>0) = 0.669198. The two marginal 90% intervals are approximately [-1.588388,1.639097] and [-1.485436,2.359993]. A separate direct integration of the prior and marginalised linear/square likelihood verifies the nonlinear normalisation and sign probability.

The joint posterior predictive vector comprises two new measurements with independent noise conditional on theta. The first is theta1+0.4*theta2+N(0,0.5²), the second is a repeat of the original sum observation for the Gaussian case or squared observation for the nonlinear case (with its original noise standard deviation). The first measurement is sensitive to sign, whereas the squared observation is sign-invariant. Integrate the conditional normal probability to compute the population P(first predictive measurement > 0): 0.674774 (Gaussian) or 0.688546 (nonlinear). Generated models share predictive noise, independent of the training draws, and the test predictive sample uses separate noise.

## Generators and selection

- **Gaussian:** moment-matched joint Gaussian with covariance ridge 1e-5, also the common source of the flows.
- **GMM:** full-covariance Gaussian mixtures with 1, 2, 4 or 8 components, covariance ridge 1e-5, three EM initialisations per candidate, 400 iteration limit and convergence required. Select the size by validation energy; draw final particles independently.
- **KDE:** isotropic Gaussian kernel density estimator, sampling a training row plus Gaussian noise in standardised coordinates. Select bandwidth from .05,.10,.20,.35,.55 by validation energy with paired random numbers.
- **Mean-only and LGT:** paired full-RBF-metric Nyström flow, 32 training landmarks refreshed each attempted step, Gram ridge 1e-9, covariance ridge 1e-4. Five bandwidth stages from the median training pairwise distance to 0.20 times that value, five attempts per stage; backtracking checks descent of the current regularised finite-feature objective, not monotonicity of a fixed global objective. Both flows use the same 600-particle fitting and probe clouds and landmark seeds, differing in the Bures covariance correction. Select the number of accepted steps, including zero, by independent validation energy. Apply stored fields to fresh Gaussian draws. No copy-avoidance criterion or density-ratio correction is imposed.
- **Resample:** iid row draws with replacement, including from the correlated MCMC sample. It cannot remove errors in the empirical reference distribution and reproduces training draws exactly.
- **Oracle:** independent draws from the known posterior, finite-sample reference rather than a fitted generator or a guaranteed empirical lower bound.

Only the reference MH sampler uses the unnormalised log posterior. The fitted generators use samples and validation scores, not gradients or evaluations of the target density. Conditional on the fitted fields, fresh source draws are independent, but their law can differ from the posterior; generating more draws does not correct approximation bias. For the nonlinear target the population mode mass and predictive event can be known here because of the one-dimensional quadrature, not because the fitted flow supplies a normalised density. Different tuning/compute budgets and one fixed posterior per problem limit inference.

## Evaluation and diagnostics

All quantities appear in `results.csv` (105 model/case/seed rows), `mcmc-diagnostics.csv` (five chain-diagnostic rows) and `output.txt`. Scores are averaged across the five seeds of each case.

- Energy: empirical two-sample energy V-statistic (divided by sqrt(2)) on the first 600 generated and test parameters in training-standardised coordinates.
- Mean error: Euclidean distance of the generated parameter mean to the reference population mean in original units. Correlation error: absolute difference from reference Pearson correlation.
- Interval error: mean absolute error across the four marginal 90% equal-tailed endpoints. Mass error: average over coordinates of the absolute difference between the true posterior mass in the generated interval and 0.90. This is **posterior mass at a fixed observed dataset**, not repeated-data frequentist coverage, simultaneous posterior coverage or simulation-based calibration.
- Mode error: absolute error in P(theta1>0); a sign-region mass proxy for the two modes in the nonlinear case, not a mode count or density-valley test. It is simply a sign probability for the Gaussian control.
- Predictive energy: the same energy V-statistic on the first 600 predictive and held-out reference-predictive draws, scaled by the predictive training standard deviations. This measures fidelity to the known posterior predictive, not a forecast score against newly observed real outcomes.
- Predictive event error: absolute difference between the generated and population probability of the positive first predictive measurement.
- Close: fraction of generated draws below the fifth percentile of validation-to-training nearest-neighbour distances in parameter space. Proximity is a descriptive diagnostic, not membership inference or privacy. No privacy claim is made.

## Findings and limitations

On the correlated Gaussian, LGT selects zero steps in four of five replications. In the nonlinear-iid case, global energy is 0.00689 for LGT versus 0.01036 for mean-only; GMM achieves 0.00161. Predictive energy is 0.04306 for LGT, 0.10054 for mean-only and 0.00436 for GMM. Mean absolute 90% interval endpoint error is 0.06600, 0.17516 and 0.02868, respectively. LGT reduces mean-only energy, predictive energy and interval error in all five nonlinear-iid runs, but does not beat GMM on those metrics in any of them. The sign-mass error is worse on average for LGT than mean-only in this case.

On nonlinear-MCMC training draws, LGT reduces mean-only energy from 0.01247 to 0.00829 and predictive energy from 0.10110 to 0.04320. GMM remains stronger on average (0.00475 and 0.00362). LGT also improves mean-only interval error (0.09046 versus 0.19946), but GMM is closer (0.03533). The exact nonlinear positive-sign mass is 0.66920; the MCMC training mass ranges from 0.64500 to 0.73167. Classical split R-hat ranges from 1.0022 to 1.0243 across both coordinates and all seeds. Apparently similar chain-level summaries do not establish exact posterior representation. The higher mean errors of several MCMC-trained generators are consistent with imperfect reference information, not an isolated causal measurement of chain dependence (training draws and scaling differ). The predictive-energy difference between GMM and LGT illustrates how a posterior approximation can distort a nonlinear predictive functional even when its global parameter discrepancy improves.

The two low-dimensional posteriors have known exact-sampling methods; this is not evidence that the flow replaces MCMC in a difficult posterior. No SMC comparison, neural baseline, cross-dataset amortisation, high-dimensional hierarchical posterior, direct-density transport, inferential significance, or simulation-based calibration claim. The five-seed comparisons are descriptive. A generator fitted to a biased reference sample need not correct that bias. Fit/generation cost is measured locally only, separately from deterministic evidence, and does not establish a speed advantage at matched posterior accuracy.

## Local timing snapshot

`timings-local.csv` is the first local benchmark's 90-row timing snapshot (Linux x86_64, AMD EPYC 9V74, Python 3.13.5, single-thread BLAS). Reference time measures generation of the 600 training draws only; fit time includes candidate search and, for the flows, source moment estimation and fitting/probe initialisation; generation time is for the 2,400 final scenarios and includes source noise for the flows. Shared operations are accounted for in each relevant model. Timing excludes validation/test/oracle reference generation, evaluation, predictive simulation and plotting. There are no timings for the oracle. Resampling has no model-fitting cost beyond retaining the training table. These are one machine's descriptive measurements, not matched-accuracy or end-to-end inference timings, and should not be extrapolated to other hardware/posteriors. Optional `--timings` writes a new machine-dependent `timings.csv` rather than overwriting the committed snapshot. CI does not compare timing values.

## Reproduction

Python 3.13 (local run 3.13.5), pinned dependencies in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
cp results.csv expected.csv
cp mcmc-diagnostics.csv expected-mcmc.csv
python experiment.py > reproduced.txt
python verify_results.py expected.csv results.csv expected-mcmc.csv mcmc-diagnostics.csv
```

On PowerShell set `$env:OPENBLAS_NUM_THREADS = '1'`, `$env:OMP_NUM_THREADS = '1'`, and `$env:MKL_NUM_THREADS = '1'`. The CI workflow regenerates the outputs and figures, verifies exact identifiers and selection settings, and compares numeric values to absolute tolerance 5e-6. All nine tests passed locally, and a second run reproduced both deterministic CSVs and the printed summary byte for byte. Hosted runner validation is separate. No external datasets or credentials are required.

- `experiment.py`: posterior definitions, exact rejection reference, MH sampler, quadrature, transport, classical baselines, predictive metrics and plots.
- `tests/test_experiment.py`: nine numerical and sampler checks.
- `verify_results.py`, `results.csv`, `mcmc-diagnostics.csv`, `output.txt`: reference evidence and verification.
- `timings-local.csv`: machine-dependent first-run timing snapshot.
- `figures/posterior-fidelity.png`, `figures/predictive-credible.png`, `figures/posterior-geometry.png`: original figures.

## Real-data validation

Added in December 2026, after the synthetic benchmark above, which is unchanged. The design was frozen in [REAL_DATA_DESIGN.md](REAL_DATA_DESIGN.md) at commit [28d81d0](https://github.com/DiogoRibeiro7/Medium-Blog/blob/28d81d0f65e91cf50d691e0b8d4429c55dc227f9/lgt-bayesian-posterior/REAL_DATA_DESIGN.md), before any sampler or generator was run on the data.

**Data and models.** The lme4 datasets cbpp (Lesnoff et al. 2004; 56 herd-period counts, 15 herds) and toenail (De Backer et al. 1998, as analysed by Lesaffre and Spiessens 2001; 1,908 visits, 294 patients), as converted by Rdatasets at commit `1dcc2bf` and pinned in [data_sources/lme4-lgt-bayesian-posterior.json](../data_sources/lme4-lgt-bayesian-posterior.json). A binomial GLMM with one random intercept for each, five parameters (four fixed effects and log σ), priors N(0, 5²) on the fixed effects and a half-normal with scale 2.5 on σ. The random effects are integrated out by 25-node adaptive Gauss–Hermite quadrature, checked against direct numerical integration. Posterior modes: cbpp intercept −1.41 and σ = 0.69, toenail intercept −1.58 and σ = 3.94.

**Reference and training draws.** Eight long Metropolis chains per model give the reference: split R-hat at most 1.0005 (cbpp) and 1.0012 (toenail), smallest batch-means effective sample size 6,979 and 7,975 of 16,000 draws (`real-diagnostics.tsv`). Each of five training runs is four short chains, 600 draws, split R-hat 1.02 to 1.05.

**Results** (`real-output.txt`, `real-results.tsv`; means over five training runs):

- Both posteriors are close to Gaussian in this parametrisation. Validation selected zero transport steps for LGT in 3 of 5 runs for each model, so LGT is identical to the moment-matched Gaussian there, and at most two steps otherwise.
- The generators barely differ, because the 600 short-run draws limit them all. For cbpp the test energy is 0.0080 (KDE) to 0.0109 (Gaussian), LGT 0.0104; for toenail 0.0132 (means-only flow) to 0.0180 (resampling), LGT 0.0134. The held-out reference chains, which carry no training error, score 0.0070 and 0.0089.
- LGT's marginal 90% intervals are closer to the reference than resampling's in 5 of 5 runs for both models (endpoint error 0.0269 against 0.0335 for cbpp, 0.0276 against 0.0310 for toenail), probably because a smooth generator does not reproduce the gaps between 600 correlated draws.
- KDE gives the best cbpp energy but releases close copies of training draws (50% of its draws are closer to a training draw than 95% of fresh draws are); LGT's rate is 5.0%.

The reference is itself a Monte Carlo estimate. In this setting, real hierarchical posteriors in five dimensions, LGT matches the Gaussian and adds nothing a Gaussian approximation lacks. Deviations from the design, both found before any result: the design's eight plain Newton steps for the random-effect modes overshoot on toenail clusters when σ is large, so a safeguarded Newton (rtsafe, Newton steps kept inside a bracket of the root) replaces them; and the mode search uses bounded L-BFGS-B from two starting points.

**Reproduce.** Copy the committed tables first (`cp real-results.tsv expected.tsv`, and likewise any other `real-*.tsv`), run `python real_data.py > real-output.txt` (about ten minutes; the toenail reference chains take most of it), then `python verify_real.py expected.tsv real-results.tsv expected-diagnostics.tsv real-diagnostics.tsv`. `tests/test_real_data.py` checks the quadrature against a dense trapezoid rule, the random-effect modes, split R-hat and the predictive quantities offline. Figures: `figures/real-posterior-fidelity.png` and `figures/real-posterior-geometry.png`, with print versions in `figures/print/`. `real_data.py` fixes its numerical environment before NumPy loads (NumPy without its AVX-512 kernels, OpenBLAS on its Haswell kernels, PyTorch on AVX2, one thread), so the tables are the same on Intel and AMD machines with AVX2. The committed tables were regenerated this way on 14 December 2026, after the first CI runs showed differences between runner types.

## Print figures

`figures_print.py` draws the original figures again for print, as `figures/print/<name>.pdf` (posterior-fidelity, predictive-credible and posterior-geometry): 4.6 inches wide, 7 pt type, no title or credit, readable in greyscale. `experiment.py` calls it after the Medium figures, with the same results and draws, so the PNGs in `figures/`, the tables and the printed output are unchanged, and CI checks that each PDF is produced. Added on 17 December 2026 for the book edition of the series.

The real-data stage draws its own print figures in `real_data.py`. On 17 December 2026 the print layout of `real-posterior-fidelity` was revised: a short metric name over the top row only, the dataset as the y label of the first column and the generators under the bottom row only, so that no panel title runs into its neighbour. The PDFs were redrawn by a full rerun of `real_data.py`, whose results and printed summary matched the committed ones. The Medium PNGs are unchanged.

