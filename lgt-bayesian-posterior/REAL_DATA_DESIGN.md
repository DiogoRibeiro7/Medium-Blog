# Real-data validation of Part 7: frozen design

Written on 11 December 2026, before any sampler or generator was run on these data. Before writing it I looked only at the tables' columns and sizes. This design extends the synthetic benchmark in `experiment.py` and leaves its results, `results.csv`, `mcmc-diagnostics.csv`, `timings-local.csv`, `output.txt` and figures unchanged.

## Question

Can a reusable LGT sampler, trained on 600 draws of a short MCMC run, approximate the posterior of a real hierarchical model in five dimensions, against a Gaussian, GMM, KDE, the matched means-only flow and plain resampling? In the synthetic two-dimensional benchmark, LGT trained on MCMC draws trailed the GMM on the nonlinear posterior.

## Data and models

Two classic generalised linear mixed models, from the lme4 datasets as converted by Rdatasets at commit `1dcc2bf5f955cc1224a3e1307256e1fe86b68dae`, checked against their SHA-256 in `../data_sources/lme4-lgt-bayesian-posterior.json`:

- **cbpp** (contagious bovine pleuropneumonia; Lesnoff et al. 2004): 56 herd-period counts from 15 herds. incidence ~ Binomial(size, logit⁻¹(β0 + β_period + u_herd)), periods 2 to 4 against period 1, u_herd ~ N(0, σ²).
- **toenail** (onychomycosis trial; De Backer et al. 1998, as analysed by Lesaffre and Spiessens 2001): 1,908 visits of 294 patients. y = 1 if the separation is moderate or severe; logit P(y = 1) = β0 + β1·terbinafine + β2·month + β3·terbinafine·month + u_patient, u_patient ~ N(0, σ²).

Parameters θ = (β0, β1, β2, β3, log σ) in both models. Priors: each β ~ N(0, 5²) independently, σ ~ half-normal with scale 2.5. Each cluster's random effect is integrated out by adaptive Gauss–Hermite quadrature with 25 nodes, centred at the cluster's conditional mode (eight Newton steps) and scaled by its curvature.

## Reference posterior and training draws

- Posterior mode by numerical optimisation of the log posterior; proposal covariance 2.38²/5 times the inverse negative Hessian at the mode, by finite differences.
- **Reference**: eight random-walk Metropolis chains with this proposal, started at the mode plus 2 L z (L the Cholesky factor of the inverse negative Hessian, z standard normal), 2,000 burn-in and 20,000 kept iterations each, thinned by 10. Each chain keeps 2,000 draws. Chains 0 and 1 give the 600 validation draws (300 evenly spaced from each), chains 2 to 5 all 8,000 of their draws as test draws, and chains 6 and 7 the reference release of 2,400 draws (1,200 evenly spaced from each). Split R-hat and batch-means effective sample size over all eight chains are reported. Seed `SeedSequence([20261211, model])`.
- **Training draws**, per seed s in (11, 23, 37, 51, 79): four new chains of the same sampler with independent starts, 500 burn-in and 750 further iterations each, every fifth kept: 600 draws, as in the MCMC case of the synthetic benchmark.

## Generators and evaluation

Gaussian, GMM (1, 2, 4 or 8 components), KDE (bandwidth 0.05 to 0.55), Mean-only, LGT (32 landmarks, five bandwidth stages of five attempts, checkpoint by validation energy) and Resample, with the hyperparameters and selection rules of `experiment.py`, each releasing 2,400 draws; the flows use the unchanged `fit_flow` and `apply_flow`. **Reference** replaces the oracle: the reference release chains, never used to fit or select.

Metrics against the test draws: energy on the first 600 standardised draws; Euclidean error of the posterior mean; mean absolute error of the ten pairwise correlations; mean absolute error of the ten marginal 90% interval endpoints; and the mass error, the mean absolute difference between 0.90 and the test-draw mass inside each generated marginal interval. Posterior predictive, with predictive noise shared across generators:

- cbpp: a new herd of 20 animals, its incidence proportions in period 1 and period 4 with one shared herd effect; event: at least 3 cases in period 1.
- toenail: a new terbinafine patient, the probabilities of moderate or severe separation at month 0 and month 12 with one shared patient effect; event: the mean month-12 probability.

Predictive energy on standardised predictive draws, the error of the predictive event against the test draws, and the close-copy diagnostic. The reference is itself a Monte Carlo estimate; its effective sample size is reported with the results.

Any deviation from this design is recorded in the README with its reason before results are reported.
