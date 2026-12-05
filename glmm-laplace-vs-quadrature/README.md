# Numerical integration for logistic mixed models: Laplace against adaptive Gauss–Hermite quadrature

Companion code for a Medium article on the one-dimensional integrals inside a logistic random-intercept model. Each group's likelihood is an integral over its random intercept with no closed form, and the estimates are the maximum of whatever rule computes it. The study compares five rules (Laplace, adaptive Gauss–Hermite quadrature, Gauss–Hermite quadrature on the prior, Monte Carlo with fixed draws, and the trapezoid and Simpson rules as a yardstick) on single integrals, on three public data sets and on 3,200 simulated data sets. The finding: **the Laplace approximation moves the variance component and the intercept, and leaves within-group effects alone, adaptive quadrature needs about twenty nodes when the variance is large, and non-adaptive quadrature with a fixed small number of nodes gets worse as groups grow.**

## What it finds

All numbers below are from `output.txt`.

- **Toenail trial** (294 patients, 1,908 visits). Laplace: *σ* 4.571 (SE 0.720), intercept −2.523, log-likelihood −627.81. Maximum likelihood (adaptive quadrature, 50 nodes): *σ* 4.007 (SE 0.380), intercept −1.618, log-likelihood −625.40. The treatment × month interaction is −0.137 under both. Adaptive quadrature is within 0.01 of the reference in *σ* from 20 nodes, non-adaptive quadrature within 0.02 only from 30, and non-adaptive quadrature also moves the interaction (−0.075 with 3 nodes, −0.124 with 10).
- **Where the Laplace error is, and what moves the fit.** At the maximum-likelihood estimates the Laplace error of each patient's log-likelihood is largest for patients with one event (about −0.062) or seven (about −0.073) and smallest for patients with none. Between the two fits the summed error of the patients without events changes from +0.20 to +5.95, and that of all the others by less than half a unit: the no-event patients tilt the approximate likelihood.
- **Contraception survey** (60 districts, 1,934 women) and **CBPP herds** (15 herds, 56 herd-periods): Laplace and the reference agree to the third decimal in every fixed effect (*σ* 0.475 against 0.479, and 0.642 against 0.648). The CBPP Laplace fit reproduces lme4's published estimates to within 0.0005.
- **Single integrals.** For a toenail patient with one event in seven visits, the error in log *L* is 0.062 with Laplace, 0.0017 with 7 adaptive nodes and below 10⁻¹⁰ with 50. Gauss–Hermite on the prior still errs by 7 × 10⁻⁵ at 100 nodes. The trapezoid on ±8*σ* is below 10⁻¹² at 100 points, Simpson at 1.2 × 10⁻⁵, Monte Carlo at 0.0071 with 10,000 draws.
- **Simulations** (200 groups, group sizes 2, 5, 10, 30, *σ* 0.5, 1, 2, 4, 200 data sets per cell). Laplace puts *σ* below maximum likelihood in nearly every data set, by up to 1.22 sampling standard deviations (groups of two, *σ* = 4) and 0.45 with groups of thirty. Seven adaptive nodes close 56% to 62% of that gap at *σ* = 4 and match maximum likelihood to 0.003 at *σ* ≤ 2 with five or more observations per group. Ten non-adaptive nodes underestimate *σ* by 37% with groups of thirty at *σ* = 4, and their 95% intervals for the treatment effect cover it in 24.5% of data sets.

## Data

- **Toenail trial** (De Backer et al. 1998; Lesaffre and Spiessens 2001), R package lme4.
- **Bangladesh contraception survey** (1988 Bangladesh Fertility Survey, Huq and Cleland 1990), R package mlmRev.
- **Contagious bovine pleuropneumonia** (Lesnoff et al. 2004), R package lme4.

All three are read from CSV conversions in Rdatasets pinned to commit `1dcc2bf5f955cc1224a3e1307256e1fe86b68dae` and checked against their SHA-256 in `analysis.py`. Downloads go to `.cache/` (not committed). The data registry records them as external references `lme4-toenail`, `mlmrev-contraception` and `lme4-cbpp` in [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data). lme4 and mlmRev are distributed under GPL (>= 2).

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v   # each rule against direct integration, the fits, the lme4 check
python analysis.py > output.txt           # everything; about 26 minutes on 2 cores
python figures.py                         # figures/fig1 to fig5, from results/
python analysis.py --quick                # 3 simulated data sets per cell, writes results/quick/
python analysis.py --from-results         # reprint the report from results/ without refitting
```

`analysis.py --workers N` sets the number of processes; results do not depend on it. The workflow `.github/workflows/glmm-laplace-vs-quadrature.yml` runs the tests, reruns the study and compares it with `output.txt` through `check_output.py`, then draws every figure. The comparison allows for rounding: different processors and BLAS builds change the last digits, and a few non-adaptive fits on rugged surfaces end at slightly different optima. Decimals must agree within 0.02, integers within 2 and numbers in scientific notation within 5%. Errors below 10⁻¹² are printed as `<1e-12`, and a fit counts as below the reference only if its *σ* is lower by more than 0.001.

## Design

- **Model.** logit P(*y*ᵢⱼ = 1 | *b*ᵢ) = *x*ᵢⱼᵀ*β* + *b*ᵢ, *b*ᵢ ~ N(0, *σ*²), binomial rows allowed. Toenail: treatment × month + (1 | patient). Contraception: age + age² + urban + living children + (1 | district). CBPP: period + (1 | herd).
- **Rules.** Each group's integrand is maximised by safeguarded Newton steps (its logarithm is strictly concave). Laplace and adaptive quadrature centre at that peak and scale by its curvature (Laplace is adaptive quadrature with one node). Non-adaptive quadrature uses Gauss–Hermite nodes on the prior. Monte Carlo averages over fixed standard normal draws scaled by *σ*. Everything is computed in logarithms.
- **Fits.** L-BFGS-B on (*β*, log *σ*) with central-difference gradients, log *σ* in [log 0.001, log 50], non-constant columns of *X* scaled during the search, one final Newton step on a numerical Hessian whose inverse gives the standard errors.
- **Reference.** Adaptive quadrature with 50 nodes, checked at its estimates against scipy's adaptive Gauss–Kronrod `quad` on every group. In the simulations, 25 nodes, checked against 50 on ten data sets of each of the two hardest cells.
- **Simulation.** logit = −1 + 1.0 × treatment + 0.5 × *x* + *b*, treatment for half the groups, *x* standard normal, 200 groups, seeds `SeedSequence([20261205, 3, cell, replicate])`.

## Files

- **`analysis.py`**: downloads and checks, the data, the integration rules, the exact integrals, the fits, the single-patient comparison, the simulation and the report.
- **`figures.py`**: the five figures.
- **`check_output.py`**: the tolerant comparison of a rerun with `output.txt` that CI uses.
- **`tests/test_analysis.py`**: padding and response patterns, posterior modes and curvature, adaptive and non-adaptive quadrature and Monte Carlo against direct integration, Laplace as one-node adaptive quadrature, the *σ* → 0 limit, recovery of known parameters, invariance to column scaling, the CBPP Laplace fit against lme4, the digest check and the output comparison.
- **`output.txt`**: the printed report.
