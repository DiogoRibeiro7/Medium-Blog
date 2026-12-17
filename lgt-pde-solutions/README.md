# Generative modelling of PDE solutions: can statistical transport respect physics?

Public research companion for Part 8 of *Generative Modelling Beyond Neural Networks*. The editorial manuscript belongs in the separate private `research-articles-medium` repository. The transport construction is inspired by Raffo, Santoro and Panaretos, [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580), arXiv:2612.06580v1 (2026). The PDE benchmark, decoder comparisons and conclusions are independent of that paper. `flow.py` adapts the finite RBF implementation from the [Part 7 companion](https://github.com/DiogoRibeiro7/Medium-Blog/tree/lgt-bayesian-posterior-v1/lgt-bayesian-posterior).

## Research question and scope

Can a generator of joint material parameters and reduced solution coefficients produce both statistically faithful and physically consistent solution fields? Does a Bures covariance correction improve an otherwise matched kernel flow? Does solving the governing equation again, on the same generated material, necessarily improve the distributional discrepancy?

We deliberately use a small one-dimensional elliptic problem with an inexpensive conservative discrete solver. This allows physical consistency to be evaluated against the reference solution for each generated material, not just against a separate set of plausible fields. The experiment is unconditional generation of random material/solution pairs; it is not learning a conditional PDE solution operator through transport. The synthetic benchmark needs no external data or credentials. The real-data validation below downloads two pinned public files.

## Governing equation and reference discretisation

The boundary-value problem on the unit interval is `-(a(x;theta) u'(x))' = f(x)`, with `u(0)=u(1)=0`, where `f(x)=1+0.4 sin(2 pi x)`. The conductivity is the exponential of a four-term log-conductivity expansion: constant, `sin(2 pi x)`, `cos(2 pi x)` and `sin(4 pi x)` with coefficients theta. It is positive for every finite parameter draw in mathematical arithmetic.

The mesh has 64 uniform intervals of width h=1/64, 65 nodes and 63 unknown interior values. Conductivities are evaluated at edge midpoints. Define `q_j=-a_j (u_{j+1}-u_j)/h`, j=0,...,63. At each interior node i=1,...,63, impose `(q_i-q_{i-1})/h=f_i`. Let `F_j=h sum_{i=1}^j f_i` with `F_0=0`. The recurrence implies `q_j=q_0+F_j`; the zero net boundary difference gives `q_0=-sum_j(F_j/a_j)/sum_j(1/a_j)`. Cumulative summation of `-h q_j/a_j` gives the nodal solution. The implementation sets the two boundary values to zero explicitly and independently tests the resulting field against a tridiagonal matrix solve. This is the exact solution of the specified discrete system up to rounding, not an exact solution of the continuous PDE. No mesh-convergence study is claimed.

The discrete flux conservation identity is `q_last-q_first=h sum_i f_i`. Discrete work balance is `h sum_j a_j ((u_{j+1}-u_j)/h)^2 = h sum_i f_i u_i`, obtained by summation by parts with zero boundary values. A small global balance error need not imply a small pointwise residual. Both are measured separately.

## Material distributions and split design

Two independent synthetic material laws, with all constants specified in `material`:

- **Gaussian material:** a full-rank correlated Gaussian coefficient vector obtained by multiplying four independent standard normals by the upper-triangular matrix in the simulator. The solution law is still nonlinear because conductivity is exponentiated and the solution operator depends nonlinearly on it.
- **Mixture material:** sign s=+1 with probability 0.30 and -1 otherwise. Let z_1,...,z_4 be independent standard normals. Set theta_1=0.55 s+0.23 z_1, theta_2=0.80 s+0.25 z_2, theta_3=0.35 sin(2 theta_1)+0.20 z_3, theta_4=0.22 theta_1^2+0.15 z_4. The material distribution is nonlinear and multimodal; the sign is not provided to the fitted models.

Five independent seeds (11,23,37,51,79) per law; 400 training, 400 independent validation, 800 independent test and 800 independent oracle pairs per seed. All models release 800 pairs. All solution snapshots are computed with the same conservative reference discretisation. The training sample alone determines coordinate means, standard deviations, the POD basis and the field scale. Validation determines settings; test data are not used in fitting or selection. The replication, rather than a node or generated scenario, is the unit of comparison.

## Reduced representation and models

Centred proper orthogonal decomposition (POD) is obtained from the SVD of the training interior fields. The first five right singular vectors define an orthonormal basis; the basis signs are fixed by their largest absolute entries. Decode the field as training mean plus the five basis vectors times the generated coefficients, with exact zero boundary values appended. This is an affine reduced space; membership guarantees the homogeneous boundary condition but not the governing equation for a particular material.

The direct statistical generators fit the nine-dimensional vector of four material coefficients and five POD coordinates, standardised coordinate by coordinate. They generate both parts jointly. Their selection uses the latent-space energy V-statistic divided by sqrt(9), not the held-out physical-space joint discrepancy. No residual term is added to the transport loss.

- **Gaussian-POD:** moment-matched joint Gaussian with covariance ridge 1e-5, the source of the flows.
- **GMM-POD:** full-covariance Gaussian mixtures with 1,2,4,8 components, covariance ridge 1e-5, three EM initialisations and convergence required; component count selected by independent latent validation energy.
- **Mean-only-POD / LGT-POD:** matched RBF/Nyström transport with 32 training landmarks refreshed uniformly per attempt, Gram stabiliser 1e-9 and feature covariance ridge 1e-4. Five bandwidth stages from the median training pairwise distance to 0.20 times that value, five attempts per stage. The Bures covariance correction is present only in LGT. Backtracking checks descent for the current landmarks; it does not establish monotonicity of one global objective. Both flows use the same 400-particle fitting/probe clouds, landmark seed and independent final Gaussian source draws. Select an accepted-step checkpoint, including zero, by validation latent energy.
- **GMM-GP:** take the same material draws as GMM-POD, discard its sampled POD coefficients and predict new coefficients from a Gaussian process regression mean. Training fits five standardised outputs with a shared fixed RBF kernel, alpha=1e-6 and no likelihood optimisation. Select the length scale from 0.5,1,2,4 by unscaled coefficient validation MSE (equivalent to minimising squared reconstructed-field error up to the independent truncation term). This is a deterministic mean emulator; there is no GP posterior-uncertainty sampling. The random material draws provide the propagated uncertainty.
- **GMM-solve:** keep exactly the same material draws as GMM-POD/GMM-GP and compute the full discrete solution. This is a solver-based comparator rather than a statistical field emulator.
- **LGT-Galerkin:** keep exactly the same material draws as LGT-POD and replace their generated POD coefficients with the affine Galerkin solution for those materials. If Phi denotes the interior POD basis and m the mean field, solve `Phi^T A(theta) Phi c = Phi^T (f-A(theta)m)` in the reduced space, with the equivalent h-scaled weak form in the code. Since the operator is symmetric positive definite, the Galerkin field minimises the material-dependent energy-norm error within that affine space. Its residual is orthogonal to the basis, not necessarily zero everywhere. It does not impose global conservation or work balance independently.
- **LGT-solve:** keep the same LGT material draws and compute the full discrete solution, discarding the original generated POD coefficients. This guarantees discrete consistency, not correct material distribution or continuous-PDE accuracy.
- **Oracle-POD / Oracle-solve:** independent draws from the true material distribution and their actual reference fields, projected into POD or left uncompressed, respectively. The projection is the closest field in the affine space in Euclidean L2; it is not an exact PDE solution. The oracle is a finite-sample reference, not a guaranteed empirical lower bound on discrepancies.

The GMM and LGT decoder comparisons are paired, using unchanged material draws. Replacing the decoded field can improve physical consistency while worsening the joint discrepancy if the fitted material distribution is imperfect. All reported models share exact boundary enforcement. No comparison of timing or computational advantage is claimed; in this one-dimensional problem the full solver is particularly cheap. The models use different tuning budgets and the candidate grids are exploratory rather than optimally tuned.

## Evaluation and evidence

All quantities are computed in `experiment.py` and recorded in `results.csv` (100 model/seed/process rows) and `output.txt`.

- **Joint energy:** energy V-statistic on the first 400 generated and held-out pairs, concatenating standardised material coefficients divided by sqrt(4) and interior solution values divided by sqrt(63) times the inverse training field scale. The field scale is the RMS of deviations of training interior fields from their spatially varying sample mean. This gives fixed block normalisation, not a theorem about equal contribution of each block. **Field energy** uses only the same scaled field block. The joint and latent validation metrics are deliberately different.
- **QoI:** trapezoidal spatial mean of the solution (unit interval), in original units. `qoi_w1` is the univariate empirical Wasserstein-1 discrepancy against independent held-out QoIs. `qoi_mass_error` is the absolute error from 90% of the fraction of independent test QoIs inside the generated central 90% interval; `qoi_width` is the interval width. These are unconditional distribution diagnostics at the specified material law, not conditional prediction coverage or a simultaneous field confidence region.
- **Paired relative L2:** average over all 800 generated pairs of `||u_generated-u_reference(theta_generated)||_2/||u_reference(theta_generated)||_2`. The paired solve uses each generated material, not a randomly selected test field. The mesh spacing cancels in the relative uniform-grid L2 norm.
- **Residual:** average norm of `A(theta_generated)u_generated-f` divided by the norm of f, across generated pairs. The discrete strong residual is evaluated on all interior nodes. Differentiation can amplify errors that are small in L2.
- **Flux balance:** average absolute global flux imbalance divided by `|h sum_i f_i|`. **Work balance:** average absolute difference of discrete dissipation and forcing work divided by `max(|work|,1e-12)`; values can be large if forcing work is close to zero. **Boundary:** maximum absolute generated endpoint value. The full-solve comparators have zero paired L2 by construction and residual/balance errors at floating-point precision, not exact continuous solutions.

All metrics are lower-is-better discrepancies except QoI width, which must be considered together with mass error. The source and test pairs are independent; only the decoder comparisons and paired physical reference calculations intentionally reuse the same material draws.

## Findings and limitations

On the mixture material law, LGT-POD reduces joint energy from 0.0417542 (mean-only) to 0.0214468, mean paired relative L2 from 0.399778 to 0.182332, and relative residual from 2.03824 to 0.871929. All three improvements occur in each of the five seeds. GMM-POD has lower mean joint energy (0.0104677), paired L2 (0.0568839) and residual (0.386953) than LGT-POD. The covariance correction helps the matched flow, but this is not a general superiority result.

For exactly the same LGT-generated materials, Galerkin reconstruction reduces mean paired L2 from 18.23% to 0.932% and relative residual from 0.871929 to 0.172322; the full solve gives zero paired L2 and mean discrete residual approximately 5.4e-14. Yet joint energy increases from 0.0214468 to 0.0242207 (Galerkin) or 0.0242444 (full solve). The spatial-mean QoI discrepancy also increases on average. This does not mean physical consistency is undesirable; the physically invalid statistical fields may compensate for errors in the generated material law under the finite-sample metric. The experiment does not isolate a causal decomposition of that discrepancy or establish that a correction must worsen fidelity in general. In the Gaussian material law the full-solve correction instead reduces mean joint energy (0.0135668 to 0.0119879).

Oracle-POD itself has nonzero residual despite small L2 projection error (0.004781 L2 and 0.244049 residual on the mixture law). The LGT Galerkin solution minimises energy-norm error in the POD space, not necessarily L2 or strong residual. GMM-GP is a strong reduced-field baseline (0.005192 mean paired L2 on mixture material) but also has nonzero residual. All endpoint errors are exactly zero by the decoder design; this does not establish equation satisfaction. The two full-solve models guarantee discrete consistency for each of their sampled materials, yet their different joint discrepancies show that solving the PDE does not correct a misspecified parameter distribution.

This is one low-dimensional, steady elliptic equation, one grid and one reduced rank; five-seed summaries are descriptive, not statistical-significance claims. No GP posterior uncertainty quantification, learned operator across arbitrary forcing/boundary conditions, high-dimensional PDE, mesh-refinement validation, privacy, PINN/neural operator, or timing advantage is established. Higher-dimensional material fields, time-dependent PDEs, conditioning on measured data, joint uncertainty regions, rank/mesh sensitivity and comparison with efficient reduced operators remain follow-up work. The synthetic benchmark has no data registry or platform dependency. The real-data validation below uses measured materials projected on the same four-term law.

## Real-data validation

Added in December 2026. The synthetic benchmark above and its results are unchanged. The design was frozen in [REAL_DATA_DESIGN.md](REAL_DATA_DESIGN.md) at commit [49ac2ae](https://github.com/DiogoRibeiro7/Medium-Blog/blob/49ac2ae8b1b8bc18a0698b4b22363bea2eea2dde/lgt-pde-solutions/REAL_DATA_DESIGN.md), before any material, solution or generator was computed from the data.

**Data.** FORCE 2020 well logs from the Norwegian continental shelf (Bormann, Aursand, Dilib, Manral and Dischington 2020, doi:10.5281/zenodo.4351156, logs from the Norwegian government under NLOD 2.0, competition data CC BY 4.0), the two test files of the competition repository at commit `c8d01ee92c1c8e1ecba36f96cca6ea7b689338a1`, 20 wells, pinned in [data_sources/force-2020-lgt-pde-solutions.json](../data_sources/force-2020-lgt-pde-solutions.json) and registered in the [data registry](https://github.com/DiogoRibeiro7/data) as `external/force-2020-well-logs-test-wells`. Only well, depth and deep resistivity are used. Each material is a 64-sample window of log-conductivity (1/resistivity) with regular 0.152 m steps, projected on the four-term law of the benchmark: 4,021 windows. Five seeds permute the windows into 400 training, 400 validation, 800 test and 800 oracle materials. Everything after the materials is the unchanged `run` loop.

**Results** (`real-output.txt`, `real-results.tsv`, every window's coefficients in `real-materials.tsv`):

- The four-term projection explains 0.616 of the within-window variance of log-conductivity, pooled (median window 0.525). The real law is wider than the synthetic ones: the constant coefficient has standard deviation 1.18, the others 0.13 to 0.22.
- Joint energy, five-split means: Oracle-POD 0.0067, GMM-GP 0.0118, GMM-solve 0.0120, GMM-POD 0.0123, LGT-Galerkin and LGT-solve 0.0152, LGT-POD 0.0192, Mean-only-POD 0.0299, Gaussian-POD 0.207.
- LGT-POD beats Mean-only-POD in all five splits on joint energy, paired relative L2 and residual, and loses to GMM-POD in all five on all three. Both flows stopped at or next to the step budget (23 to 25 of 25), and the mixture chose eight components in four splits.
- The POD decoders are physically inconsistent on these materials: paired relative L2 is 35.7 for LGT-POD, 42.1 for Mean-only-POD and 1.04 for GMM-POD. Solving or projecting on the generated material repairs it (LGT-Galerkin 0.0054, the solves exactly zero), as in the synthetic benchmark.

So the covariance term still improves the matched means-only flow and the mixture still beats LGT, here by a wider margin, and physical consistency still comes from the solver-based decoders. The materials are projections of the logs, not the logs themselves. Neighbouring windows of one well can fall in different sets, and the five seeds are repeated partitions of one pool. The flows reaching the budget means their scores are not converged values. No deviations from the design.

**Reproduce.** `cp real-results.tsv expected.tsv` and `cp real-materials.tsv expected-materials.tsv`, then `python real_data.py > real-output.txt` and `python verify_real.py expected.tsv real-results.tsv expected-materials.tsv real-materials.tsv`. `tests/test_real_data.py` checks the window rule (gaps, missing values, irregular steps) and the projection offline. Figures: `figures/real-materials.png` and `figures/real-scores.png`, with print versions in `figures/print/`. `real_data.py` fixes its numerical environment before NumPy loads (NumPy without its AVX-512 kernels, OpenBLAS on its Haswell kernels, one thread), so the tables are the same on Intel and AMD machines with AVX2. Two local runs on 14 December 2026 gave byte-identical tables and printed output.

## Reproduction

Python 3.13 (local run: 3.13.5), dependencies pinned in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
cp results.csv expected.csv
python experiment.py > reproduced.txt
python verify_results.py expected.csv results.csv
```

On Windows PowerShell, set `$env:OPENBLAS_NUM_THREADS = '1'`, `$env:OMP_NUM_THREADS = '1'` and `$env:MKL_NUM_THREADS = '1'`. The eight numerical tests check conductivity, the independently assembled full system, exact discrete conservation and work balance, POD orthogonality and projection, Galerkin residual orthogonality and energy optimality, physical metrics on exact and perturbed fields, scaling, and Bures map/descent. The second local run reproduced all 100 rows and the printed summary byte for byte. CI checks exact identifiers and selected settings and numerical agreement (absolute tolerance 5e-6, relative tolerance 1e-6), and requires all three figures to be regenerated. Cross-runner validation is separate.

**Runner CPUs.** The synthetic tables above were produced with AVX-512 kernels (NumPy, and OpenBLAS on its SkylakeX kernels). They reproduce exactly under those kernels (`OPENBLAS_CORETYPE=SkylakeX` on an AVX-512 machine) but not bit for bit on AVX2-only machines, where some printed values change. The workflow therefore compares the synthetic tables only on runners with AVX-512 and otherwise runs the benchmark and records a notice. The real-data tables are compared on every runner.

- `experiment.py`: material DGPs, conservative reference, POD and Galerkin, GMM/GP, evaluation and plots.
- `flow.py`: matched finite RBF flow, adapted from Part 7.
- `tests/test_experiment.py`, `verify_results.py`, `results.csv`, `output.txt`: reference evidence and verification.
- `real_data.py`, `tests/test_real_data.py`, `verify_real.py`, `real-results.tsv`, `real-materials.tsv`, `real-output.txt`, `figures/real-*.png`: the real-data validation.
- `figures/distribution-fidelity.png`, `figures/physics-consistency.png`, `figures/paired-solutions.png`: original figures. The logarithmic physics figure floors plotted values at 1e-14; this floor is not applied in the CSV or summary.

## Print figures

`figures_print.py` draws the original figures again for print, as `figures/print/<name>.pdf` (distribution-fidelity, physics-consistency and paired-solutions): 4.6 inches wide, 7 pt type, no title or credit, readable in greyscale. `experiment.py` calls it after the Medium figures, with the same results and draws, so the PNGs in `figures/`, the tables and the printed output are unchanged, and CI checks that each PDF is produced. Added on 17 December 2026 for the book edition of the series.

The real-data stage draws its own print figures in `real_data.py`. On 17 December 2026 the print layout of `real-materials` was revised: one legend above the three panels instead of two inside them, which covered the curves and were cut off, the y label on the first window only and a shorter title over the coefficients. The PDFs were redrawn by a full rerun of `real_data.py`, whose results and printed summary matched the committed ones. The Medium PNGs are unchanged.

