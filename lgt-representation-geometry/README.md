# Beyond fixed kernels: adaptive representation geometry and lifting-ratio optimisation

Public research companion for Part 11 of *Generative Modelling Beyond Neural Networks*. The editorial manuscript belongs in the separate private `research-articles-medium` repository. The transport is inspired by Raffo, Santoro and Panaretos, [Generative Flows via Lifted Gaussian Transport](https://arxiv.org/abs/2612.06580), arXiv:2612.06580v1 (2026), especially Proposition 3, equations (8), (10) and the energy-dissipation discussion in Proposition 4. `flow.py` adapts the [Part 10 finite RBF implementation](https://github.com/DiogoRibeiro7/Medium-Blog/tree/lgt-regularisation-v1/lgt-regularisation). The adaptive rules, diagnostics and experiment here are independently specified, not results from the preprint.

## Research question and mathematical construction

Does selecting a kernel by the fraction of prescribed feature displacement realised by forward matching improve independent fidelity? Does guarding against a small absolute displacement help? Can a representation with apparently good alignment still fail to discriminate distributions?

For fixed landmarks L and RBF bandwidth sigma, construct finite feature coordinates with `W=(K+1e-9 I)^(-1/2)`, where `K` is the unregularised landmark Gram. The empirical source and target feature covariances receive ridge `1e-3`. The Bures map is `A=S^(-1/2)(S^(1/2) T S^(1/2))^(1/2)S^(-1/2)`. The desired finite-coordinate field is `v(x)=m_t-m_s+(A-I)(W k_L(x)-m_s)`. Its represented RKHS field uses coefficients `alpha(x)=W v(x)=a+C k_L(x)` at the landmarks. The full RBF pullback metric is `G=sigma^(-2) I`, and the forward-matching velocity is `b(x)=sum_l alpha_l(x) k(x,L_l)(L_l-x)`.

We measure the following **at the current fitting cloud before the attempted update**, not on the probe or release:

- Desired power D: average `alpha(x)^T K alpha(x)`, the squared norm of the represented RKHS field, using the **unregularised** K for its actual norm. The Gram ridge affects the coefficients, so this is not simply the squared norm of the regularised finite coordinate vector.
- Projected power J: average `||b(x)||^2/sigma^2`, the squared norm captured by the full RKHS tangent projection.
- Weighted lifting ratio eta = J/D. With a fixed field and exact arithmetic, `0 <= J <= D`. This is the ratio of sums (equivalently of sample averages), not the arithmetic mean of pointwise ratios. If D <= 1e-14 the ratio is assigned zero for selection, and tiny roundoff at the upper bound is clipped. No fitted field with an undefined ratio is claimed to achieve perfect alignment.

For a fixed finite feature map, the first variation of the regularised finite-coordinate objective along the fitted field equals `-J`; the independent centred finite-difference test checks this identity for both mean-only and Bures cases. This does not imply a common objective across widths or landmarks, a global convergence rate for the discrete adaptive procedure, or independent population improvement. The finite-rank/ridge implementation and full-kernel metric differ from using the exact metric of a truncated feature map. The ratio is the geometry of the actual represented field in the full RBF RKHS, not an exact infinite-dimensional transport between unapproximated lifts.

A flat linear feature map has full tangent alignment for nonzero prescribed displacements, but cannot distinguish distributions with equal means and covariances (a two-point +/-1 law and an equally weighted sample at -sqrt(2),0,0,+sqrt(2) are a counterexample). If the desired displacement is zero, a ratio is undefined. Thus large alignment alone is not a guarantee of distribution discrimination. This argument is also consistent with the paper's linear-kernel example.

## Data, pairing and selection design

Two known iid target laws, in dimensions 2 and 8, five independently seeded replications (11,23,37,51,79) per process/dimension cell. The 20 groups have distinct random substreams, fresh relative to Part 10; the dimensions are not paired or nested. Within each group, all paths share training, validation, test, source fitting/probe/release noise and the 24-landmark index sets refreshed per attempted step.

- Gaussian: independent standard normals except `X2=0.65 Z1+0.75 Z2`.
- Mixture: `X1 ~ 0.85 N(-1.5,0.45²)+0.15 N(2.5,0.55²)`, `X2=0.45 X1²+0.30 Z2`, independent standard normal noise. In d=8, the remaining six coordinates are independent standard normal nuisance variables. The mixture labels are not available to the generators. True positive sign-region probability is `0.85 Phi(-1.5/0.45)+0.15 Phi(2.5/0.55)`; Gaussian 0.5. This measures a sign-region mass, not complete mode coverage.

Each group has 256 training, 512 independent validation, 512 independent test and 256 independent oracle rows. Means and standard deviations are estimated from training only. The fitted Gaussian source has population-normalised sample covariance plus ridge `1e-5` in standardised coordinates. Source fitting cloud 192, probe 256, final release 256, independently drawn conditional on source fit. Only fitting particles determine the fields and adaptive width choices. The probe selects checkpoints by validation energy. Final release draws are not used in fitting or selection. No copy-avoidance criterion is used.

## Path policies and classical comparators

All paths have the same maximum of 12 attempted updates, checkpoints at 4/8/12 (zero is separately available for validation selection), same rank 24, feature ridge 1e-3, Gram ridge 1e-9. Candidate bandwidths are `{0.2,0.5,1,2,4}` times the median training pairwise distance. The candidate width set, guard and all budgets are fixed exploratory design choices.

- **Fixed 0.2/0.5/1/2/4:** five separate fixed-width full LGT paths.
- **Annealed LGT:** prespecified 1, 0.5, 0.2 multipliers, four attempts at each stage.
- **Annealed mean-only:** same schedule and source, removes the Bures covariance term. The alignment diagnostic now concerns the mean displacement, so it is not the same prescribed field as full LGT.
- **Ratio:** at each attempt construct five candidate fields using the current fitting cloud and same landmarks. Choose largest eta.
- **Guarded ratio:** discard candidates with D below half the maximum D among the five, then maximise eta over the remaining candidates. This is a relative displacement guard, not a proof of characteristic discrimination or a validated optimal threshold.
- **Projected power:** choose largest J. This maximises the estimated instantaneous local descent magnitude among the candidates in their respective metrics/objectives, not the descent of a shared objective or a test-energy guarantee.

Ties prefer the smaller width. Only the chosen field is used for the update. Backtracking starts at step size one, checks descent of the current regularised finite-feature objective, and halves up to 12 trials. Failed attempts consume the budget. The same accepted step advances fitting, probe and release clouds separately. With refreshed landmarks and widths this is not monotonicity of one fixed global objective. All 2,400 attempted updates were accepted at step size one in this grid; no numerical-instability regime is observed.

Each path has one independent validation-selected checkpoint, with the shared Gaussian zero-step option eligible. **Fixed best** additionally selects from all 15 positive fixed-width checkpoints and zero, using validation energy only. Ties prefer shorter paths, then lexicographic method label. Fixed best searches more validation candidates. At the maximum budget, each adaptive path constructs 60 candidate fields and all five fixed paths together also construct 60 candidate fields (excluding extra diagnostics). Fixed/annealed single paths construct 12. These counts do not equal matched wall-clock or floating-point-operation cost: candidate fitting, backtracking and validation workloads differ. There is no runtime comparison.

Classical controls: moment-matched source Gaussian; GMM with full covariance, 1/2/4/8 components, ridge 1e-5, three EM initialisations, 400 iteration limit, convergence required, selected by independent validation energy; isotropic Gaussian KDE with bandwidth selected from .10/.20/.40/.80, using common candidate probe noise and independent final draws; independent oracle. The oracle is a finite-sample reference, not a guaranteed empirical lower bound. No neural or alternative-source comparison is claimed.

## Independent representation discrimination

For each group generate 24 triples of independent 32-row reference, normal and alternative blocks, separate from the training, validation and generative-test samples. The alternative replaces coordinate two by an independent population draw of that coordinate; all one-coordinate marginals are preserved while the dependence between coordinates one and two is removed. Use the same independent triples for all representations within a group. For every landmark set and candidate width compute the squared difference of finite feature means (MMD V-statistic) for each null/reference and alternative/reference pair. Record the mean null and alternative scores and the ROC AUC of the 24 alternative scores against the 24 null scores. These values never participate in fit or model selection. Each score pair shares a reference block, and representations reuse the same blocks. AUC is a descriptive diagnostic of one particular finite-feature discrimination task, not a calibrated two-sample test, universal discriminative power, or proof of information loss in the full characteristic RBF kernel.

For each path, aggregate pre-update step diagnostics through its checkpoint: arithmetic means of width, eta, D, J and discrimination AUC; also record `pooled_ratio=sum(J)/sum(D)` as a descriptive across-step power-weighted summary. Different steps can use different representations, so neither aggregate is a continuous-time dissipation identity. Geometry fields are zero placeholders for non-flow controls or zero-step selections, where alignment and representation discrimination are not applicable. The independent discrimination scores use finite-coordinate means, while the ratio uses the actual RKHS norm of the represented field. This distinction is intentional.

## Evaluation and evidence

All energy statistics are empirical V-statistics, including within-sample diagonals, divided by the square root of the evaluated dimension. Global test energy compares the 256 release rows against 512 independent test rows in all standardised coordinates. Structured energy evaluates only the first two coordinates, divided by sqrt(2), using the same rows and scaling. For d=2 both metrics coincide. Validation energy compares probe to the 512 independent validation rows and is the only checkpoint/model selection objective. Training energy compares release to 256 training rows; it is not sample-count matched to the 512-row test energy. We do not report the subtraction as a generalisation-gap estimate.

Sign-mass error is the absolute error of the original-coordinate positive first-coordinate probability. Proximity is the fraction of released rows whose training nearest-neighbour distance is below the fifth percentile of validation-to-training distances. Exact fraction is at distance <= 1e-10. These are descriptive proximity diagnostics, not membership inference or privacy guarantees. The current benchmark does not run a membership attack.

Evidence: 680 checkpoint/control rows (`results.csv`, 20 groups x 34 rows), 220 selection records (`selected.csv`, 20 x 11 policies; duplicate corresponding checkpoint/control evidence), 2,400 attempted-step rows (`steps.csv`, 20 x 10 paths x 12 attempts), 100 initial candidate rows (`initial.csv`, 20 x 5 widths), plus `output.txt`. The 200 fitted paths share data and noise within each group. Five seeds in each of four cells are the replication units, not the step/selection/configuration records. Step logs describe the chosen field, not all rejected candidate fields. No formal significance or optimally tuned result is claimed.

## Findings and interpretation

At the common initial mixture cloud in d=8, mean weighted ratio increases from 0.333043 at width multiplier 1 to 0.817070 at width 4; desired power falls from 0.0116303 to 0.00041738 and projected power from 0.00387318 to 0.000341288. This is a direct example of higher relative alignment but smaller absolute projection. The broad width can make a weak prescribed displacement easier to realise. In the 2D Gaussian control, initial ratio rises from 0.497826 (width 1) to 0.895656 (width 4), but independent discrimination AUC falls from 0.696875 to 0.481250. In the 2D mixture, initial discrimination AUC is 0.785417 at width 0.5 and 0.601389 at width 4. In d=8 these finite-feature dependence discrimination diagnostics remain near chance on average across widths; this does not establish that the characteristic full kernel has become non-discriminative.

At 12 attempted steps on the 2D mixture, pure ratio selection obtains mean ratio 0.429934 and global/structured test energy 0.0205541, better than annealed LGT (ratio 0.202413, energy 0.0314466) and guarded ratio (0.331296, 0.0242026). In 8D the ordering changes: pure ratio has mean ratio 0.314677, structured energy 0.0512329; guarded ratio has lower ratio 0.187972 but better structured energy 0.0397143. The projected-power policy has 0.183620/0.0414826. Pure ratio chooses broader widths on average (2.525 versus 0.608333 for guarded) and lower mean projected power (0.000493365 versus 0.00136771). The result is a counterexample to a universal claim that better alignment necessarily improves held-out fidelity, not a causal explanation of the relative performance.

Validation-selected 2D mixture: fixed best energy 0.0201444, pure ratio 0.0206578, guarded ratio 0.0242026, projected power 0.0246264, annealed full 0.0310906, annealed means-only 0.0297613. The GMM and KDE remain stronger on global energy (0.00786812 and 0.0139902). In 8D mixture, fixed best global energy 0.0112351, pure ratio 0.0127592, guarded ratio 0.0129417, projected power 0.0127393; GMM 0.0108816, KDE 0.011214. Fixed best structured energy 0.061228 versus pure ratio 0.0893523 and guarded ratio 0.0755769. Many selected adaptive paths retain the Gaussian zero-step option. The selected global score can hide errors in the structured subspace: the source has 8D mixture energy 0.013317 but structured energy 0.102904. KDE obtains small structured energy 0.00970199 while 99.61% of its 8D mixture release is close to training by the specified diagnostic; no privacy conclusion follows. All comparisons are descriptive five-seed averages.

The main finding is that the lifting ratio, absolute projected power, finite-feature discrimination and independent fidelity measure different properties. Neither maximising alignment nor guarding it by displacement establishes generalisation. The guard is one heuristic tested here, not a solution to representation learning.

## Limitations

Two target laws, two dimensions, fixed training/particle sizes, one covariance ridge/rank, five bandwidth choices, one guard level, 12 attempts and five seeds. The high-dimensional setting adds independent nuisance coordinates; it is not a study of arbitrary high-dimensional geometry. The discrimination task is one dependence perturbation with 24 small block pairs per group. No formal significance, general convergence, optimal adaptive representation, numerical-instability, runtime or privacy conclusion from the synthetic benchmark (the real-data validation below adds one real table). No learned neural features, anisotropic kernels, actual tangent metric of the truncated map, alternative source family or full-kernel Bures transport is evaluated. Adaptive width choice uses fitting geometry rather than a held-out discrimination objective; a follow-up could develop such a rule with a separate design split and fresh final evaluation. Part 12 will compare methods across tasks with matched computational/tuning budgets where feasible.

## Real-data validation

Added in December 2026. The synthetic benchmark above and its results are unchanged. The design was frozen in [REAL_DATA_DESIGN.md](REAL_DATA_DESIGN.md) at commit [49ac2ae](https://github.com/DiogoRibeiro7/Medium-Blog/blob/49ac2ae8b1b8bc18a0698b4b22363bea2eea2dde/lgt-representation-geometry/REAL_DATA_DESIGN.md), before any path, control or discrimination test was run on the data.

**Data.** The same California housing pool and features as the real-data validation of Part 10 (Pace and Barry 1997, Géron's `handson-ml2` copy at commit `7b7e23e7267356f8355580877eff98c43cda1bd0`), pinned in [data_sources/california-housing-lgt-representation-geometry.json](../data_sources/california-housing-lgt-representation-geometry.json). Dimensions 2 and 8, five seeds each. In each group the training (256), validation, test, oracle and discrimination rows are disjoint slices of one permutation of the pool. The discrimination alternative takes latitude from independent rows, which keeps every marginal and removes the link between longitude and latitude. Everything else is the unchanged `run` loop.

**Results** (`real-output.txt`, `real-results.tsv`, `real-selected.tsv`, `real-steps.tsv`, `real-initial.tsv`):

- Initial alignment in two dimensions: as the width multiplier grows from 0.2 to 4 the lifting ratio rises from 0.243 to 0.576 while the desired power falls from 0.224 to 0.0012, and the discrimination AUC is 0.868, 0.948, 0.940, 0.777 and 0.647. The widths with the highest ratio are the ones that discriminate the real map from the shuffled one worst, as on the synthetic laws.
- Validation-selected test energy in two dimensions: annealed LGT 0.00755, guarded ratio 0.00783, best fixed width 0.00826, projected power 0.00863, pure ratio 0.00892, annealed means-only 0.0132, kernel density 0.0093, mixture 0.0160, oracle rows 0.0040. Pure-ratio selection drives the width up (mean 2.42 against 0.48 for the guarded rule) and has the highest ratio (0.514) but the worst fidelity of the adaptive LGT policies.
- In eight dimensions the best fixed width is best among the transport policies (0.0148), then annealed LGT (0.0167), guarded ratio (0.0168), projected power (0.0171), pure ratio (0.0178) and annealed means-only (0.0179). The kernel density estimate is better (0.0128) but 83% of its release is close to training rows, and the mixture is at 0.0172. In the longitude-latitude subspace every transport policy is poor (structured energy 0.044 to 0.075 against 0.015 for the kernel density and 0.009 for the oracle rows), and several adaptive policies kept the Gaussian source in two of five seeds.
- The eight-dimensional discrimination AUC is between 0.47 and 0.54 at every width: the finite features cannot tell the real map from one without the longitude-latitude link.
- 1,200 attempted updates, none rejected, no backtracking.

The synthetic finding holds on these data: the lifting ratio, discrimination and independent fidelity measure different things, and maximising the ratio does not select the most faithful path. The covariance term matters here (annealed LGT against annealed means-only). The ranking of the adaptive rules is not the synthetic one: on the synthetic two-dimensional mixture pure ratio selection was the best adaptive rule, here it is the worst. Groups overlap, so five seeds are repeated draws from one table. No significance claims.

**Deviation from the design.** The same as in Part 10: longitude is negative everywhere, so only columns that are logged or divide another must be positive. The 207 rows with a missing bedroom count are removed, leaving 20,433 block groups. Results are written as tab-separated files.

**Reproduce.** Copy the four committed `real-*.tsv` tables to `expected-*.tsv`, then `python real_data.py > real-output.txt` and `python verify_real.py` with each expected/actual pair. `tests/test_real_data.py` checks that the group slices fit in the pool and the region-mass error offline. Figures: `figures/real-selected.png` and `figures/real-widths.png`, with print versions in `figures/print/`. `real_data.py` fixes its numerical environment before NumPy loads (NumPy without its AVX-512 kernels, OpenBLAS on its Haswell kernels, one thread), so the tables are the same on Intel and AMD machines with AVX2. Two local runs on 14 December 2026 gave byte-identical tables and printed output.

## Reproduction

Python 3.13 (local run 3.13.5); pinned dependencies in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
mkdir -p expected
cp results.csv selected.csv steps.csv initial.csv expected/
python experiment.py > reproduced.txt
python verify_results.py expected .
```

On Windows PowerShell, set the three thread environment variables with `$env:OPENBLAS_NUM_THREADS = '1'`, `$env:OMP_NUM_THREADS = '1'`, `$env:MKL_NUM_THREADS = '1'`. Nine tests cover a single-landmark analytic ratio, full Gram norm and finite-difference kernel projection, Bures identities and projection bound, objective directional derivative/local descent, adaptive rules, dependence-alternative construction, validation-only selection, structured energy and linear moment blindness. Two full executions reproduced the four CSVs and printed summary byte for byte; the final plot-formatting rerun preserved all evidence. CI checks the four expected row counts, exact identifiers/decisions and numeric agreement (absolute tolerance 5e-6, relative tolerance 1e-6), and requires all four figures. Local evidence and hosted cross-runner validation are distinct. The synthetic benchmark needs no external data or credentials.

**Runner CPUs.** The synthetic tables above were produced with AVX-512 kernels (NumPy, and OpenBLAS on its SkylakeX kernels). They reproduce exactly under those kernels (`OPENBLAS_CORETYPE=SkylakeX` on an AVX-512 machine) but not bit for bit on AVX2-only machines, where some values change. The workflow therefore compares the synthetic tables only on runners with AVX-512 and otherwise runs the benchmark and records a notice. The real-data tables are compared on every runner.

- `experiment.py`, `flow.py`: benchmark and finite-field geometry.
- `tests/test_experiment.py`, `verify_results.py`: numerical/protocol checks and verification.
- `results.csv`, `selected.csv`, `steps.csv`, `initial.csv`, `output.txt`: deterministic evidence.
- `real_data.py`, `tests/test_real_data.py`, `verify_real.py`, `real-results.tsv`, `real-selected.tsv`, `real-steps.tsv`, `real-initial.tsv`, `real-output.txt`, `figures/real-*.png`: the real-data validation.
- `figures/alignment-scale.png`: initial weighted ratio, desired power and independent finite-feature discrimination AUC across widths.
- `figures/adaptive-widths.png`: seed-averaged width trajectories.
- `figures/alignment-fidelity.png`: terminal mean ratio versus structured held-out energy; seed-level points.
- `figures/validation-fidelity.png`: validation-selected policies and fixed controls, seed-level global energy.

## Print figures

`figures_print.py` draws the original figures again for print, as `figures/print/<name>.pdf` (alignment-scale, adaptive-widths, alignment-fidelity and validation-fidelity): 4.6 inches wide, 7 pt type, no title or credit, readable in greyscale. `experiment.py` calls it after the Medium figures, with the same results and draws, so the PNGs in `figures/`, the tables and the printed output are unchanged, and CI checks that each PDF is produced. Added on 17 December 2026 for the book edition of the series.
