# Lifted Gaussian transport: comparative empirical assessment

Phase A of Part 12 of *Generative Modelling Beyond Neural Networks*. This is a retrospective, reproducible synthesis of the eleven completed independent synthetic companions. The new, matched-budget benchmark is a separate Phase B described in [BENCHMARK_PROTOCOL.md](BENCHMARK_PROTOCOL.md). The initial unconditional benchmark completed on hosted CI. [Evidence review](EVIDENCE_REVIEW.md) documents the independently audited first-run artifact and immutable lock. All original files are committed under [evidence/](evidence/). No new claim of compute-matched superiority, neural superiority or real-data performance is made. Phase C, in [neural-extension/](neural-extension/README.md), adds a spline flow and a diffusion model to the same benchmark.

## Research question

Which findings are consistent with a useful covariance correction or representation policy, and where do simpler or domain-specific alternatives remain stronger? Compare within each original task, data-generating process, evaluation metric and stated selection policy. Do not rank all applications by a pooled percentage of wins: the metrics, data, tuning freedom, independent units and computational costs differ.

## Immutable evidence

[sources.json](sources.json) pins all eleven v1 companion releases by both commit and exact Git blob for 12 historical files (2,096 parsed source rows, including reused selected checkpoints). Files remain in the original repository history; no copied datasets, new acquisition, registry or data-platform dependency. Part 1 has only the printed per-seed evidence at rounded precision. All other inputs are the original committed CSVs. Part 11 includes separate selected and terminal evidence, and Part 10 uses the selected policy records.

[comparison-plan.json](comparison-plan.json) is an explicit retrospective inventory, not a prospectively registered hypothesis test. It specifies focal policies, comparators, groups, stages, metric transformations, directions and independent-unit counts. The comparison plan was authored after the original results were known. It does not choose a best comparator from held-out test results.

[contrasts.csv](contrasts.csv) contains 1,475 descriptive comparisons across eleven parts. Source-specific comparison counts: Part 1: 4; Part 2: 56; Part 3: 170; Part 4: 126; Part 5: 84; Part 6: 96; Part 7: 135; Part 8: 80; Part 9: 400; Part 10: 112; Part 11: 212. Repeated comparisons are not independent replications.

- Each seeded contrast pairs the exact same seed within the original experimental cell and averages the metric and raw focal-minus-baseline difference over those units. Three seeds for Part 1, five for each other seeded cell. No cross-study pairing of numerically identical seed labels.
- A win means a strictly better recorded metric according to its declared direction; ties use tolerance 1e-12 times max(1, absolute values). Counts are descriptive, not p-values or confidence intervals. The aggregate Part 3 comparison has one record per method/cell and intentionally no paired counts. Conditional detection uses the original eligible denominators; false alarms are available in separate null context rows.
- Part 9 reports nominally calibrated recall, AP, AUC and original prevalence-adjusted cost, with realised FPR as context. Equal nominal calibration does not imply identical realised FPR. Repeated FPR records across scenarios are not separate null experiments.
- Context metrics (including proximity, attack AUC, signed bias, actual FPR, interval width, attempts and geometry) are never counted as wins/losses. The Part 6 absolute relative tail errors and Part 5 absolute coverage errors are transformed per seed *before* aggregation; the signed bias remains a separate context metric. Gaussian tabular support-invalid values are explicitly not applicable (n=0). Exact-solver near-zero residual differences are context, not a meaningful ranking.
- Method comparisons use the original selection protocol, not an equal compute or tuning budget. LGT-POD and LGT-Galerkin differ in reconstruction; temporal versus level LGT differs in representation; early and terminal policies differ in search space. No common performance unit or statistical independence across contrasts is assumed.

## Selected findings

- Part 1, all, energy: LGT **0.010667**, Mean-only **0.014500** (3/0/0 paired wins/ties/losses for the focal policy).
- Part 2, process=VAR, energy: LGT-temporal **0.016305**, VAR-residual **0.011087** (0/0/5 paired wins/ties/losses for the focal policy).
- Part 3, rho=0.00000000;scenario=variance, conditional_detection: Lifted BW **0.64189**, Nystrom MMD **0.45085** (aggregate; no seed-level paired counts).
- Part 3, rho=0.00000000;scenario=correlation, conditional_detection: Lifted BW **0.18305**, Gaussian GLR **0.84797** (aggregate; no seed-level paired counts).
- Part 4, process=Nonlinear, energy: LGT **0.0062262**, VAE **0.023252** (5/0/0 paired wins/ties/losses for the focal policy).
- Part 4, process=Nonlinear, energy: LGT **0.0062262**, GMM **0.0035805** (0/0/5 paired wins/ties/losses for the focal policy).
- Part 5, process=Nonlinear, energy: Conditional LGT **0.49772**, Local resampling **0.49287** (1/0/4 paired wins/ties/losses for the focal policy).
- Part 6, process=Stress mixture, absolute_es99_relative_error: LGT-tail **0.12311**, Historical **0.095822** (2/0/3 paired wins/ties/losses for the focal policy).
- Part 7, case=Nonlinear-iid, predictive_energy: LGT **0.043057**, GMM **0.0043642** (0/0/5 paired wins/ties/losses for the focal policy).
- Part 8, process=Mixture material, joint_energy: LGT-Galerkin **0.024221**, LGT-POD **0.021447** (2/0/3 paired wins/ties/losses for the focal policy).
- Part 8, process=Mixture material, relative_l2: LGT-Galerkin **0.0093203**, LGT-POD **0.18233** (5/0/0 paired wins/ties/losses for the focal policy).
- Part 9, process=Nonlinear;scenario=context, tpr: Lifted BW **1.0000**, Nystrom MMD **0.13733** (5/0/0 paired wins/ties/losses for the focal policy).
- Part 9, process=Linear;scenario=cross, tpr: Lifted BW **0.054000**, Gaussian contrast **0.79533** (0/0/5 paired wins/ties/losses for the focal policy).
- Part 10, process=Mixture;dimension=8;n_train=128, test_energy: early/LGT **0.015649**, terminal/LGT **0.015971** (2/3/0 paired wins/ties/losses for the focal policy).
- Part 11, process=Mixture;dimension=8, structured_energy: Ratio **0.051233**, Guarded ratio **0.039714** (0/0/5 paired wins/ties/losses for the focal policy).
- Part 11, process=Mixture;dimension=2, structured_energy: Ratio **0.020554**, Guarded ratio **0.024203** (5/0/0 paired wins/ties/losses for the focal policy).

These are examples from the complete inventory, not a post-hoc scoring rule or a universal ranking. In particular, the covariance correction may improve a matched ablation while a strong classical comparator remains better. Generative fidelity, physical consistency, conditional forecasting, tail accuracy, anomaly detection and privacy are different objectives.

## Reproduce

Node.js 22+ and Git with full history are sufficient. From this folder:

```bash
node reproduce.mjs --check
```

The check resolves every pinned historical commit/path to its exact blob, verifies the Git object hash, parses strict row shapes, validates all unit pairings and reruns the 13 numerical/protocol checks. It compares the regenerated CSV byte for byte with the committed evidence. Run without `--check` to intentionally regenerate the CSV. No third-party packages, network calls, credentials or mutable source vintages are needed after checkout with full history.

Development validation: all 13 checks and all source row counts/pairings passed in the connector execution environment using the same pure aggregation functions used by the Node script. The evidence was generated directly from the pinned source files read from GitHub, checking returned blob identifiers. Hosted Git checkout reproduction passed alongside the fresh benchmark on [run 48048334297](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/48048334297).

## Phase B evidence and next step

The frozen unconditional design and implementation remain in [benchmark/](benchmark/README.md). [Evidence review](EVIDENCE_REVIEW.md) documents the completed run and independent audit, [the immutable lock](evidence-lock.json) pins the original artifact, and `verify_evidence.py` checks the frozen files and recomputes all summaries offline. The historical benchmark README describes the implementation-time status; this review is the later status record. The actual artifact files are preserved under [evidence/](evidence/), including the original figures. The smoke replay is not a second full-grid reproduction. The next step is editorial synthesis, with the remaining reproducibility limitation stated explicitly.

## Phase C: stronger neural baselines

[neural-extension/](neural-extension/README.md) adds a rational-quadratic spline coupling flow and a DDPM to the Phase B grid under a design frozen on 14 December 2026, and refits every Phase B family alongside them on the same runners. That refit is a second full-grid training of Phase B on different hardware: all 960 selections match the archived run and every primary metric agrees within 2.3 × 10⁻⁶. The flow beats LGT in 36 of 60 seed-level pairs in the large setting and the frozen DDPM in 26, but the DDPM sampler had a defect. A post hoc [revision C.1](neural-extension/revision-c1/README.md) that clips the predicted clean sample beats LGT in 42 of 60. The Phase B files above are unchanged.

## Real-data run

[real-data/](real-data/README.md) runs the ten families (Phase B, the Phase C flow and the C.1 diffusion sampler) on California housing, white wines and FORCE 2020 well logs, under a design frozen on 14 December 2026. On these tables the kernel density estimate beats LGT in 50 of 60 large-setting pairs and the Gaussian mixture in 42. LGT beats its Gaussian source, the VAE and the means-only flow, and loses to the flow in 38 pairs and to the diffusion model in 40. Neither neural family beats the kernel density estimate.

## Print figures

`print_figures.py` draws the two Phase B frontier figures again for print, as `figures/print/energy-frontier.pdf` and `figures/print/structured_energy-frontier.pdf`, from `evidence/summary.csv`: 4.6 inches wide, 7 pt type, no title, families told apart by marker and line style and the two settings by hollow and filled markers. The PDFs sit outside the hash-locked `evidence/` tree, which the script only reads, and the `lgt-comparative-assessment` workflow redraws and checks them. Added on 17 December 2026 for the book edition of the series.

The aggregators of `neural-extension/`, `neural-extension/revision-c1/` and `real-data/` save their figures to `evidence/figures/print/` at the 13-inch Medium size, which a book page would shrink to a third. The same script therefore also draws, from the frozen evidence tables, print versions of the three the article shows: `figures/print/structured_energy-with-clipped-diffusion.pdf` (Phase C families and the clipped sampler of revision C.1), `figures/print/resource-frontier.pdf` (Phase C) and `figures/print/structured_energy-by-family.pdf` (the three real tables). Families sit on the vertical axis so that their names are set horizontally, with the same encodings as the Medium figures: triangles for 128 training rows, circles for 512, a bar at the mean and a shaded band between the two held-out means. The evidence trees and their locks are unchanged.
