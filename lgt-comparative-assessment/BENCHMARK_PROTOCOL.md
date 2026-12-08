# Phase B — prospective comparative benchmark protocol

Status: initial unconditional stratum executed successfully and independently audited; see [evidence review](EVIDENCE_REVIEW.md). The exact first-run artifact is pinned for transfer to the review branch. Phase A is a retrospective synthesis and must not be used as if it were an independently preregistered hypothesis test.

## Scope and estimands

Construct a fresh paired synthetic benchmark with common training, validation and test samples, prespecified data-generating processes and separate model-specific random streams. Start with unconditional generation tasks that have comparable inputs and outputs: correctly specified Gaussian, asymmetric curved mixture, and heavy-tailed dependent scenarios. Extend to multivariate trajectories and conditional forecasts in separate task strata only when strong task-appropriate methods can be evaluated under the same information set. Do not compare a detector with a generator by treating their native scores as a common loss.

Cross each primary law with at least two training sizes and two ambient dimensions, with independent replication seeds that were not used in Parts 1–11. Fix the seed list, candidate grids, test metrics and primary contrasts before generating the test evidence. Use known laws to distinguish sample noise, systematic bias and model failure.

## Methods

- Gaussian or domain-specific parametric source; eligible zero-step control.
- Full finite-landmark LGT and an otherwise matched means-only ablation. Include the previously tested fixed and guarded policies in the design grid, without using final test data to choose a policy.
- KDE, full-covariance GMM and empirical/resampling controls where appropriate.
- At least one actual trained neural generator, for example a small VAE or normalising flow for unconditional continuous data. Document capacity, optimiser, parameter count and stopping choices. A Part 4 VAE is historical evidence for that one task, not a substitute for this fresh benchmark.
- Independent oracle samples as a finite-sample reference, not a competitive fitted estimator or a guaranteed empirical lower bound.

## Budget and evaluation discipline

Use separate analysis tracks:
1. Equal information and tuning opportunities: identical training/validation/test data per paired group, the same count of eligible validation candidates or checkpoints per model family, fixed release size, and a common validation objective within each task. Include all candidate fitting, rejected updates and validation scoring in accounting. Record the budget actually consumed.
2. Measured resource frontier: record fit/search wall time, process CPU time, sample-generation latency for prespecified release sizes, peak process memory, thread limits, hardware, software versions, and model size. Report observed fidelity versus cost at prespecified resource settings. Identical iteration counts are not matched compute. Use a single-threaded CPU profile as the initial reproducible track; label hardware-specific costs and do not compare machine timings from different environments as matched.
3. If using a hard wall-time cap, implement it prospectively on the same host, count setup and failed candidates, specify treatment of timeouts and do not quietly omit a failed model. Time-dependent stopping is not expected to reproduce bit for bit across hosts; deterministic iteration-limited evidence and timing records must be separate.

No test-based model selection, selection of an apparently best comparator after seeing test scores, or imputation of failed models. Record explicit failures, convergence status, timeout reason and selection eligibility. Report quality conditional on completion alongside completion rate, not as the only ranking.

## Metrics

For unconditional generation, prespecify held-out energy discrepancy in standardised coordinates, structured-subspace discrepancy where scientifically defined, and marginal/tail and sign-region diagnostics appropriate to the target law. Assess downstream or physical constraints only for tasks where those quantities are defined. Any detection task requires its own normal-only calibration, false-alarm and power protocol. Privacy attack and exact/proximity statistics must be separate from fidelity and never imply formal privacy.

Calculate paired within-cell differences using independent replication units, with uncertainty appropriate to the number of groups and explicitly limited claims if the grid is exploratory. Preserve zero-step selections and baseline advantages. No pooled rank across incompatible metrics or application strata.

## Acceptance gates before a Part 12 manuscript

- [x] Freeze a machine-readable experimental design and distinct seed list.
- [x] Implement the initial unconditional benchmark, neural and classical controls, independent validation/test separation, budget logging and failure handling (validation pending).
- [x] Run deterministic correctness tests and a repeated hosted smoke run; execute the complete hosted benchmark and independently recompute the archived summaries locally. Machine-dependent timings remain separate. A second full-grid training run on an independent environment is not claimed.
- [ ] Commit the complete verified artifact files (including results, selection records, resource measurements, failure inventory and original figures). The immutable lock and guarded branch transfer are supplied; the gate is satisfied only after the actual files are staged and verified.
- [ ] Review the observed evidence against the protocol, document any deviations, and pin the manuscript to the merged companion release.

Any deviation requires a documented reason. The initial unconditional design is frozen; the original resource measurements are hardware-specific. Trajectory/conditional extensions, independent full-grid retraining, and final editorial review remain open.
