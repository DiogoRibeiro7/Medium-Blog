# Phase C: stronger neural baselines (frozen design)

Frozen on 14 December 2026, before any candidate of the two new families was fitted to the benchmark's data. The machine-readable version is [design.json](design.json).

## Why

Part 12 compared lifted Gaussian transport with one small beta-VAE, trained for 15 or 45 epochs (at most 180 gradient steps), and its Section 19 says that this is not a fair test of modern neural generators. Phase C adds two standard neural families for low-dimensional continuous data, each with a fixed, documented capacity grid and a budget of 1,000 or 4,000 gradient steps, against 15 to 180 for the VAE.

## What is reused unchanged

Everything that defines the comparison comes from the Phase B design ([../benchmark/design.json](../benchmark/design.json), SHA-256 `2ba80ac4…`): the three laws, two training sizes, two dimensions, five seeds, validation, test, probe and release sizes, metrics and the validation-energy selection rule with ties broken by design order. The modules `data.py`, `models.py` and `flow.py` of `../benchmark/` are imported, not copied, and their Git blobs are pinned in the design. Splits are therefore identical to Phase B, which the runner checks through the split fingerprint.

## New families

**Flow.** A rational-quadratic neural spline coupling flow (Durkan, Bekasov, Murray and Papamakarios 2019) with a standard normal base, 8 bins, tail bound 5 and identity tails, alternating coordinate halves and, when *d* > 2, a fixed random permutation before each coupling. Each conditioner is an MLP with two hidden ReLU layers and a zero-initialised output layer, so the untrained flow is the identity. Candidates: 4 or 8 couplings × width 32 or 64. Trained by maximum likelihood.

**Diffusion.** A denoising diffusion probabilistic model (Ho, Jain and Abbeel 2020) with noise prediction, the cosine schedule of Nichol and Dhariwal (2021), an MLP with three hidden SiLU layers and a 32-dimensional sinusoidal time embedding, and ancestral sampling with the posterior variance. Candidates: width 64 or 128 × 50 or 200 diffusion steps.

**Optimisation, common to both.** Adam, learning rate 0.001 with cosine decay to zero, batches of 128 drawn as shuffled epochs (full batch when *n* = 128), gradient norm clipped at 5, float32, one thread, deterministic PyTorch algorithms. The step budget is 1,000 in the small setting and 4,000 in the large one. There is no early stopping. Each family has four candidates, like every tuned family of Phase B, and the validation energy of a 256-draw probe chooses among them.

## Streams

Model streams use keys that Phase B does not use: 400 and 401 for the flow's PyTorch seed and permutations, 500 for the diffusion model, and probe, release and timing-release keys 1801–1803 and 1901–1903. Sampling draws its noise from the NumPy stream, so a release replays exactly on the same machine.

## Execution

One GitHub-hosted job per cell (law, *n*, *d*), twelve jobs. Each job refits all ten families, the eight of Phase B with their unchanged code and the two new ones, in isolated worker processes, so resource measurements compare families on the same runner. The Phase B families' rows are not used to replace the archived evidence. They serve two purposes: the paired contrasts are computed within the Phase C run, and the archive check compares them with the archived Phase B rows (selected candidate, primary metrics, proximity and attack AUC) to show how much a different runner changes the earlier results.

## Analysis

- Primary contrasts, paired by seed within each cell and setting: LGT − Flow and LGT − Diffusion, on energy and structured energy. Mean difference, standard deviation, wins, ties and losses.
- Secondary contrasts: Flow and Diffusion against the VAE, the Gaussian mixture and the kernel density estimate, and LGT against the VAE again.
- Context: close share, exact copies and the release-distance membership AUC.
- Resources: fit/search wall and CPU time, release latency for 256 and 2,048 draws, peak RSS, parameter count and numeric state size, compared only within a cell.
- Descriptive only. Five seeds per cell, no pooled ranks, no significance tests, no privacy guarantee.

## Limits fixed in advance

The candidate grids are small and fixed, and no family gets early stopping or a learning-rate search. Larger models, longer training or other architectures (masked autoregressive flows, score-based models with other samplers, transformers) may do better. A GPU is not used. The hosted runners differ in CPU model between cells, so timings are comparable only within a cell.

## Timing pilot

Before freezing, the time per training step and per release was measured for the smallest and largest candidates on one seed outside the design (seed 999). No fidelity, proximity or attack metric was computed. The pilot set the step budgets so that a cell fits in one hosted job.

## Deviations

Any deviation found while running will be recorded here with its reason before the evidence is reported. Failed candidates are recorded and never replaced.
