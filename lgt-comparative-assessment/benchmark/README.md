# Fresh comparative benchmark — Phase B

The [frozen design](DESIGN.md) and [machine-readable grid](design.json) precede any results. The retrospective synthesis remains in the parent folder. This implementation covers unconditional continuous generation, not all previous application tasks.

## Implementation

- `data.py`: known synthetic laws, independent splits, shared data fingerprints, held-out fidelity and separate proximity/attack diagnostics.
- `flow.py`: unchanged vendored Part 11 implementation, pinned to [commit 81b5648c](https://github.com/DiogoRibeiro7/Medium-Blog/blob/81b5648cfc6b71d67c6d81f0eff6a75957128405/lgt-representation-geometry/flow.py), Git blob `4443acf68737e239376dc5d0adc18ac326afd9f3`. Reuse avoids mutable imports from another companion. CI verifies the blob.
- `models.py`: eight families, matched full and means-only transport, zero-step option, Gaussian, bootstrap, KDE, GMM and trained CPU float64 beta-VAE. GMM records the winning EM initialisation's iterations, not total EM iterations; search time includes all initialisations. VAE records full trained parameter count and decoder numeric storage estimate. Numeric state bytes are not peak memory or serialized file size.
- `run.py`: fit/validation-only selection, independent final release, all candidate outcomes and work counts, isolated per-family/tier workers. Fit/search timing includes candidate construction, lazy model imports, validation scoring and selection; does not include common dataset preparation, interpreter startup or test evaluation. Generation timing includes sampling and shape/finite validation. Peak RSS is lifetime process peak, includes library import and evaluation, not allocation solely attributable to a model. Linux/macOS measurement; Windows records RSS as unavailable. No hard wall-time or compute-matched claim.
- `aggregate.py`: verifies the entire design grid, selected candidate identity, split consistency and failure inventory; generates per-cell completion and conditional quality, paired contrasts, and high-dimensional resource plots. Hardware metadata belongs to individual workers. Cross-cell and cross-host timing comparisons are not matched-compute experiments.

Each full run must contain 960 family/tier results, 2,760 candidate records, 960 resource records and 240 primary paired contrasts (12 cells × 2 tiers × 5 comparisons × 2 metrics). Some candidates may fail; their entries remain. A release failure has no performance metrics; an unexpected worker crash fails the CI cell rather than silently dropping a group. No reranking on test outcomes.

## Run

Python 3.13, pinned dependencies; single-thread CPU. Use an isolated environment. The full hosted workflow runs 12 cells, at most four concurrently, after a unit and isolated smoke-replay gate. The source requires no external data or credentials. The neural dependencies use the official CPU wheel index.

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-neural.txt
python -m unittest discover -s tests -v
python run.py --law "Curved mixture" --n 128 --d 2 --smoke --output /tmp/lgt-smoke
python run.py --law "Curved mixture" --n 128 --d 2 --output /tmp/lgt-cells/mixture-128-2
```

For the full aggregation, run all 12 law/size/dimension combinations into distinct subdirectories of the same input directory, then run:

```bash
python aggregate.py /tmp/lgt-cells /tmp/lgt-evidence
```

CI uploads the full evidence and figures under `lgt-comparative-benchmark-evidence`, with a SHA-256 manifest, design fingerprint and workflow/source commit identifiers. Preserve the manifest and original worker environments when freezing the evidence. The two independent smoke runs compare numerical results and candidate logs byte for byte on the same host; timing and RSS are excluded. This gate is not a second full-grid reproduction. Full runs on another host may differ numerically or in resource costs; review selection changes and reproduction before freezing publication evidence. No workflow pushes artifacts to main automatically.

## Status

Design frozen before execution. Implementation and test workflow supplied; local/hosted benchmark evidence is not yet verified or committed. Do not write the final manuscript or report comparative performance from this branch alone. Review the first complete run and freeze its results in a separate evidence PR.
