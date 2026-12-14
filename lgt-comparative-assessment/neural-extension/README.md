# Phase C: stronger neural baselines

Extension of the Part 12 comparative benchmark. The [frozen design](DESIGN.md) ([machine-readable](design.json)) adds a rational-quadratic spline coupling flow and a DDPM, each with four predeclared candidates and 1,000 or 4,000 gradient steps, to the eight Phase B families. Phase B's design, code and archived evidence are unchanged and reused.

## Files

- `neural.py`: spline flow and diffusion model, training and replayable samplers.
- `neural_run.py`: isolated per-family/tier workers for all ten families. Parent families use the unchanged `../benchmark/models.py`.
- `aggregate.py`: validates the complete grid, writes within-cell summaries, paired contrasts and the check against the archived Phase B rows, and draws the figures.
- `evidence_transfer.py`: writes the aggregated evidence into the hosted job log with SHA-256 digests and restores it byte for byte.
- `verify.py`: offline check of committed evidence, without training or network.
- `check_replay.py`, `tests/test_neural.py`: same-host smoke replay and offline tests.

## Run

```bash
python -m pip install -r ../benchmark/requirements.txt
python -m pip install -r ../benchmark/requirements-neural.txt
python -m unittest discover -s tests -v
python neural_run.py --law "Curved mixture" --n 128 --d 2 --smoke --output /tmp/neural-smoke
python neural_run.py --law "Curved mixture" --n 128 --d 2 --output /tmp/neural-cells/mixture-128-2
python aggregate.py /tmp/neural-cells /tmp/neural-evidence
```

The full grid runs on GitHub-hosted runners through [the Phase C workflow](../../.github/workflows/lgt-comparative-neural.yml), one job per cell.

## Evidence

- **Run:** [https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/49301079428](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/49301079428), triggered by the push of commit `3313365`, one hosted job per cell. The design was frozen at commit `883b7bd`, before any candidate of the new families was fitted. The first push failed before fitting because both requirement files were passed to one `pip` call, and the fix changed only the workflow.
- **Files:** [evidence/](evidence/): 1,200 family/tier results, 3,720 candidate records, 1,200 resource records, 432 paired contrasts, the archive check, worker environments, an empty failure inventory, figures (PNG, and PDF for print) and the manifest. [evidence-lock.json](evidence-lock.json) pins the run, job, artifact digest, log digest and manifest digest.
- **Transfer:** the aggregate job printed every file with its SHA-256 and size, and `evidence_transfer.py restore` rebuilt them from the job log. Sizes, digests and the manifest all matched. `verify.py` recomputes the summaries, contrasts and archive check from the committed raw rows.
- **Runners:** AMD EPYC 9V74 (five cells), AMD EPYC 9V45 (four), Intel Xeon 6975P-C (two), AMD EPYC 7763 (one). Timings compare families only within a cell.

## Findings

All values are means over five seeds in the large setting, structured energy (first two standardised coordinates) unless stated. Descriptive only.

- **Phase B reproduces on other runners.** All 960 refitted Phase B family/tier results selected the same candidate as the archived run. The largest absolute difference in any primary metric is 2.3 × 10⁻⁶ (GMM), 5.8 × 10⁻¹¹ for LGT and 3 × 10⁻¹⁶ for the VAE. Close shares, exact copies and attack AUCs are identical. This is a second full-grid training of the Phase B families on different hardware, with the same code and pinned dependencies.
- **Spline flow.** Better than LGT in 36 of 60 seed-level pairs. By law: LGT is better in 16 of 20 pairs on the Gaussian law, 2 of 20 on the curved mixture and 6 of 20 on the Student law. On the curved mixture with *d* = 2 and *n* = 512 the flow reaches 0.0051, against 0.0050 for the oracle rows and 0.0110 for LGT. It beats the Phase B VAE in 49 of 60 pairs, but it loses to the GMM in 34 and to the KDE in 37.
- **Flow disclosure.** With 128 training rows the flow's release-distance attack AUC is 0.74 to 0.75 on the Gaussian law and 0.72 on the Student law, with close shares of 0.23 to 0.34. LGT stays at or below 0.58 in every cell.
- **Flow cost.** In the *n* = 512, *d* = 8 cells the flow's mean fit and search CPU time is 119 to 210 seconds in the large setting, against about 0.1 s for LGT, 0.2 to 0.5 s for the GMM and 1.6 to 2.6 s for the VAE.
- **DDPM as frozen.** LGT is better in 34 of 60 pairs. The sampler produces extreme draws in several groups (mean upper-5% loss error above 200 standardised units for the curved mixture with *d* = 8, *n* = 512 in the small setting). The cause is the first reverse step of the clipped cosine schedule, see [revision C.1](revision-c1/DESIGN.md).

## Revision C.1

A post hoc revision with its own frozen design, run and evidence: [revision-c1/](revision-c1/README.md). It keeps the Phase C diffusion training and changes only the sampler. It is not part of the prospective Phase C design.
