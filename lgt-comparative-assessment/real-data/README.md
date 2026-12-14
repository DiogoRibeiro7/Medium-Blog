# The Part 12 benchmark on real populations

The ten families of the Part 12 benchmark (Phase B, the Phase C spline flow and the diffusion model with the revision C.1 sampler) on three real tables: California housing block groups, white Vinho Verde wines and FORCE 2020 well-log depth samples. [Frozen design](DESIGN.md), [machine-readable design](design.json).

## Files

- `populations.py`: downloads and verifies the pinned files of each contract and builds the eight-feature tables.
- `real_run.py`: per-cell runner with isolated per-family workers. The estimators are imported, unchanged, from `../benchmark/`, `../neural-extension/` and `../neural-extension/revision-c1/`.
- `aggregate_real.py`, `verify_real_benchmark.py`: complete-grid validation, summaries, contrasts, figures and manifest, and the offline check of committed evidence.
- `tests/test_real_benchmark.py`: offline tests on fixtures.

## Data

Contracts in `../../data_sources/`: `california-housing-lgt-comparative-assessment.json`, `pmlb-wine-quality-lgt-comparative-assessment.json`, `force-2020-lgt-comparative-assessment.json`, all pinned to the data registry record of each source. No data are committed. Cite Pace and Barry (1997) for California housing, Cortez et al. (2009) for Wine Quality and Bormann et al. (2020, doi:10.5281/zenodo.4351156) for FORCE 2020.

## Run

```bash
python -m pip install -r ../benchmark/requirements.txt
python -m pip install -r ../benchmark/requirements-neural.txt
python -m unittest discover -s tests -v
python real_run.py --population "White wine" --n 128 --d 2 --smoke --output /tmp/real-smoke
```

## Evidence

- **Cells:** [run 49333211145](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/49333211145), triggered by the push of the frozen design at commit `3ad48e6`. All twelve cells completed. Its aggregate job stopped on a too strict table check, recorded as [deviation 1](DESIGN.md#deviations).
- **Aggregation:** [run 49342156718](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/49342156718) aggregated the stored cell artifacts of run 49333211145 with the corrected check (commit `458b1fb`). Nothing in the cells changed.
- **Files:** [evidence/](evidence/): 1,200 results, 3,720 candidates, 1,200 resource rows, summaries, 504 paired contrasts, environments, an empty failure inventory, figures (PNG, and PDF for print) and the manifest, which records every cell's table digest and processor. [evidence-lock.json](evidence-lock.json) pins both runs, the job, artifact, log and manifest digests. The files were restored from the aggregation job log and checked file by file. `verify_real_benchmark.py` recomputes the derived tables offline.

## Findings

Large setting, structured energy (first two features), 60 seed-level pairs per contrast unless stated. Descriptive only, and the five seeds of a cell are repeated draws from one table.

- **Classical estimators lead.** The kernel density estimate beats LGT in 50 of 60 pairs and the Gaussian mixture in 42. The bootstrap, which releases training rows, has the lowest mean structured energy in 6 of the 12 cells and the kernel density estimate in 5, a reminder that energy alone rewards copying.
- **LGT beats its weak comparators.** It is better than its Gaussian source in 47 pairs (3 losses), than the VAE in 50 and than the means-only flow in 35 (19 losses, 6 ties).
- **Neural generators sit between.** LGT loses to the spline flow in 38 pairs and to the diffusion model in 40. Neither neural family beats the kernel density estimate (flow 23 wins, diffusion 24), and both are level with the Gaussian mixture (31 and 28). In the small setting, with 1,000 gradient steps, the diffusion model is weaker: LGT beats it in 43 pairs and the flow in 53.
- **Disclosure.** With 128 rows and *d* = 8 the kernel density estimate has attack AUC 0.87 to 0.92 and close shares of 0.40 to 0.66. The flow reaches 0.64 to 0.74 with 128 rows. LGT, the Gaussian mixture and the diffusion model stay at or below 0.63, 0.59 and 0.57.
- **Cost.** In the *n* = 512, *d* = 8 cells, mean fit and search CPU time is 0.09 to 0.13 s for LGT, 0.3 to 0.4 s for the mixture, 158 to 270 s for the flow and 18 to 29 s for the diffusion model.
- **Tables.** Cells of the California and well-log populations built tables that differ in the last bit of their logged features, depending on the processor (deviation 1). The white-wine table is identical in every cell.
