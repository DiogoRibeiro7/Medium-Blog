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

## Status

Design frozen and code tested on 14 December 2026. The hosted run is pending.
