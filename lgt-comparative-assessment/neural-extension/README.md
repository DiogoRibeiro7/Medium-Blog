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

## Status

Design frozen and code tested on 14 December 2026. The hosted run and its evidence are pending.
