# Revision C.1: clipped diffusion sampler

[DESIGN.md](DESIGN.md) explains the reason and the single change. The design was written after the Phase C evidence had been inspected and frozen at commit `fa12da6` before this revision was run.

## Files

- `ddpm_clip.py`: the Phase C DDPM training loop, unchanged, and a sampler that clips the predicted clean sample to [−5, 5].
- `run_c1.py`, `aggregate_c1.py`, `verify_c1.py`, `tests/test_c1.py`: runner, aggregation against the committed Phase C evidence, offline verification and tests. A test checks that, with an infinite bound, the new sampler reproduces the Phase C sampler on the same trained network to float32 rounding.
- [evidence/](evidence/): 120 results, 480 candidate records, summaries, 120 contrasts against the Phase C rows, figures and manifest. [evidence-lock.json](evidence-lock.json) pins run [49308694866](https://github.com/DiogoRibeiro7/Medium-Blog/actions/runs/49308694866), its aggregate job, artifact digest, log digest and manifest digest. The files were restored from the job log and checked as in Phase C.

## Findings

Means over five seeds, large setting, structured energy. Descriptive only, and post hoc.

- The clipped sampler is better than the frozen Phase C sampler in 43 of 60 seed-level pairs.
- LGT is better than the clipped diffusion model in 18 of 60 pairs: 8 of 20 on the Gaussian law, 3 of 20 on the curved mixture and 7 of 20 on the Student law.
- The clipped diffusion model beats the Phase B VAE in 55 of 60 pairs, the GMM in 38, the spline flow in 38 and the KDE in 34.
- It is close to the held-out oracle rows in several cells: 0.0049 against 0.0050 for the curved mixture with *d* = 2, *n* = 512, and 0.0070 against 0.0071 for the Student law with *d* = 8, *n* = 128. On the curved mixture with *d* = 8, *n* = 128 it reaches 0.0149, against 0.0204 for the KDE and 0.0700 for LGT.
- Its attack AUC is at most 0.59 and its close share at most 0.09 in every cell.
- The clip bound truncates the Student law's tails by construction. Timings come from a different set of runners than Phase C, so they are not compared with the Phase C timings.

## Run

```bash
python -m unittest discover -s tests -v
python run_c1.py --law "Curved mixture" --n 128 --d 2 --smoke --output /tmp/c1-smoke
python aggregate_c1.py /tmp/c1-cells /tmp/c1-evidence
python verify_c1.py
```
