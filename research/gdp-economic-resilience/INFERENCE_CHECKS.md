# Calibration checks for structure correlations and concentration rankings

`inference_checks.py` closes three gaps left by the descriptive [robustness phase](ROBUSTNESS.md). It reuses the
same pinned registry inputs and the same matched country samples. Python 3.12+, standard library only, fixed seed
(20261128). It writes nothing to disk unless `--output` is given.

```bash
python inference_checks.py --fetch --data-dir data     # first run, pinned downloads with hash checks
python inference_checks.py --data-dir data             # later runs, offline
python -m unittest discover -s tests -v
```

## What it computes

1. **Interval and permutation check.** For each episode, benchmark and structure feature (services and manufacturing
   share): the Spearman correlation, a 95% percentile interval from 10,000 bootstrap resamples of countries, and a
   two-sided Monte Carlo permutation p-value from 20,000 shuffles of the shortfalls.
2. **Partial rank correlations.** The same correlation after residualising the ranks of the structure feature and of
   the shortfall on the ranks of pre-shock trend growth (the 5-year trend used by the benchmark), of log real GDP per
   capita at the anchor year, and of both together, with a bootstrap interval for the last (2,000 resamples). Also the
   benchmark-free correlation of services share with each control.
3. **Granularity ladder.** HHI rank agreement, per year, between the published A64 partition and coarser partitions
   built by summing A64 sections inside the same snapshot: A10 (reproduces the published A10 exactly in rank), and a
   three-sector partition (agriculture, industry with construction, services). Also each partition against services
   share.

## Reading the output

The country panel is chosen and its members share shocks, so the intervals and p-values are calibration yardsticks, not
inferential claims. The protocol of the earlier phases (no p-values) is unchanged; this module is a separate check and
its results are not part of the original tables. Different partitions have different HHI lower bounds, so only ranks
are compared.

## Results on the registered snapshots

- Services-share rank correlations reproduce the nine published values. Two of nine have a permutation p-value below
  0.05 (pandemic against the flat baseline, 0.048; energy episode against the five-year trend, 0.037), and their
  bootstrap intervals barely exclude zero. The other seven include zero.
- Services share correlates with pre-shock trend growth between −0.71 and −0.65 and with log income between +0.57 and
  +0.70. After adjusting for both, the nine partial correlations lie between −0.33 and +0.13 and none has an interval
  that clearly excludes zero.
- Manufacturing share against the energy-episode shortfall: +0.37 (5-year trend), +0.37 (10-year trend), +0.18 (flat);
  after adjustment +0.32, +0.32, +0.35, with intervals that touch zero or just exclude it.
- The A10 built from A64 reproduces the published A10 concentration ranking (rank correlation 1.000 in all five years),
  so the A10-versus-A64 agreement (0.45 to 0.76) is a pure granularity effect. The three-sector partition correlates
  with A64 between −0.59 and −0.42, and with services share between +0.98 and +1.00, while the A64 partition correlates
  with services share between −0.61 and −0.51.
