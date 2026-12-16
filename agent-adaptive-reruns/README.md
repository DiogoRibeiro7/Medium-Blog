# Sequential testing and Neyman allocation for AI agent evaluation: which reruns are worth paying for

Companion code for a Medium article that tests the closing conjecture of [`agent-eval-runs`](../agent-eval-runs): run every task once or twice, then spend further runs only on the tasks whose outcome has varied. It reads the 6,428 τ-bench and τ²-bench runs that folder already commits. No model is called.

Thesis: **adapt the comparison, not the tasks.** A task that agreed with itself twice is not settled, dropping it freezes its error, and weighting tasks by their noise saves little. Stopping the whole comparison once the answer is clear saves a median 37% of the runs.

## What it finds

All numbers are from `output.txt`.

- **Settled tasks break.** On τ²-bench, 78% of tasks agree in two runs, 23% of those split in the other two, and they hold 66% of the remaining run-to-run noise. On the eight-run cells the chance that the next run disagrees after *s* agreeing runs is 0.244, 0.161, 0.123, 0.100, 0.084, 0.072, 0.060, against 1/(2(*s* + 1)).
- **Dropping them has a lid.** With the split tasks rerun for ever, a two-run screen is worth at most 2.75 even runs per task (median of 20 comparisons), 2.95 and 2.77 without any model, and 8/3 exactly when task pass rates follow the arcsine law. Three runs: 5.63. Four: 9.75.
- **At the same budget** of four runs per task, dropping after two has a 26% larger error than an even plan, and its usual 95% interval covers 46%. The smoothed variance in `rerun_rule.py` restores about 95%.
- **Weighting tasks by noise** (every task stays eligible) is worth 3.93 even runs at 4, 8.20 at 8 and 13.91 at 13. Knowing every pass rate would save about a quarter.
- **Splitting money by price** between a dear and a cheap model saves a median 6% and up to 30%.
- **Stopping early** (O'Brien–Fleming, rounds of two) saves a median 37% of runs (6% to 70%), decides 78.5% of comparisons against 78.8% for the fixed plan, and keeps false verdicts at 5.0%. Looking at *z* = 1.96 every round gives 13.1%. On the released retail and telecom runs, 7 of 12 comparisons are over the second bar after four real runs per task.

## Data

`../agent-eval-runs/data/runs.csv`, checked against its SHA-256 before use. Its sources are pinned there: sierra-research/tau-bench at `59a200c` and sierra-research/tau2-bench at `57e5414`, both MIT licensed. The data registry records them as the external reference `tau-bench-released-runs` in [DiogoRibeiro7/data](https://github.com/DiogoRibeiro7/data).

## Reproduce

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v     # estimators and rules on cases with a known answer
python analyse.py > output.txt              # every number in the article, about four minutes
python figures.py                           # publication_figures/fig1 to fig3
```

Python 3.13. All randomness comes from seeded generators, so a rerun with the pinned versions reproduces `output.txt`, and the workflow checks that it does.

## Files

- `rerun_rule.py`: the rule and the standard error quoted in the article, ready to copy.
- `common.py`: loading, unbiased moments, the rerun rules, intervals, the limit of a screen, and the boundaries.
- `analyse.py`: the nine sections of `output.txt`, and `results/summary.json` for the figures.
- `figures.py`: the next-run curve, the worth of each rule by budget, and the runs saved by early stopping.

## Assumptions

- Sections 2, the first lines of 3, and the replay in 5 use the released runs directly. The rest simulates runs from each task's true pass rate, drawn from its posterior under a Beta prior fitted to the cell, as in `agent-eval-runs`. Section 5 repeats the comparison with a second model in which some tasks never vary.
- Runs are independent given the task. Intervals and verdicts are for the released tasks, except in section 9.
- The published two-stage rule in section 5 (Shen et al., arXiv:2609.28560) is an approximation: its pilot sizes and weights, with a Beta prior fitted by moments in place of its hierarchical prior.
- Costs are the recorded τ²-bench costs, agent plus simulated user, at mid-2025 prices.
