"""The rule the article recommends, in the form a team would use it."""

import numpy as np


def noise(passes, runs):
    """Run-to-run variance of each task. Never zero, also when every run so far agreed."""
    a, b = passes + 0.5, runs - passes + 0.5
    return a * b / ((a + b) * (a + b + 1))


def next_round(passes, runs, new_runs):
    """How many of the next new_runs each task gets: every run goes where it removes most variance."""
    value, extra = noise(passes, runs), np.zeros(len(runs), dtype=int)
    for _ in range(new_runs):
        done = runs + extra
        extra[np.argmax(value / (done * (done + 1)))] += 1
    return extra


def mean_and_error(passes, runs):
    """Pass rate on these tasks, and its standard error."""
    return np.mean(passes / runs), np.sqrt(np.sum(noise(passes, runs) / runs)) / len(runs)
