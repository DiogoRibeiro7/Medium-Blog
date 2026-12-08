"""Competing-risks estimators, written out so that each step can be checked.

Every function takes durations ``t`` (years, non-negative), event codes ``e`` (0 = still waiting at the end of the
data, 1, 2, ... = the outcome that ended the wait) and, where useful, weights ``w`` (1 for counts, megawatts for
capacity).

- ``aalen_johansen``: the cumulative incidence of each outcome, the probability that the wait has ended in that
  outcome by time t, allowing for the other outcomes and for projects still waiting.
- ``kaplan_meier``: the survival curve. ``1 - kaplan_meier`` with every other outcome treated as censoring is the
  naive estimate that competing-risks methods correct.
- ``cox``: a proportional-hazards model for one outcome's cause-specific hazard (Breslow ties, Newton-Raphson).
- ``logit``: a logistic regression, for the probability of an outcome within a fixed horizon among projects that were
  all followed that long.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class Incidence:
    """Cumulative incidence curves on the distinct event times."""

    times: np.ndarray  # distinct times at which something ended (ascending), starting at 0
    cif: dict[int, np.ndarray]  # outcome -> cumulative incidence at each time
    survival: np.ndarray  # probability of still waiting at each time

    def at(self, k: int, t: float) -> float:
        """Cumulative incidence of outcome ``k`` at time ``t`` (right-continuous step function)."""
        i = int(np.searchsorted(self.times, t, side="right")) - 1
        return float(self.cif[k][max(i, 0)])

    def waiting(self, t: float) -> float:
        i = int(np.searchsorted(self.times, t, side="right")) - 1
        return float(self.survival[max(i, 0)])


def _tables(t: np.ndarray, e: np.ndarray, w: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Distinct event times, weighted number at risk just before each, and weighted events of each outcome."""
    t = np.asarray(t, dtype=float)
    e = np.asarray(e, dtype=int)
    w = np.ones_like(t) if w is None else np.asarray(w, dtype=float)
    if (t < 0).any():
        raise ValueError("negative durations")
    times = np.unique(t[e > 0])
    order = np.argsort(t)
    ts, ws = t[order], w[order]
    # at risk at time s: everyone with t >= s (those ending at s are at risk at s)
    tail = np.concatenate([np.cumsum(ws[::-1])[::-1], [0.0]])
    at_risk = tail[np.searchsorted(ts, times, side="left")]
    events = {}
    for k in np.unique(e[e > 0]):
        m = e == k
        idx = np.searchsorted(times, t[m])
        events[int(k)] = np.bincount(idx, weights=w[m], minlength=len(times))
    return times, at_risk, events


def aalen_johansen(t: np.ndarray, e: np.ndarray, w: np.ndarray | None = None) -> Incidence:
    """Aalen-Johansen estimator of the cumulative incidence of every outcome."""
    times, n, d = _tables(t, e, w)
    total = sum(d.values()) if d else np.zeros_like(times)
    hazard = np.divide(total, n, out=np.zeros_like(total), where=n > 0)
    s = np.cumprod(1.0 - hazard)
    s_before = np.concatenate([[1.0], s[:-1]])
    cif = {}
    for k, dk in d.items():
        hk = np.divide(dk, n, out=np.zeros_like(dk), where=n > 0)
        cif[k] = np.concatenate([[0.0], np.cumsum(s_before * hk)])
    return Incidence(np.concatenate([[0.0], times]), cif, np.concatenate([[1.0], s]))


def kaplan_meier(t: np.ndarray, e: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier survival of the time to any event coded > 0. Returns (times, survival), starting at (0, 1)."""
    times, n, d = _tables(t, e, w)
    total = sum(d.values()) if d else np.zeros_like(times)
    s = np.cumprod(1.0 - np.divide(total, n, out=np.zeros_like(total), where=n > 0))
    return np.concatenate([[0.0], times]), np.concatenate([[1.0], s])


def step_at(times: np.ndarray, values: np.ndarray, t: float) -> float:
    i = int(np.searchsorted(times, t, side="right")) - 1
    return float(values[max(i, 0)])


def naive_incidence(t: np.ndarray, e: np.ndarray, k: int, at: float, w: np.ndarray | None = None) -> float:
    """1 - Kaplan-Meier for outcome ``k`` with every other outcome treated as censoring: the naive estimate."""
    times, s = kaplan_meier(t, np.where(np.asarray(e) == k, 1, 0), w)
    return 1.0 - step_at(times, s, at)


def median_time(t: np.ndarray, e: np.ndarray, k: int) -> float:
    """Median duration among the projects that ended in outcome ``k`` (no censoring involved)."""
    x = np.asarray(t)[np.asarray(e) == k]
    return float(np.median(x)) if len(x) else float("nan")


@dataclass
class CoxFit:
    names: list[str]
    beta: np.ndarray
    se: np.ndarray
    loglik: float
    n: int
    events: int

    def hazard_ratios(self) -> list[tuple[str, float, float, float, float]]:
        """(name, HR, lower 95%, upper 95%, p) for each covariate."""
        z = self.beta / self.se
        p = 2 * stats.norm.sf(np.abs(z))
        lo, hi = np.exp(self.beta - 1.96 * self.se), np.exp(self.beta + 1.96 * self.se)
        return list(zip(self.names, np.exp(self.beta), lo, hi, p, strict=True))


def cox(t: np.ndarray, event: np.ndarray, x: np.ndarray, names: list[str], max_iter: int = 50) -> CoxFit:
    """Cox proportional hazards by Newton-Raphson, Breslow's handling of tied times.

    ``event`` is 1 for the outcome modelled and 0 otherwise (still waiting or ended by another outcome): this is the
    cause-specific hazard of that outcome.
    """
    t = np.asarray(t, dtype=float)
    d = np.asarray(event, dtype=int)
    x = np.asarray(x, dtype=float)
    order = np.argsort(-t, kind="stable")  # descending time: cumulative sums give risk sets
    t, d, x = t[order], d[order], x[order]
    n, p = x.shape
    # last index of each block of equal times, so that ties share the risk set
    last = np.searchsorted(-t, -t, side="right") - 1
    beta = np.zeros(p)
    ll_old = -np.inf
    for _ in range(max_iter):
        eta = x @ beta
        r = np.exp(eta - eta.max())
        s0 = np.cumsum(r)[last]
        s1 = np.cumsum(r[:, None] * x, axis=0)[last]
        s2 = np.cumsum(r[:, None, None] * x[:, :, None] * x[:, None, :], axis=0)[last]
        ev = d == 1
        ll = float(np.sum(eta[ev] - eta.max() - np.log(s0[ev])))
        mean = s1[ev] / s0[ev, None]
        grad = (x[ev] - mean).sum(axis=0)
        info = (s2[ev] / s0[ev, None, None] - mean[:, :, None] * mean[:, None, :]).sum(axis=0)
        step = np.linalg.solve(info, grad)
        beta = beta + step
        if abs(ll - ll_old) < 1e-10 and np.max(np.abs(step)) < 1e-9:
            break
        ll_old = ll
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    return CoxFit(list(names), beta, se, ll, n, int(d.sum()))


@dataclass
class LogitFit:
    names: list[str]
    beta: np.ndarray
    se: np.ndarray
    n: int

    def predict(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(np.asarray(x, dtype=float) @ self.beta)))


def logit(y: np.ndarray, x: np.ndarray, names: list[str], max_iter: int = 50) -> LogitFit:
    """Logistic regression by Newton-Raphson. ``x`` must include the intercept column."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    beta = np.zeros(x.shape[1])
    for _ in range(max_iter):
        pr = 1.0 / (1.0 + np.exp(-(x @ beta)))
        grad = x.T @ (y - pr)
        info = (x * (pr * (1 - pr))[:, None]).T @ x
        step = np.linalg.solve(info, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    se = np.sqrt(np.diag(np.linalg.inv(info)))
    return LogitFit(list(names), beta, se, len(y))
