"""The battery: a daily linear programme that buys and sells on the day-ahead market.

A battery of power ``power`` MW and energy ``energy`` MWh starts each day empty and ends it empty. In each hour it
charges ``ch`` MWh from the grid and discharges ``dis`` MWh to it. Charging stores ``eta * ch`` and discharging takes
``dis / eta`` from the store, so a full cycle returns ``eta**2`` (the round-trip efficiency) of what was bought. The
energy it discharges in a day is at most ``energy`` (one full cycle a day). Given hourly prices ``p`` it chooses the
schedule that maximises ``sum(p * (dis - ch))``.

The schedule is chosen with one set of prices (a forecast) and paid with another (the prices that cleared). Many days
are solved as one block-diagonal programme by HiGHS; the blocks are independent, so the result is the same as solving
day by day, and the days are always split into the same chunks so ties are broken the same way on every run.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

H = 24
CHUNK = 64


@dataclass(frozen=True)
class Battery:
    power: float = 1.0  # MW
    energy: float = 2.0  # MWh
    round_trip: float = 0.85

    @property
    def eta(self) -> float:
        return float(np.sqrt(self.round_trip))


@lru_cache(maxsize=16)
def _blocks(n: int, battery: Battery) -> tuple[sparse.csr_matrix, sparse.csr_matrix, list[tuple[float, float]]]:
    """Constraint matrices for ``n`` days. Variables per day: charge (24), discharge (24), state of charge (24)."""
    eta = battery.eta
    eye = sparse.identity(H, format="csr")
    lag = sparse.eye(H, k=-1, format="csr")
    # s_h - s_{h-1} - eta * ch_h + dis_h / eta = 0, with s_{-1} = 0, and s_23 = 0 (the day ends empty)
    balance = sparse.hstack([-eta * eye, eye / eta, eye - lag])
    end = sparse.csr_matrix(([1.0], ([0], [3 * H - 1])), shape=(1, 3 * H))
    a_eq = sparse.vstack([balance, end])
    a_ub = sparse.hstack([sparse.csr_matrix((1, H)), sparse.csr_matrix(np.ones((1, H))), sparse.csr_matrix((1, H))])
    bounds = [(0.0, battery.power)] * (2 * H) + [(0.0, battery.energy)] * H
    return (
        sparse.block_diag([a_eq] * n, format="csr"),
        sparse.block_diag([a_ub] * n, format="csr"),
        bounds * n,
    )


def _solve(prices: np.ndarray, battery: Battery) -> np.ndarray:
    n = len(prices)
    a_eq, a_ub, bounds = _blocks(n, battery)
    cost = np.hstack([prices, -prices, np.zeros_like(prices)]).ravel()
    res = linprog(
        cost,
        A_ub=a_ub,
        b_ub=np.full(n, battery.energy),
        A_eq=a_eq,
        b_eq=np.zeros(n * (H + 1)),
        bounds=bounds,
        method="highs",
    )
    if res.status != 0:
        raise RuntimeError(f"battery programme not solved: {res.message}")
    x = res.x.reshape(n, 3 * H)
    return np.stack([x[:, :H], x[:, H : 2 * H]], axis=1)


BASE = Battery()


def schedule(prices: np.ndarray, battery: Battery = BASE) -> np.ndarray:
    """Optimal charge and discharge (days, 2, 24) for each day's price vector (days, 24)."""
    prices = np.asarray(prices, dtype=float)
    if prices.ndim != 2 or prices.shape[1] != H or not np.isfinite(prices).all():
        raise ValueError("prices must be a finite (days, 24) array")
    out = [_solve(prices[i : i + CHUNK], battery) for i in range(0, len(prices), CHUNK)]
    return np.concatenate(out) if out else np.zeros((0, 2, H))


def profit(prices: np.ndarray, sched: np.ndarray) -> np.ndarray:
    """Money earned each day by ``sched`` at ``prices``: sum over hours of price times (discharge - charge)."""
    return (np.asarray(prices) * (sched[:, 1] - sched[:, 0])).sum(axis=1)


def net(sched: np.ndarray) -> np.ndarray:
    """Net energy sold each hour (discharge - charge), MWh."""
    return sched[:, 1] - sched[:, 0]
