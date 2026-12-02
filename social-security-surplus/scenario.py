"""Arithmetic scenarios for a social security balance: not a forecast.

Starting from the last observed year, contributions grow at rate *g_c* a year, benefits at *g_b*, transfers from the
rest of government at *g_t*, and everything else stays at its last level. The balance in year *t* is

    B(t) = C0 (1 + g_c)^t + T0 (1 + g_t)^t - S0 (1 + g_b)^t + R0

with C0, T0, S0 the last observed contributions, transfers and benefits and R0 the rest of the balance. The scenario
answers one question: under which growth rates does the surplus last, and for how long.
"""

from __future__ import annotations

import numpy as np


def path(c0: float, t0: float, s0: float, r0: float, g_c: float, g_t: float, g_b: float, years: int) -> np.ndarray:
    t = np.arange(years + 1)
    return c0 * (1 + g_c) ** t + t0 * (1 + g_t) ** t - s0 * (1 + g_b) ** t + r0


def years_to_zero(
    c0: float, t0: float, s0: float, r0: float, g_c: float, g_t: float, g_b: float, horizon: int = 60, threshold: float = 0.0
) -> int | None:
    """First year (counted from the start, 0 = start) in which the balance is below ``threshold``; None within the horizon."""
    p = path(c0, t0, s0, r0, g_c, g_t, g_b, horizon)
    below = np.flatnonzero(p < threshold)
    return int(below[0]) if below.size else None


def cagr(first: float, last: float, years: int) -> float:
    return (last / first) ** (1 / years) - 1
