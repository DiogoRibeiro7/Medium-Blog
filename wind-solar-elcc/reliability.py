"""Loss-of-load probability, its calibration, the effective load-carrying capability, and a sequential Monte Carlo.

The conventional fleet is ``units`` identical units of ``size`` GW, each available with probability ``availability``
independently of the others, plus ``firm`` GW that is always there (positive or negative: it tunes the fleet to the
reliability target between whole units). In an hour with net load ``n`` (demand minus wind minus solar), supply falls
short when firm + size * B < n, with B ~ Binomial(units, availability). Summing that probability over the hours of a
run of weather years and dividing by the number of years gives the loss-of-load expectation in hours a year (LOLE).

The effective load-carrying capability (ELCC, Garver 1966) of a resource is the amount of perfectly firm capacity
that gives the system the same LOLE as the resource does. It is found by bisection: first the LOLE with the
resource, then the firm capacity that gives the system without the resource that same LOLE.

The sequential Monte Carlo lets units fail and come back over time (two states per unit, exponential times to
failure and to repair), so that it can count events and their durations, which the hour-by-hour probabilities above
cannot. With identical, independent units the number available is a birth-death chain, simulated directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.stats import binom


@dataclass(frozen=True)
class Fleet:
    units: int
    size: float = 0.5  # GW
    availability: float = 0.92

    @cached_property
    def pmf(self) -> np.ndarray:
        return binom.pmf(np.arange(self.units + 1), self.units, self.availability)

    @cached_property
    def cdf_ext(self) -> np.ndarray:
        """P(B <= k) for k = -1 .. units, so index k + 1."""
        return np.concatenate([[0.0], np.minimum(np.cumsum(self.pmf), 1.0)])

    @cached_property
    def first_moment_ext(self) -> np.ndarray:
        """sum over j <= k of j * P(B = j), for k = -1 .. units."""
        return np.concatenate([[0.0], np.cumsum(np.arange(self.units + 1) * self.pmf)])

    @property
    def capacity(self) -> float:
        return self.units * self.size


def _k(net: np.ndarray, fleet: Fleet, firm: float) -> np.ndarray:
    """Largest number of available units that still leaves a shortfall, clipped to -1 .. units."""
    k = np.ceil((net - firm) / fleet.size - 1e-12) - 1
    return np.clip(k, -1, fleet.units).astype(np.int64)


def lolp(net: np.ndarray, fleet: Fleet, firm: float) -> np.ndarray:
    """Probability of a shortfall in each hour."""
    return fleet.cdf_ext[_k(net, fleet, firm) + 1]


def unserved(net: np.ndarray, fleet: Fleet, firm: float) -> np.ndarray:
    """Expected unserved energy in each hour, GWh."""
    k = _k(net, fleet, firm) + 1
    return np.maximum((net - firm) * fleet.cdf_ext[k] - fleet.size * fleet.first_moment_ext[k], 0.0)


def lole(net: np.ndarray, fleet: Fleet, firm: float, years: int) -> float:
    """Loss-of-load expectation, hours a year."""
    return float(lolp(net, fleet, firm).sum() / years)


def eue(net: np.ndarray, fleet: Fleet, firm: float, years: int) -> float:
    """Expected unserved energy, GWh a year."""
    return float(unserved(net, fleet, firm).sum() / years)


def solve_firm(net: np.ndarray, fleet: Fleet, years: int, target: float, tol: float = 1e-5) -> float:
    """Firm capacity at which the LOLE equals ``target`` (LOLE falls as firm capacity rises)."""
    lo, hi = -fleet.capacity, float(net.max())
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if lole(net, fleet, mid, years) > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def size_fleet(net: np.ndarray, years: int, target: float, size: float, availability: float) -> tuple[Fleet, float]:
    """The number of units, and the firm remainder between 0 and one unit, that meet the target exactly."""
    n = max(1, int(np.ceil(net.max() / size)))
    for _ in range(1000):
        fleet = Fleet(n, size, availability)
        firm = solve_firm(net, fleet, years, target)
        if firm >= size:
            n += 1
        elif firm < 0:
            n -= 1
        else:
            return fleet, firm
    raise RuntimeError("fleet sizing did not converge")


def elcc(base: np.ndarray, added: np.ndarray, fleet: Fleet, years: int, target: float) -> float:
    """Effective load-carrying capability (GW) of the generation ``added`` to a system with net load ``base``.

    Garver's definition at the reliability standard: the constant load the system can carry in addition, at the same
    LOLE ``target``, once ``added`` is in place. Equivalently, the firm capacity that could be withdrawn.
    """
    return solve_firm(base, fleet, years, target) - solve_firm(base - added, fleet, years, target)


# ---------------------------------------------------------------- per-year curves for the bootstrap


def year_curves(net: np.ndarray, year: np.ndarray, fleet: Fleet, grid: np.ndarray) -> np.ndarray:
    """LOLE of each weather year (rows) at each firm capacity of ``grid`` (columns), hours."""
    ny = int(year.max()) + 1
    out = np.empty((ny, len(grid)))
    for j, f in enumerate(grid):
        out[:, j] = np.bincount(year, weights=lolp(net, fleet, f), minlength=ny)
    return out


def firm_at(curve: np.ndarray, grid: np.ndarray, target: float) -> float:
    """Firm capacity at which a decreasing LOLE curve on ``grid`` reaches ``target`` (log-linear interpolation)."""
    c = np.maximum(curve, 1e-12)
    if target >= c[0]:
        return float(grid[0])
    if target <= c[-1]:
        return float(grid[-1])
    j = int(np.argmax(c <= target))
    a, b = np.log(c[j - 1]), np.log(c[j])
    w = (np.log(target) - a) / (b - a)
    return float(grid[j - 1] + w * (grid[j] - grid[j - 1]))


def lole_at(curve: np.ndarray, grid: np.ndarray, firm: float) -> float:
    c = np.log(np.maximum(curve, 1e-12))
    return float(np.exp(np.interp(firm, grid, c)))


# ---------------------------------------------------------------- sequential Monte Carlo


@dataclass
class Events:
    lole: float  # hours a year
    lolf: float  # events a year
    eue: float  # GWh a year
    durations: np.ndarray  # hours, every event
    peaks: np.ndarray  # GW short at the worst hour of every event
    years: float  # simulated years


def sequential(
    net: np.ndarray, fleet: Fleet, firm: float, mttr: float, replicates: int, seed: int, years_per_pass: int
) -> Events:
    """Simulate ``replicates`` passes over the weather years with units that fail and are repaired over time.

    Each unit is up for an exponential time with mean ``mttr * a / (1 - a)`` hours and down for one with mean
    ``mttr``, so it is available a share ``a`` of the time. The number of units up follows the chain
    B(t+1) = B(t) - Binomial(B(t), 1/MTTF) + Binomial(units - B(t), 1/MTTR), started from its stationary law.
    """
    a = fleet.availability
    p_fail = 1.0 / (mttr * a / (1 - a))
    p_repair = 1.0 / mttr
    rng = np.random.default_rng(seed)
    b = rng.binomial(fleet.units, a, size=replicates)
    run = np.zeros(replicates, dtype=np.int64)
    peak = np.zeros(replicates)
    hours, energy = 0, 0.0
    durations: list[np.ndarray] = []
    peaks: list[np.ndarray] = []
    for t in range(len(net)):
        s = net[t] - firm - fleet.size * b
        on = s > 0
        ended = (run > 0) & ~on
        if ended.any():
            durations.append(run[ended].copy())
            peaks.append(peak[ended].copy())
            run[ended], peak[ended] = 0, 0.0
        if on.any():
            run[on] += 1
            peak[on] = np.maximum(peak[on], s[on])
            hours += int(on.sum())
            energy += float(s[on].sum())
        b = b - rng.binomial(b, p_fail) + rng.binomial(fleet.units - b, p_repair)
    if (run > 0).any():
        durations.append(run[run > 0])
        peaks.append(peak[run > 0])
    d = np.concatenate(durations) if durations else np.zeros(0, dtype=np.int64)
    pk = np.concatenate(peaks) if peaks else np.zeros(0)
    total_years = replicates * years_per_pass
    return Events(
        lole=hours / total_years,
        lolf=float(len(d) / total_years),
        eue=energy / total_years,
        durations=d,
        peaks=pk,
        years=float(total_years),
    )
