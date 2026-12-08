"""Temperature-mortality accounting with explicit boundaries.

The exposure-response functions are those of Masselot et al. (2023): for every city and adult age group,
a quadratic B-spline in daily mean temperature with internal knots at the 10th, 75th and 90th percentiles
of the city's 1990-2019 ERA5-Land series and boundary knots at its range. The log relative risk on a day
with temperature t is (B(t) - B(mmt)) . beta, where mmt is the minimum mortality temperature, and the
attributable fraction is 1 - exp(-log RR). Annual attributable deaths are the age group's annual deaths times
the mean attributable fraction over the days of the series. Days at or above mmt are heat days, the rest cold
days. This is the computation in 09_ResultsCityAge.R of the authors' repository, written in Python, and it
reproduces their published city and age results.

A warming counterfactual keeps the curve fixed and moves the temperatures: every day of the series is
cooled by ``delta`` degrees, the convention of Barnes et al. (2026) and Lomborg (2026) (one shift for every day
of a month), simplified here to one shift for the whole year. The basis is evaluated with the factual knots,
so cooled days below the factual minimum are extrapolated exactly as R's splines::bs does.

Everything is returned day by day, so that any accounting boundary (which months, which side of the curve,
which days, which cities, deaths or years of life) is a sum over a mask.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np
from scipy.interpolate import BSpline

DEGREE = 2
KNOT_PERCENTILES = (10.0, 75.0, 90.0)
# Percentile grid on which the authors search the minimum, and the admissible range of that minimum.
PRED_PERCENTILES = np.concatenate([np.arange(1, 11) / 10.0, np.arange(2, 99), 99 + np.arange(0, 10) / 10.0])
MMP_RANGE = (25.0, 99.0)
EXTREME_COLD_PERCENTILE = 2.5


def bs_basis(x: np.ndarray, knots: np.ndarray, boundary: tuple[float, float], degree: int = DEGREE) -> np.ndarray:
    """B-spline basis without intercept, identical to R's splines::bs(x, knots, degree, Boundary.knots).

    Values outside the boundary knots are extrapolated with R's Taylor expansion of order ``degree`` around a
    pivot a quarter of the way from the boundary knot to the nearest internal knot (R >= 3.2.3).
    """
    x = np.asarray(x, dtype=float)
    order = degree + 1
    lo, hi = float(boundary[0]), float(boundary[1])
    aknots = np.sort(np.concatenate([np.repeat(lo, order), np.asarray(knots, dtype=float), np.repeat(hi, order)]))
    nbasis = len(aknots) - order
    spline = BSpline(aknots, np.eye(nbasis), degree, extrapolate=False)
    basis = np.zeros((x.size, nbasis))
    inside = (x >= lo) & (x <= hi)
    if inside.any():
        # BSpline is right-open on its last interval; the right boundary is evaluated just inside it.
        xi = np.minimum(x[inside], np.nextafter(hi, -np.inf))
        basis[inside] = spline(xi)
    e = 0.25
    for pivot, mask in (
        ((1 - e) * lo + e * aknots[order], x < lo),
        ((1 - e) * hi + e * aknots[len(aknots) - order - 1], x > hi),
    ):
        if not mask.any():
            continue
        # Rows: derivatives of order 0..degree at the pivot, divided by their factorials.
        taylor = np.vstack([spline.derivative(d)(pivot) if d else spline(pivot) for d in range(order)])
        taylor = taylor / np.array([factorial(d) for d in range(order)], dtype=float)[:, None]
        powers = np.vstack([(x[mask] - pivot) ** d for d in range(order)]).T
        basis[mask] = powers @ taylor
    return basis[:, 1:]


@dataclass(frozen=True)
class CityCurve:
    """Exposure-response functions of one city: one coefficient vector and one minimum per age group."""

    code: str
    knots: np.ndarray
    boundary: tuple[float, float]
    coefs: np.ndarray  # (n_age, 5)
    mmt: np.ndarray  # (n_age,)

    @classmethod
    def from_series(cls, code: str, temps: np.ndarray, coefs: np.ndarray, mmt: np.ndarray) -> CityCurve:
        """Knots at the 10th, 75th and 90th percentiles of the series, boundary knots at its range."""
        knots = np.percentile(temps, KNOT_PERCENTILES)
        boundary = (float(np.min(temps)), float(np.max(temps)))
        return cls(code, knots, boundary, np.atleast_2d(np.asarray(coefs, dtype=float)), np.asarray(mmt, dtype=float))

    def basis(self, t: np.ndarray) -> np.ndarray:
        return bs_basis(t, self.knots, self.boundary)

    def log_rr(self, t: np.ndarray) -> np.ndarray:
        """Log relative risk against the minimum, (n_days, n_age)."""
        b = self.basis(np.asarray(t, dtype=float))
        centre = np.vstack([self.basis(np.array([m]))[0] for m in self.mmt])  # (n_age, 5)
        return b @ self.coefs.T - np.sum(centre * self.coefs, axis=1)[None, :]

    def search_mmt(self, temps: np.ndarray) -> np.ndarray:
        """Minimum over the authors' percentile grid within the 25th-99th percentiles (basis on the grid's range)."""
        grid = np.percentile(temps, PRED_PERCENTILES)
        ok = (PRED_PERCENTILES >= MMP_RANGE[0]) & (PRED_PERCENTILES <= MMP_RANGE[1])
        b = bs_basis(grid, self.knots, (float(grid.min()), float(grid.max())))
        fit = b[ok] @ self.coefs.T
        return grid[ok][np.argmin(fit, axis=0)]


def reweight_moderate_cold(log_rr: np.ndarray, t: np.ndarray, mmt: np.ndarray, cut: float, cut_log_rr: np.ndarray, weight: float) -> np.ndarray:
    """Scale the log relative risk on the moderate-cold segment [cut, mmt) by ``weight``.

    Below the cut the curve keeps its own increment over the cut value, so it stays continuous; with weight 0
    only the cold effect below the cut remains, measured from the cut.
    """
    if weight == 1.0:
        return log_rr
    t = t[:, None]
    moderate = (t < mmt[None, :]) & (t >= cut)
    extreme = t < cut
    out = np.where(moderate, weight * log_rr, log_rr)
    return np.where(extreme, log_rr - (1.0 - weight) * cut_log_rr[None, :], out)


@dataclass(frozen=True)
class DayAccount:
    """Annualised attributable deaths per day and age group, split by side of the minimum, (n_days, n_age)."""

    heat: np.ndarray
    cold: np.ndarray


def attributable_by_day(
    curve: CityCurve,
    temps: np.ndarray,
    deaths: np.ndarray,
    factual: np.ndarray,
    curve_shift: float = 0.0,
    moderate_cold_weight: float = 1.0,
    extreme_cold_percentile: float = EXTREME_COLD_PERCENTILE,
) -> DayAccount:
    """Deaths attributable to temperature on each day of ``temps``, divided by the number of days.

    Summing over all days gives annual deaths. ``curve_shift`` = s moves the whole curve s degrees down (a
    population adapted to a climate s degrees cooler): the relative risk at t is the original one at t + s.
    ``factual`` is the observed series, which fixes the extreme-cold cut (its 2.5th percentile by default).
    """
    t_curve = np.asarray(temps, dtype=float) + curve_shift  # position on the original curve
    lrr = curve.log_rr(t_curve)
    if moderate_cold_weight != 1.0:
        cut = float(np.percentile(factual, extreme_cold_percentile))
        cut_lrr = curve.log_rr(np.array([cut]))[0]
        lrr = reweight_moderate_cold(lrr, t_curve, curve.mmt, cut, cut_lrr, moderate_cold_weight)
    return split_attributable(lrr, t_curve, curve.mmt, deaths)


def split_attributable(log_rr: np.ndarray, t_curve: np.ndarray, mmt: np.ndarray, deaths: np.ndarray) -> DayAccount:
    """Attributable fraction 1 - exp(-log RR) times annual deaths over the number of days, split at the minimum."""
    af = 1.0 - np.exp(-log_rr)
    heat_day = t_curve[:, None] >= mmt[None, :]
    scale = np.asarray(deaths, dtype=float)[None, :] / t_curve.size
    return DayAccount(np.where(heat_day, af, 0.0) * scale, np.where(heat_day, 0.0, af) * scale)


@dataclass(frozen=True)
class WarmingEffect:
    """Per day and age group: extra heat deaths and avoided cold deaths in world A against world B."""

    extra_heat: np.ndarray
    avoided_cold: np.ndarray

    def net(self) -> np.ndarray:
        """Net extra deaths: positive means warming adds deaths."""
        return self.extra_heat - self.avoided_cold


def warming_by_day(
    curve: CityCurve,
    factual: np.ndarray,
    deaths: np.ndarray,
    delta: float,
    future: float = 0.0,
    adaptation: float = 0.0,
    moderate_cold_weight: float = 1.0,
) -> WarmingEffect:
    """World A: the factual series plus ``future`` degrees. World B: the factual series minus ``delta`` degrees.

    With ``adaptation`` = a, the population of world B has a curve a * delta degrees cooler; a = 0 is the fixed
    curve of the published studies, a = 1 full adaptation to the cooler climate.
    """
    a = attributable_by_day(curve, factual + future, deaths, factual, 0.0, moderate_cold_weight)
    b = attributable_by_day(curve, factual - delta, deaths, factual, adaptation * delta, moderate_cold_weight)
    return WarmingEffect(a.heat - b.heat, b.cold - a.cold)
