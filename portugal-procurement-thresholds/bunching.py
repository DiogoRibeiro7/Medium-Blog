"""Bunching at a notch: excess contracts just below a value threshold and missing contracts just above.

A contract priced at or above the direct-award limit needs a slower procedure with more firms. If buyers
respond, contract prices pile up just below the limit and thin out just above it. The estimator follows the
bunching literature for notches (Kleven and Waseem, 2013):

1. Count contracts in bins of equal width around the threshold *z*; *z* is a bin edge.
2. Fit a polynomial in the bin midpoint to the counts outside an excluded window [*z_L*, *z_U*), with
   dummies for bins that start at round values (multiples of 1,000, 5,000 and 10,000 euros), because prices
   heap on round numbers whether or not a threshold sits there.
3. The fitted values, round-number effects included, are the counterfactual. Excess mass *B* is the sum of
   observed minus counterfactual over the bins in [*z_L*, *z*); missing mass *M* is the sum of counterfactual
   minus observed over [*z*, *z_U*).

Standard errors come from a residual bootstrap of the fit outside the window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ROUND_STEPS = (1_000.0, 5_000.0, 10_000.0)


def bin_counts(values: np.ndarray, lo: float, hi: float, width: float) -> tuple[np.ndarray, np.ndarray]:
    """Left edges and counts of half-open bins [edge, edge + width) covering [lo, hi)."""
    n = int(round((hi - lo) / width))
    if not np.isclose(lo + n * width, hi):
        raise ValueError("hi - lo must be a multiple of width")
    edges = lo + width * np.arange(n + 1)
    v = np.asarray(values, dtype=float)
    v = v[(v >= lo) & (v < hi)]
    idx = np.floor((v - lo) / width + 1e-9).astype(int)
    counts = np.bincount(idx, minlength=n).astype(float)
    return edges[:-1], counts


def _design(left: np.ndarray, width: float, z: float, degree: int, scale: float, steps: tuple[float, ...]) -> np.ndarray:
    mid = (left + width / 2 - z) / scale
    cols = [mid**k for k in range(degree + 1)]
    for s in steps:
        cols.append((np.isclose(np.mod(left, s), 0.0) | np.isclose(np.mod(left, s), s)).astype(float))
    return np.column_stack(cols)


@dataclass
class Bunching:
    z: float
    width: float
    left: np.ndarray
    observed: np.ndarray
    counterfactual: np.ndarray
    z_lo: float
    z_hi: float
    excess: float  # B, contracts
    missing: float  # M, contracts
    excess_ratio: float  # B divided by the counterfactual count in [z_lo, z)
    excess_value: float  # euros: excess contracts times the midpoint of their bins
    se_excess: float
    se_excess_ratio: float


def _fit(left, counts, width, z, z_lo, z_hi, degree, scale, steps, fit_above=True):
    X = _design(left, width, z, degree, scale, steps)
    keep = (left < z_lo) | (left >= z_hi) if fit_above else (left < z_lo)
    # Drop round-number dummies that are constant on the fitted sample, so the fit stays identified.
    cols = [0] + [j for j in range(1, X.shape[1]) if np.ptp(X[keep, j]) > 0]
    beta, *_ = np.linalg.lstsq(X[keep][:, cols], counts[keep], rcond=None)
    fitted = X[:, cols] @ beta
    return fitted, keep, X[:, cols]


def _summaries(left, counts, cf, width, z, z_lo, z_hi):
    below = (left >= z_lo) & (left < z)
    above = (left >= z) & (left < z_hi)
    excess = float(np.sum(counts[below] - cf[below]))
    missing = float(np.sum(cf[above] - counts[above]))
    base = float(np.sum(cf[below]))
    ratio = excess / base if base > 0 else float("nan")
    value = float(np.sum((counts[below] - cf[below]) * (left[below] + width / 2)))
    return excess, missing, ratio, value


def estimate(
    values: np.ndarray,
    z: float,
    *,
    width: float,
    lo: float,
    hi: float,
    z_lo: float,
    z_hi: float,
    degree: int = 5,
    steps: tuple[float, ...] = ROUND_STEPS,
    reps: int = 200,
    seed: int = 7,
    fit_above: bool = True,
) -> Bunching:
    """Bunching estimate at threshold ``z`` with excluded window [``z_lo``, ``z_hi``).

    With ``fit_above=False`` the counterfactual is fitted on the bins below ``z_lo`` only and extrapolated
    to [``z_lo``, ``z``): use it when the threshold also moves the density above it for good (a level shift),
    which a polynomial through both sides would smear into the window. Missing mass is then not estimated.
    """
    if not (lo < z_lo < z < z_hi < hi):
        raise ValueError("need lo < z_lo < z < z_hi < hi")
    for edge in (z, z_lo, z_hi):
        if not np.isclose(((edge - lo) / width) % 1, 0) and not np.isclose(((edge - lo) / width) % 1, 1):
            raise ValueError("z, z_lo and z_hi must be bin edges")
    scale = (hi - lo) / 2
    left, counts = bin_counts(values, lo, hi, width)
    cf, keep, X = _fit(left, counts, width, z, z_lo, z_hi, degree, scale, steps, fit_above)
    excess, missing, ratio, value = _summaries(left, counts, cf, width, z, z_lo, z_hi)
    if not fit_above:
        missing = float("nan")

    rng = np.random.default_rng(seed)
    resid = counts[keep] - cf[keep]
    boot_b, boot_r = [], []
    for _ in range(reps):
        sim = cf.copy()
        sim[keep] = cf[keep] + rng.choice(resid, size=resid.size, replace=True)
        sim[~keep] = counts[~keep]
        beta, *_ = np.linalg.lstsq(X[keep], sim[keep], rcond=None)
        cf_b = X @ beta
        b, _, r, _ = _summaries(left, sim, cf_b, width, z, z_lo, z_hi)
        boot_b.append(b)
        boot_r.append(r)
    return Bunching(
        z, width, left, counts, cf, z_lo, z_hi, excess, missing, ratio, value, float(np.std(boot_b, ddof=1)), float(np.std(boot_r, ddof=1))
    )


def below_above(values: np.ndarray, z: float, band: float) -> tuple[int, int]:
    """Contracts in [z - band, z) and in [z, z + band): the plainest view of a notch."""
    v = np.asarray(values, dtype=float)
    return int(np.sum((v >= z - band) & (v < z))), int(np.sum((v >= z) & (v < z + band)))


@dataclass
class Shift:
    bands: list[tuple[float, float]]
    observed: np.ndarray
    counterfactual: np.ndarray
    lo95: np.ndarray
    hi95: np.ndarray
    scale: float


def against_reference(
    treated: np.ndarray, control: np.ndarray, reference: tuple[float, float], bands: list[tuple[float, float]], reps: int = 500, seed: int = 11
) -> Shift:
    """Counts in ``bands`` for the treated contracts against the counts the control contracts' price shape
    predicts, after scaling the control to the treated count in a ``reference`` band that neither regime's
    thresholds touch. Intervals come from a Poisson bootstrap of every count involved.
    """
    t = np.asarray(treated, dtype=float)
    c = np.asarray(control, dtype=float)

    def count(v, a, b):
        return float(np.sum((v >= a) & (v < b)))

    rt, rc = count(t, *reference), count(c, *reference)
    obs = np.array([count(t, a, b) for a, b in bands])
    ctl = np.array([count(c, a, b) for a, b in bands])
    scale = rt / rc
    cf = ctl * scale
    rng = np.random.default_rng(seed)
    sims = []
    for _ in range(reps):
        s = rng.poisson(rt) / max(rng.poisson(rc), 1)
        sims.append(rng.poisson(obs) - rng.poisson(ctl) * s)
    sims = np.array(sims)
    return Shift(list(bands), obs, cf, np.percentile(sims, 2.5, axis=0), np.percentile(sims, 97.5, axis=0), scale)
