"""Estimators for the merit-order study: fixed effects by alternating projections, OLS and two-stage least squares
with standard errors clustered by week, first-stage strength and the Hansen J test.

Every function works on plain NumPy arrays, so the tests can check it against a reference implementation
(linearmodels) and against simulated data with a known answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse, stats


def as_2d(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a[:, None] if a.ndim == 1 else a


def group_codes(g: np.ndarray) -> np.ndarray:
    """Integer codes 0..G-1 for the levels of ``g``."""
    return np.unique(np.asarray(g), return_inverse=True)[1].ravel()


def indicators(groups: list[np.ndarray]) -> sparse.csr_matrix:
    """Sparse 0/1 matrix with one column for each level of each grouping."""
    blocks = []
    for g in groups:
        c = group_codes(g)
        n = len(c)
        blocks.append(sparse.csr_matrix((np.ones(n), (np.arange(n), c)), shape=(n, c.max() + 1)))
    return sparse.hstack(blocks).tocsr()


def absorb(a: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Remove the fixed effects of every grouping in ``groups`` from each column of ``a``.

    The residuals of a least-squares regression on every group dummy, computed through the normal equations of
    the sparse dummy matrix: the cross-product is only as large as the number of groups (about a thousand here),
    so this is exact and fast, where alternating projections converge slowly when groupings overlap, as weeks and
    months do.
    """
    out = as_2d(a)
    d = indicators(groups)
    gram = (d.T @ d).toarray()
    coef = np.linalg.lstsq(gram, d.T @ out, rcond=None)[0]
    return out - d @ coef


def fe_rank(groups: list[np.ndarray]) -> int:
    """Number of independent fixed effects in ``groups`` (for the small-sample factor)."""
    d = indicators(groups)
    return int(np.linalg.matrix_rank((d.T @ d).toarray()))


def residualise(a: np.ndarray, w: np.ndarray | None) -> np.ndarray:
    """Residuals of each column of ``a`` on the columns of ``w`` (Frisch-Waugh-Lovell)."""
    a = as_2d(a)
    if w is None or w.shape[1] == 0:
        return a
    coef, *_ = np.linalg.lstsq(w, a, rcond=None)
    return a - w @ coef


def cluster_meat(scores: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Sum over clusters of the outer product of the within-cluster sums of ``scores``."""
    g = codes.max() + 1
    sums = np.column_stack([np.bincount(codes, weights=scores[:, j], minlength=g) for j in range(scores.shape[1])])
    return sums.T @ sums


def robust_wald(coef: np.ndarray, cov: np.ndarray) -> float:
    return float(coef @ np.linalg.solve(cov, coef))


@dataclass
class IVFit:
    """Coefficients on the endogenous regressors, with standard errors clustered by ``clusters``."""

    names: list[str]
    coef: np.ndarray
    cov: np.ndarray
    nobs: int
    nclusters: int
    first_stage_f: dict[str, float] = field(default_factory=dict)
    sw_f: dict[str, float] = field(default_factory=dict)
    j_stat: float | None = None
    j_df: int = 0
    resid: np.ndarray | None = None

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    def get(self, name: str) -> tuple[float, float]:
        i = self.names.index(name)
        return float(self.coef[i]), float(self.se[i])

    @property
    def j_pvalue(self) -> float | None:
        return None if self.j_stat is None else float(stats.chi2.sf(self.j_stat, self.j_df))

    def ci(self, name: str, level: float = 0.95) -> tuple[float, float]:
        b, s = self.get(name)
        q = stats.norm.ppf(0.5 + level / 2)
        return b - q * s, b + q * s


def small_sample(n: int, k: int, g: int) -> float:
    """Stata's factor for clustered errors: G/(G-1) times (N-1)/(N-K)."""
    return g / (g - 1) * (n - 1) / (n - k)


def first_stage_f(x: np.ndarray, z: np.ndarray, codes: np.ndarray, k_extra: int) -> float:
    """Clustered Wald test that every excluded instrument has a zero coefficient, divided by their number."""
    zz = np.linalg.inv(z.T @ z)
    pi = zz @ z.T @ x
    e = x - z @ pi
    n, m = z.shape
    cov = small_sample(n, m + k_extra, codes.max() + 1) * zz @ cluster_meat(z * e[:, None], codes) @ zz
    return robust_wald(pi, cov) / m


def tsls(
    y: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    w: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    names: list[str] | None = None,
    k_absorbed: int = 0,
    diagnostics: bool = True,
) -> IVFit:
    """Two-stage least squares of ``y`` on endogenous ``x`` with excluded instruments ``z`` and exogenous ``w``.

    Arrays should already be free of absorbed fixed effects; ``k_absorbed`` counts those effects for the
    small-sample factor. With ``z`` equal to ``x`` this is OLS. Standard errors are clustered by ``clusters``
    (each observation its own cluster when None).
    """
    y = as_2d(y)[:, 0]
    x, z = as_2d(x), as_2d(z)
    n, k = x.shape
    m = z.shape[1]
    if m < k:
        raise ValueError(f"{m} instruments for {k} endogenous regressors")
    kw = 0 if w is None else w.shape[1]
    yt, xt, zt = residualise(y, w)[:, 0], residualise(x, w), residualise(z, w)
    codes = np.arange(n) if clusters is None else group_codes(clusters)
    g = codes.max() + 1
    pi, *_ = np.linalg.lstsq(zt, xt, rcond=None)
    xhat = zt @ pi
    beta = np.linalg.solve(xhat.T @ xt, xhat.T @ yt)
    u = yt - xt @ beta
    bread = np.linalg.inv(xhat.T @ xhat)
    cov = small_sample(n, k + kw + k_absorbed, g) * bread @ cluster_meat(xhat * u[:, None], codes) @ bread
    names = names or [f"x{i}" for i in range(k)]
    fit = IVFit(names=names, coef=beta, cov=cov, nobs=n, nclusters=int(g), resid=u)
    if not diagnostics:
        return fit
    for j, nm in enumerate(names):
        fit.first_stage_f[nm] = first_stage_f(xt[:, j], zt, codes, kw + k_absorbed)
        if k == 1:
            fit.sw_f[nm] = fit.first_stage_f[nm]
            continue
        others = [i for i in range(k) if i != j]
        xo = xt[:, others]
        ho = zt @ np.linalg.lstsq(zt, xo, rcond=None)[0]
        delta = np.linalg.solve(ho.T @ xo, ho.T @ xt[:, j])
        e = xt[:, j] - xo @ delta
        fit.sw_f[nm] = first_stage_f(e, zt, codes, kw + k_absorbed) * m / (m - k + 1)
    if m > k:
        fit.j_stat, fit.j_df = hansen_j(yt, xt, zt, u, codes), m - k
    return fit


def hansen_j(y: np.ndarray, x: np.ndarray, z: np.ndarray, u_2sls: np.ndarray, codes: np.ndarray) -> float:
    """Hansen's J for the overidentifying restrictions, robust to clustering (two-step efficient GMM)."""
    s = cluster_meat(z * u_2sls[:, None], codes)
    s_inv = np.linalg.pinv(s)
    zx, zy = z.T @ x, z.T @ y
    b = np.linalg.solve(zx.T @ s_inv @ zx, zx.T @ s_inv @ zy)
    gbar = z.T @ (y - x @ b)
    return float(gbar @ s_inv @ gbar)


def ols(
    y: np.ndarray,
    x: np.ndarray,
    w: np.ndarray | None = None,
    clusters: np.ndarray | None = None,
    names: list[str] | None = None,
    k_absorbed: int = 0,
) -> IVFit:
    """OLS of ``y`` on ``x`` and ``w``, reporting the coefficients on ``x`` with clustered standard errors."""
    x = as_2d(x)
    return tsls(y, x, x, w=w, clusters=clusters, names=names, k_absorbed=k_absorbed, diagnostics=False)


def power_curve(v: np.ndarray, cut_in: float = 3.0, rated: float = 12.0, cut_out: float = 25.0) -> np.ndarray:
    """A generic wind-turbine power curve: share of rated output at hub-height wind speed ``v`` (m/s).

    Zero below cut-in, rising with the cube of the speed to one at rated speed, one up to cut-out, zero above.
    It is used only to turn wind speed into an instrument, so it needs to be monotone over the usual range,
    not exact for any turbine.
    """
    v = np.asarray(v, dtype=float)
    out = np.clip((v**3 - cut_in**3) / (rated**3 - cut_in**3), 0.0, 1.0)
    out[(v < cut_in) | (v >= cut_out)] = 0.0
    return out
