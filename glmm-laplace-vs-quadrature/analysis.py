"""Laplace approximation against adaptive Gauss-Hermite quadrature in logistic random-intercept models.

Companion to the Medium article on numerical integration in generalized linear mixed models.

A logistic model with a random intercept per cluster has no closed-form likelihood. Each cluster contributes

    L_i = integral over b of  prod_j f(y_ij | b) * phi(b; 0, sigma^2)  db

and the estimates depend on how that one-dimensional integral is computed. This script fits the same model by
maximum likelihood with five integration rules (the Laplace approximation, adaptive Gauss-Hermite quadrature with
Q nodes, non-adaptive Gauss-Hermite quadrature, Monte Carlo with fixed draws, and adaptive quadrature with 50 nodes
as the reference) on three public clustered data sets and on simulated data whose truth is known. It also
compares the classical rules (trapezoid, Simpson, Gauss-Hermite, Monte Carlo) on single-cluster integrals.

Usage:
    python analysis.py            # full study, writes results/ and prints every number in the article
    python analysis.py --quick    # a few simulated data sets per cell, writes results/quick/
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import io
import json
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import time
import urllib.request
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, special

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"

SEED = 20261205
REFERENCE_Q = 50  # adaptive nodes of the reference fit
LOG_SIGMA_BOUNDS = (math.log(1e-3), math.log(50.0))
GRAD_STEP = 1e-4
NEWTON_TOL = 1e-12

RDATASETS = (
    "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/1dcc2bf5f955cc1224a3e1307256e1fe86b68dae/csv"
)
SOURCES: dict[str, dict[str, object]] = {
    # Toenail trial (De Backer et al. 1998; Lesaffre and Spiessens 2001), as shipped with the R package lme4.
    "toenail.csv": {
        "url": f"{RDATASETS}/lme4/toenail.csv",
        "sha256": "2d147344995318ae5fd4de6d7eb05765b095084eb20f6821e1850a216b022564",
    },
    # Bangladesh Fertility Survey 1989 contraception subsample (Huq and Cleland 1990), R package mlmRev.
    "Contraception.csv": {
        "url": f"{RDATASETS}/mlmRev/Contraception.csv",
        "sha256": "dd76de5f4f1fb57081b01ef0f81581cd928ad545d13feb8bf7d337d71e690034",
    },
    # Contagious bovine pleuropneumonia in Ethiopian herds (Lesnoff et al. 2004), R package lme4.
    "cbpp.csv": {
        "url": f"{RDATASETS}/lme4/cbpp.csv",
        "sha256": "8919ad586aabfa75fa3b3ece7ad7b398c7b31bf17467f17c304cbec86afa910a",
    },
}

# Simulation grid: logit P(y_ij = 1 | b_i) = beta0 + beta1 * treatment_i + beta2 * x_ij + b_i, b_i ~ N(0, sigma^2).
SIM_CLUSTERS = 200
SIM_SIZES = (2, 5, 10, 30)
SIM_SIGMAS = (0.5, 1.0, 2.0, 4.0)
SIM_BETA = (-1.0, 1.0, 0.5)
SIM_COEF = ("intercept", "treatment", "x")
SIM_METHODS = (("laplace", 1), ("aghq", 3), ("aghq", 7), ("ghq", 10), ("aghq", 25))
SIM_REFERENCE = "aghq25"

# Rules compared on the toenail data and on single-cluster integrals.
NODE_GRID = (1, 2, 3, 4, 5, 7, 10, 15, 20, 25, 30, 40, 50, 75, 100)
MC_DRAWS = (50, 200, 1000)
MC_SEEDS = 10
RULE_EVALS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50, 70, 100, 150, 200, 300, 500, 1000)
RULE_MC_EVALS = (10, 30, 100, 300, 1000, 3000, 10000)
RULE_MC_SEEDS = 400
RULE_RANGE = 8.0  # trapezoid and Simpson integrate b over +-RULE_RANGE * sigma
RULE_MAX_NODES = 300  # Gauss-Hermite weights underflow beyond this
FLOOR = 1e-12  # errors below this are rounding noise and are printed as such
TIE_TOL = 1e-3  # a fit counts as below the reference only if sigma is lower by more than this
CHECK_REPS = 10  # data sets of the two sigma = 4 cells with the smallest and largest clusters, refitted with 50 nodes


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    """Return the hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def fetch(name: str, cache: Path = CACHE) -> bytes:
    """Return the bytes of a pinned source file, downloading it once into ``cache``.

    The download is accepted only if its SHA-256 matches the pinned digest; otherwise ``RuntimeError``.
    """
    src = SOURCES[name]
    path = cache / name
    if path.exists() and sha256_bytes(path.read_bytes()) == src["sha256"]:
        return path.read_bytes()
    cache.mkdir(parents=True, exist_ok=True)
    try:
        body = urllib.request.urlopen(str(src["url"]), timeout=120).read()
    except Exception as exc:  # reported with the source name, then raised as a verification failure
        raise RuntimeError(f"download of {name} from {src['url']} failed: {exc}") from exc
    if sha256_bytes(body) != src["sha256"]:
        raise RuntimeError(f"hash mismatch for {name} from {src['url']}")
    path.write_bytes(body)
    return body


def read_csv(name: str) -> list[dict[str, str]]:
    """Rows of a pinned CSV file as dictionaries."""
    return list(csv.DictReader(io.StringIO(fetch(name).decode())))


@dataclass(frozen=True)
class Clustered:
    """Binomial responses grouped in clusters, padded to the largest cluster.

    ``X`` has shape (m, nmax, p), ``y`` and ``n`` (successes and trials) have shape (m, nmax). Padding cells have
    ``n = 0`` and contribute nothing. ``log_choose`` is the sum of the log binomial coefficients, a constant that
    makes the log-likelihood comparable with R's ``glmer``.
    """

    name: str
    coef: tuple[str, ...]
    X: np.ndarray
    y: np.ndarray
    n: np.ndarray
    log_choose: float

    @property
    def m(self) -> int:
        return self.y.shape[0]

    @property
    def sizes(self) -> np.ndarray:
        return (self.n > 0).sum(axis=1)


def pack(name: str, coef: tuple[str, ...], groups: list[str], X: np.ndarray, y: np.ndarray, n: np.ndarray) -> Clustered:
    """Group rows by cluster label (in order of first appearance) and pad them into a :class:`Clustered`."""
    order: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        order.setdefault(g, []).append(i)
    m, nmax, p = len(order), max(len(v) for v in order.values()), X.shape[1]
    Xp, yp, np_ = np.zeros((m, nmax, p)), np.zeros((m, nmax)), np.zeros((m, nmax))
    for c, rows in enumerate(order.values()):
        k = len(rows)
        Xp[c, :k], yp[c, :k], np_[c, :k] = X[rows], y[rows], n[rows]
    log_choose = float(np.sum(special.gammaln(n + 1) - special.gammaln(y + 1) - special.gammaln(n - y + 1)))
    return Clustered(name, coef, Xp, yp, np_, log_choose)


def load_toenail() -> Clustered:
    """Toenail trial: moderate or severe onycholysis ~ treatment * time + (1 | patient)."""
    rows = read_csv("toenail.csv")
    terb = np.array([r["treatment"] == "terbinafine" for r in rows], dtype=float)
    t = np.array([float(r["time"]) for r in rows])
    X = np.column_stack([np.ones(len(rows)), terb, t, terb * t])
    y = np.array([r["outcome"] == "moderate or severe" for r in rows], dtype=float)
    coef = ("intercept", "terbinafine", "month", "terbinafine x month")
    return pack("toenail", coef, [r["patientID"] for r in rows], X, y, np.ones(len(rows)))


def load_contraception() -> Clustered:
    """Bangladesh survey: contraceptive use ~ age + age^2 + urban + living children + (1 | district)."""
    rows = read_csv("Contraception.csv")
    age = np.array([float(r["age"]) for r in rows])
    urban = np.array([r["urban"] == "Y" for r in rows], dtype=float)
    livch = [r["livch"] for r in rows]
    dummies = [np.array([v == level for v in livch], dtype=float) for level in ("1", "2", "3+")]
    X = np.column_stack([np.ones(len(rows)), age, age**2, urban, *dummies])
    y = np.array([r["use"] == "Y" for r in rows], dtype=float)
    coef = ("intercept", "age", "age^2", "urban", "1 child", "2 children", "3+ children")
    return pack("contraception", coef, [r["district"] for r in rows], X, y, np.ones(len(rows)))


def load_cbpp() -> Clustered:
    """CBPP herds: cbind(incidence, size - incidence) ~ period + (1 | herd)."""
    rows = read_csv("cbpp.csv")
    period = [r["period"] for r in rows]
    dummies = [np.array([v == level for v in period], dtype=float) for level in ("2", "3", "4")]
    X = np.column_stack([np.ones(len(rows)), *dummies])
    y = np.array([float(r["incidence"]) for r in rows])
    n = np.array([float(r["size"]) for r in rows])
    return pack("cbpp", ("intercept", "period 2", "period 3", "period 4"), [r["herd"] for r in rows], X, y, n)


LOADERS = {"toenail": load_toenail, "contraception": load_contraception, "cbpp": load_cbpp}


# --------------------------------------------------------------------------------------------
# The integrals
# --------------------------------------------------------------------------------------------


@functools.cache
def hermite(q: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite nodes and log weights for the weight function exp(-z^2)."""
    z, w = np.polynomial.hermite.hermgauss(q)
    return z, np.log(w)


def conditional_loglik(eta: np.ndarray, y: np.ndarray, n: np.ndarray, b: np.ndarray) -> np.ndarray:
    """sum_j log f(y_ij | b_ik) without the binomial coefficients, for every cluster i and value b_ik.

    ``eta`` (m, nmax) is the fixed-effect linear predictor, ``b`` has shape (m, K); the result has shape (m, K).
    """
    e = eta[:, None, :] + b[:, :, None]
    return np.sum(y[:, None, :] * e - n[:, None, :] * np.logaddexp(0.0, e), axis=2)


def posterior_modes(
    eta: np.ndarray, y: np.ndarray, n: np.ndarray, sigma: float, tol: float = NEWTON_TOL, max_iter: int = 200
) -> tuple[np.ndarray, np.ndarray]:
    """Mode of each cluster's integrand and the curvature there, by safeguarded Newton steps.

    The log integrand h_i(b) = sum_j log f(y_ij | b) - b^2 / (2 sigma^2) is strictly concave, so a Newton step
    is an ascent direction and halving it until h does not decrease always succeeds. Returns the modes and
    H_i = -h_i''(mode).
    """
    inv_s2 = 1.0 / sigma**2
    b = np.zeros(eta.shape[0])

    def h(v: np.ndarray) -> np.ndarray:
        return conditional_loglik(eta, y, n, v[:, None])[:, 0] - 0.5 * inv_s2 * v * v

    hb = h(b)
    for _ in range(max_iter):
        p = special.expit(eta + b[:, None])
        grad = np.sum(y - n * p, axis=1) - inv_s2 * b
        curv = np.sum(n * p * (1.0 - p), axis=1) + inv_s2
        step = grad / curv
        t = np.ones_like(b)
        new = b + step
        hn = h(new)
        for _ in range(60):
            bad = hn < hb - 1e-14 * (1.0 + np.abs(hb))
            if not bad.any():
                break
            t[bad] *= 0.5
            new = b + t * step
            hn = np.where(bad, h(new), hn)
        b, hb = new, hn
        if np.max(np.abs(t * step)) < tol:
            break
    p = special.expit(eta + b[:, None])
    return b, np.sum(n * p * (1.0 - p), axis=1) + inv_s2


def cluster_logliks(
    theta: np.ndarray, data: Clustered, method: str, q: int = 1, draws: np.ndarray | None = None
) -> np.ndarray:
    """Approximate log L_i for every cluster at theta = (beta, log sigma), without binomial coefficients.

    Methods: ``laplace`` (adaptive quadrature with one node), ``aghq`` (adaptive Gauss-Hermite with ``q`` nodes,
    centred at each cluster's mode and scaled by its curvature), ``ghq`` (Gauss-Hermite with ``q`` nodes on the
    prior of b, the same nodes for every cluster) and ``mc`` (the average of the conditional likelihood over
    fixed standard normal ``draws`` of shape (m, R), scaled by sigma).
    """
    beta, sigma = theta[:-1], math.exp(theta[-1])
    eta = data.X @ beta
    if method in ("laplace", "aghq"):
        z, logw = hermite(1 if method == "laplace" else q)
        mode, curv = posterior_modes(eta, data.y, data.n, sigma)
        scale = math.sqrt(2.0) / np.sqrt(curv)
        b = mode[:, None] + scale[:, None] * z[None, :]
        log_prior = -0.5 * (b / sigma) ** 2 - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)
        terms = logw[None, :] + z[None, :] ** 2 + conditional_loglik(eta, data.y, data.n, b) + log_prior
        return np.log(scale) + special.logsumexp(terms, axis=1)
    if method == "ghq":
        z, logw = hermite(q)
        b = np.broadcast_to(math.sqrt(2.0) * sigma * z, (data.m, q))
        terms = logw[None, :] + conditional_loglik(eta, data.y, data.n, b)
        return special.logsumexp(terms, axis=1) - 0.5 * math.log(math.pi)
    if method == "mc":
        if draws is None:
            raise ValueError("method 'mc' needs draws")
        terms = conditional_loglik(eta, data.y, data.n, sigma * draws)
        return special.logsumexp(terms, axis=1) - math.log(draws.shape[1])
    raise ValueError(f"unknown method {method!r}")


def loglik(theta: np.ndarray, data: Clustered, method: str, q: int = 1, draws: np.ndarray | None = None) -> float:
    """Approximate marginal log-likelihood, binomial coefficients included."""
    return float(np.sum(cluster_logliks(theta, data, method, q, draws))) + data.log_choose


def cluster_logliks_exact(theta: np.ndarray, data: Clustered) -> np.ndarray:
    """log L_i by adaptive Gauss-Kronrod integration (scipy.integrate.quad), split at each cluster's mode.

    Slow, used only to check the reference rule at the estimates.
    """
    beta, sigma = theta[:-1], math.exp(theta[-1])
    eta = data.X @ beta
    mode, _ = posterior_modes(eta, data.y, data.n, sigma)
    out = np.empty(data.m)
    for i in range(data.m):
        e, yi, ni = eta[i : i + 1], data.y[i : i + 1], data.n[i : i + 1]

        def log_g(b: float, e: np.ndarray = e, yi: np.ndarray = yi, ni: np.ndarray = ni) -> float:
            cond = conditional_loglik(e, yi, ni, np.array([[b]]))[0, 0]
            return cond - 0.5 * (b / sigma) ** 2 - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)

        peak = log_g(mode[i])
        total = 0.0
        for lo, hi in ((-np.inf, mode[i]), (mode[i], np.inf)):
            val, _ = integrate.quad(
                lambda b, peak=peak, log_g=log_g: math.exp(log_g(b) - peak), lo, hi, epsabs=0.0, epsrel=1e-12, limit=400
            )
            total += val
        out[i] = peak + math.log(total)
    return out


# --------------------------------------------------------------------------------------------
# Maximum likelihood
# --------------------------------------------------------------------------------------------


def glm_start(data: Clustered, iterations: int = 25) -> np.ndarray:
    """Ordinary logistic regression (no random effect) by Newton steps, the starting point of every fit."""
    keep = data.n > 0
    X, y, n = data.X[keep], data.y[keep], data.n[keep]
    beta = np.zeros(X.shape[1])
    for _ in range(iterations):
        p = special.expit(X @ beta)
        beta = beta + np.linalg.solve((X * (n * p * (1 - p))[:, None]).T @ X, X.T @ (y - n * p))
    return beta


def numerical_gradient(f, x: np.ndarray, step: float = GRAD_STEP) -> np.ndarray:
    """Central-difference gradient."""
    g = np.empty_like(x)
    for k in range(x.size):
        e = np.zeros_like(x)
        e[k] = step
        g[k] = (f(x + e) - f(x - e)) / (2.0 * step)
    return g


def numerical_hessian(f, x: np.ndarray, step: float = 1e-3) -> np.ndarray:
    """Central-difference Hessian, symmetrised."""
    k = x.size
    H = np.empty((k, k))
    for a in range(k):
        for c in range(a, k):
            ea, ec = np.zeros(k), np.zeros(k)
            ea[a], ec[c] = step, step
            val = (f(x + ea + ec) - f(x + ea - ec) - f(x - ea + ec) + f(x - ea - ec)) / (4.0 * step * step)
            H[a, c] = H[c, a] = val
    return H


@dataclass
class Fit:
    """One maximum-likelihood fit: estimates, standard errors and the approximate log-likelihood."""

    method: str
    q: int
    theta: np.ndarray
    se: np.ndarray
    loglik: float
    boundary: bool
    evaluations: int

    @property
    def sigma(self) -> float:
        return math.exp(float(self.theta[-1]))

    @property
    def sigma_se(self) -> float:
        return self.sigma * float(self.se[-1])

    def as_dict(self, data: Clustered) -> dict:
        return {
            "method": self.method,
            "q": self.q,
            "beta": dict(zip(data.coef, self.theta[:-1].tolist(), strict=True)),
            "beta_se": dict(zip(data.coef, self.se[:-1].tolist(), strict=True)),
            "sigma": self.sigma,
            "sigma_se": self.sigma_se,
            "loglik": self.loglik,
            "boundary": self.boundary,
            "evaluations": self.evaluations,
        }


def fit(
    data: Clustered,
    method: str,
    q: int = 1,
    draws: np.ndarray | None = None,
    start: np.ndarray | None = None,
    with_se: bool = True,
) -> Fit:
    """Maximise the approximate log-likelihood of ``method`` over theta = (beta, log sigma).

    L-BFGS-B with central-difference gradients (log sigma kept in [log 0.001, log 50]), then one Newton step on a
    central-difference Hessian when it is positive definite and lowers the objective. Standard errors come from
    the inverse of that Hessian. A fit is ``boundary`` if log sigma ends at its lower bound. Non-constant columns
    of X are divided by their standard deviation during the search (better conditioning), and the estimates
    and standard errors are mapped back to the original columns.
    """
    keep = data.n > 0
    scale = data.X[keep].std(axis=0)
    scale[scale == 0.0] = 1.0
    unscaled = data
    data = Clustered(data.name, data.coef, data.X / scale, data.y, data.n, data.log_choose)
    to_internal = np.append(scale, 1.0)
    count = [0]

    def objective(th: np.ndarray) -> float:
        count[0] += 1
        return -loglik(th, data, method, q, draws)

    x0 = np.append(glm_start(unscaled), 0.0) if start is None else np.asarray(start, dtype=float).copy()
    x0 = x0 * to_internal
    bounds = [(None, None)] * (x0.size - 1) + [LOG_SIGMA_BOUNDS]
    res = optimize.minimize(
        objective,
        x0,
        jac=lambda th: numerical_gradient(objective, th),
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 1000, "ftol": 1e-15, "gtol": 1e-6},
    )
    theta, value = res.x, float(res.fun)
    boundary = bool(theta[-1] <= LOG_SIGMA_BOUNDS[0] + 1e-6)
    se = np.full(theta.size, np.nan)
    if with_se or not boundary:
        free = slice(0, theta.size - 1) if boundary else slice(0, theta.size)

        def sub(th_free: np.ndarray) -> float:
            th = theta.copy()
            th[free] = th_free
            return objective(th)

        H = numerical_hessian(sub, theta[free])
        if np.all(np.linalg.eigvalsh(H) > 0):
            if not boundary:
                cand = theta.copy()
                cand[free] = theta[free] - np.linalg.solve(H, numerical_gradient(sub, theta[free]))
                cand_value = objective(cand)
                if cand_value < value and LOG_SIGMA_BOUNDS[0] < cand[-1] < LOG_SIGMA_BOUNDS[1]:
                    theta, value = cand, cand_value
                    H = numerical_hessian(sub, theta[free])
            if with_se and np.all(np.linalg.eigvalsh(H) > 0):
                se[free] = np.sqrt(np.diag(np.linalg.inv(H)))
    return Fit(method, q, theta / to_internal, se / to_internal, -value, boundary, count[0])


# --------------------------------------------------------------------------------------------
# Real data
# --------------------------------------------------------------------------------------------


def response_pattern(data: Clustered) -> np.ndarray:
    """'none' if a cluster has no events, 'all' if every trial is an event, else 'mixed'."""
    events, trials = data.y.sum(axis=1), data.n.sum(axis=1)
    return np.where(events == 0, "none", np.where(events == trials, "all", "mixed"))


def run_dataset(task: tuple[str, dict]) -> dict:
    """Every integration rule on one data set, the reference checked against adaptive Gauss-Kronrod."""
    name, cfg = task
    t0 = time.perf_counter()
    data = LOADERS[name]()
    laplace = fit(data, "laplace")
    ref = fit(data, "aghq", REFERENCE_Q, start=laplace.theta)
    out: dict = {
        "name": name,
        "clusters": data.m,
        "observations": int((data.n > 0).sum()),
        "trials": float(data.n.sum()),
        "events": float(data.y.sum()),
        "sizes": data.sizes.tolist(),
        "coef": list(data.coef),
        "laplace": laplace.as_dict(data),
        "reference": ref.as_dict(data),
    }
    pattern = response_pattern(data)
    out["patterns"] = {p: int(np.sum(pattern == p)) for p in ("none", "mixed", "all")}
    # Per-cluster error of the Laplace rule, both evaluated at the reference estimates.
    exact = cluster_logliks_exact(ref.theta, data)
    ref_i = cluster_logliks(ref.theta, data, "aghq", REFERENCE_Q)
    lap_i = cluster_logliks(ref.theta, data, "laplace")
    out["reference_vs_exact_max_abs"] = float(np.max(np.abs(ref_i - exact)))
    out["laplace_error"] = {
        p: {
            "clusters": int(np.sum(pattern == p)),
            "sum": float(np.sum((lap_i - exact)[pattern == p])),
            "mean": float(np.mean((lap_i - exact)[pattern == p])) if np.any(pattern == p) else float("nan"),
        }
        for p in ("none", "mixed", "all")
    }
    out["laplace_error_by_cluster"] = (lap_i - exact).tolist()
    # The same error at the Laplace estimates: how it changes between the two fits is what moves the maximum.
    exact_at_lap = cluster_logliks_exact(laplace.theta, data)
    err_at_lap = cluster_logliks(laplace.theta, data, "laplace") - exact_at_lap
    out["laplace_error_at_laplace_estimates"] = {
        p: float(np.sum(err_at_lap[pattern == p])) for p in ("none", "mixed", "all")
    }
    out["laplace_error_at_laplace_estimates_by_cluster"] = err_at_lap.tolist()
    out["pattern_by_cluster"] = pattern.tolist()
    out["events_by_cluster"] = data.y.sum(axis=1).tolist()
    out["first_covariate_by_cluster"] = data.X[:, 0, 1].tolist()  # toenail: 1 = terbinafine
    # The Laplace log-likelihood surface checked against the reference at the Laplace estimates.
    out["loglik_at_laplace_estimates"] = {
        "laplace": loglik(laplace.theta, data, "laplace"),
        "reference": loglik(laplace.theta, data, "aghq", REFERENCE_Q),
    }
    if name == "toenail":
        # What the two fits say about itraconazole patients at month 0: the typical patient (b = 0) and the share
        # of all patients (b averaged over N(0, sigma^2)), against the observed share of month-0 visits.
        z, logw = hermite(200)
        base = {}
        for label, f in (("laplace", laplace), ("reference", ref)):
            b0, sig = float(f.theta[0]), f.sigma
            share = float(np.sum(np.exp(logw) * special.expit(b0 + math.sqrt(2.0) * sig * z)) / math.sqrt(math.pi))
            base[label] = {"typical": float(special.expit(b0)), "share": share}
        rows = (data.n > 0) & (data.X[:, :, 1] == 0.0) & (data.X[:, :, 2] == 0.0)
        base["observed"] = {"share": float(data.y[rows].mean()), "visits": int(rows.sum())}
        out["baseline_itraconazole"] = base
        grid = cfg["node_grid"]
        out["aghq_by_q"] = [fit(data, "aghq", q, start=laplace.theta).as_dict(data) for q in grid if q > 1]
        # One non-adaptive node puts every b_i at 0: ordinary logistic regression, sigma unidentified. Skipped.
        out["ghq_by_q"] = [fit(data, "ghq", q, start=laplace.theta).as_dict(data) for q in grid if q > 1]
        mc = []
        for r in cfg["mc_draws"]:
            for s in range(cfg["mc_seeds"]):
                draws = np.random.default_rng(np.random.SeedSequence([SEED, 1, r, s])).standard_normal((data.m, r))
                f = fit(data, "mc", draws=draws, start=laplace.theta, with_se=False)
                mc.append({"draws": r, "seed": s, **f.as_dict(data)})
        out["mc"] = mc
        out["single_cluster"] = single_cluster_rules(data, ref.theta, cfg)
    else:
        out["aghq_by_q"] = [fit(data, "aghq", q, start=laplace.theta).as_dict(data) for q in (3, 7, 25)]
    print(f"# {name}: {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    return out


def single_cluster_rules(data: Clustered, theta: np.ndarray, cfg: dict) -> dict:
    """Error of classical rules on two clusters' integrals, as a function of the integrand evaluations.

    Two 7-visit patients: the one with a single event whose Laplace error is largest, and the one with no events
    whose Laplace error is largest (no events is the most common pattern). Rules: Laplace and adaptive
    Gauss-Hermite (centred and scaled at the mode), Gauss-Hermite on the prior, trapezoid and Simpson on b in
    +-8 sigma, plain Monte Carlo from the prior (median absolute error over seeds).
    """
    beta, sigma = theta[:-1], math.exp(theta[-1])
    eta = data.X @ beta
    exact = cluster_logliks_exact(theta, data)
    lap = cluster_logliks(theta, data, "laplace")
    sizes, events = data.sizes, data.y.sum(axis=1)
    full = np.flatnonzero(sizes == sizes.max())

    def worst(k: int) -> int:
        return int(full[np.argmax(np.where(events[full] == k, np.abs(lap - exact)[full], -1.0))])

    out = {"sigma": sigma}
    for label, i in (("one_event", worst(1)), ("no_events", worst(0))):
        e, yi, ni = eta[i : i + 1], data.y[i : i + 1], data.n[i : i + 1]

        def log_g(b: np.ndarray, e: np.ndarray = e, yi: np.ndarray = yi, ni: np.ndarray = ni) -> np.ndarray:
            b = np.asarray(b, dtype=float)
            c = conditional_loglik(e, yi, ni, b.reshape(1, -1))[0]
            return c - 0.5 * (b / sigma) ** 2 - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)

        mode, curv = posterior_modes(e, yi, ni, sigma)
        rec: dict = {
            "cluster": i,
            "visits": int(sizes[i]),
            "events": int(events[i]),
            "exact": float(exact[i]),
            "mode": float(mode[0]),
            "curvature": float(curv[0]),
        }
        rules: dict[str, list] = {"aghq": [], "ghq": [], "trapezoid": [], "simpson": []}
        for k in cfg["rule_evals"]:
            if k <= RULE_MAX_NODES:
                z, logw = hermite(k)
                s = math.sqrt(2.0 / curv[0])
                rules["aghq"].append(
                    abs(math.log(s) + float(special.logsumexp(logw + z**2 + log_g(mode[0] + s * z))) - exact[i])
                )
                cond = conditional_loglik(e, yi, ni, (math.sqrt(2.0) * sigma * z).reshape(1, -1))[0]
                rules["ghq"].append(abs(float(special.logsumexp(logw + cond)) - 0.5 * math.log(math.pi) - exact[i]))
            else:
                rules["aghq"].append(None)
                rules["ghq"].append(None)
            if k >= 2:
                grid = np.linspace(-RULE_RANGE * sigma, RULE_RANGE * sigma, k)
                lg = log_g(grid)
                peak = lg.max()
                trap = integrate.trapezoid(np.exp(lg - peak), grid)
                rules["trapezoid"].append(abs(peak + math.log(trap) - exact[i]))
            else:
                rules["trapezoid"].append(None)
            if k >= 3:  # scipy's Simpson rule takes an even number of points too (Cartwright's correction)
                grid = np.linspace(-RULE_RANGE * sigma, RULE_RANGE * sigma, k)
                lg = log_g(grid)
                peak = lg.max()
                simp = integrate.simpson(np.exp(lg - peak), x=grid)
                rules["simpson"].append(abs(peak + math.log(simp) - exact[i]) if simp > 0 else None)
            else:
                rules["simpson"].append(None)
        mc = []
        for r in cfg["rule_mc_evals"]:
            rng = np.random.default_rng(np.random.SeedSequence([SEED, 2, i, r]))
            u = rng.standard_normal((cfg["rule_mc_seeds"], r))
            cond = conditional_loglik(
                np.repeat(e, u.shape[0], axis=0),
                np.repeat(yi, u.shape[0], axis=0),
                np.repeat(ni, u.shape[0], axis=0),
                sigma * u,
            )
            est = special.logsumexp(cond, axis=1) - math.log(r)
            mc.append(float(np.median(np.abs(est - exact[i]))))
        rec["evals"] = list(cfg["rule_evals"])
        rec["rules"] = rules
        rec["mc_evals"] = list(cfg["rule_mc_evals"])
        rec["mc_median_abs_error"] = mc
        grid = np.linspace(-RULE_RANGE * sigma, RULE_RANGE * sigma, 2001)
        rec["curve_b"] = grid.tolist()
        rec["curve_log_g"] = log_g(grid).tolist()
        z5, _ = hermite(5)
        rec["aghq5_nodes"] = (mode[0] + math.sqrt(2.0 / curv[0]) * z5).tolist()
        rec["ghq5_nodes"] = (math.sqrt(2.0) * sigma * z5).tolist()
        out[label] = rec
    return out


# --------------------------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------------------------


def simulate(rng: np.random.Generator, clusters: int, size: int, sigma: float) -> Clustered:
    """Binary responses from the simulation model, half the clusters treated, x_ij standard normal."""
    treat = (np.arange(clusters) % 2).astype(float)
    x = rng.standard_normal((clusters, size))
    b = sigma * rng.standard_normal(clusters)
    eta = SIM_BETA[0] + SIM_BETA[1] * treat[:, None] + SIM_BETA[2] * x + b[:, None]
    y = (rng.random((clusters, size)) < special.expit(eta)).astype(float)
    X = np.stack([np.ones_like(x), np.broadcast_to(treat[:, None], x.shape), x], axis=2)
    return Clustered(f"sim n={size} sigma={sigma}", SIM_COEF, X, y, np.ones_like(y), 0.0)


def run_replicate(task: tuple[int, int, int, float]) -> dict:
    """Fit every simulation method to one simulated data set."""
    cell, rep, size, sigma = task
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 3, cell, rep]))
    data = simulate(rng, SIM_CLUSTERS, size, sigma)
    pattern = response_pattern(data)
    out = {
        "size": size,
        "sigma": sigma,
        "rep": rep,
        "none": int(np.sum(pattern == "none")),
        "all": int(np.sum(pattern == "all")),
        "fits": {},
    }
    start = None
    for method, q in SIM_METHODS:
        f = fit(data, method, q, start=start)
        if method == "laplace":
            start = f.theta
        out["fits"][f"{method}{q}"] = {
            "theta": f.theta.tolist(),
            "se": [None if math.isnan(v) else v for v in f.se.tolist()],
            "sigma": f.sigma,
            "boundary": f.boundary,
            "loglik": f.loglik,
        }
    if size in (min(SIM_SIZES), max(SIM_SIZES)) and sigma == max(SIM_SIGMAS) and rep < CHECK_REPS:
        out["aghq50_sigma"] = fit(data, "aghq", 50, start=start, with_se=False).sigma
    return out


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def small(x: float, spec: str = ".1e") -> str:
    """Format an error, printing values below FLOOR as '<1e-12': they are rounding noise and differ between machines."""
    return f"<{FLOOR:.0e}" if x < FLOOR else format(x, spec)


def fmt(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}"


def interval(est: float, se: float) -> str:
    return f"{fmt(est)} (SE {fmt(se)})"


def print_fit(rec: dict, coef: list[str]) -> None:
    label = "Laplace" if rec["method"] == "laplace" else f"{rec['method'].upper()} Q={rec['q']}"
    if rec["method"] == "mc":
        label = f"MC R={rec.get('draws')}"
    print(f"   {label:16} loglik {rec['loglik']:.4f}   sigma {interval(rec['sigma'], rec['sigma_se'])}")
    for c in coef:
        print(f"   {'':16} {c:22} {interval(rec['beta'][c], rec['beta_se'][c])}")


def summarise_cell(reps: list[dict], key: str) -> dict:
    """Bias, standard deviation and RMSE of sigma-hat and each beta, and 95% Wald coverage of each beta."""
    sig = np.array([r["fits"][key]["sigma"] for r in reps])
    true_sigma = reps[0]["sigma"]
    out = {
        "sigma_mean": float(sig.mean()),
        "sigma_rel_bias": float(sig.mean() / true_sigma - 1.0),
        "sigma_rel_bias_se": float(sig.std(ddof=1) / math.sqrt(len(sig)) / true_sigma),
        "sigma_rmse": float(np.sqrt(np.mean((sig - true_sigma) ** 2))),
        "boundary": int(sum(r["fits"][key]["boundary"] for r in reps)),
    }
    ref = np.array([r["fits"][SIM_REFERENCE]["sigma"] for r in reps])
    out["sigma_minus_reference_mean"] = float(np.mean(sig - ref))
    out["sigma_minus_reference_sd"] = float(np.std(sig - ref, ddof=1))
    tr = np.array([r["fits"][key]["theta"][1] for r in reps]) - np.array(
        [r["fits"][SIM_REFERENCE]["theta"][1] for r in reps]
    )
    out["treatment_minus_reference_mean"] = float(np.mean(tr))
    ref_sd = float(np.std(ref, ddof=1))
    out["sigma_minus_reference_in_sd"] = float(np.mean(sig - ref) / ref_sd) if ref_sd > 0 else 0.0
    out["below_reference"] = int(np.sum(sig < ref - TIE_TOL))
    out["equal_at_zero"] = int(np.sum((np.abs(sig - ref) <= TIE_TOL) & (ref < 1e-2)))
    treat_se = np.array([np.nan if r["fits"][key]["se"][1] is None else r["fits"][key]["se"][1] for r in reps])
    out["treatment_se_mean"] = float(np.nanmean(treat_se))
    out["treatment_sd"] = float(np.std([r["fits"][key]["theta"][1] for r in reps], ddof=1))
    ref_se = np.array(
        [np.nan if r["fits"][SIM_REFERENCE]["se"][1] is None else r["fits"][SIM_REFERENCE]["se"][1] for r in reps]
    )
    out["treatment_minus_reference_in_se"] = float(np.mean(tr) / np.nanmean(ref_se))
    for k, c in enumerate(SIM_COEF):
        est = np.array([r["fits"][key]["theta"][k] for r in reps])
        se = np.array([np.nan if r["fits"][key]["se"][k] is None else r["fits"][key]["se"][k] for r in reps])
        ok = ~np.isnan(se)
        cover = np.abs(est[ok] - SIM_BETA[k]) <= 1.959964 * se[ok]
        out[c] = {
            "bias": float(est.mean() - SIM_BETA[k]),
            "bias_se": float(est.std(ddof=1) / math.sqrt(len(est))),
            "rmse": float(np.sqrt(np.mean((est - SIM_BETA[k]) ** 2))),
            "coverage": float(cover.mean()) if ok.any() else float("nan"),
            "with_se": int(ok.sum()),
        }
    return out


def print_report(real: list[dict], cells: list[dict], reps: list[dict], cfg: dict) -> None:
    print("Laplace approximation against adaptive Gauss-Hermite quadrature in logistic random-intercept models")
    print(f"seed {SEED}; reference: adaptive Gauss-Hermite with {REFERENCE_Q} nodes; log sigma in [log 0.001, log 50]")
    print()
    for d in real:
        coef = d["coef"]
        print(
            f"== {d['name']}: {d['clusters']} clusters, {d['observations']} rows, {d['events']:.0f} events in "
            f"{d['trials']:.0f} trials"
        )
        sizes = np.array(d["sizes"])
        print(f"   rows per cluster: min {sizes.min()}, median {np.median(sizes):g}, max {sizes.max()}")
        pat = d["patterns"]
        print(f"   clusters with no events {pat['none']}, mixed {pat['mixed']}, all events {pat['all']}")
        print_fit(d["laplace"], coef)
        print_fit(d["reference"], coef)
        print(
            f"   reference rule against adaptive Gauss-Kronrod at the reference estimates: max |difference| "
            f"{small(d['reference_vs_exact_max_abs'], '.2e')}"
        )
        at = d["loglik_at_laplace_estimates"]
        print(
            f"   at the Laplace estimates: Laplace loglik {at['laplace']:.4f}, reference loglik {at['reference']:.4f}"
        )
        for p in ("none", "mixed", "all"):
            e = d["laplace_error"][p]
            if e["clusters"]:
                print(
                    f"   Laplace error of log L_i at the reference estimates, {p:5} clusters ({e['clusters']}): "
                    f"sum {e['sum']:+.4f}, mean {e['mean']:+.5f}"
                )
        tilt = d["laplace_error_at_laplace_estimates"]
        print(
            "   Laplace error of log L_i at the Laplace estimates, by pattern: "
            + ", ".join(f"{p} {tilt[p]:+.4f}" for p in ("none", "mixed", "all") if d["laplace_error"][p]["clusters"])
        )
        if d["name"] == "toenail":
            ev = np.array(d["events_by_cluster"])
            change = np.array(d["laplace_error_at_laplace_estimates_by_cluster"]) - np.array(
                d["laplace_error_by_cluster"]
            )
            sizes = np.array(d["sizes"])
            print(
                "   change in the Laplace error from the reference to the Laplace estimates, seven-visit patients "
                "by events: " + ", ".join(f"{k}: {np.sum(change[(ev == k) & (sizes == 7)]):+.3f}" for k in range(8))
            )
            print(f"   ... all patients with fewer visits: {np.sum(change[sizes < 7]):+.3f}")
        print("   adaptive quadrature by nodes Q (sigma, then each coefficient):")
        for rec in d["aghq_by_q"]:
            betas = ", ".join(fmt(rec["beta"][c]) for c in coef)
            print(f"   AGHQ Q={rec['q']:<3} loglik {rec['loglik']:.4f}  sigma {fmt(rec['sigma'])}  beta {betas}")
        if "baseline_itraconazole" in d:
            b = d["baseline_itraconazole"]
            print(
                f"   itraconazole, month 0: typical patient {b['laplace']['typical']:.3f} (Laplace) and "
                f"{b['reference']['typical']:.3f} (reference); share of patients {b['laplace']['share']:.3f} and "
                f"{b['reference']['share']:.3f}; observed {b['observed']['share']:.3f} "
                f"of {b['observed']['visits']} visits"
            )
        if "ghq_by_q" in d:
            print("   non-adaptive Gauss-Hermite by nodes Q:")
            for rec in d["ghq_by_q"]:
                betas = ", ".join(fmt(rec["beta"][c]) for c in coef)
                print(
                    f"   GHQ  Q={rec['q']:<3} loglik {rec['loglik']:.4f}  sigma {fmt(rec['sigma'])}  beta {betas}  "
                    f"SE(sigma) {fmt(rec['sigma_se'])}"
                )
        if "mc" in d:
            print(f"   Monte Carlo with fixed draws, {cfg['mc_seeds']} seeds per number of draws R:")
            for r in cfg["mc_draws"]:
                recs = [x for x in d["mc"] if x["draws"] == r]
                sig = np.array([x["sigma"] for x in recs])
                inter = np.array([x["beta"][coef[-1]] for x in recs])
                print(
                    f"   MC R={r:<5} sigma mean {fmt(sig.mean())} range {fmt(sig.min())} to {fmt(sig.max())};  "
                    f"{coef[-1]} mean {fmt(inter.mean())} range {fmt(inter.min())} to {fmt(inter.max())}"
                )
        if "single_cluster" in d:
            sc = d["single_cluster"]
            print(f"   single-cluster integrals at the reference estimates (sigma {fmt(sc['sigma'])}):")
            for label in ("one_event", "no_events"):
                rec = sc[label]
                print(
                    f"   {label}: cluster {rec['cluster']}, {rec['visits']} visits, {rec['events']} events, "
                    f"log L_i {rec['exact']:.6f}, mode {fmt(rec['mode'])}, curvature {rec['curvature']:.4f}"
                )
                for rule in ("aghq", "ghq", "trapezoid", "simpson"):
                    pairs = [
                        f"{k}:{small(v)}"
                        for k, v in zip(rec["evals"], rec["rules"][rule], strict=True)
                        if v is not None and k in (1, 3, 5, 7, 10, 15, 20, 30, 50, 100, 200, 1000)
                    ]
                    print(f"      {rule:9} |error| by evaluations  " + "  ".join(pairs))
                pairs = [f"{k}:{v:.1e}" for k, v in zip(rec["mc_evals"], rec["mc_median_abs_error"], strict=True)]
                print("      MC median |error| by draws  " + "  ".join(pairs))
        print()
    print(
        f"== Simulation: {SIM_CLUSTERS} clusters, beta = {SIM_BETA} for {SIM_COEF}, "
        f"{cfg['sim_reps']} data sets per cell"
    )
    for cell in cells:
        print(
            f"-- cluster size {cell['size']}, sigma {cell['sigma']}: clusters with no events "
            f"{cell['none_mean']:.1f}, all events {cell['all_mean']:.1f} (means)"
        )
        for key, s in cell["summary"].items():
            b1, b2 = s["treatment"], s["x"]
            print(
                f"   {key:8} sigma mean {fmt(s['sigma_mean'])} rel. bias {s['sigma_rel_bias']:+.3f} "
                f"(SE {s['sigma_rel_bias_se']:.3f}) RMSE {fmt(s['sigma_rmse'])} at bound {s['boundary']};  "
                f"treatment bias {b1['bias']:+.3f} cover {b1['coverage']:.3f};  "
                f"x bias {b2['bias']:+.3f} cover {b2['coverage']:.3f};  "
                f"intercept bias {s['intercept']['bias']:+.3f};  minus reference: sigma "
                f"{s['sigma_minus_reference_mean']:+.3f} (SD {s['sigma_minus_reference_sd']:.3f}), treatment "
                f"{s['treatment_minus_reference_mean']:+.3f}"
            )
            print(
                f"   {'':8} sigma below reference by more than {TIE_TOL} in {s['below_reference']} "
                f"(both at zero in {s['equal_at_zero']}), "
                f"mean shift {s['sigma_minus_reference_in_sd']:+.2f} reference SDs;  treatment shift "
                f"{s['treatment_minus_reference_in_se']:+.2f} reference SEs, mean SE {s['treatment_se_mean']:.3f} "
                f"against SD of estimates {s['treatment_sd']:.3f}"
            )
    for size in (min(SIM_SIZES), max(SIM_SIZES)):
        checks = [r for r in reps if "aghq50_sigma" in r and r["size"] == size]
        if checks:
            diff = max(abs(r["aghq50_sigma"] - r["fits"][SIM_REFERENCE]["sigma"]) for r in checks)
            print(
                f"   check: {len(checks)} data sets with cluster size {size} and sigma {max(SIM_SIGMAS)} refitted "
                f"with 50 adaptive nodes, max |sigma(Q=50) - sigma(Q=25)| {diff:.4f}"
            )


def summarise(reps: list[dict]) -> list[dict]:
    """One summary per simulation cell, in the order of the grid."""
    cells = []
    for size in SIM_SIZES:
        for sigma in SIM_SIGMAS:
            rs = [r for r in reps if r["size"] == size and r["sigma"] == sigma]
            cells.append(
                {
                    "size": size,
                    "sigma": sigma,
                    "none_mean": float(np.mean([r["none"] for r in rs])),
                    "all_mean": float(np.mean([r["all"] for r in rs])),
                    "summary": {f"{m}{q}": summarise_cell(rs, f"{m}{q}") for m, q in SIM_METHODS},
                }
            )
    return cells


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="a few simulated data sets per cell")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--from-results", action="store_true", help="print the report from results/ without refitting anything"
    )
    args = parser.parse_args()
    cfg = {
        "node_grid": NODE_GRID,
        "mc_draws": MC_DRAWS,
        "mc_seeds": MC_SEEDS,
        "rule_evals": RULE_EVALS,
        "rule_mc_evals": RULE_MC_EVALS,
        "rule_mc_seeds": RULE_MC_SEEDS,
        "sim_reps": 200,
    }
    outdir = HERE / "results"
    if args.quick:
        cfg.update({"node_grid": (1, 3, 10, 50), "mc_draws": (50,), "mc_seeds": 2, "rule_mc_seeds": 50, "sim_reps": 3})
        outdir = outdir / "quick"
    if args.from_results:
        real = json.loads((outdir / "real.json").read_text())
        reps = json.loads((outdir / "simulation.json").read_text())["replicates"]
        print_report(real, summarise(reps), reps, cfg)
        return
    for name in SOURCES:  # download once, before the workers start
        fetch(name)
    tasks = [
        (c, rep, size, sigma)
        for c, (size, sigma) in enumerate((n, s) for n in SIM_SIZES for s in SIM_SIGMAS)
        for rep in range(cfg["sim_reps"])
    ]
    t0 = time.perf_counter()
    with Pool(args.workers) as pool:
        real = pool.map(run_dataset, [(name, cfg) for name in LOADERS], chunksize=1)
        reps = pool.map(run_replicate, tasks, chunksize=1)
    print(f"# total {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    cells = summarise(reps)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "real.json").write_text(json.dumps(real))
    (outdir / "simulation.json").write_text(json.dumps({"cells": cells, "replicates": reps}))
    print_report(real, cells, reps, cfg)


if __name__ == "__main__":
    main()
