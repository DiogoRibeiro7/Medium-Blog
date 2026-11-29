"""Deterministic Bayesian normal-normal hierarchical meta-analysis on log ORs."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import norm

from meta_analysis import Effect

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Prior:
    """Zero-centred normal mean and half-normal heterogeneity priors on log OR."""

    mean_sd: float
    tau_sd: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) and x > 0 for x in (self.mean_sd, self.tau_sd)):
            raise ValueError("Prior scales must be finite and positive")


@dataclass(frozen=True)
class Posterior:
    """Quadrature masses over tau and conditional normal distributions for mu."""

    tau: FloatArray
    mass: FloatArray
    mean: FloatArray
    variance: FloatArray

    def cdf(self, x: float, *, predictive: bool = False) -> float:
        """Marginal CDF of mu, or a new underlying study effect (not an estimate)."""
        variance = self.variance + self.tau**2 if predictive else self.variance
        return float(self.mass @ norm.cdf((x - self.mean) / np.sqrt(variance)))

    def quantile(self, probability: float, *, predictive: bool = False) -> float:
        """Invert the mixture CDF with a bracket covering all components."""
        if not 0 < probability < 1:
            raise ValueError("Probability must lie strictly inside (0, 1)")
        variance = self.variance + self.tau**2 if predictive else self.variance
        bound = 1 + float(np.max(np.abs(self.mean) + 12 * np.sqrt(variance)))
        return float(brentq(
            lambda x: self.cdf(x, predictive=predictive) - probability,
            -bound, bound, xtol=1e-12,
        ))

    def tau_quantile(self, probability: float) -> float:
        """Approximate a tau quantile using cumulative trapezoidal mass."""
        if not 0 < probability < 1:
            raise ValueError("Probability must lie strictly inside (0, 1)")
        # The integration weights are trapezoidal, so recover interval masses
        # rather than treating each endpoint as an atom.
        density = self.mass.copy()
        density[[0, -1]] *= 2
        interval_mass = (density[:-1] + density[1:]) / 2
        cdf = np.concatenate(([0.0], np.cumsum(interval_mass)))
        cdf /= cdf[-1]
        return float(np.interp(probability, cdf, self.tau))


def conditional(
    effects: Sequence[Effect], tau: FloatArray, prior: Prior
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute conditional mu moments and log marginal likelihood at each tau.

    Model: y_i | mu,tau ~ Normal(mu, v_i + tau^2). Integrate mu against
    its normal prior analytically; terms constant in tau can be discarded.
    """
    if len(effects) < 2 or len({e.study_id for e in effects}) != len(effects):
        raise ValueError("At least two independent studies required")
    if tau.ndim != 1 or not tau.size or not np.all(np.isfinite(tau) & (tau >= 0)):
        raise ValueError("Invalid heterogeneity grid")
    y = np.array([e.log_or for e in effects], dtype=np.float64)
    v = np.array([e.variance for e in effects], dtype=np.float64)
    sampling_variance = v[None, :] + tau[:, None] ** 2
    weights = 1 / sampling_variance
    variance = 1 / (weights.sum(axis=1) + 1 / prior.mean_sd**2)
    mean = variance * (weights @ y)
    residual = np.sum(weights * (y[None, :] - mean[:, None]) ** 2, axis=1)
    log_likelihood = -0.5 * (
        np.log(sampling_variance).sum(axis=1)
        + residual
        + mean**2 / prior.mean_sd**2
        + np.log(prior.mean_sd**2 / variance)
    )
    return mean, variance, log_likelihood


def fit_bayesian(
    effects: Sequence[Effect], prior: Prior, *, points: int = 4001
) -> Posterior:
    """Integrate tau by deterministic trapezoidal quadrature in log space."""
    if type(points) is not int or points < 101:
        raise ValueError("At least 101 quadrature points required")
    tau = np.linspace(0, max(3.0, 8 * prior.tau_sd), points)
    mean, variance, log_likelihood = conditional(effects, tau, prior)
    log_mass = log_likelihood - 0.5 * (tau / prior.tau_sd) ** 2
    log_mass[[0, -1]] -= math.log(2)
    mass = np.exp(log_mass - logsumexp(log_mass))
    if not np.all(np.isfinite(mass)) or not np.isclose(mass.sum(), 1):
        raise ArithmeticError("Invalid posterior normalization")
    if float(mass[tau >= 0.95 * tau[-1]].sum()) > 1e-8:
        raise ArithmeticError("Posterior mass near upper integration boundary")
    return Posterior(tau, mass, mean, variance)


def summarize(posterior: Posterior) -> dict[str, float]:
    """Report scalar quantities; illustrative regions are not clinical thresholds."""
    result = {
        "median_or": math.exp(posterior.quantile(0.5)),
        "cr95_lower": math.exp(posterior.quantile(0.025)),
        "cr95_upper": math.exp(posterior.quantile(0.975)),
        "predictive95_lower": math.exp(posterior.quantile(0.025, predictive=True)),
        "predictive95_upper": math.exp(posterior.quantile(0.975, predictive=True)),
        "p_mean_or_gt_1": 1 - posterior.cdf(0),
        "p_new_true_or_gt_1": 1 - posterior.cdf(0, predictive=True),
        "tau_mean": float(posterior.mass @ posterior.tau),
        "tau_cr95_lower": posterior.tau_quantile(0.025),
        "tau_cr95_upper": posterior.tau_quantile(0.975),
    }
    for percent in (5, 10, 20):
        margin = math.log1p(percent / 100)
        result[f"p_mean_or_within_factor_{percent}pct"] = (
            posterior.cdf(margin) - posterior.cdf(-margin)
        )
    return result


def prior_predictive_interval(prior: Prior, *, points: int = 4001) -> tuple[float, float]:
    """Central 95% prior predictive interval for a new underlying study's OR."""
    tau = np.linspace(0, 8 * prior.tau_sd, points)
    log_mass = -0.5 * (tau / prior.tau_sd) ** 2
    log_mass[[0, -1]] -= math.log(2)
    mass = np.exp(log_mass - logsumexp(log_mass))
    posterior_like = Posterior(
        tau, mass, np.zeros_like(tau), np.full_like(tau, prior.mean_sd**2)
    )
    return (
        math.exp(posterior_like.quantile(0.025, predictive=True)),
        math.exp(posterior_like.quantile(0.975, predictive=True)),
    )


def checked_summary(effects: Sequence[Effect], prior: Prior) -> dict[str, float]:
    """Check grid refinement for probabilities, interval endpoints and tau summaries."""
    coarse = summarize(fit_bayesian(effects, prior, points=4001))
    fine = summarize(fit_bayesian(effects, prior, points=8001))
    error = max(abs(coarse[key] - fine[key]) for key in fine)
    if error > 2e-5:
        raise ArithmeticError(f"Bayesian quadrature has not converged: {error}")
    return {**fine, "max_grid_refinement_difference": error}
