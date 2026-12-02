"""Synthetic paired experiments: significance is not equivalence.

The unit is one population marginal outcome SD, set to one. The base pair
has unit-variance Gaussian outcomes with correlation rho, so its difference
noise is Normal(0, 2(1-rho)). Treatment-effect mixtures are hypothetical and
independent of this noise; rho refers to the base pair, not the mixture's
post-treatment correlation. There is no carryover or period effect here.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.stats import nct, t

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Scenario:
    """Known data-generating process, not a reconstruction of any actual study."""

    n: int
    rho: float
    effect: float
    susceptible_fraction: float = 0.0
    susceptible_effect: float = 0.0
    label: str = "homogeneous"

    def __post_init__(self) -> None:
        if type(self.n) is not int or self.n < 2:
            raise ValueError("Paired sample size must be an integer >= 2")
        if not -1 < self.rho < 1:
            raise ValueError("Correlation must be strictly inside (-1, 1)")
        if not 0 <= self.susceptible_fraction <= 1:
            raise ValueError("Invalid hypothetical subgroup prevalence")
        if not all(math.isfinite(x) for x in (self.effect, self.susceptible_effect)):
            raise ValueError("Effects must be finite")

    @property
    def true_mean(self) -> float:
        """Population-average treatment effect in marginal SD units."""
        p = self.susceptible_fraction
        return (1 - p) * self.effect + p * self.susceptible_effect


def decisions(
    mean: FloatArray, se: FloatArray, n: int, margin: float, *, alpha: float = 0.05
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Two-sided t-test and TOST with both one-sided tests at alpha."""
    if n < 2 or not math.isfinite(margin) or margin <= 0 or not 0 < alpha < 0.5:
        raise ValueError("Invalid test parameters")
    if mean.shape != se.shape or not np.all(np.isfinite(mean)):
        raise ValueError("Invalid mean array or shape mismatch")
    if not np.all(np.isfinite(se) & (se > 0)):
        raise ValueError("Standard errors must be positive and finite")
    significant = np.abs(mean) > t.ppf(1 - alpha / 2, n - 1) * se
    radius = t.ppf(1 - alpha, n - 1) * se
    equivalent = (mean - radius > -margin) & (mean + radius < margin)
    return significant, equivalent


def exact_detection_power(scenario: Scenario) -> float | None:
    """Noncentral t power under the homogeneous normal data-generating process."""
    if 0 < scenario.susceptible_fraction < 1:
        return None
    noise_sd = math.sqrt(2 * (1 - scenario.rho))
    nc = scenario.true_mean * math.sqrt(scenario.n) / noise_sd
    cutoff = float(t.ppf(0.975, scenario.n - 1))
    return float(nct.cdf(-cutoff, scenario.n - 1, nc) + nct.sf(cutoff, scenario.n - 1, nc))


def rate(mask: NDArray[np.bool_]) -> tuple[float, float]:
    """Estimate a probability and its Monte Carlo standard error."""
    p = float(np.mean(mask))
    return p, math.sqrt(p * (1 - p) / mask.size)


def simulate(
    scenario: Scenario, *, replicates: int, seed: int,
    margins: tuple[float, ...] = (0.10, 0.20, 0.30),
) -> list[dict[str, str | int | float | None]]:
    """Draw known paired differences and compare rejection and equivalence rates."""
    if type(replicates) is not int or replicates < 2:
        raise ValueError("At least two replicates required")
    if not margins or any(not math.isfinite(m) or m <= 0 for m in margins):
        raise ValueError("Invalid illustrative margins")
    rng = np.random.default_rng(seed)
    shape = (replicates, scenario.n)
    differences = rng.normal(0, math.sqrt(2 * (1 - scenario.rho)), size=shape)
    if scenario.susceptible_fraction:
        group = rng.random(shape) < scenario.susceptible_fraction
        differences += np.where(group, scenario.susceptible_effect, scenario.effect)
    else:
        differences += scenario.effect
    mean = differences.mean(axis=1)
    se = differences.std(axis=1, ddof=1) / math.sqrt(scenario.n)
    radius = float(t.ppf(0.975, scenario.n - 1)) * se
    covered = (mean - radius <= scenario.true_mean) & (mean + radius >= scenario.true_mean)
    power = exact_detection_power(scenario)
    output: list[dict[str, str | int | float | None]] = []
    for margin in margins:
        significant, equivalent = decisions(mean, se, scenario.n, margin)
        row: dict[str, str | int | float | None] = {
            "status": "synthetic-not-clinical-evidence",
            "scenario": scenario.label,
            "n_pairs": scenario.n,
            "base_pair_correlation": scenario.rho,
            "true_mean": scenario.true_mean,
            "reference_group_effect": scenario.effect,
            "susceptible_fraction": scenario.susceptible_fraction,
            "susceptible_effect": scenario.susceptible_effect,
            "margin": margin,
            "replicates": replicates,
            "seed": seed,
            "exact_detection_power": power,
        }
        masks = {
            "significant": significant,
            "equivalent": equivalent,
            "coverage": covered,
            "significant_only": significant & ~equivalent,
            "equivalent_only": equivalent & ~significant,
            "both": significant & equivalent,
            "neither": ~significant & ~equivalent,
        }
        for name, mask in masks.items():
            row[name], row[f"{name}_mcse"] = rate(mask)
        output.append(row)
    return output


def scenarios() -> list[Scenario]:
    """Cross sample size, base correlation and known homogeneous/mixture effects."""
    result: list[Scenario] = []
    for n in (24, 48, 96, 192, 384):
        for rho in (0.0, 0.5, 0.8):
            for effect in (0.0, 0.10, 0.20, 0.40):
                result.append(Scenario(n, rho, effect))
            result.extend([
                Scenario(n, rho, 0.0, 0.10, 0.60, "rare-positive-response"),
                Scenario(n, rho, -0.60, 0.50, 0.60, "opposite-effects-zero-mean"),
            ])
    return result
