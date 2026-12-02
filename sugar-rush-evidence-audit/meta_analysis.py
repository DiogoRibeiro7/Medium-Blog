"""Study-level log-odds-ratio meta-analysis with explicit interval conventions."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq
from scipy.stats import norm, t

Method = Literal["common", "pm", "dl"]
Interval = tuple[float, float]
Z = float(norm.ppf(0.975))


@dataclass(frozen=True)
class Effect:
    """An independent study's log OR and sampling variance."""

    study_id: str
    log_or: float
    variance: float

    def __post_init__(self) -> None:
        if not self.study_id or not math.isfinite(self.log_or):
            raise ValueError("Invalid study ID or effect")
        if not math.isfinite(self.variance) or self.variance <= 0:
            raise ValueError("Sampling variance must be positive and finite")

    @classmethod
    def from_or(cls, study_id: str, estimate: float, lower: float, upper: float) -> Effect:
        """Recover SE from a rounded two-sided 95% log-scale confidence interval."""
        if not all(math.isfinite(x) for x in (estimate, lower, upper)):
            raise ValueError("Non-finite odds ratio or interval")
        if not 0 < lower < estimate < upper:
            raise ValueError("Expected 0 < lower < estimate < upper")
        se = (math.log(upper) - math.log(lower)) / (2 * Z)
        return cls(study_id, math.log(estimate), se**2)


@dataclass(frozen=True)
class Study:
    """One denominator per study; strata never duplicate the participant count."""

    study_id: str
    n: int
    design: str
    outcome_group: str
    contrast_type: str


@dataclass(frozen=True)
class Fit:
    """Summary on the original log scale; exponentiate for odds-ratio reporting."""

    method: Method
    k: int
    mean: float
    tau2: float
    q_common: float
    i2: float
    se_wald: float
    se_hk: float
    hk_scale: float
    ci_wald: Interval
    ci_hk: Interval
    ci_modified_hk: Interval
    pi_normal: Interval | None
    pi_t: Interval | None


def combine_strata(effects: Sequence[Effect]) -> Effect:
    """Fixed inverse-variance combination of disjoint strata from one study."""
    if not effects or len({e.study_id for e in effects}) != 1:
        raise ValueError("Strata must belong to one nonempty study")
    weights = [1 / e.variance for e in effects]
    total = sum(weights)
    mean = sum(w * e.log_or for w, e in zip(weights, effects, strict=True)) / total
    return Effect(effects[0].study_id, mean, 1 / total)


def load_evidence(directory: Path) -> tuple[list[Study], list[Effect]]:
    """Read the registered study inventory and collapse Lien's two disjoint strata."""
    studies: list[Study] = []
    with (directory / "studies.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            n = int(row["n_study"])
            if n <= 0:
                raise ValueError("Invalid denominator")
            studies.append(
                Study(row["study_id"], n, row["design"], row["outcome_group"], row["contrast_type"])
            )
    ids = {s.study_id for s in studies}
    if len(studies) != 9 or len(ids) != 9 or sum(s.n for s in studies) != 461109:
        raise ValueError("Unexpected registered study inventory")
    strata: dict[str, dict[str, Effect]] = defaultdict(dict)
    with (directory / "effects.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            study_id, stratum = row["study_id"], row["stratum"]
            if study_id not in ids or stratum in strata[study_id]:
                raise ValueError("Unknown study or duplicate stratum")
            expected_metric = (
                "review-converted-hr-to-or" if study_id == "kim-2024" else "review-reported-or"
            )
            if row["original_metric_status"] != expected_metric or row["n_stratum"]:
                raise ValueError("Unexpected source metric or stratum denominator")
            strata[study_id][stratum] = Effect.from_or(
                study_id,
                float(row["adjusted_or_as_reported"]),
                float(row["ci95_lower"]),
                float(row["ci95_upper"]),
            )
    combined: list[Effect] = []
    for study in studies:
        expected = {"boys", "girls"} if study.study_id == "lien-2006" else {"overall"}
        if set(strata[study.study_id]) != expected:
            raise ValueError(f"Unexpected stratum inventory: {study.study_id}")
        combined.append(combine_strata(list(strata[study.study_id].values())))
    return studies, combined


def weighted_statistics(
    y: NDArray[np.float64], variance: NDArray[np.float64], tau2: float
) -> tuple[float, float, float]:
    """Return weighted mean, residual Q and variance of the pooled mean."""
    weights = 1 / (variance + tau2)
    total = float(weights.sum())
    mean = float(weights @ y / total)
    q = float(weights @ ((y - mean) ** 2))
    return mean, q, 1 / total


def symmetric_interval(mean: float, se: float, critical: float) -> Interval:
    """Return a symmetric interval on the log scale."""
    return mean - critical * se, mean + critical * se


def fit(effects: Sequence[Effect], method: Method = "pm") -> Fit:
    """Fit common-effect, Paule-Mandel or DerSimonian-Laird pooling.

    I² uses common-effect Cochran Q. HK uses the unmodified residual scale;
    modified HK floors that scale at one. Both normal and t_(k-2) prediction
    intervals use the unmodified HK mean-estimation variance. They are
    approximate and not guaranteed to have nominal coverage with few studies.
    """
    k = len(effects)
    if k < 2 or len({e.study_id for e in effects}) != k:
        raise ValueError("At least two independent, uniquely identified studies required")
    if method not in {"common", "pm", "dl"}:
        raise ValueError(f"Unsupported method: {method}")
    y = np.array([e.log_or for e in effects], dtype=np.float64)
    v = np.array([e.variance for e in effects], dtype=np.float64)
    _, q0, _ = weighted_statistics(y, v, 0)
    df = k - 1
    i2 = max(0.0, 1 - df / q0) if q0 > 0 else 0.0
    tau2 = 0.0
    if q0 > df and method == "pm":
        def objective(value: float) -> float:
            return weighted_statistics(y, v, value)[1] - df

        upper = max(float(np.var(y)), float(np.max(v)), 1e-8)
        while objective(upper) > 0:
            upper *= 2
            if not math.isfinite(upper):
                raise ArithmeticError("Could not bracket Paule-Mandel root")
        tau2 = float(brentq(objective, 0, upper, xtol=1e-13))
    elif q0 > df and method == "dl":
        w = 1 / v
        c = float(w.sum() - (w @ w) / w.sum())
        tau2 = max(0.0, (q0 - df) / c)
    mean, q, var_mean = weighted_statistics(y, v, tau2)
    hk_scale = q / df
    se_wald = math.sqrt(var_mean)
    se_hk = math.sqrt(hk_scale * var_mean)
    critical = float(t.ppf(0.975, df))
    pi_normal: Interval | None = None
    pi_t: Interval | None = None
    if method != "common" and k >= 3:
        predictive_se = math.sqrt(tau2 + se_hk**2)
        pi_normal = symmetric_interval(mean, predictive_se, Z)
        pi_t = symmetric_interval(mean, predictive_se, float(t.ppf(0.975, k - 2)))
    return Fit(
        method, k, mean, tau2, q0, i2, se_wald, se_hk, hk_scale,
        symmetric_interval(mean, se_wald, Z),
        symmetric_interval(mean, se_hk, critical),
        symmetric_interval(mean, math.sqrt(max(1.0, hk_scale) * var_mean), critical),
        pi_normal, pi_t,
    )


def leave_one_out(effects: Sequence[Effect]) -> dict[str, Fit]:
    """Refit the primary model after excluding each independent study."""
    if len(effects) < 3:
        raise ValueError("At least three studies required")
    return {
        effect.study_id: fit([e for e in effects if e.study_id != effect.study_id])
        for effect in effects
    }


def on_or_scale(interval: Interval | None) -> Interval | None:
    """Exponentiate both limits without changing their order."""
    return None if interval is None else (math.exp(interval[0]), math.exp(interval[1]))
