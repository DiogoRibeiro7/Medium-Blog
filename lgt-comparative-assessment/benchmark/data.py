"""Deterministic independent populations, split preparation and evaluation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from scipy.stats import wasserstein_distance, rankdata
from flow import energy

Array = NDArray[np.float64]
ROOT = Path(__file__).resolve().parent
DESIGN: dict[str, Any] = json.loads((ROOT / "design.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Case:
    """One independent training/validation/test group."""
    law: str
    n: int
    d: int
    seed: int

    def __post_init__(self) -> None:
        if (self.law not in DESIGN["laws"] or self.n not in DESIGN["training_sizes"]
                or self.d not in DESIGN["dimensions"] or self.seed not in DESIGN["seeds"]):
            raise ValueError(f"Outside frozen design: {self}")

    def rng(self, key: int) -> np.random.Generator:
        """Use stable, distinct streams, independent of Python's hash seed."""
        return np.random.default_rng(np.random.SeedSequence([
            *DESIGN["namespace"], DESIGN["laws"].index(self.law),
            self.n, self.d, self.seed, key,
        ]))

    def fields(self) -> dict[str, str | int]:
        return dict(law=self.law, n=self.n, d=self.d, seed=self.seed)


def simulate(law: str, rng: np.random.Generator, n: int, d: int) -> Array:
    """Three known laws; only the first two coordinates contain dependence."""
    if law not in DESIGN["laws"] or n < 1 or d < 2:
        raise ValueError("Invalid simulation")
    z = rng.normal(size=(n, d))
    if law == "Curved mixture":
        x = np.where(rng.random(n) < .15, 2.5 + .55*z[:, 0], -1.5 + .45*z[:, 0])
        z[:, 1] = .45*x*x + .30*z[:, 1]
        z[:, 0] = x
    else:
        z[:, 1] = .65*z[:, 0] + .75*z[:, 1]
        if law == "Student":
            z[:, :2] *= np.sqrt(5/rng.chisquare(5, size=n))[:, None]
    return z


@dataclass(frozen=True)
class Splits:
    """Standardise with training moments only; fingerprint all shared splits."""
    train: Array
    val: Array
    test: Array
    mu: Array
    sd: Array
    fingerprint: str


def prepare(case: Case) -> Splits:
    train, val, test = (
        simulate(case.law, case.rng(key), n, case.d)
        for key, n in [(1, case.n), (2, DESIGN["validation_n"]), (3, DESIGN["test_n"])]
    )
    mu, sd = train.mean(axis=0), train.std(axis=0)
    if np.any(sd <= 0):
        raise ValueError("Degenerate training scale")
    train, val, test = ((x-mu)/sd for x in (train, val, test))
    digest = hashlib.sha256()
    for x in (train, val, test):
        digest.update(np.asarray(x, dtype="<f8", order="C").tobytes())
    return Splits(train, val, test, mu, sd, digest.hexdigest())


def check_sample(x: Array, n: int, d: int) -> Array:
    """Reject malformed or nonfinite releases and validation samples."""
    if x.shape != (n, d) or not np.isfinite(x).all():
        raise FloatingPointError(f"Invalid generated sample: {x.shape}")
    return x


def es95(x: Array) -> float:
    """Mean of the largest ceil(n/20) empirical losses."""
    loss = np.mean(x[:, :2], axis=1)
    count = (len(loss) + 19)//20
    return float(np.sort(loss)[-count:].mean())


def membership_auc(release: Array, train: Array, test: Array) -> float:
    """Rank-based release-distance attack, with equal member/nonmember counts."""
    if len(test) < len(train):
        raise ValueError("Insufficient independent nonmembers")
    scores = -np.r_[cdist(train, release).min(axis=1),
                    cdist(test[:len(train)], release).min(axis=1)]
    n = len(train)
    return float((rankdata(scores)[:n].sum()-n*(n+1)/2)/(n*n))


def evaluate(case: Case, splits: Splits, release: Array) -> dict[str, float]:
    """Evaluate only after validation selection; privacy quantities are context."""
    train, val, test = splits.train, splits.val, splits.test
    sign = (.85*ndtr(-1.5/.45)+.15*ndtr(2.5/.55)) if case.law == "Curved mixture" else .5
    threshold = np.quantile(train[:, :2], .9, axis=0)
    def joint_tail(x: Array) -> float:
        return float(np.mean(np.all(x[:, :2] > threshold, axis=1)))
    nn = cdist(release, train).min(axis=1)
    return dict(
        energy=energy(release, test), structured_energy=energy(release[:, :2], test[:, :2]),
        marginal_w1=float(np.mean([wasserstein_distance(release[:, j], test[:, j]) for j in range(case.d)])),
        sign_mass_error=abs(float(np.mean(release[:, 0]*splits.sd[0]+splits.mu[0] > 0))-float(sign)),
        joint_tail_error=abs(joint_tail(release)-joint_tail(test)),
        es95_error=abs(es95(release)-es95(test)),
        close=float(np.mean(nn < np.quantile(cdist(val, train).min(axis=1), .05))),
        exact=float(np.mean(nn <= 1e-10)),
        mia_auc=membership_auc(release, train, test),
    )
