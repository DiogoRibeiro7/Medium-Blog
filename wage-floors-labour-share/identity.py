"""The labour share as technology over product- and labour-market power.

With output elasticity of labour theta, price markup mu = P / marginal cost and wage markdown
nu = marginal revenue product of labour / wage, profit maximisation gives

    w = (P / mu) * theta * (Y / L) / nu   =>   s = w L / (P Y) = theta / (mu * nu).

In log changes the labour-share term of the pay-gap decomposition (minus the change in the labour share)
splits exactly into a markup term, a markdown term and a technology term:

    -dln s = dln mu + dln nu - dln theta.

All changes are returned in natural-log points (100 x dln) so that they add up exactly, as in
``../pay-gap-decomposition``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def labour_share(theta: float | np.ndarray, mu: float | np.ndarray, nu: float | np.ndarray) -> float | np.ndarray:
    """Labour share of value added implied by technology, the markup and the markdown."""
    theta, mu, nu = (np.asarray(x, dtype=float) for x in (theta, mu, nu))
    if np.any(theta <= 0) or np.any(mu <= 0) or np.any(nu <= 0):
        raise ValueError("theta, mu and nu must be strictly positive")
    out = theta / (mu * nu)
    return float(out) if out.ndim == 0 else out


def markdown_from_shares(theta_l: float, alpha_l: float, theta_m: float, alpha_m: float) -> float:
    """Markdown from output elasticities and revenue shares, with materials as the flexible input.

    Materials bought in a competitive market give the markup mu = theta_m / alpha_m. Labour then gives
    theta_l / alpha_l = mu * nu, so nu = (theta_l / alpha_l) / (theta_m / alpha_m).
    """
    for name, v in (("theta_l", theta_l), ("alpha_l", alpha_l), ("theta_m", theta_m), ("alpha_m", alpha_m)):
        if not v > 0:
            raise ValueError(f"{name} must be strictly positive")
    return (theta_l / alpha_l) / (theta_m / alpha_m)


@dataclass(frozen=True)
class ShareChange:
    """Minus the change in the labour share, split into its three sources (log points)."""

    labour_share_term: float
    markup: float
    markdown: float
    technology: float

    def residual(self) -> float:
        return self.labour_share_term - (self.markup + self.markdown + self.technology)


def split_labour_share_term(theta0: float, mu0: float, nu0: float, theta1: float, mu1: float, nu1: float) -> ShareChange:
    """Split -dln s between two dates into markup, markdown and technology terms (log points)."""
    s0, s1 = labour_share(theta0, mu0, nu0), labour_share(theta1, mu1, nu1)
    return ShareChange(
        labour_share_term=-100.0 * np.log(s1 / s0),
        markup=100.0 * np.log(mu1 / mu0),
        markdown=100.0 * np.log(nu1 / nu0),
        technology=-100.0 * np.log(theta1 / theta0),
    )
