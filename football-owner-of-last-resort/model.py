"""Two small models behind the article: how a members' majority in a club company is spent, and how much of a
Champions League place a contest between clubs burns.

Members' majority (capital in EUR million of nominal value)
-----------------------------------------------------------
A club company has share capital S and book equity E. The founding club (the members) holds a fraction m of the
shares. Each season the company makes a result

    X = mu + V * Q + eps,    Q ~ Bernoulli(q),    eps ~ Normal(0, sigma^2)

where mu is the result without Champions League money, V the money a Champions League season brings and eps the
noise of player trading. Results go to equity; they never change who owns the shares.

When equity falls below a fraction theta of the share capital, the company is recapitalised with a "harmonica"
operation: the capital is first reduced to the equity that is left (every shareholder loses the same fraction, so m
does not change; if equity is gone, a token capital remains), then R new shares are issued at par, enough to bring
equity back to S0. The members subscribe a = min(c, m * R) of them, where c is the cash the association can put in;
an investor takes the rest. Then

    m' = (m * S_red + a) / (S_red + R).

Two things follow, and the tests check both. If the members can always pay their share (c >= m * R), m never moves.
If they cannot, m only goes down: a profitable season adds to equity, not to the members' shares. The majority is a
stock that recapitalisations spend.

Under the alternative policy, the members refuse every recapitalisation. Then nothing is issued, losses accumulate,
and the company is insolvent when equity falls below -L.

Contest for a place
-------------------
n clubs spend s_i on players for one prize V; club i wins with probability s_i**r / sum_j s_j**r (Tullock). For
r <= n / (n - 1) the symmetric equilibrium is s* = r * V * (n - 1) / n**2, so the clubs together spend the fraction
r * (n - 1) / n of the prize. For larger r there is no symmetric pure equilibrium and the known equilibria dissipate
the whole prize in expectation (Alcalde and Dahm, 2010).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Club:
    """Parameters of the members'-majority model. Money in EUR million."""

    S0: float = 115.0  # share capital (Benfica SAD: EUR 115m)
    E0: float = 116.0  # book equity at the start (Benfica SAD, 30 June 2025: EUR 116.3m)
    m0: float = 0.6698  # founding club's share (Benfica: 66.98%)
    mu: float = -15.0  # yearly result without Champions League money
    V: float = 50.0  # Champions League money in a season the club takes part
    q: float = 0.5  # probability of taking part in a season
    sigma: float = 35.0  # standard deviation of the result from player trading
    theta: float = 0.5  # recapitalise when equity < theta * capital
    c: float = 5.0  # cash the members can put into one recapitalisation
    floor_frac: float = 0.01  # capital kept after the reduction when equity is gone (a token, as a fraction of S0)
    L_frac: float = 0.5  # refuse policy: insolvent when equity < -L_frac * S0

    def as_dict(self) -> dict:
        return asdict(self)


def recapitalise(m: float, S_red: float, R: float, c: float) -> tuple[float, float]:
    """Members' share and members' subscription after a reduction to S_red and an issue of R new shares at par."""
    a = min(c, m * R)
    return (m * S_red + a) / (S_red + R), a


def majority_buffer(m: float, S: float) -> float:
    """Nominal capital the members hold above one half: (m - 1/2) * S. A recapitalisation of size R, of which the
    members pay a, keeps the majority if and only if a >= R / 2 - buffer."""
    return (m - 0.5) * S


def simulate(club: Club, n_paths: int, years: int, seed: int, policy: str = "accept") -> dict[str, np.ndarray]:
    """Simulate n_paths companies for `years` seasons.

    Returns arrays of shape (n_paths, years + 1): members' share m, equity E, capital S; and per path the season of
    the first recapitalisation, the season the majority was lost (m < 1/2) and, under policy "refuse", the season of
    insolvency (or -1 if it never happened). Seasons are numbered 1..years; index 0 is the start.
    """
    if policy not in ("accept", "refuse"):
        raise ValueError(policy)
    rng = np.random.default_rng(seed)
    q_draw = rng.random((n_paths, years)) < club.q
    eps = rng.normal(0.0, club.sigma, (n_paths, years))
    X = club.mu + club.V * q_draw + eps

    m = np.full((n_paths, years + 1), club.m0)
    E = np.full((n_paths, years + 1), club.E0)
    S = np.full((n_paths, years + 1), club.S0)
    first_recap = np.full(n_paths, -1)
    lost = np.full(n_paths, -1)
    insolvent = np.full(n_paths, -1)
    n_recaps = np.zeros(n_paths, dtype=int)
    paid = np.zeros(n_paths)

    for t in range(1, years + 1):
        e = E[:, t - 1] + X[:, t - 1]
        mt = m[:, t - 1].copy()
        st = S[:, t - 1].copy()
        alive = insolvent < 0
        if policy == "accept":
            trig = alive & (e < club.theta * st)
            if trig.any():
                s_red = np.maximum(e[trig], club.floor_frac * club.S0)
                R = club.S0 - e[trig]  # cash that brings equity back to S0 (more than S0 - s_red if equity is negative)
                a = np.minimum(club.c, mt[trig] * R)
                mt[trig] = (mt[trig] * s_red + a) / (s_red + R)
                st[trig] = s_red + R
                e[trig] = club.S0
                paid[trig] += a
                n_recaps[trig] += 1
                newly = trig & (first_recap < 0)
                first_recap[newly] = t
        else:
            dead = alive & (e < -club.L_frac * club.S0)
            insolvent[dead] = t
        newly_lost = (mt < 0.5) & (lost < 0)
        lost[newly_lost] = t
        m[:, t], E[:, t], S[:, t] = mt, e, st
    return {"m": m, "E": E, "S": S, "first_recap": first_recap, "lost": lost, "insolvent": insolvent, "n_recaps": n_recaps, "paid": paid}


def share_by(event: np.ndarray, horizon: int) -> float:
    """Fraction of paths with the event in seasons 1..horizon."""
    return float(np.mean((event > 0) & (event <= horizon)))


def median_time(event: np.ndarray, years: int) -> float | None:
    """Median season of the event, or None if fewer than half the paths reach it within `years`."""
    t = np.where(event > 0, event, years + 10_000)
    med = float(np.median(t))
    return None if med > years else med


def tullock_symmetric(n: int, r: float, V: float = 1.0) -> dict[str, float | bool]:
    """Symmetric equilibrium of an n-player Tullock contest with decisiveness r for a prize V.

    Returns each club's spending, the total and the share of the prize spent. For r > n / (n - 1) no symmetric pure
    equilibrium exists; the function then reports full dissipation and flags it."""
    if n < 2 or r <= 0:
        raise ValueError((n, r))
    bound = n / (n - 1)
    if r <= bound:
        s = r * V * (n - 1) / n**2
        return {"each": s, "total": n * s, "dissipated": r * (n - 1) / n, "pure": True}
    return {"each": V / n, "total": V, "dissipated": 1.0, "pure": False}


def best_response(s_others: float, n: int, r: float, V: float, grid: np.ndarray) -> float:
    """Best reply of one club when each of the other n - 1 spends s_others (grid search, for the tests)."""
    others = (n - 1) * s_others**r
    payoff = V * grid**r / (grid**r + others) - grid
    return float(grid[np.argmax(payoff)])
