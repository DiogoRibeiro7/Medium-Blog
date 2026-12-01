"""Rank countries under every way of weighting a set of indicators.

A composite score is a weighted sum of standardised indicators. There is no correct set of weights, so instead of
choosing one, draw weight vectors uniformly from the simplex (a flat Dirichlet) and record, for each draw, which
country comes first and where each country ranks. The share of draws a country wins is the share of all possible
priorities under which it is the best place on those indicators.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class WeightResult:
    countries: list[str]
    indicators: list[str]
    weights: np.ndarray  # (n_draws, k)
    ranks: np.ndarray  # (n_draws, n_countries), 1 = best

    def first_share(self) -> pd.Series:
        wins = (self.ranks == 1).mean(axis=0)
        return pd.Series(wins, index=self.countries).sort_values(ascending=False)

    def rank_share(self, geo: str, top: int) -> float:
        return float((self.ranks[:, self.countries.index(geo)] <= top).mean())

    def median_rank(self, geo: str) -> float:
        return float(np.median(self.ranks[:, self.countries.index(geo)]))

    def weights_when_first(self, geo: str) -> pd.Series:
        won = self.ranks[:, self.countries.index(geo)] == 1
        if not won.any():
            return pd.Series(np.nan, index=self.indicators)
        return pd.Series(self.weights[won].mean(axis=0), index=self.indicators)


def simplex_ranks(z: pd.DataFrame, n_draws: int = 200_000, seed: int = 20261201) -> WeightResult:
    """Rank the rows of ``z`` (countries x standardised indicators, higher is better) under random weights."""
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(z.shape[1]), size=n_draws)
    s = w @ z.to_numpy().T
    # Rank 1 for the highest score; ties are broken by row order, which never happens with continuous weights.
    ranks = (-s).argsort(axis=1).argsort(axis=1) + 1
    return WeightResult(list(z.index), list(z.columns), w, ranks)


def equal_weight_ranking(z: pd.DataFrame) -> pd.Series:
    return z.mean(axis=1).sort_values(ascending=False)
