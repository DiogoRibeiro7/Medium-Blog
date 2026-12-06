"""Forecasters of the next day's 24 prices, and the decision-focused SPO+ correction.

Accuracy-focused:
- ``naive_d1``: tomorrow equals the last known day;
- ``naive_d7``: tomorrow equals the same weekday a week before;
- ``profile28``: the mean price of each hour over the last 28 known days, the rule of thumb "charge when it is
  usually cheap, sell when it is usually dear";
- ``ridge``: one ridge regression per hour on asinh of the scaled price (the LEAR recipe of Lago, Marcjasz,
  De Schutter and Weron 2021, refitted each quarter instead of each day);
- ``boosting``: histogram gradient boosting, one model over all hours, on the same target.

Decision-focused:
- ``spo``: the ridge forecast plus a linear correction per hour, on the same features, fitted by minimising the SPO+
  loss of Elmachtoub and Grigas (2022), a convex surrogate of the money the battery loses against perfect foresight.
  The correction starts at zero, so the model starts as the ridge and moves only where moving pays. On the training
  days the ridge forecast it corrects is cross-fitted (each year predicted by a ridge fitted on the other years), so
  the correction learns from out-of-sample errors.

Every model is refitted at the start of each quarter on all days before it. Settings (ridge penalty, boosting
iterations, SPO+ passes) are chosen once, on 2023, from models fitted on 2019 to 2022, before any test day is seen:
the ridge penalty and the boosting iterations by mean absolute error, the SPO+ passes by money.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from battery import Battery, profit, schedule
from features import Panel

H = 24
RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1000.0)
BOOST_ITERS = (100, 200, 400, 800)
LEARNED = ("ridge", "boosting", "spo")


# ---------------------------------------------------------------- rules


def naive(panel: Panel, rows: np.ndarray, lag: int) -> np.ndarray:
    """Price of ``lag`` calendar days before, or of the last earlier day with prices."""
    out = np.empty((len(rows), H))
    for i, r in enumerate(rows):
        j = np.searchsorted(panel.dates, panel.dates[r] - pd.Timedelta(days=lag), side="right") - 1
        out[i] = panel.price[j]
    return out


def profile(panel: Panel, rows: np.ndarray, days: int = 28) -> np.ndarray:
    """Mean of each hour over the known days in the ``days`` calendar days before delivery."""
    out = np.empty((len(rows), H))
    for i, r in enumerate(rows):
        sel = (panel.dates >= panel.dates[r] - pd.Timedelta(days=days)) & (panel.dates < panel.dates[r])
        out[i] = panel.price[sel].mean(axis=0)
    return out


# ---------------------------------------------------------------- ridge and boosting


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> Scaler:
        flat = x.reshape(-1, x.shape[-1])
        sd = flat.std(axis=0)
        return cls(flat.mean(axis=0), np.where(sd > 1e-12, sd, 1.0))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


def ridge_fit(x: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Ridge coefficients per hour for scaled x (days, 24, k) and y (days, 24): (24, k + 1), intercept first."""
    n, _, k = x.shape
    coef = np.empty((H, k + 1))
    pen = alpha * np.eye(k + 1)
    pen[0, 0] = 0.0
    for h in range(H):
        a = np.hstack([np.ones((n, 1)), x[:, h, :]])
        coef[h] = np.linalg.solve(a.T @ a + pen, a.T @ y[:, h])
    return coef


def linear(x: np.ndarray, coef: np.ndarray) -> np.ndarray:
    return coef[None, :, 0] + np.einsum("dhk,hk->dh", x, coef[:, 1:])


def _stack(x: np.ndarray) -> np.ndarray:
    n = len(x)
    return np.hstack([np.tile(np.arange(H), n)[:, None], x.reshape(n * H, -1)])


def boost_fit(x: np.ndarray, y: np.ndarray, iters: int) -> HistGradientBoostingRegressor:
    m = HistGradientBoostingRegressor(
        max_iter=iters,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=0,
    )
    return m.fit(_stack(x), y.reshape(-1))


def boost_predict(m: HistGradientBoostingRegressor, x: np.ndarray) -> np.ndarray:
    return m.predict(_stack(x)).reshape(len(x), H)


def to_price(panel: Panel, rows: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Back from asinh of the scaled price to price."""
    return panel.level[rows, None] + panel.scale[rows, None] * np.sinh(y)


def ridge_crossfit(panel: Panel, x: np.ndarray, rows: np.ndarray, alpha: float) -> np.ndarray:
    """Ridge forecasts of the training days, each year predicted by a ridge fitted on the other years."""
    years = panel.dates[rows].year.to_numpy()
    y = np.arcsinh(panel.z()[rows])
    out = np.empty((len(rows), H))
    for yr in np.unique(years):
        held = years == yr
        coef = ridge_fit(x[~held], y[~held], alpha)
        out[held] = to_price(panel, rows[held], linear(x[held], coef))
    return out


# ---------------------------------------------------------------- SPO+


@dataclass(frozen=True)
class SpoSettings:
    lr: float = 0.001
    l2: float = 1e-4
    batch: int = 64
    max_epochs: int = 15
    seed: int = 0


def day_scale(price: np.ndarray) -> np.ndarray:
    """Each day's own standard deviation, at least 5 per MWh."""
    return np.maximum(price.std(axis=1), 5.0)


def spo_grad(q: np.ndarray, target: np.ndarray, w_true: np.ndarray, battery: Battery) -> np.ndarray:
    """Subgradient of the SPO+ loss with respect to the predicted prices ``q`` (days, 24).

    A schedule w = (charge, discharge) costs sum(v * charge) - sum(v * discharge) at prices v. The SPO+ subgradient
    in the cost vector is 2 (w*(c) - w*(2 c_hat - c)); mapped back to prices it is its charge part minus its
    discharge part.
    """
    g = 2 * (w_true - schedule(2 * q - target, battery))
    return g[:, 0] - g[:, 1]


def spo_fit(
    x: np.ndarray,
    base: np.ndarray,
    target: np.ndarray,
    settings: SpoSettings,
    battery: Battery,
    epochs: int,
    monitor: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, list[float], list[np.ndarray]]:
    """Fit the per-hour linear correction by Adam on the SPO+ loss.

    ``x``: scaled features (days, 24, k); ``base``: the ridge forecast over the last known day's scale (days, 24);
    ``target``: true prices over their own day's standard deviation. The battery's decision is the same for prices
    multiplied by any positive number, so dividing each day by a scale only decides how much each day weighs in the
    fit: every day weighs alike. ``monitor`` = (x, base, price) of a validation period: the share of perfect-foresight
    profit captured is recorded before the first pass and after each pass, with the coefficients at that point.
    """
    rng = np.random.default_rng(settings.seed)
    k = x.shape[2]
    coef = np.zeros((H, k + 1))
    m, v = np.zeros_like(coef), np.zeros_like(coef)
    w_true = schedule(target, battery)
    curve: list[float] = []
    history: list[np.ndarray] = []

    def record() -> None:
        if monitor is not None:
            xv, bv, pv = monitor
            best = profit(pv, schedule(pv, battery)).sum()
            curve.append(float(profit(pv, schedule(bv + linear(xv, coef), battery)).sum() / best))
            history.append(coef.copy())

    record()
    step = 0
    for _ in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), settings.batch):
            b = order[start : start + settings.batch]
            gq = spo_grad(base[b] + linear(x[b], coef), target[b], w_true[b], battery)
            grad = np.empty_like(coef)
            grad[:, 0] = gq.sum(axis=0)
            grad[:, 1:] = np.einsum("dh,dhk->hk", gq, x[b])
            grad = grad / len(b) + settings.l2 * np.hstack([np.zeros((H, 1)), coef[:, 1:]])
            step += 1
            m = 0.9 * m + 0.1 * grad
            v = 0.999 * v + 0.001 * grad**2
            coef -= settings.lr * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
        record()
    return coef, curve, history


# ---------------------------------------------------------------- tuning and the quarterly refits


@dataclass
class Tuned:
    alpha: float
    iters: int
    epochs: int
    ridge_mae: dict[float, float] = field(default_factory=dict)
    boost_mae: dict[int, float] = field(default_factory=dict)
    spo_curve: list[float] = field(default_factory=list)
    settings_year: dict[str, np.ndarray] = field(default_factory=dict)  # 2023 forecasts of the chosen settings


def tune(panel: Panel, x: np.ndarray, battery: Battery, settings: SpoSettings) -> Tuned:
    """Choose the settings on 2023 with models fitted on 2019 to 2022."""
    tr, va = panel.rows("2019-01-01", "2022-12-31"), panel.rows("2023-01-01", "2023-12-31")
    sc = Scaler.fit(x[tr])
    xt, xv = sc(x[tr]), sc(x[va])
    y = np.arcsinh(panel.z()[tr])
    truth = panel.price[va]

    def mae(pred: np.ndarray) -> float:
        return float(np.abs(pred - truth).mean())

    ridge_mae = {a: mae(to_price(panel, va, linear(xv, ridge_fit(xt, y, a)))) for a in RIDGE_ALPHAS}
    alpha = min(ridge_mae, key=lambda a: ridge_mae[a])
    staged = list(boost_fit(xt, y, max(BOOST_ITERS)).staged_predict(_stack(xv)))
    boost_mae = {k: mae(to_price(panel, va, staged[k - 1].reshape(len(va), H))) for k in BOOST_ITERS}
    iters = min(boost_mae, key=lambda k: boost_mae[k])
    base_tr = ridge_crossfit(panel, xt, tr, alpha) / panel.scale[tr, None]
    base_va = to_price(panel, va, linear(xv, ridge_fit(xt, y, alpha))) / panel.scale[va, None]
    target = panel.price[tr] / day_scale(panel.price[tr])[:, None]
    _, curve, history = spo_fit(
        xt, base_tr, target, settings, battery, settings.max_epochs, monitor=(xv, base_va, truth)
    )
    epochs = int(np.argmax(curve))
    ridge_va = base_va * panel.scale[va, None]
    year = {
        "ridge": ridge_va,
        "boosting": to_price(panel, va, staged[iters - 1].reshape(len(va), H)),
        "spo": ridge_va + panel.scale[va, None] * linear(xv, history[epochs]),
    }
    return Tuned(
        alpha=alpha,
        iters=iters,
        epochs=epochs,
        ridge_mae=ridge_mae,
        boost_mae=boost_mae,
        spo_curve=curve,
        settings_year=year,
    )


def quarters(start: str, end: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    return [
        (p.start_time, min(p.end_time.normalize(), pd.Timestamp(end))) for p in pd.period_range(start, end, freq="Q")
    ]


def learned_forecasts(
    panel: Panel, x: np.ndarray, battery: Battery, tuned: Tuned, settings: SpoSettings, start: str, end: str
) -> dict[str, np.ndarray]:
    """Ridge, boosting and SPO+ forecasts of the delivery days from ``start`` to ``end``, refitted each quarter."""
    test = panel.rows(start, end)
    out = {k: np.empty((len(test), H)) for k in LEARNED}
    for q0, q1 in quarters(start, end):
        tr = np.flatnonzero(panel.dates < q0)
        rows = panel.rows(q0, q1)
        pos = np.searchsorted(test, rows)
        sc = Scaler.fit(x[tr])
        xt, xq = sc(x[tr]), sc(x[rows])
        y = np.arcsinh(panel.z()[tr])
        ridge = to_price(panel, rows, linear(xq, ridge_fit(xt, y, tuned.alpha)))
        out["ridge"][pos] = ridge
        out["boosting"][pos] = to_price(panel, rows, boost_predict(boost_fit(xt, y, tuned.iters), xq))
        base_tr = ridge_crossfit(panel, xt, tr, tuned.alpha) / panel.scale[tr, None]
        target = panel.price[tr] / day_scale(panel.price[tr])[:, None]
        coef, _, _ = spo_fit(xt, base_tr, target, settings, battery, tuned.epochs)
        # The SPO+ prices are the ridge's plus the correction, on the last known day's scale
        out["spo"][pos] = ridge + panel.scale[rows, None] * linear(xq, coef)
    return out


def rule_forecasts(panel: Panel, start: str, end: str) -> dict[str, np.ndarray]:
    rows = panel.rows(start, end)
    return {
        "naive_d1": naive(panel, rows, 1),
        "naive_d7": naive(panel, rows, 7),
        "profile28": profile(panel, rows),
    }
