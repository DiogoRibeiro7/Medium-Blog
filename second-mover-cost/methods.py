"""Methods: frontier records, follower events, Kaplan-Meier, price curves and a model bootstrap.

Vocabulary used throughout:

* A *record* (or pioneer event) on a benchmark is a date on which some model scored higher than every
  model available before it. The record score ``s`` is the capability level, the record date ``t0`` is
  when that level first existed, and the record price ``p0`` is the cheapest price at which a model
  reaching ``s`` was offered on that date.
* A *follower event* for a record is the first later date on which some condition holds for a model
  that scores at least ``s - delta``: a model from another organization (rival parity), any model at
  half or a tenth of ``p0``, or such a model from the pioneer's own organization or from another one.
* Follow-up ends at the last date in the panel, so a record whose follower has not arrived is
  right-censored at that date, and the Kaplan-Meier estimator uses it as such.
* Records are retrospective. Scores were measured after the fact, sometimes on benchmarks published
  after the model, so a record marks when a level first existed among the sampled models, not when
  anyone could have observed it. ``from_benchmark_release`` gives the observable version.
* Censoring is administrative but not independent of the record date: a recent record has a short
  potential follow-up. ``followed_within`` compares records over the same fixed horizon instead.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

DAYS_PER_MONTH = 365.25 / 12


def months_between(a: pd.Timestamp, b: pd.Timestamp) -> float:
    """Months from a to b (calendar days divided by the mean month length)."""
    return (b - a).days / DAYS_PER_MONTH


def records(panel: pd.DataFrame, bench: str) -> pd.DataFrame:
    """Dates on which the best score on ``bench`` rose, with the record score, price and model.

    On a date with several models, the record score is the best score of that date, and the record
    price is the cheapest price among that date's rows that reach it.
    """
    p = panel.dropna(subset=[bench]).sort_values("date")
    best = -np.inf
    out = []
    for date, day in p.groupby("date", sort=True):
        top = day[bench].max()
        if top > best:
            reach = day[day[bench] >= top].sort_values(["price", "model"])
            first = reach.iloc[0]
            out.append(
                {
                    "benchmark": bench,
                    "date": date,
                    "score": float(top),
                    "previous_best": float(best) if np.isfinite(best) else np.nan,
                    "price": float(first["price"]),
                    "model": first["model"],
                    "organization": first["organization"],
                }
            )
            best = top
    return pd.DataFrame(out)


@dataclass(frozen=True)
class Follow:
    """Time to a follower event in months, and whether it happened before the panel ended."""

    months: float
    observed: bool
    model: str | None


def first_follower(
    panel: pd.DataFrame,
    bench: str,
    rec: pd.Series,
    end: pd.Timestamp,
    condition: Callable[[pd.DataFrame], pd.Series],
    delta: float = 0.0,
    same_day: bool = False,
) -> Follow:
    """First row after the record date (or on it, if ``same_day``) that reaches ``score - delta`` and meets ``condition``."""
    p = panel.dropna(subset=[bench])
    later = p["date"] >= rec["date"] if same_day else p["date"] > rec["date"]
    cand = p[later & (p[bench] >= rec["score"] - delta)]
    cand = cand[condition(cand)].sort_values(["date", "price", "model"])
    if cand.empty:
        return Follow(months_between(rec["date"], end), False, None)
    row = cand.iloc[0]
    return Follow(months_between(rec["date"], row["date"]), True, row["model"])


FOLLOWER_EVENTS: dict[str, str] = {
    "rival_parity": "a model from another organization reaches the record score",
    "half_price": "any model reaches the record score at half the record price or less",
    "tenth_price": "any model reaches the record score at a tenth of the record price or less",
    "half_price_same_org": "a model from the pioneer's own organization does it at half the price",
    "half_price_other_org": "a model from another organization does it at half the price",
}


def follower_table(panel: pd.DataFrame, bench: str, end: pd.Timestamp, delta: float = 0.0) -> pd.DataFrame:
    """One row per record on ``bench`` with the time to each follower event and its censoring flag."""
    rows = []
    for _, rec in records(panel, bench).iterrows():
        org, p0 = rec["organization"], rec["price"]
        conds: dict[str, tuple[Callable[[pd.DataFrame], pd.Series], bool]] = {
            "rival_parity": (lambda c, org=org: c["organization"] != org, True),
            "half_price": (lambda c, p0=p0: c["price"] <= p0 / 2, False),
            "tenth_price": (lambda c, p0=p0: c["price"] <= p0 / 10, False),
            "half_price_same_org": (lambda c, p0=p0, org=org: (c["price"] <= p0 / 2) & (c["organization"] == org), False),
            "half_price_other_org": (lambda c, p0=p0, org=org: (c["price"] <= p0 / 2) & (c["organization"] != org), False),
        }
        row = rec.to_dict()
        row["followup_months"] = months_between(rec["date"], end)
        for name, (cond, same_day) in conds.items():
            f = first_follower(panel, bench, rec, end, cond, delta=delta, same_day=same_day)
            row[f"{name}_months"] = f.months
            row[f"{name}_observed"] = f.observed
            row[f"{name}_model"] = f.model
        rows.append(row)
    return pd.DataFrame(rows)


def kaplan_meier(months: np.ndarray, observed: np.ndarray) -> pd.DataFrame:
    """Kaplan-Meier survival curve with Greenwood standard errors and log-log 95% limits.

    ``months`` are follow-up times and ``observed`` is True where the event happened (False where the
    record was still waiting when the panel ended). At tied times, events are counted before censorings.
    """
    t = np.asarray(months, dtype=float)
    e = np.asarray(observed, dtype=bool)
    if t.shape != e.shape or t.size == 0:
        raise ValueError("months and observed must be non-empty and of equal length")
    times = np.unique(t[e])
    surv, var_sum, rows = 1.0, 0.0, []
    for u in times:
        n = int(np.sum(t >= u))
        d = int(np.sum((t == u) & e))
        surv *= 1 - d / n
        if n > d:
            var_sum += d / (n * (n - d))
        se = surv * np.sqrt(var_sum)
        if 0 < surv < 1 and n > d:
            log_s = np.log(surv)
            half = 1.96 * np.sqrt(var_sum) / abs(log_s)
            lo, hi = surv ** np.exp(half), surv ** np.exp(-half)
        else:
            lo, hi = (0.0, 0.0) if surv == 0 else (np.nan, np.nan)
        rows.append({"months": u, "at_risk": n, "events": d, "survival": surv, "se": se, "lower": lo, "upper": hi})
    return pd.DataFrame(rows)


def km_survival_at(km: pd.DataFrame, month: float) -> float:
    """Kaplan-Meier survival at ``month`` (a step function, 1 before the first event)."""
    before = km[km["months"] <= month]
    return 1.0 if before.empty else float(before["survival"].iloc[-1])


def km_median(km: pd.DataFrame) -> float:
    """First time at which survival falls to one half or below; NaN if it never does."""
    hit = km[km["survival"] <= 0.5]
    return float(hit["months"].iloc[0]) if not hit.empty else float("nan")


def at_risk(months: np.ndarray, at: float) -> int:
    """Number of records still at risk at ``at``: follow-up time (event or censoring) of at least ``at``."""
    return int(np.sum(np.asarray(months, dtype=float) >= at))


def followed_within(ft: pd.DataFrame, event: str, horizon: float) -> tuple[int, int]:
    """Records with at least ``horizon`` months of potential follow-up, and how many had ``event`` by then.

    Every eligible record is observed for the whole horizon, so the share is a plain proportion with no
    censoring, and recent records cannot enter with a shorter follow-up than older ones.
    """
    eligible = ft[ft["followup_months"] >= horizon]
    hit = eligible[eligible[f"{event}_observed"] & (eligible[f"{event}_months"] <= horizon)]
    return int(len(eligible)), int(len(hit))


def from_benchmark_release(panel: pd.DataFrame, bench: str, released: pd.Timestamp) -> pd.DataFrame:
    """The panel as an observer of ``bench`` could have seen it: nothing on it exists before its release.

    Rows dated before the benchmark's public release are replaced by each model's latest such row (the
    price in effect when the benchmark appeared), moved to the release date. Later rows are unchanged.
    Records and followers computed on the result start no earlier than the benchmark itself.
    """
    p = panel.dropna(subset=[bench])
    early = p[p["date"] < released].sort_values(["date", "price"], ascending=[True, False])
    before = early.groupby("model", sort=False).tail(1).assign(date=released)
    after = p[p["date"] >= released]
    return pd.concat([before, after], ignore_index=True).sort_values(["date", "price", "model"]).reset_index(drop=True)


def price_ratio_after(panel: pd.DataFrame, bench: str, rec: pd.Series, months: float, end: pd.Timestamp) -> float:
    """Cheapest price of the record score available ``months`` after the record, over the record price.

    NaN when that date lies beyond the end of the panel.
    """
    when = rec["date"] + pd.Timedelta(days=months * DAYS_PER_MONTH)
    if when > end:
        return float("nan")
    p = panel.dropna(subset=[bench])
    avail = p[(p["date"] <= when) & (p[bench] >= rec["score"])]
    return float(avail["price"].min() / rec["price"])


def new_lows(panel: pd.DataFrame, bench: str, threshold: float) -> pd.DataFrame:
    """Rows that set a new lowest price among models scoring at least ``threshold`` (the price staircase)."""
    p = panel.dropna(subset=[bench])
    p = p[p[bench] >= threshold].sort_values(["date", "price"])
    low, keep = np.inf, []
    for i, row in p.iterrows():
        if row["price"] < low:
            keep.append(i)
            low = row["price"]
    return p.loc[keep]


def annual_decline(points: pd.DataFrame) -> float:
    """Factor by which the price falls per year: exp(-slope) of least squares of ln(price) on years."""
    if len(points) < 3:
        return float("nan")
    years = (points["date"] - points["date"].min()).dt.days.to_numpy() / 365.25
    if np.ptp(years) == 0:
        return float("nan")
    slope = np.polyfit(years, np.log(points["price"].to_numpy()), 1)[0]
    return float(np.exp(-slope))


def resample_models(panel: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Bootstrap sample: draw models with replacement and keep every row (price) of each draw.

    Records and first followers are extrema (the highest score, the earliest date, the lowest price),
    so a second copy of a model changes none of them. A replicate is in effect the subset of distinct
    models drawn, about 63% of them, and its spread measures how much a result depends on which models
    the panel contains (model-selection sensitivity), not sampling error with a known coverage.
    """
    models = panel["model"].unique()
    draw = rng.choice(models, size=models.size, replace=True)
    parts = [panel[panel["model"] == m] for m in draw]
    return pd.concat(parts, ignore_index=True)


def trend_discount(rate_per_year: float, days: float) -> float:
    """Share of the price removed after ``days`` if prices fall ``rate_per_year``-fold a year."""
    return 1 - rate_per_year ** (-days / 365.25)


def compute_gap(years_behind: float, frontier_growth: float, efficiency_gain: float) -> dict[str, float]:
    """Compute of a follower that matches a capability ``years_behind`` late, relative to the pioneer.

    The follower needs ``efficiency_gain ** -years`` of the pioneer's original compute; the pioneer's
    next run, at the frontier, uses ``frontier_growth ** years`` of it.
    """
    follower = efficiency_gain ** (-years_behind)
    pioneer_next = frontier_growth**years_behind
    return {"follower": follower, "pioneer_next": pioneer_next, "ratio": pioneer_next / follower}
