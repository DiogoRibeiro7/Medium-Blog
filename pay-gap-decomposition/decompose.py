"""The productivity-pay gap as an exact sum of log terms, and the statistics used on it.

Notation, for one country and year *t* (all in levels, any base):

* *q* = real output per person employed (output prices),
* *s* = labour share of GDP (compensation per employee over nominal GDP per person employed),
* *n* = net over gross domestic product, 1 - consumption of fixed capital / GDP,
* *P_Y*, *P_C*, *CPI* = GDP deflator, consumption deflator, consumer price index,
* *m* = median over mean earnings.

Nominal compensation per employee is *s* · *q* · *P_Y*. Real median pay in consumer prices is therefore

    median pay / CPI = q · (s / n) · n · (P_Y / P_C) · (P_C / CPI) · m

up to a constant. The productivity-pay gap between *t0* and *t1* is Δln *q* - Δln(median pay / CPI), which is the
sum of five terms, each minus the log change of one factor:

    gap = -Δln(s / n) - Δln n - Δln(P_Y / P_C) - Δln(P_C / CPI) - Δln m

1. ``labour_share``: the labour share of *net* output fell (a transfer from labour to capital, net of depreciation);
2. ``depreciation``: more of gross output goes to replace worn-out capital;
3. ``output_prices``: the goods and services the economy produces got cheaper relative to what households buy;
4. ``index_choice``: the CPI rose faster than the national-accounts consumption deflator;
5. ``dispersion``: median pay fell behind mean pay.

A term is positive when it widens the gap. Without the factor *m* the same sum is the gap to *mean* pay.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TERMS = ("labour_share", "depreciation", "output_prices", "index_choice", "dispersion")
LABELS = {
    "labour_share": "Labour share of net output",
    "depreciation": "Depreciation",
    "output_prices": "Output vs consumer prices",
    "index_choice": "CPI vs consumption deflator",
    "dispersion": "Median vs mean pay",
}
# Factor whose log change (with a minus sign) is each term.
FACTOR = {
    "labour_share": "s_net",
    "depreciation": "n",
    "output_prices": "py_pc",
    "index_choice": "pc_cpi",
    "dispersion": "m",
}


def factors(q, s, n, py, pc, cpi, m=None) -> pd.DataFrame:
    """Yearly factor levels from aligned Series (index = year). Missing inputs give missing factors."""
    df = pd.DataFrame({"q": q, "s": s, "n": n, "py": py, "pc": pc, "cpi": cpi})
    df["m"] = m if m is not None else np.nan
    out = pd.DataFrame(index=df.index)
    out["q"] = df["q"]
    out["s_net"] = df["s"] / df["n"]
    out["n"] = df["n"]
    out["py_pc"] = df["py"] / df["pc"]
    out["pc_cpi"] = df["pc"] / df["cpi"]
    out["m"] = df["m"]
    return out


def decompose(f: pd.DataFrame, t0: int, t1: int) -> dict[str, float]:
    """Productivity growth, the five gap terms and the two gaps between t0 and t1 (natural-log points).

    Terms whose factor is missing at either end are NaN. ``gap_mean`` sums the four terms that do not need the
    median; ``gap`` adds dispersion and is NaN when the median is missing.
    """
    r = {"productivity": float(np.log(f.at[t1, "q"] / f.at[t0, "q"]))}
    for term in TERMS:
        col = FACTOR[term]
        r[term] = float(-np.log(f.at[t1, col] / f.at[t0, col]))
    r["gap_mean"] = sum(r[t] for t in TERMS[:4])
    r["gap"] = r["gap_mean"] + r["dispersion"]
    r["pay_mean_cpi"] = r["productivity"] - r["gap_mean"]
    r["pay_median_cpi"] = r["productivity"] - r["gap"]
    return r


def cumulative(f: pd.DataFrame, t0: int) -> pd.DataFrame:
    """Each term and the gap cumulated from t0 to every later year with complete factors."""
    rows = []
    for t in f.index:
        if t < t0:
            continue
        r = decompose(f, t0, t)
        r["year"] = t
        rows.append(r)
    return pd.DataFrame(rows).set_index("year")


def specification_gaps(f: pd.DataFrame, t0: int, t1: int) -> pd.DataFrame:
    """The gap under 12 common choices: gross or net productivity x CPI, consumption or GDP deflator x mean or median.

    Mean nominal pay is *s* · *q* · *P_Y*; net productivity is *q* · *n* (net output in the same output prices).
    With gross productivity, the GDP deflator and mean pay the gap is minus the change in the gross labour share.
    """
    # Mean pay in CPI prices, s * q * P_Y / CPI up to a constant; the other deflators are rebuilt relative to the CPI.
    mean_cpi = f["s_net"] * f["n"] * f["q"] * f["py_pc"] * f["pc_cpi"]
    deflators = {
        "CPI": pd.Series(1.0, index=f.index),
        "consumption deflator": f["pc_cpi"],
        "GDP deflator": f["py_pc"] * f["pc_cpi"],
    }
    rows = []
    for prod_name, prod in (("gross", f["q"]), ("net", f["q"] * f["n"])):
        for defl_name, defl in deflators.items():
            for pay_name, pay in (("mean", mean_cpi), ("median", mean_cpi * f["m"])):
                real = pay / defl
                gap = np.log(prod[t1] / prod[t0]) - np.log(real[t1] / real[t0])
                rows.append({"productivity": prod_name, "deflator": defl_name, "pay": pay_name, "gap": float(gap)})
    return pd.DataFrame(rows)


def variance_shares(contrib: pd.DataFrame, terms: list[str]) -> pd.Series:
    """Share of the cross-country variance of the gap (sum of ``terms``) owed to each term: Cov(term, gap) / Var(gap).

    The shares add up to one. A share can be negative when a term moves against the gap across countries.
    """
    gap = contrib[terms].sum(axis=1)
    var = gap.var(ddof=1)
    return pd.Series({t: contrib[t].cov(gap) / var for t in terms})


def bootstrap_shares(contrib: pd.DataFrame, terms: list[str], reps: int, seed: int) -> pd.DataFrame:
    """Percentile intervals (5%, 50%, 95%) of the variance shares, resampling countries with replacement."""
    rng = np.random.default_rng(seed)
    x = contrib[terms].to_numpy()
    k = len(x)
    draws = np.empty((reps, len(terms)))
    for b in range(reps):
        xb = x[rng.integers(0, k, size=k)]
        gap = xb.sum(axis=1)
        var = gap.var(ddof=1)
        draws[b] = [np.cov(xb[:, j], gap, ddof=1)[0, 1] / var for j in range(len(terms))]
    q = np.quantile(draws, [0.05, 0.5, 0.95], axis=0)
    return pd.DataFrame(q.T, index=terms, columns=["p05", "p50", "p95"])


def last_changed_year(values: pd.Series) -> int | None:
    """Last year in which a series differs from its previous observed value.

    The Penn World Table carries the labour share forward unchanged when it has no new data, so a run of identical
    values at the end of a country's series is an extrapolation, not an observation.
    """
    v = values.dropna()
    if v.empty:
        return None
    changed = v.ne(v.shift())
    changed.iloc[0] = True
    return int(v.index[changed][-1])


def share_of(term: str, r: dict[str, float], gap_key: str = "gap") -> float:
    """One term as a share of a gap."""
    return r[term] / r[gap_key]
