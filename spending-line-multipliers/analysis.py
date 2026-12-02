"""Every number quoted in the article, printed in order. ``output.txt`` is the reference output.

    python fetch.py && python analysis.py > output.txt

One question asked of six spending lines: what happens to output, and to private consumption, when the line moves by
one euro? Three designs answer it: local projections on quarterly data (1995-2026), forecast errors in the
Commission's autumn forecasts (2012-2019), and annual data that separate pensions from the other cash benefits.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

import measures as M
import panel as P

LINES = list(P.LINES)
CONTROL_COLS = ["gdp", "consumption", *LINES, "TR", "OTHER"]
H2 = 7  # quarters after the first: the first eight quarters, two years
H1 = 3  # the first year
HORIZONS = range(0, 13)
EXCLUDED = ["IE"]  # Irish GDP has measured multinationals' accounts since 2015 (25% growth that year), not activity
Z90 = 1.645


def fmt(b: float, se: float) -> str:
    return f"{b:5.2f} (se {se:.2f})"


def ci(b: float, se: float, z: float = 1.96) -> str:
    return f"[{b - z * se:.2f}, {b + z * se:.2f}]"


# Quarterly design ------------------------------------------------------------------------------------------------------
@cache
def frame(adjust: str = "median", ireland: bool = False) -> pd.DataFrame:
    f = P.quarterly_panel(adjust)
    if not ireland:
        f = f[~f["geo"].isin(EXCLUDED)]
    return f.reset_index(drop=True)


@cache
def ctrl(adjust: str = "median", ireland: bool = False) -> pd.DataFrame:
    return M.controls(frame(adjust, ireland), CONTROL_COLS)


def covid(f: pd.DataFrame) -> pd.Series:
    return (f["quarter"] >= P.COVID[0]) & (f["quarter"] <= P.COVID[1])


def keep_main(f: pd.DataFrame) -> pd.Series:
    return ~covid(f)


SPECS = {
    "main": {},
    "Ireland included": {"ireland": True},
    "mean seasonal factor": {"adjust": "mean"},
    "raw data, country-quarter effects": {"adjust": "none"},
    "output and consumption first": {"extra": ["gdp", "consumption"]},
    "same-quarter revenue controlled": {"extra": ["TR"]},
    "pandemic quarters included": {"keep": "all"},
    "outcomes before 2020 only": {"keep": "pre2020"},
    "without 2008-2013": {"keep": "no_crisis"},
    "2008 onwards": {"keep": "since2008"},
}


def _keep(f: pd.DataFrame, rule: str) -> pd.Series:
    q = f["quarter"]
    crisis = (q >= pd.Period("2008Q1", "Q")) & (q <= pd.Period("2013Q4", "Q"))
    return {
        "main": ~covid(f),
        "all": pd.Series(True, index=f.index),
        "pre2020": q <= pd.Period("2019Q4", "Q") - H2,
        "no_crisis": ~covid(f) & ~crisis,
        "since2008": ~covid(f) & (q >= pd.Period("2008Q1", "Q")),
    }[rule]


def _setup(
    adjust: str = "median", ireland: bool = False, extra: list[str] | None = None, keep: str = "main", drop: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    f = frame(adjust, ireland)
    c = ctrl(adjust, ireland)
    if drop:
        f = f[f["geo"] != drop].reset_index(drop=True)
        c = M.controls(f, CONTROL_COLS)
    if extra:
        c = c.copy()
        for e in extra:
            c[f"now_{e}"] = M.change(f, e, 0)
    if adjust == "none":
        seas = pd.DataFrame(M.dummies(f["geo"] + "-" + f["quarter"].dt.quarter.astype(str)), index=f.index).add_prefix("s")
        c = pd.concat([c, seas], axis=1)
    return f, c, _keep(f, keep)


def multiplier(line: str | list[str], h: int = H2, outcome: str = "gdp", **spec) -> dict[str, np.ndarray]:
    lines = [line] if isinstance(line, str) else line
    f, c, k = _setup(**spec)
    return M.projection(f, outcome, lines, h, c, k)


def cut_split(line: str, h: int = H2, outcome: str = "gdp", rule: str = "nominal_yoy", **spec) -> dict[str, float]:
    """Separate multipliers for quarters in which the line was cut and the rest. ``rule``: ``real_qoq`` (real,
    adjusted change below zero), ``nominal_qoq`` (nominal adjusted change below zero), ``nominal_yoy`` (nominal raw
    level below the same quarter a year earlier, which needs no seasonal adjustment)."""
    f, c, k = _setup(**spec)
    z = M.change(f, line, 0)
    if rule == "real_qoq":
        down = z < 0
    elif rule == "nominal_qoq":
        nominal = f[line] * f["deflator"]
        down = nominal.groupby(f["geo"]).diff() < 0
    else:
        raw = P.government_nsa()[line].reindex(pd.MultiIndex.from_frame(f[["geo", "quarter"]])).to_numpy()
        down = pd.Series(raw, index=f.index).groupby(f["geo"]).diff(4) < 0
    y = M.cumulate(f, outcome, h)
    X = M.cumulate(f, line, h)
    Xs = pd.concat([X.where(~down, 0.0), X.where(down, 0.0)], axis=1)
    Zs = pd.concat([z.where(~down, 0.0), z.where(down, 0.0)], axis=1)
    ok = k & y.notna() & X.notna() & z.notna() & c.notna().all(axis=1)
    if rule == "nominal_yoy":
        ok &= pd.Series(P.government_nsa()[line].reindex(pd.MultiIndex.from_frame(f[["geo", "quarter"]])).to_numpy(),
                        index=f.index).groupby(f["geo"]).shift(4).notna()  # fmt: skip
    g = f[ok]
    W = np.hstack([np.ones((ok.sum(), 1)), c[ok].to_numpy(), M.dummies(g["geo"]), M.dummies(g["quarter"].astype(str))])
    r = M.iv_cluster(y[ok].to_numpy(), Xs[ok].to_numpy(), Zs[ok].to_numpy(), W, g["geo"].to_numpy())
    se = np.sqrt(np.diag(r["cov"]))
    return {"cut": r["beta"][1], "cut_se": se[1], "rise": r["beta"][0], "rise_se": se[0], "share_cut": float(down[ok].mean()),
            "f_cut": r["first_stage_f"][1]}  # fmt: skip


CUT_RULES = {
    "real fall, adjusted (median factor)": ("real_qoq", "median"),
    "nominal fall, adjusted (median factor)": ("nominal_qoq", "median"),
    "nominal fall, adjusted (mean factor)": ("nominal_qoq", "mean"),
    "below a year earlier, adjusted": ("nominal_yoy", "median"),
    "below a year earlier, raw data": ("nominal_yoy", "none"),
}


@cache
def horizon_paths(outcome: str = "gdp") -> pd.DataFrame:
    rows = []
    for line in LINES:
        for h in HORIZONS:
            r = multiplier(line, h, outcome)
            rows.append({"line": line, "h": h, "b": r["beta"][0], "se": np.sqrt(r["cov"][0, 0]), "f": r["first_stage_f"][0], "n": int(r["n"])})
    return pd.DataFrame(rows)


@cache
def ledger() -> pd.DataFrame:
    rows = []
    for name, spec in SPECS.items():
        for line in LINES:
            r = multiplier(line, **spec)
            rows.append({"spec": name, "line": line, "b": r["beta"][0], "se": np.sqrt(r["cov"][0, 0]), "n": int(r["n"])})
    joint = multiplier(LINES)
    for i, line in enumerate(LINES):
        rows.append({"spec": "all six lines together", "line": line, "b": joint["beta"][i], "se": np.sqrt(joint["cov"][i, i]),
                     "n": int(joint["n"])})  # fmt: skip
    return pd.DataFrame(rows)


@cache
def leave_one_out() -> pd.DataFrame:
    rows = []
    for geo in sorted(set(frame()["geo"])):
        for line in LINES:
            r = multiplier(line, drop=geo)
            rows.append({"dropped": geo, "line": line, "b": r["beta"][0]})
    return pd.DataFrame(rows)


@cache
def cut_grid(outcome: str = "gdp") -> pd.DataFrame:
    rows = []
    for name, (rule, adjust) in CUT_RULES.items():
        for line in LINES:
            r = cut_split(line, outcome=outcome, rule=rule, adjust=adjust)
            rows.append({"rule": name, "line": line, **r})
    return pd.DataFrame(rows)


# Forecast design -------------------------------------------------------------------------------------------------------
FORECAST_CONTROLS = ["forecast_growth", "debt_lag", "TR", "unemployment_change"]


def forecast_fit(
    span: int = 1, outcome: str = "error", controls: list[str] | None = None, ireland: bool = False, split: str | None = None, bootstrap: bool = False
) -> dict[str, object]:
    """Growth forecast error regressed on the planned real change of the six lines, year effects and controls,
    clustered by country. With ``split`` that line enters as planned cuts and planned increases separately."""
    ctrls = FORECAST_CONTROLS if controls is None else controls
    f = P.forecast_panel(span)
    if not ireland:
        f = f[~f["geo"].isin(EXCLUDED)]
    d = f.dropna(subset=[*P.AMECO_LINES, outcome, *ctrls]).reset_index(drop=True)
    lines = list(P.AMECO_LINES)
    if split:
        cols = [f"{split}_cut", f"{split}_rise"] + [x for x in lines if x != split]
        d[f"{split}_cut"] = d[split].clip(upper=0)
        d[f"{split}_rise"] = d[split].clip(lower=0)
    else:
        cols = lines
    W = np.hstack([np.ones((len(d), 1)), M.dummies(d["year"])] + ([d[ctrls].to_numpy()] if ctrls else []))
    X = d[cols].to_numpy()
    r = M.iv_cluster(d[outcome].to_numpy(), X, X, W, d["geo"].to_numpy())
    out = {"cols": cols, "beta": r["beta"], "se": np.sqrt(np.diag(r["cov"])), "n": len(d), "countries": d["geo"].nunique(), "data": d}
    if bootstrap:
        XW = np.hstack([X, W])
        out["wild_p"] = [M.wild_cluster_p(d[outcome].to_numpy(), XW, d["geo"].to_numpy(), j, draws=4999) for j in range(len(cols))]
    return out


def forecast_partial(span: int, line: str) -> pd.DataFrame:
    """Growth error and planned change of one line, both net of year effects, controls and the other lines."""
    fit = forecast_fit(span)
    d = fit["data"]
    others = [x for x in P.AMECO_LINES if x != line]
    W = np.hstack([np.ones((len(d), 1)), M.dummies(d["year"]), d[FORECAST_CONTROLS].to_numpy(), d[others].to_numpy()])
    e, x = M.residualise(W, d["error"].to_numpy(), d[line].to_numpy())
    return pd.DataFrame({"geo": d["geo"], "year": d["year"], "planned": x, "error": e})


# Annual design ---------------------------------------------------------------------------------------------------------
ANNUAL_LINES = ["pensions", "unemployment", "other_benefits", "D1PAY", "P2", "D632PAY", "P51G"]
ANNUAL_NAMES = {"pensions": "Pensions (old age, survivors)", "unemployment": "Unemployment benefits",
                "other_benefits": "Other cash benefits", "D1PAY": "Compensation of employees", "P2": "Intermediate consumption",
                "D632PAY": "Social transfers in kind (market)", "P51G": "Gross fixed capital formation"}  # fmt: skip


@cache
def annual_frame() -> pd.DataFrame:
    a = P.annual_panel().rename(columns={"year": "quarter"})
    a = a[~a["geo"].isin(EXCLUDED)].dropna(subset=["gdp", "consumption", *ANNUAL_LINES, "TR", "OTHER"])
    return a.reset_index(drop=True)


def annual_fit(h: int = 1, outcome: str = "gdp", extra: list[str] | None = None) -> dict[str, np.ndarray]:
    a = annual_frame()
    c = M.controls(a, ["gdp", "consumption", *ANNUAL_LINES, "TR", "OTHER"], lags=2)
    if extra:
        for e in extra:
            c[f"now_{e}"] = M.change(a, e, 0)
    keep = ~a["quarter"].isin([2020, 2021])
    return M.projection(a, outcome, ANNUAL_LINES, h, c, keep)


# Thresholds ------------------------------------------------------------------------------------------------------------
@cache
def thresholds(year: int = 2025) -> pd.DataFrame:
    rows = []
    for geo in [g for g in P.EU27 if g not in EXCLUDED]:
        tau, b = P.ameco(geo, "revenue")[year], P.ameco(geo, "debt")[year]
        rows.append({"geo": geo, "revenue": tau, "debt": b, "debt_threshold": M.debt_ratio_threshold(tau, b),
                     "deficit_threshold": 100 / tau})  # fmt: skip
    return pd.DataFrame(rows).set_index("geo").sort_values("debt_threshold")


# Description -----------------------------------------------------------------------------------------------------------
def annual_real(f: pd.DataFrame) -> pd.DataFrame:
    """Sum of the four adjusted quarters per year, real (2020 euro, million)."""
    g = f.assign(year=f["quarter"].dt.year)
    counts = g.groupby(["geo", "year"])["gdp"].count()
    sums = g.groupby(["geo", "year"])[[*LINES, "OTHER", "gdp"]].sum()
    return sums[counts == 4]


def what_was_cut(start: int = 2009, end: int = 2013) -> pd.DataFrame:
    """Real change of each line from ``start`` to ``end``, % of ``start`` GDP, every country (Ireland included)."""
    a = annual_real(frame(ireland=True))
    out = {}
    for geo in a.index.get_level_values(0).unique():
        x = a.loc[geo]
        if start in x.index and end in x.index:
            out[geo] = 100 * (x.loc[end, [*LINES, "OTHER"]] - x.loc[start, [*LINES, "OTHER"]]) / x.loc[start, "gdp"]
    t = pd.DataFrame(out).T
    t["primary"] = t.sum(axis=1)
    return t.sort_values("primary")


def composition(year: int = 2025) -> pd.Series:
    """Share of each line in primary expenditure, EU27 total (raw quarterly data summed over the year), %."""
    g = P.government_nsa().reset_index()
    g = g[g["quarter"].dt.year == year]
    full = g.groupby("geo")["quarter"].count() == 4
    g = g[g["geo"].isin(full[full].index)]
    tot = g[[*LINES, "TE", "D41PAY"]].sum()
    primary = tot["TE"] - tot["D41PAY"]
    s = 100 * tot[LINES] / primary
    s["OTHER"] = 100 - s.sum()
    return s


# Report ----------------------------------------------------------------------------------------------------------------
def main() -> None:
    pd.set_option("display.width", 160)
    f = frame()
    print("1. Data")
    print(
        f"   quarterly panel: {f['geo'].nunique()} countries (Ireland left out), {len(f)} country-quarters, "
        f"{f['quarter'].min()} to {f['quarter'].max()}"
    )
    starts = P.government_nsa()["D1PAY"].dropna().reset_index().groupby("geo")["quarter"].min()
    print("   quarterly government data start: " + ", ".join(f"{q}: {' '.join(sorted(g.index))}" for q, g in starts.groupby(starts)))
    es = P.government_nsa().loc["ES", "D1PAY"]
    print(
        f"   Spain, compensation of employees as published, fourth quarter: 2011 {es[pd.Period('2011Q4', 'Q')] / 1000:.1f} bn, "
        f"2012 {es[pd.Period('2012Q4', 'Q')] / 1000:.1f} bn, 2013 {es[pd.Period('2013Q4', 'Q')] / 1000:.1f} bn"
    )
    irl = P.national_accounts().loc["IE", "gdp"]
    irl_a = irl.groupby(irl.index.year).sum()
    print(f"   Irish real GDP growth in 2015: {100 * (irl_a[2015] / irl_a[2014] - 1):.1f}%")
    comp = composition()
    print("   share of primary expenditure, EU27, 2025 (%): " + ", ".join(f"{P.SHORT[k]} {v:.1f}" for k, v in comp.items()))
    split = P.benefit_split()
    cof = P.cofog_benefits().reset_index()
    tot = cof[cof["year"] == 2024][["pensions", "unemployment", "social_protection"]].sum()
    print(
        f"   cash benefits of social protection, EU27 2024: pensions (old age and survivors) {100 * tot['pensions'] / tot['social_protection']:.1f}%, "
        f"unemployment {100 * tot['unemployment'] / tot['social_protection']:.1f}%"
    )
    first = P.cofog_benefits()["pensions"].dropna().reset_index().groupby("geo")["year"].min()
    print("   pensions by function start: " + ", ".join(f"{y}: {' '.join(sorted(g.index))}" for y, g in first.groupby(first)))
    s24 = split.xs(2024, level="year")["pensions"]
    print(f"   pension share of cash benefits 2024, lowest {s24.idxmin()} {s24.min():.1f}%, highest {s24.idxmax()} {s24.max():.1f}%")

    print("\n2. What was cut, 2009 to 2013: real change by line, % of 2009 GDP")
    w = what_was_cut()
    print(w.round(2).to_string())
    top = w.head(8)
    print(f"   the eight largest real falls in primary spending: {', '.join(top.index)}")
    for geo in top.index:
        r = top.loc[geo, [*LINES, "OTHER"]]
        print(
            f"   {geo}: primary {top.loc[geo, 'primary']:.2f}, of which wages {r['D1PAY']:.2f}, cash benefits {r['D62PAY']:.2f}, "
            f"intermediate {r['P2']:.2f}, investment {r['P51G']:.2f}; wages and benefits {100 * (r['D1PAY'] + r['D62PAY']) / top.loc[geo, 'primary']:.0f}% of the fall"
        )
    cuts = top[[*LINES, "OTHER"]].clip(upper=0).sum()
    print(
        "   sum of the falls across the eight (share of all line falls, %): "
        + ", ".join(f"{P.SHORT[k]} {100 * v / cuts.sum():.0f}" for k, v in cuts.items())
    )
    nsa = P.government_nsa()
    for geo in ["EL", "SI"]:
        d9 = nsa.loc[geo, "D9PAY"]
        d9 = d9.groupby(d9.index.year).sum()
        print(f"   capital transfers paid (bank support sits here), {geo}: {d9[2009] / 1000:.1f} bn euro in 2009, {d9[2013] / 1000:.1f} bn in 2013")

    print("\n3. Cumulative output multipliers by horizon (one line at a time), 90% bands in the figure")
    hp = horizon_paths()
    for line in LINES:
        x = hp[hp["line"] == line].set_index("h")
        print(f"   {P.SHORT[line]:16s} " + " ".join(f"h{h}:{x.loc[h, 'b']:.2f}" for h in [0, 1, 3, 5, 7, 9, 11]))
    print("   first year (four quarters) and two years (eight quarters):")
    for line in LINES:
        x = hp[hp["line"] == line].set_index("h")
        print(
            f"   {P.SHORT[line]:16s} 1y {fmt(x.loc[H1, 'b'], x.loc[H1, 'se'])}  2y {fmt(x.loc[H2, 'b'], x.loc[H2, 'se'])} "
            f"95% {ci(x.loc[H2, 'b'], x.loc[H2, 'se'])}  first-stage F {x.loc[H2, 'f']:.0f}  n {int(x.loc[H2, 'n'])}"
        )
    joint = multiplier(LINES)
    print(
        "   all six together, two years: "
        + ", ".join(f"{P.SHORT[k]} {fmt(b, s)}" for k, b, s in zip(LINES, joint["beta"], np.sqrt(np.diag(joint["cov"])), strict=True))
    )
    b2 = hp[hp["h"] == H2].set_index("line")
    d = b2.loc["P2", "b"] - b2.loc["D1PAY", "b"]
    print(f"   intermediate minus wages, two years: {d:.2f} (separate regressions)")
    for k in ["D1PAY", "D62PAY"]:
        r = multiplier([k, "P2"])
        diff = r["beta"][1] - r["beta"][0]
        se = np.sqrt(r["cov"][0, 0] + r["cov"][1, 1] - 2 * r["cov"][0, 1])
        print(f"   intermediate minus {P.SHORT[k].lower()}, estimated together: {fmt(diff, se)}, z {diff / se:.2f}")

    print("\n4. Private consumption, cumulative multipliers")
    hc = horizon_paths("consumption")
    for line in LINES:
        x = hc[hc["line"] == line].set_index("h")
        print(f"   {P.SHORT[line]:16s} 1y {fmt(x.loc[H1, 'b'], x.loc[H1, 'se'])}  2y {fmt(x.loc[H2, 'b'], x.loc[H2, 'se'])}")

    print("\n5. Robustness of the two-year output multiplier")
    led = ledger()
    for line in LINES:
        x = led[led["line"] == line].set_index("spec")
        print(f"   {P.LINES[line]}: range {x['b'].min():.2f} to {x['b'].max():.2f}")
        for spec, row in x.iterrows():
            print(f"      {spec:36s} {fmt(row['b'], row['se'])} n {row['n']}")
    loo = leave_one_out()
    for line in LINES:
        x = loo[loo["line"] == line].set_index("dropped")["b"]
        print(f"   leave one country out, {P.SHORT[line]}: {x.min():.2f} (without {x.idxmin()}) to {x.max():.2f} (without {x.idxmax()})")

    print("\n6. Cuts against increases, two years, five ways to define a cut")
    cg = cut_grid()
    for line in LINES:
        x = cg[cg["line"] == line].set_index("rule")
        print(
            f"   {P.LINES[line]}: cut-side range {x['cut'].min():.2f} to {x['cut'].max():.2f}; increase-side {x['rise'].min():.2f} to {x['rise'].max():.2f}"
        )
        for rule, row in x.iterrows():
            print(
                f"      {rule:40s} cut {fmt(row['cut'], row['cut_se'])}  rise {fmt(row['rise'], row['rise_se'])}  "
                f"share of quarters cut {row['share_cut']:.2f}"
            )
    for line in ["D1PAY", "D62PAY"]:
        for rule in ["nominal_qoq", "nominal_yoy"]:
            r = cut_split(line, rule=rule, drop="RO")
            print(f"   without Romania, {P.SHORT[line]}, {rule}: cut {fmt(r['cut'], r['cut_se'])} rise {fmt(r['rise'], r['rise_se'])}")
    na = P.national_accounts().loc["RO", "gdp"]
    na = na.groupby(na.index.year).sum()
    ro = P.government_nsa().loc["RO", "D1PAY"]
    ro = ro.groupby(ro.index.year).sum()
    print(
        f"   Romania 2010: real GDP {100 * (na[2010] / na[2009] - 1):+.1f}%, compensation of employees in euro {100 * (ro[2010] / ro[2009] - 1):+.1f}%"
    )
    print("   consumption, cut side:")
    cc = cut_grid("consumption")
    for line in LINES:
        x = cc[cc["line"] == line].set_index("rule")
        print(f"   {P.SHORT[line]:16s} cut-side range {x['cut'].min():.2f} to {x['cut'].max():.2f}")

    print("\n7. Forecast errors: the Commission's autumn forecasts, 2012-2019")
    fp = P.forecast_panel(1)
    fp = fp[~fp["geo"].isin(EXCLUDED)]
    print(f"   {len(fp)} country-years, {fp['geo'].nunique()} countries; mean growth error {fp['error'].mean():.2f} pp, sd {fp['error'].std():.2f}")
    sd = fp[list(P.AMECO_LINES)].std()
    print("   sd of the planned real change (% of GDP): " + ", ".join(f"{P.SHORT[k]} {v:.2f}" for k, v in sd.items()))
    cutshare = (fp[list(P.AMECO_LINES)] < 0).mean()
    print("   share of country-years with a planned real cut: " + ", ".join(f"{P.SHORT[k]} {100 * v:.0f}%" for k, v in cutshare.items()))
    for span in [1, 2]:
        for outcome in ["error", "error_consumption"]:
            fit = forecast_fit(span, outcome, bootstrap=(outcome == "error"))
            label = f"{'one' if span == 1 else 'two'} year{'s' if span == 2 else ''}, {'GDP' if outcome == 'error' else 'consumption'}"
            print(f"   {label}: n {fit['n']}, {fit['countries']} countries")
            for j, col in enumerate(fit["cols"]):
                extra = f"  wild p {fit['wild_p'][j]:.3f}" if "wild_p" in fit else ""
                print(f"      {P.SHORT[col]:16s} {fmt(fit['beta'][j], fit['se'][j])}{extra}")
    for label, kw in [("year effects only", {"controls": []}), ("Ireland included", {"ireland": True})]:
        for span in [1, 2]:
            fit = forecast_fit(span, **kw)
            print(f"   {label}, span {span}: " + ", ".join(f"{P.SHORT[c]} {b:.2f}" for c, b in zip(fit["cols"], fit["beta"], strict=True)))
    for line in ["D1PAY", "D62PAY", "P2"]:
        for span in [1, 2]:
            fit = forecast_fit(span, split=line)
            print(
                f"   {P.SHORT[line]} planned cuts vs increases, span {span}: cut {fmt(fit['beta'][0], fit['se'][0])}, "
                f"increase {fmt(fit['beta'][1], fit['se'][1])}"
            )
    for span in [1, 2]:
        base = P.forecast_panel(span)
        rows = []
        for geo in sorted(set(base["geo"]) - set(EXCLUDED)):
            P_fp = base[(base["geo"] != geo) & ~base["geo"].isin(EXCLUDED)]
            d = P_fp.dropna(subset=[*P.AMECO_LINES, "error", *FORECAST_CONTROLS]).reset_index(drop=True)
            W = np.hstack([np.ones((len(d), 1)), M.dummies(d["year"]), d[FORECAST_CONTROLS].to_numpy()])
            X = d[list(P.AMECO_LINES)].to_numpy()
            r = M.iv_cluster(d["error"].to_numpy(), X, X, W, d["geo"].to_numpy())
            rows.append(pd.Series(r["beta"], index=list(P.AMECO_LINES), name=geo))
        loo = pd.DataFrame(rows)
        print(
            f"   leave one country out, span {span}: "
            + ", ".join(
                f"{P.SHORT[k]} {loo[k].min():.2f} (without {loo[k].idxmin()}) to {loo[k].max():.2f} (without {loo[k].idxmax()})"
                for k in P.AMECO_LINES
            )
        )
    mt = P.forecast_panel(1).set_index(["geo", "year"])["error"]
    print("   Malta, one-year growth errors: " + ", ".join(f"{y} {mt[('MT', y)]:+.1f}" for y in [2013, 2015, 2017]))
    part = forecast_partial(2, "D1PAY")
    print(f"   partial correlation, wages, two years: {np.corrcoef(part['planned'], part['error'])[0, 1]:.2f}")
    print(
        "   largest planned real wage-bill cuts (two years, % of GDP): "
        + ", ".join(f"{r.geo} {r.year} {r.D1PAY:.2f}" for r in P.forecast_panel(2).nsmallest(6, "D1PAY").itertuples())
    )

    print("\n8. Annual data: pensions apart from the other cash benefits")
    a = annual_frame()
    print(f"   {a['geo'].nunique()} countries, {len(a)} country-years, {a['quarter'].min()}-{a['quarter'].max()}")
    for h in [0, 1]:
        for outcome in ["gdp", "consumption"]:
            r = annual_fit(h, outcome)
            print(f"   {'same year' if h == 0 else 'two years'}, {outcome}: n {int(r['n'])}")
            for j, line in enumerate(ANNUAL_LINES):
                print(f"      {ANNUAL_NAMES[line]:36s} {fmt(r['beta'][j], np.sqrt(r['cov'][j, j]))}  F {r['first_stage_f'][j]:.0f}")
    r = annual_fit(1, "gdp", extra=["gdp", "consumption"])
    print(
        "   two years, output first: " + ", ".join(f"{ANNUAL_NAMES[k].split(' (')[0]} {b:.2f}" for k, b in zip(ANNUAL_LINES, r["beta"], strict=True))
    )
    nom = P.cofog_benefits()["pensions"].unstack(0)
    cuts = (nom.diff() < 0) & nom.shift().notna()
    cuts = cuts.drop(columns=EXCLUDED, errors="ignore")
    years = cuts.stack()
    years = years[years]
    print(
        f"   nominal falls in pension spending: {len(years)} of {int(nom.drop(columns=EXCLUDED, errors='ignore').diff().notna().sum().sum())} country-years: "
        + ", ".join(f"{g} {y}" for y, g in years.index)
    )

    print("\n9. When a cut stops paying for itself")
    t = thresholds()
    print(
        f"   debt-ratio threshold 1/(revenue + debt), 2025: median {t['debt_threshold'].median():.2f}, "
        f"lowest {t['debt_threshold'].idxmin()} {t['debt_threshold'].min():.2f}, highest {t['debt_threshold'].idxmax()} {t['debt_threshold'].max():.2f}"
    )
    print(
        f"   deficit threshold 1/revenue: median {t['deficit_threshold'].median():.2f}, range {t['deficit_threshold'].min():.2f}-{t['deficit_threshold'].max():.2f}"
    )
    for geo in ["EL", "IT", "FR", "ES", "PT", "BE", "DE", "PL", "NL", "SE", "EE", "BG"]:
        print(f"      {geo}: revenue {t.loc[geo, 'revenue']:.1f}, debt {t.loc[geo, 'debt']:.1f}, debt threshold {t.loc[geo, 'debt_threshold']:.2f}")
    print(f"   countries with a debt threshold below 1: {(t['debt_threshold'] < 1).sum()} of {len(t)}")
    for line in LINES:
        b = b2.loc[line, "b"]
        print(f"   {P.SHORT[line]:16s} two-year multiplier {b:.2f} exceeds the debt threshold in {(t['debt_threshold'] < b).sum()} countries")
    for line in ["D1PAY", "D62PAY"]:
        x = cg[cg["line"] == line]["cut"]
        med = float(x.median())
        print(
            f"   {P.SHORT[line]:16s} median cut-side estimate across the five definitions {med:.2f} exceeds the debt threshold in "
            f"{(t['debt_threshold'] < med).sum()} countries; the largest ({x.max():.2f}) in {(t['debt_threshold'] < x.max()).sum()}, "
            f"and the deficit threshold in {(t['deficit_threshold'] < x.max()).sum()}"
        )
    for geo in ["IT", "DE", "EE"]:
        for m in [b2.loc["D1PAY", "b"], b2.loc["P2", "b"], 1.0]:
            print(
                f"   {geo}: a cut of 1% of GDP at multiplier {m:.2f} moves the debt ratio by {M.debt_ratio_change(m, t.loc[geo, 'revenue'], t.loc[geo, 'debt']):+.2f} points"
            )


if __name__ == "__main__":
    main()
