"""EU funds, the fiscal rules and the capacity to spend: cohesion absorption in three programme periods and the RRF.

    python fetch.py      # once: download and verify the pinned registry files
    python analysis.py   # prints every number the article quotes (output.txt is the reference run)

Sections: (1) the common slowdown, (2) the southern five, (3) persistence, (4) capacity or fiscal space,
(5) selection and spending, (6) the RRF, (7) crowding, (8) fiscal positions of the southern five.
The figures (figures.py) are drawn from the same functions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import measures as m
import panel as p

AGE = 4  # end of the fifth calendar year of a period: 2011, 2018, 2025
EU = list(p.EU27)
TOP_UP = ["EL", "PT", "IE", "HU", "LV", "RO", "CY"]  # 10-point co-financing top-up on 2007-2013 payments


def name(code: str) -> str:
    return "EU" if code == "EU" else p.name(code)


# (1)-(3) positions ---------------------------------------------------------------------------------------------------
def positions(age: int = AGE, measure: str = "interim") -> pd.DataFrame:
    """Absorption at ``age`` and its distance from the cross-country mean, one row per country and period. Croatia's
    2007-2013 value is left out (it joined in July 2013)."""
    rows = []
    for period in p.PERIODS:
        ab = p.absorption(period, measure)
        year = p.PERIODS[period] + age
        if year not in ab.index or year > p.LAST_FULL_YEAR:
            continue
        s = ab.loc[year].drop("EU")
        if period == "2007-13":
            s = s.drop("HR")
        rel = m.relative(s)
        for c in s.index:
            rows.append({"ms": c, "period": period, "absorption": s[c], "rel": rel[c]})
    return pd.DataFrame(rows)


def wide(pos: pd.DataFrame, col: str = "rel") -> pd.DataFrame:
    return pos.pivot(index="ms", columns="period", values=col)


# (4) panel -----------------------------------------------------------------------------------------------------------
def panel_frame(age: int = AGE, measure: str = "interim", wgi_series: str = "ge_est") -> pd.DataFrame:
    pos = positions(age, measure)
    rows = []
    for _, r in pos.iterrows():
        start = p.PERIODS[r["period"]]
        c = r["ms"]
        g = p.wgi_country(c, wgi_series)
        rows.append({**r.to_dict(), "ge": g.loc[start - 2 : start].mean(), "debt": p.ameco(c, "debt")[start - 1],
                     "pressure": p.rules_pressure(c, start), "balance": p.ameco(c, "balance").loc[start : start + 3].mean()})  # fmt: skip
    d = pd.DataFrame(rows)
    nat = {}
    for period, key in (("2014-20", 2018), ("2021-27", 202512)):
        s = p.selection_spending(period).loc[key]["national_share"]
        for c in s.index:
            nat[(c, period)] = s[c]
    d["national_share"] = [nat.get((c, per), np.nan) for c, per in zip(d["ms"], d["period"], strict=True)]
    return d


def estimate(d: pd.DataFrame, xs: list[str], fe: list[str], draws: int = 9999, loo: bool = False) -> dict:
    """Standardised regressors (per standard deviation of the pooled sample), clustered by country."""
    d = d.dropna(subset=["rel", *xs]).reset_index(drop=True)
    z = d.copy()
    for x in xs:
        z[x] = m.standardise(d[x])
    X = m.design(z, xs, fe)
    y = z["rel"].to_numpy(float)
    cl = z["ms"].to_numpy()
    b, se = m.ols_cluster(y, X, cl)
    out = {"n": len(d), "clusters": len(np.unique(cl)), "sd": {x: d[x].std() for x in xs}}
    for i, x in enumerate(xs, start=1):
        out[x] = {"b": b[i], "se": se[i], "p": m.wild_cluster_p(y, X, cl, i, draws=draws)}
        if loo:
            lo = m.leave_one_cluster_out(y, X, cl, i)
            out[x].update(loo_min=lo.min(), loo_max=lo.max(), loo_argmin=lo.idxmin(), loo_argmax=lo.idxmax())
    return out


def partial_residuals(d: pd.DataFrame, x: str, others: list[str]) -> tuple[pd.Series, pd.Series]:
    """Frisch-Waugh: ``rel`` and ``x`` each net of the other regressors and period effects (for figure 4)."""
    d = d.dropna(subset=["rel", x, *others]).reset_index(drop=True)
    X = m.design(d, others, ["period"])
    res = {}
    for v in ("rel", x):
        bb = np.linalg.lstsq(X, d[v].to_numpy(float), rcond=None)[0]
        res[v] = pd.Series(d[v].to_numpy(float) - X @ bb, index=d["ms"] + " " + d["period"])
    return res[x], res["rel"]


# (6)-(7) RRF ---------------------------------------------------------------------------------------------------------
def rrf_frame() -> pd.DataFrame:
    r = p.rrf_grants().drop("EU")
    r = r[r.index.isin(EU)]
    r["size"] = [100 * r.loc[c, "allocation_bn"] / p.ameco(c, "gdp_eur")[2021] for c in r.index]  # AMECO GDP in billion euro
    r["ge"] = [p.wgi_country(c).loc[2019:2021].mean() for c in r.index]
    r["debt"] = [p.ameco(c, "debt")[2020] for c in r.index]
    w = wide(positions())
    r["rel_1420"] = w["2014-20"]
    r["rel_2127"] = w["2021-27"]
    r["change"] = r["rel_2127"] - r["rel_1420"]
    return r


def cross(r: pd.DataFrame, y: str, xs: list[str], draws: int = 20000) -> dict:
    d = r.dropna(subset=[y, *xs])
    X = np.column_stack([np.ones(len(d))] + [d[x].to_numpy(float) for x in xs])
    b, se = m.ols_hc3(d[y].to_numpy(float), X)
    out = {"n": len(d)}
    for i, x in enumerate(xs, start=1):
        out[x] = {"b": b[i], "se": se[i], "p": m.permutation_p(d[y].to_numpy(float), X, i, draws=draws)}
    return out


# Printing ------------------------------------------------------------------------------------------------------------
def fp(x: float) -> str:
    return "< 0.001" if x < 0.001 else f"= {x:.3f}"


def fmt_est(label: str, e: dict, xs: list[str], unit: str = "points per standard deviation") -> str:
    parts = [f"{x} {e[x]['b']:+.2f} (s.e. {e[x]['se']:.2f}, wild bootstrap p {fp(e[x]['p'])})" for x in xs]
    return f"{label}: " + ", ".join(parts) + f"; {unit}; n = {e['n']}, countries = {e['clusters']}"


def main() -> None:
    pd.set_option("display.width", 200)
    print("EU FUNDS, THE FISCAL RULES AND THE CAPACITY TO SPEND: COHESION ABSORPTION 2007-2026 AND THE RRF")
    print("Absorption = cumulative EU interim payments (reimbursed expenditure) as % of the planned EU amount, ERDF, Cohesion Fund and ESF")
    print("(plus YEI in 2014-2020 and JTF in 2021-2027), EU27. Age 4 = end of 2011, 2018 and 2025.")

    print("\n(1) THE COMMON SLOWDOWN: all EU27 programmes together, % of the planned EU amount at the end of each year of the period")
    for period, start in p.PERIODS.items():
        ab = p.absorption(period)["EU"]
        ages = [a for a in range(0, 10) if start + a in ab.index and start + a <= p.LAST_FULL_YEAR]
        print(f"  {period}: " + ", ".join(f"age {a} ({start + a}) {ab[start + a]:.1f}" for a in ages))
    print(f"  2021-27, 2026 year to date (data of 1 December 2026): {p.absorption('2021-27')['EU'][2026]:.1f}")
    pos = positions()
    for period in p.PERIODS:
        s = pos[pos["period"] == period]["absorption"]
        tot = p.at_age(period, AGE, "total")["EU"]
        print(
            f"  {period} at age {AGE}: country mean {s.mean():.1f}, median {s.median():.1f}, lowest {s.min():.1f}, highest {s.max():.1f}, "
            f"countries below 10% {int((s < 10).sum())} of {len(s)}; with advances (pre-financing) the EU total is {tot:.1f}"
        )

    print(f"\n(2) THE SOUTHERN FIVE: absorption at age {AGE}, rank among the EU27 (1 = fastest) and distance from the country mean")
    for c in p.SOUTH:
        parts = []
        for period in p.PERIODS:
            sub = pos[pos["period"] == period].set_index("ms")
            if c not in sub.index:
                parts.append(f"{period} n/a (joined 2013)")
                continue
            rank = int(sub["absorption"].rank(ascending=False)[c])
            parts.append(f"{period} {sub.loc[c, 'absorption']:.1f} (rank {rank} of {len(sub)}, {sub.loc[c, 'rel']:+.1f})")
        print(f"  {name(c)}: " + "; ".join(parts) + f"; 2026 year to date {p.absorption('2021-27')[c][2026]:.1f}")
    print("  Years to pass 50% of the planned amount: " + ", ".join(
        f"{name(c)} " + "/".join(str(int(p.absorption(per)[c].ge(50).idxmax()) - p.PERIODS[per]) if p.absorption(per)[c].ge(50).any() else "-"
                                for per in ("2007-13", "2014-20")) for c in [*p.SOUTH, "EU"]) + " (ages, 2007-13/2014-20)")  # fmt: skip

    print(f"\n(3) PERSISTENCE: distance from the country mean at age {AGE}")
    w = wide(pos)
    for a, b in (("2007-13", "2014-20"), ("2014-20", "2021-27"), ("2007-13", "2021-27")):
        x = w[[a, b]].dropna()
        print(f"  {a} vs {b}: Pearson {x[a].corr(x[b]):.2f}, Spearman {x[a].corr(x[b], method='spearman'):.2f}, n = {len(x)}")
    print(f"  Share of the variance of the distance that lies between countries (three periods): {m.between_share(pos, 'rel', 'ms'):.2f}")
    print(
        "  Every country, distance from the mean (2007-13 / 2014-20 / 2021-27): "
        + "; ".join(f"{name(c)} " + "/".join("n/a" if pd.isna(w.loc[c, per]) else f"{w.loc[c, per]:+.1f}" for per in p.PERIODS) for c in w.index)
    )
    for age in (3, 5):
        pa = positions(age)
        wa = wide(pa)
        if "2021-27" in wa:
            x = wa[["2014-20", "2021-27"]].dropna()
            extra = f", 2014-20 vs 2021-27 Pearson {x['2014-20'].corr(x['2021-27']):.2f}"
        else:
            extra = ""
        x = wa[["2007-13", "2014-20"]].dropna()
        print(
            f"  At age {age}: 2007-13 vs 2014-20 Pearson {x['2007-13'].corr(x['2014-20']):.2f}{extra}; between-country share {m.between_share(pa, 'rel', 'ms'):.2f}"
        )

    print(f"\n(4) CAPACITY OR FISCAL SPACE: distance from the mean at age {AGE} on government effectiveness (WGI, mean of the three years")
    print("    up to the first year), debt (% of GDP, year before the period) and rules pressure (share of the first four years in which the")
    print("    rules applied and the previous deficit exceeded 3% of GDP). Coefficients in points of absorption per standard deviation.")
    d = panel_frame()
    print("  Means by period: " + "; ".join(f"{per} effectiveness {g['ge'].mean():.2f}, debt {g['debt'].mean():.1f}%, pressure {g['pressure'].mean():.2f}"
                                         for per, g in d.groupby("period")))  # fmt: skip
    print(f"  Standard deviations: effectiveness {d['ge'].std():.2f}, debt {d['debt'].std():.1f} points, pressure {d['pressure'].std():.2f}")
    xs = ["ge", "debt", "pressure"]
    main_est = estimate(d, xs, ["period"], loo=True)
    print("  " + fmt_est("Period effects", main_est, xs))
    for x in ("ge", "debt"):
        e = main_est[x]
        print(
            f"    leave one country out, {x}: {e['loo_min']:+.2f} (without {name(e['loo_argmin'])}) to {e['loo_max']:+.2f} (without {name(e['loo_argmax'])})"
        )
    for x in xs:
        print("  " + fmt_est(f"Alone, {x}", estimate(d, [x], ["period"]), [x]))
    print("  " + fmt_est("Country and period effects", estimate(d, xs, ["period", "ms"]), xs))
    d2 = d[d["period"] != "2007-13"]
    print(
        "  "
        + fmt_est(
            "2014-20 and 2021-27 with the national co-financing share", estimate(d2, [*xs, "national_share"], ["period"]), [*xs, "national_share"]
        )
    )
    print("  Robustness of the period-effects model:")
    checks = [
        ("payments including advances", panel_frame(measure="total")),
        ("2007-13 without the seven top-up countries", d[~((d["period"] == "2007-13") & d["ms"].isin(TOP_UP))]),
        ("age 3", panel_frame(age=3)),
        ("age 5 (two periods)", panel_frame(age=5)),
        ("regulatory quality instead of effectiveness", panel_frame(wgi_series="rq_est")),
        ("rule of law instead of effectiveness", panel_frame(wgi_series="rl_est")),
        ("control of corruption instead of effectiveness", panel_frame(wgi_series="cc_est")),
    ]  # fmt: skip
    for label, dd in checks:
        e = estimate(dd, xs, ["period"], draws=1999)
        print(
            f"    {label}: ge {e['ge']['b']:+.2f} (p {fp(e['ge']['p'])}), debt {e['debt']['b']:+.2f} (p {fp(e['debt']['p'])}), "
            f"pressure {e['pressure']['b']:+.2f} (p {fp(e['pressure']['p'])}), n = {e['n']}"
        )
    ge21 = p.wgi("ge_est").loc[2021, [p.EU27[c][0] for c in EU]]
    se21 = p.wgi("ge_se").loc[2021, [p.EU27[c][0] for c in EU]]
    print(
        f"  Measurement: in 2021 the EU27 effectiveness estimates have a standard deviation of {ge21.std():.2f} and a mean standard error of "
        f"{se21.mean():.2f}, so a reliability of {m.reliability(ge21, se21):.2f} (a coefficient is attenuated toward zero by about that factor)"
    )
    for c in p.SOUTH:
        print(f"  {name(c)} effectiveness: " + ", ".join(f"{y} {p.wgi_country(c).get(y, np.nan):.2f}" for y in (2005, 2012, 2019, 2024)))

    print(
        f"\n(5) SELECTION AND SPENDING: cost of selected projects and eligible expenditure declared, % of the planned total (EU plus national), age {AGE}"
    )
    s14 = p.selection_spending("2014-20").loc[2018]
    s21 = p.selection_spending("2021-27").loc[202512]
    s21b = p.selection_spending("2021-27").loc[202606]
    for c in [*p.SOUTH, "EU"]:
        print(
            f"  {name(c)}: 2014-20 (end 2018) selected {s14.loc[c, 'selected']:.1f}, spent {s14.loc[c, 'spent']:.1f}; 2021-27 (end 2025) selected "
            f"{s21.loc[c, 'selected']:.1f}, spent {s21.loc[c, 'spent']:.1f}; mid-2026 selected {s21b.loc[c, 'selected']:.1f}, spent {s21b.loc[c, 'spent']:.1f}; "
            f"national co-financing share {s14.loc[c, 'national_share']:.1f}% -> {s21.loc[c, 'national_share']:.1f}%"
        )

    print(
        "\n(6) THE RECOVERY AND RESILIENCE FACILITY: grants received and grant-financed government expenditure, cumulative to the end of 2025, % of allocation"
    )
    g = p.rrf_grants()
    r = rrf_frame()
    for c in [*p.SOUTH, "EU"]:
        rank = (
            ""
            if c == "EU"
            else f", spending rank {int(r['used'].rank(ascending=False)[c])} of {len(r)}, allocation {r.loc[c, 'size']:.1f}% of 2021 GDP"
        )
        print(
            f"  {name(c)}: received {g.loc[c, 'received']:.1f}, spent {g.loc[c, 'used']:.1f} (gap {g.loc[c, 'received'] - g.loc[c, 'used']:+.1f}), allocation EUR {g.loc[c, 'allocation_bn']:.1f} bn{rank}"
        )
    top = r.sort_values("used", ascending=False).head(5)
    print(
        "  Highest spending shares: "
        + ", ".join(f"{name(c)} {top.loc[c, 'used']:.1f} (allocation {top.loc[c, 'size']:.1f}% of GDP)" for c in top.index)
    )
    print(
        f"  Countries that had spent more than they had received: {int((r['used'] > r['received']).sum())} of {len(r)}; "
        f"Hungary received {r.loc['HU', 'received']:.1f}% and spent {r.loc['HU', 'used']:.1f}%"
    )
    print(
        f"  Correlations across the 27 (spent, effectiveness, plan size, debt): spent-effectiveness {r['used'].corr(r['ge']):.2f}, "
        f"spent-size {r['used'].corr(r['size']):.2f}, spent-debt {r['used'].corr(r['debt']):.2f}, effectiveness-size {r['ge'].corr(r['size']):.2f}"
    )
    for xs_ in (["ge"], ["size"], ["debt"], ["ge", "size", "debt"]):
        e = cross(r, "used", xs_)
        print("  spent on " + " + ".join(xs_) + ": " + ", ".join(f"{x} {e[x]['b']:+.2f} (HC3 s.e. {e[x]['se']:.2f}, permutation p {fp(e[x]['p'])})" for x in xs_)
              + f", n = {e['n']}")  # fmt: skip
    ub = p.rrf_used_by_year()
    print(
        "  Spent by year, cumulative: "
        + "; ".join(f"{name(c)} " + ", ".join(f"{y} {ub.loc[y, c]:.1f}" for y in range(2021, 2026)) for c in [*p.SOUTH, "EU"])
    )

    print(f"\n(7) CROWDING: change in distance from the mean at age {AGE}, 2021-27 minus 2014-20, against the RRF grant allocation (% of 2021 GDP)")
    e = cross(r, "change", ["size"])
    print(
        f"  slope {e['size']['b']:+.2f} points per point of GDP (HC3 s.e. {e['size']['se']:.2f}, permutation p {fp(e['size']['p'])}), n = {e['n']}; "
        f"Spearman {r['change'].corr(r['size'], method='spearman'):.2f}"
    )
    e2 = cross(r, "change", ["size", "ge"])
    print(f"  with effectiveness: size {e2['size']['b']:+.2f} (p {fp(e2['size']['p'])}), effectiveness {e2['ge']['b']:+.2f} (p {fp(e2['ge']['p'])})")
    big = r[r["size"] > 5].sort_values("size")
    print(
        "  Allocation above 5% of GDP: " + ", ".join(f"{name(c)} {big.loc[c, 'size']:.1f}% (change {big.loc[c, 'change']:+.1f})" for c in big.index)
    )
    print(f"  Mean change, allocation above 5% of GDP {big['change'].mean():+.1f}, below {r[r['size'] <= 5]['change'].mean():+.1f}")

    print("\n(8) FISCAL POSITIONS OF THE SOUTHERN FIVE at the start of each period")
    for c in p.SOUTH:
        parts = []
        for period, start in p.PERIODS.items():
            parts.append(f"{period} debt {p.ameco(c, 'debt')[start - 1]:.1f}%, balance {p.ameco(c, 'balance').loc[start : start + 3].mean():+.1f}% "
                         f"(first four years), pressure {p.rules_pressure(c, start):.2f}")  # fmt: skip
        print(f"  {name(c)}: " + "; ".join(parts))


if __name__ == "__main__":
    main()
