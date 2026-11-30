"""Every number in the article, printed in the order the article uses them.

    OPENBLAS_NUM_THREADS=1 python analysis.py > output.txt
    python analysis.py --quick        # 99 bootstrap draws instead of 999 (development only)

Also writes results/results.json for figures.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import methods as m
import panel as pn

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
H = 8  # longest horizon of the local projections
START, END = 1973, 2019  # shock years of the local projections; outcomes end in 2019
VARS = ["u", "g", "s", "wedge", "p", "y"]
LABEL = {
    "u": "unemployment rate (points)",
    "g": "pay-productivity gap",
    "s": "wage share",
    "wedge": "price wedge",
    "p": "real pay",
    "y": "productivity",
}
SEED = 20261130


def section(title: str) -> None:
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)


def f1(x: float) -> str:
    return f"{x:+.1f}"


# --------------------------------------------------------------------------- local projections
def lp_all(panel: pd.DataFrame, **kw) -> dict[tuple[str, int], m.LPDesign]:
    return {(v, h): m.lp_design(panel, v, h, **kw) for v in VARS for h in range(H + 1)}


def lp_point(designs: dict, w_year=None, year0: int = START, year_fe: bool = False) -> dict:
    return {k: m.lp_responses(d, w_year, year0, year_fe) for k, d in designs.items()}


def lp_point_weighted_by_country(designs: dict, w_country: dict[str, float]) -> dict:
    out = {}
    for k, d in designs.items():
        w = np.array([w_country[c] for c in d.c])
        b = m.within_ols(d.c, d.X, d.y, w)
        out[k] = (float(b[0]), float(-b[1]))
    return out


def exposure_summary(r: dict, var: str = "g") -> dict[str, float]:
    """Loss after a rise and gain after a fall at horizon H, per point-year of extra unemployment."""
    e_rise = sum(r[("u", h)][0] for h in range(H + 1))
    e_fall = sum(r[("u", h)][1] for h in range(H + 1))
    rise, fall = r[(var, H)]
    k_rise, k_fall = rise / e_rise, fall / e_fall
    return {
        "rise": rise,
        "fall": fall,
        "u_rise": r[("u", H)][0],
        "u_fall": r[("u", H)][1],
        "e_rise": e_rise,
        "e_fall": e_fall,
        "k_rise": k_rise,
        "k_fall": k_fall,
        "ratio": k_fall / k_rise,
        "diff": k_fall - k_rise,
    }


def bootstrap_years(designs: dict, draws: int, block: int, seed: int, year_fe: bool = False) -> list[dict]:
    rng = np.random.default_rng(seed)
    n = END - START + 1
    return [lp_point(designs, m.block_weights(n, block, rng), START, year_fe) for _ in range(draws)]


def bootstrap_countries(designs: dict, draws: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [lp_point_weighted_by_country(designs, m.cluster_weights(pn.COUNTRIES, rng)) for _ in range(draws)]


def ci(values: np.ndarray, level: float = 90) -> tuple[float, float]:
    lo, hi = np.percentile(values, [(100 - level) / 2, 100 - (100 - level) / 2])
    return float(lo), float(hi)


def symmetry_p(point: float, draws: np.ndarray) -> float:
    """Two-sided bootstrap p-value of H0: difference = 0, from the centred bootstrap distribution."""
    return float(np.mean(np.abs(draws - point) >= abs(point)))


def report_exposure(tag: str, point: dict, boot: list[dict] | None, var: str = "g") -> dict:
    e = exposure_summary(point, var)
    line = (
        f"{tag}: {LABEL[var]} at h={H}: after a rise {e['rise']:+.2f}, after a fall {e['fall']:+.2f}; "
        f"unemployment at h={H}: {e['u_rise']:+.2f} / {e['u_fall']:+.2f}; point-years {e['e_rise']:+.1f} / {e['e_fall']:+.1f}; "
        f"per point-year {e['k_rise']:+.3f} / {e['k_fall']:+.3f}"
    )
    if var not in ("p", "y"):  # the ratio is meaningless when the response to a rise is close to zero
        line += f"; recovery ratio {e['ratio']:.2f}"
    print(line)
    if boot is not None:
        bs = [exposure_summary(b, var) for b in boot]
        for key, name in [("rise", "after a rise"), ("fall", "after a fall"), ("k_rise", "per point-year, rise"), ("k_fall", "per point-year, fall")]:
            lo, hi = ci(np.array([b[key] for b in bs]))
            print(f"    90% interval, {name}: [{lo:+.3f}, {hi:+.3f}]")
        d = np.array([b["diff"] for b in bs])
        lo, hi = ci(d)
        print(
            f"    difference per point-year (fall minus rise; 0 if symmetric): {e['diff']:+.3f}, 90% interval [{lo:+.3f}, {hi:+.3f}], "
            f"bootstrap p = {symmetry_p(e['diff'], d):.3f}"
        )
        rr = np.array([b["ratio"] for b in bs])
        print(f"    share of draws with recovery ratio below 1: {np.mean(rr < 1):.3f}; below 0.5: {np.mean(rr < 0.5):.3f}")
    return e


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    draws = 99 if args.quick else 999

    panel = pn.load()
    eu = pn.europe_average(panel)
    out: dict = {"countries": pn.COUNTRIES, "names": pn.NAMES}

    section("1. Data")
    print(f"Countries ({len(pn.COUNTRIES)}): {', '.join(pn.NAMES[c] for c in pn.COUNTRIES)}")
    print(f"Years: {pn.FIRST}-{pn.LAST} (AMECO outturns); local projections use shock years {START}-{END} with outcomes up to {END}")
    print(f"Identity g = s + 100 ln(Py/Pc) + constant: largest deviation {pn.identity_error(panel):.2e} log points")
    miss = panel[["p", "y", "s", "u"]].loc[(slice(None), slice(1960, 2025)), :].isna().sum().sum()
    print(f"Missing values in p, y, s, u for 1960-2025: {miss}")

    section("2. Twelve-country average (log points relative to 1970; unemployment in per cent)")
    years = [1960, 1970, 1973, 1976, 1979, 1982, 1985, 1990, 1992, 1994, 1995, 2001, 2005, 2007, 2008, 2013, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
    print("year     pay   prod    gap  wshare  wedge   unemp")
    for yr in years:
        r = eu.loc[yr]
        print(f"{yr}  {r.p:6.1f} {r.y:6.1f} {r.g:6.1f} {r.s:7.1f} {r.wedge:6.1f}  {r.u:6.1f}")
    for a, b in [(1970, 1979), (1979, 2019), (1970, 2019), (2019, 2025), (1970, 2025)]:
        d = eu.loc[b] - eu.loc[a]
        print(
            f"{a}-{b}: pay {f1(d.p)}, productivity {f1(d.y)}, gap {f1(d.g)} (wage share {f1(d.s)}, price wedge {f1(d.wedge)}); unemployment {eu.u[a]:.1f} -> {eu.u[b]:.1f}"
        )
    print(f"Lowest average unemployment since 1980: {eu.u.loc[1980:].idxmin()} ({eu.u.loc[1980:].min():.2f}%)")
    low = eu.u.loc[1980:].nsmallest(5)
    print("Five lowest years since 1980: " + ", ".join(f"{int(k)} {v:.2f}" for k, v in low.items()))
    print(f"Peak of the gap: {int(eu.g.loc[1960:2025].idxmax())} ({eu.g.max():+.1f}); lowest: {int(eu.g.idxmin())} ({eu.g.min():+.1f})")
    out["eu"] = {k: [None if pd.isna(v) else round(float(v), 4) for v in eu[k].loc[1960:2025]] for k in ["p", "y", "g", "s", "wedge", "u"]}
    out["eu_years"] = list(range(1960, 2026))

    section("3. Country changes (log points)")
    print("country      1970-2019: pay   prod    gap  wshare wedge | u1970 u2019 | 1979-2019 gap wshare")
    rows = {}
    for c in pn.COUNTRIES:
        x = panel.loc[c]
        a, b = x.loc[2019] - x.loc[1970], x.loc[2019] - x.loc[1979]
        rows[c] = a
        print(
            f"{pn.NAMES[c]:12s}          {a.p:6.1f} {a.y:6.1f} {a.g:6.1f} {a.s:6.1f} {a.wedge:5.1f} | {x.u[1970]:5.1f} {x.u[2019]:5.1f} |      {b.g:6.1f} {b.s:6.1f}"
        )
    gaps = pd.Series({c: rows[c].g for c in pn.COUNTRIES})
    shares = pd.Series({c: rows[c].s for c in pn.COUNTRIES})
    print(f"Countries with a negative gap change 1970-2019: {(gaps < 0).sum()} of 12; with a falling wage share: {(shares < 0).sum()} of 12")

    section("4. Phases of the average unemployment rate (zigzag, moves of at least 1 point)")
    labels, points = m.phase_labels(eu.u.loc[1970:2019], 1.0)
    print("Turning points: " + ", ".join(f"{'trough' if k == 'T' else 'peak'} {t}" for t, k in points))
    for (a, ka), (b, _) in zip(points[:-1], points[1:], strict=True):
        d = eu.loc[b] - eu.loc[a]
        kind = "upswing  " if ka == "T" else "downswing"
        print(
            f"{kind} {a}-{b}: unemployment {f1(eu.u[b] - eu.u[a])} points; gap {f1(d.g)} (wage share {f1(d.s)}, wedge {f1(d.wedge)}); pay {f1(d.p)}, productivity {f1(d.y)}"
        )
    ch = eu[["g", "s", "wedge"]].diff().loc[1971:2019]
    lab = labels.loc[1971:2019]
    for ph in ["up", "down"]:
        sel = lab == ph
        print(
            f"Sum over {ph:4s} years ({int(sel.sum())}): unemployment {f1(eu.du.loc[1971:2019][sel].sum())}, gap {f1(ch.g[sel].sum())}, wage share {f1(ch.s[sel].sum())}, wedge {f1(ch.wedge[sel].sum())}"
        )
    out["phases"] = [[int(t), k] for t, k in points]

    print()
    print("By country (each country's own phases; 1971-2019):")
    print("country      up yrs  du_up   gap_up  ws_up | down yrs du_down gap_down ws_down")
    ctab = {}
    for c in pn.COUNTRIES:
        x = panel.loc[c]
        u_chain = x.u.loc[1970] + x.du.loc[1971:2019].cumsum()
        u_chain.loc[1970] = x.u.loc[1970]
        lab_c, _ = m.phase_labels(u_chain.sort_index(), 1.0)
        dd = x[["g", "s"]].diff().loc[1971:2019]
        lab_c = lab_c.loc[1971:2019]
        r = {}
        for ph in ["up", "down"]:
            sel = lab_c == ph
            r[ph] = (int(sel.sum()), x.du.loc[1971:2019][sel].sum(), dd.g[sel].sum(), dd.s[sel].sum())
        ctab[c] = r
        print(
            f"{pn.NAMES[c]:12s} {r['up'][0]:5d} {r['up'][1]:7.1f} {r['up'][2]:8.1f} {r['up'][3]:6.1f} | {r['down'][0]:5d} {r['down'][1]:7.1f} {r['down'][2]:8.1f} {r['down'][3]:7.1f}"
        )
    print(f"Countries whose gap fell over their downswing years: {sum(ctab[c]['down'][2] < 0 for c in pn.COUNTRIES)} of 12")
    print(f"Countries whose gap fell over their upswing years: {sum(ctab[c]['up'][2] < 0 for c in pn.COUNTRIES)} of 12")

    ds = panel.s.groupby(level="c").diff()
    rose09 = int((ds.xs(2009, level="t") > 0).sum())
    print(f"Wage share rose in 2009 in {rose09} of 12 countries; average change {ds.xs(2009, level='t').mean():+.2f}")
    print(f"Average unemployment change 2009: {eu.du[2009]:+.2f}; gap change 2009: {eu.g[2009] - eu.g[2008]:+.2f}")

    section("5. Local projections: responses to a one-point rise and a one-point fall in unemployment")
    print(
        f"Pooled within countries, shock years {START}-{END - H} at the longest horizon, two lags of the unemployment change and of the outcome's own change."
    )
    print(f"Intervals: moving-block bootstrap over years (blocks of 6 years, all countries together), {draws} draws, 90%.")
    designs = lp_all(panel)
    point = lp_point(designs)
    boot = bootstrap_years(designs, draws, 6, SEED)
    nobs = {h: len(designs[("g", h)].y) for h in range(H + 1)}
    print(f"Observations per horizon (gap): {', '.join(f'h{h} {n}' for h, n in nobs.items())}")
    lp_out = {}
    for v in VARS:
        print(f"-- {LABEL[v]}")
        lp_out[v] = {"rise": [], "fall": [], "rise_lo": [], "rise_hi": [], "fall_lo": [], "fall_hi": []}
        for h in range(H + 1):
            r, f = point[(v, h)]
            rl, rh = ci(np.array([b[(v, h)][0] for b in boot]))
            fl, fh = ci(np.array([b[(v, h)][1] for b in boot]))
            print(f"   h={h}: rise {r:+.2f} [{rl:+.2f}, {rh:+.2f}]   fall {f:+.2f} [{fl:+.2f}, {fh:+.2f}]")
            for key, val in zip(["rise", "fall", "rise_lo", "rise_hi", "fall_lo", "fall_hi"], [r, f, rl, rh, fl, fh], strict=True):
                lp_out[v][key].append(round(val, 4))
    out["lp"] = lp_out

    section("6. Losses and gains per point-year of extra unemployment (horizon 8)")
    base_g = report_exposure("Base", point, boot, "g")
    report_exposure("Base", point, boot, "s")
    report_exposure("Base", point, boot, "wedge")
    report_exposure("Base", point, None, "p")
    report_exposure("Base", point, None, "y")
    out["exposure"] = base_g

    print()
    print(f"Alternative inference: resampling countries with replacement ({draws} draws)")
    boot_c = bootstrap_countries(designs, draws, SEED + 1)
    report_exposure("Countries resampled", point, boot_c, "g")
    report_exposure("Countries resampled", point, boot_c, "s")
    for block in [4, 10]:
        print()
        print(f"Moving-block bootstrap with blocks of {block} years")
        report_exposure(f"Blocks of {block}", point, bootstrap_years(designs, draws, block, SEED + block), "g")

    section("7. Robustness of the point estimates (gap and wage share, horizon 8)")
    specs = [
        ("one lag", dict(lags=1)),
        ("three lags", dict(lags=3)),
        ("shocks from 1980", dict(start=1980)),
        ("shocks from 1986", dict(start=1986)),
    ]
    for tag, kw in specs:
        r = lp_point(lp_all(panel, **kw), year0=kw.get("start", START))
        report_exposure(tag, r, None, "g")
        report_exposure(tag, r, None, "s")
    r = lp_point(designs, year_fe=True)
    report_exposure("year fixed effects", r, None, "g")
    report_exposure("year fixed effects", r, None, "s")
    south = panel.drop(index=["ESP", "GRC", "PRT"], level="c")
    r = lp_point(lp_all(south))
    report_exposure("without Spain, Greece, Portugal", r, None, "g")
    report_exposure("without Spain, Greece, Portugal", r, None, "s")
    loo = {}
    for c in pn.COUNTRIES:
        r = lp_point(lp_all(panel.drop(index=c, level="c")))
        loo[c] = exposure_summary(r, "g")
    ratios = pd.Series({c: v["ratio"] for c, v in loo.items()})
    rises = pd.Series({c: v["rise"] for c, v in loo.items()})
    falls = pd.Series({c: v["fall"] for c, v in loo.items()})
    print(
        f"Leaving out one country at a time (gap): after a rise {rises.min():+.2f} to {rises.max():+.2f}; after a fall {falls.min():+.2f} to {falls.max():+.2f}; "
        f"recovery ratio {ratios.min():.2f} ({pn.NAMES[ratios.idxmin()]} out) to {ratios.max():.2f} ({pn.NAMES[ratios.idxmax()]} out)"
    )

    print()
    print("Union density (OECD), same sample with and without it as a control (lags 0-2 of its change):")
    req = lp_all(panel, require=("ud",))
    r = lp_point(req)
    print(f"   observations at h={H}: {len(req[('g', H)].y)} (base {len(designs[('g', H)].y)}); countries {len(np.unique(req[('g', H)].c))}")
    report_exposure("union sample, no control", r, None, "g")
    report_exposure("union sample, no control", r, None, "s")
    r = lp_point(lp_all(panel, controls=("ud",), require=("ud",)))
    report_exposure("union sample, union control", r, None, "g")
    report_exposure("union sample, union control", r, None, "s")
    udm = panel.ud.groupby(level="t").mean()
    cnt = panel.ud.groupby(level="t").count()
    for yr in [1980, 1990, 2000, 2010, 2019]:
        print(f"   average union density {yr}: {udm[yr]:.1f}% ({int(cnt[yr])} countries)")

    section("8. Country by country: distributed lags of the yearly change on rises and falls (k = 4)")
    print("Change five years after a lasting one-point step in unemployment (1975-2019); Newey-West errors, 4 lags.")
    print("country        gap: rise (se)    fall (se)   p(sym) | wage share: rise (se)  fall (se)   p(sym)")
    dl_out = {}
    for c in [*pn.COUNTRIES, "EU"]:
        x = eu.loc[:2019] if c == "EU" else panel.loc[c].loc[:2019]
        res = {v: m.dl_asymmetry(x[v].diff(), x.du, 4, 4, first=1975) for v in ["g", "s"]}
        name = "Average" if c == "EU" else pn.NAMES[c]
        rg, rs = res["g"], res["s"]
        print(
            f"{name:12s} {rg.rise:+6.2f} ({rg.se_rise:.2f})  {rg.fall:+6.2f} ({rg.se_fall:.2f})  {rg.p_symmetry:5.3f} | "
            f"{rs.rise:+6.2f} ({rs.se_rise:.2f})  {rs.fall:+6.2f} ({rs.se_fall:.2f})  {rs.p_symmetry:5.3f}   n={rg.n}"
        )
        dl_out[c] = {v: vars(res[v]) for v in ["g", "s"]}
    countries = pn.COUNTRIES
    neg_rise = sum(dl_out[c]["g"]["rise"] < 0 for c in countries)
    short = sum(dl_out[c]["g"]["fall"] < -dl_out[c]["g"]["rise"] for c in countries)
    neg_fall = sum(dl_out[c]["g"]["fall"] < 0 for c in countries)
    rej = [pn.NAMES[c] for c in countries if dl_out[c]["g"]["p_symmetry"] < 0.05]
    print(f"Gap lower after a lasting rise: {neg_rise} of 12. Gain after a fall smaller than the loss after a rise: {short} of 12.")
    print(f"Gap also lower after a lasting fall: {neg_fall} of 12. Symmetry rejected at 5%: {len(rej)} ({', '.join(rej)})")
    early = {c: m.dl_asymmetry(panel.loc[c].g.loc[:2019].diff(), panel.loc[c].du.loc[:2019], 4, 4, first=1966) for c in countries}
    print(
        f"Sample from 1966 instead: gap lower after a rise in {sum(r.rise < 0 for r in early.values())} of 12; gain smaller than loss in "
        f"{sum(r.fall < -r.rise for r in early.values())}; symmetry rejected at 5% in {sum(r.p_symmetry < 0.05 for r in early.values())}"
    )
    print(
        f"Sign test, {short} of 12 (one-sided, as if countries were independent): p = {stats.binomtest(short, 12, 0.5, alternative='greater').pvalue:.3f}"
    )
    out["dl"] = dl_out

    section("9. 2019-2025: the downswing after the pandemic")
    print("Twelve-country average by year (log points relative to 2019):")
    for yr in range(2019, 2026):
        d = eu.loc[yr] - eu.loc[2019]
        print(f"{yr}: unemployment {eu.u[yr]:.2f}; pay {f1(d.p)}, productivity {f1(d.y)}, gap {f1(d.g)}, wage share {f1(d.s)}, wedge {f1(d.wedge)}")
    print()
    print("country       u2019 u2025  min(year)   gap  wshare  wedge    pay   prod   (2019-2025, log points)")
    recent = {}
    for c in pn.COUNTRIES:
        x = panel.loc[c]
        d = x.loc[2025] - x.loc[2019]
        umin = x.u.loc[2019:2025]
        recent[c] = {
            "du": float(x.u[2025] - x.u[2019]),
            "g": float(d.g),
            "s": float(d.s),
            "wedge": float(d.wedge),
            "p": float(d.p),
            "y": float(d.y),
            "u2019": float(x.u[2019]),
            "u2025": float(x.u[2025]),
        }
        print(
            f"{pn.NAMES[c]:12s} {x.u[2019]:5.1f} {x.u[2025]:5.1f}  {umin.min():4.1f} ({int(umin.idxmin())})  {d.g:5.1f} {d.s:6.1f} {d.wedge:6.1f} {d.p:6.1f} {d.y:6.1f}"
        )
    fell = [c for c in pn.COUNTRIES if recent[c]["du"] < 0]
    print(f"Unemployment lower in 2025 than in 2019: {len(fell)} of 12 ({', '.join(pn.NAMES[c] for c in fell)})")
    print(f"   of these, wage share higher in 2025: {sum(recent[c]['s'] > 0 for c in fell)}; gap higher: {sum(recent[c]['g'] > 0 for c in fell)}")
    du_s = pd.Series({c: recent[c]["du"] for c in pn.COUNTRIES})
    g_s = pd.Series({c: recent[c]["g"] for c in pn.COUNTRIES})
    s_s = pd.Series({c: recent[c]["s"] for c in pn.COUNTRIES})
    print(
        f"Correlation across countries, change in unemployment vs change in gap: {du_s.corr(g_s):+.2f}; vs change in wage share: {du_s.corr(s_s):+.2f}"
    )
    print(f"Without Portugal: {du_s.drop('PRT').corr(g_s.drop('PRT')):+.2f} and {du_s.drop('PRT').corr(s_s.drop('PRT')):+.2f}")
    e = exposure_summary(point, "g")
    print(
        f"For scale: the local projections give {e['fall']:+.2f} log points of gap eight years after a one-point fall, and {-e['rise']:+.2f} for the mirror image of a rise"
    )
    out["recent"] = recent

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
