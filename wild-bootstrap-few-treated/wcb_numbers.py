"""Every number in the article: placebo reforms on Penn World Table 10.01, then two real cases.

    python wcb_numbers.py > output.txt

Reads data/external/pwt10.01.rda (fetch.py downloads it at a pinned commit). Writes results/summary.json for the
figures. All randomness comes from one seeded generator.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wcb_core as W  # noqa: E402

PWT = HERE / "data" / "external" / "pwt10.01.rda"
OUT = HERE / "results"
SEED = 20261206
YEARS = list(range(1970, 2020))  # growth years; levels from 1969
OECD21 = ["AUS", "AUT", "BEL", "CAN", "CHE", "DEU", "DNK", "ESP", "FIN", "FRA", "GBR", "GRC", "IRL", "ITA", "JPN",
          "NLD", "NOR", "NZL", "PRT", "SWE", "USA"]  # fmt: skip
EURO = {"AUT": 1999, "BEL": 1999, "DEU": 1999, "ESP": 1999, "FIN": 1999, "FRA": 1999, "IRL": 1999, "ITA": 1999,
        "NLD": 1999, "PRT": 1999, "GRC": 2001}  # fmt: skip
R = 2000  # placebo draws per scenario
B = 999  # bootstrap draws
N_RI = 999  # random permutations when the assignments are too many to enumerate


def load() -> pd.DataFrame:
    conv = rdata.read_rda(str(PWT))
    df = conv[next(iter(conv))]
    df = df.assign(isocode=df["isocode"].astype(str), year=df["year"].astype(int))
    return df[["isocode", "country", "year", "rgdpna", "pop", "emp"]]


def panels(df: pd.DataFrame, codes: list[str]) -> dict[str, np.ndarray]:
    """Growth of real GDP per person (percent, log difference) and the employment rate (persons engaged per
    hundred people), countries in rows and 1970-2019 in columns."""
    d = df[df.isocode.isin(codes) & df.year.between(1969, 2019)].sort_values(["isocode", "year"])
    gdppc = d.pivot(index="isocode", columns="year", values="rgdpna") / d.pivot(
        index="isocode", columns="year", values="pop"
    )
    growth = 100 * np.log(gdppc).diff(axis=1).loc[:, YEARS]
    emp = (
        100
        * d.pivot(index="isocode", columns="year", values="emp")
        / d.pivot(index="isocode", columns="year", values="pop")
    ).loc[:, YEARS]
    assert growth.notna().all().all() and emp.notna().all().all()
    return {"codes": list(growth.index), "growth": growth.to_numpy(), "emp": emp.to_numpy()}


def large_sample(df: pd.DataFrame) -> list[str]:
    """Every country with complete real GDP and population for 1969-2019 and at least a million people in 1969."""
    d = df[df.year.between(1969, 2019)]
    ok = d.groupby("isocode").apply(
        lambda g: (
            g["rgdpna"].notna().sum() == 51
            and g["pop"].notna().sum() == 51
            and g["emp"].notna().sum() == 51
            and float(g.loc[g.year == 1969, "pop"].iloc[0]) >= 1.0
        )
    )
    return sorted(ok[ok].index)


def placebo_D(G: int, treated: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Treatment matrix: each treated country adopts in a year drawn from 1980-2010 and stays treated."""
    D = np.zeros((G, len(YEARS)))
    for g in treated:
        start = int(rng.integers(1980, 2011))
        D[g, YEARS.index(start) :] = 1.0
    return D


def scenario(Y_all: np.ndarray, G: int, G1: int, rng: np.random.Generator, effect: float = 0.0, reps: int = R) -> dict:
    """Placebo reforms (or reforms with a true effect) on G countries, G1 of them treated."""
    rej = {m: 0 for m in ("conventional", "cr1", "wcr", "wcu", "ri")}
    b, se_cr1, se_conv = [], [], []
    for _ in range(reps):
        rows = rng.choice(Y_all.shape[0], size=G, replace=False) if G < Y_all.shape[0] else np.arange(G)
        Y = Y_all[rows]
        treated = rng.choice(G, size=G1, replace=False)
        D = placebo_D(G, treated, rng)
        res = W.all_pvalues(Y + effect * D, D, rng, B, N_RI)
        for m in rej:
            rej[m] += res[m] < 0.05
        b.append(res["b"])
        se_cr1.append(res["se_cr1"])
        se_conv.append(res["se_conv"])
    b = np.array(b)
    return {"G": G, "G1": G1, "effect": effect, "reps": reps, **{m: v / reps for m, v in rej.items()},
            "sd_b": float(b.std(ddof=1) if effect == 0 else (b - effect).std(ddof=1)),
            "mean_se_cr1": float(np.mean(se_cr1)), "mean_se_conv": float(np.mean(se_conv))}  # fmt: skip


def real_case(Y: np.ndarray, D: np.ndarray, rng: np.random.Generator) -> dict:
    res = W.all_pvalues(Y, D, rng, B, N_RI)
    Yt, Dt = W.demean2(Y), W.demean2(D)
    V = rng.choice(W.WEBB, size=(9999, Y.shape[0]))
    tr = W.wild_t(Yt, Dt, V, restricted=True)
    tu = W.wild_t(Yt, Dt, V, restricted=False)
    perms, exact = W.ri_permutations(Y.shape[0], np.flatnonzero(D.any(axis=1)), rng, 9999)
    ti = W.ri_t(Yt, Dt, perms)
    q = [0.025, 0.5, 0.975]
    res.update({
        "treated": int(D.any(axis=1).sum()),
        "wcr_quantiles": np.quantile(np.abs(tr), q).tolist(),
        "wcu_quantiles": np.quantile(np.abs(tu), q).tolist(),
        "ri_exact": exact, "ri_assignments": int(len(perms)),
        "t_star_wcr": tr.tolist(), "t_star_wcu": tu.tolist(), "t_ri": ti.tolist(),
        "share_wcr_within_10pct_of_t": float((np.abs(np.abs(tr) - abs(res["t"])) <= 0.1 * abs(res["t"])).mean()),
    })  # fmt: skip
    return res


def main() -> dict:
    rng = np.random.default_rng(SEED)
    df = load()
    p21 = panels(df, OECD21)
    big = large_sample(df)
    pbig = panels(df, big)
    out = {"countries_21": p21["codes"], "countries_big": pbig["codes"], "years": [YEARS[0], YEARS[-1]]}

    g = p21["growth"]
    out["growth_21"] = {"mean": float(g.mean()), "sd": float(g.std(ddof=1)),
                        "sd_country_means": float(g.mean(axis=1).std(ddof=1))}  # fmt: skip
    resid = W.demean2(g)
    ac = [float(np.corrcoef(r[:-1], r[1:])[0, 1]) for r in resid]
    out["growth_21"]["median_ar1_within"] = float(np.median(ac))
    # volatility: each country's standard deviation of growth over 1970-2019
    sd_big = pbig["growth"].std(axis=1, ddof=1)
    in21 = [pbig["codes"].index(c) for c in p21["codes"]]
    top = np.argsort(-sd_big)[:8]
    out["growth_sd_by_country"] = {
        "median_21": float(np.median(sd_big[in21])),
        "max_21": float(sd_big[in21].max()),
        "median_big": float(np.median(sd_big)),
        "n_big_above_max_21": int((sd_big > sd_big[in21].max()).sum()),
        "most_volatile": [[pbig["codes"][i], float(sd_big[i])] for i in top],
    }

    # leverage: share of the demeaned regressor's sum of squares that sits in the treated countries
    lev = {}
    for G in (10, 21, 84):
        for k in (1, 2, 3, 5):
            D = np.zeros((G, len(YEARS)))
            D[:k, YEARS.index(1995) :] = 1.0
            Dt = W.demean2(D)
            lev[f"G{G}_k{k}"] = float((Dt[:k] ** 2).sum() / (Dt**2).sum())
    out["leverage_treated_share"] = lev
    out["ri_assignments_21"] = {str(k): math.perm(21, k) for k in (1, 2, 3)}

    out["placebo_21"] = [scenario(p21["growth"], 21, k, rng) for k in (1, 2, 3, 4, 6, 8, 10)]
    out["placebo_10"] = [scenario(p21["growth"], 10, k, rng) for k in (1, 2, 3, 5)]
    out["placebo_big"] = [scenario(pbig["growth"], len(big), k, rng, reps=1000) for k in (1, 2, 3, 5, 10, 25, 48)]
    out["power_21"] = [
        scenario(p21["growth"], 21, k, rng, effect=e) for e in (0.5, 1.0) for k in (1, 2, 3, 4, 6, 8, 10)
    ]

    codes = p21["codes"]
    De = np.zeros_like(p21["growth"])
    for c, y in EURO.items():
        De[codes.index(c), YEARS.index(y) :] = 1.0
    out["euro"] = real_case(p21["growth"], De, rng)

    # Germany from 2005 (Hartz IV took effect in January 2005), employment rate after reunification, 1991-2019
    cols = [YEARS.index(y) for y in range(1991, 2020)]
    Ye = p21["emp"][:, cols]
    Dg = np.zeros_like(Ye)
    Dg[codes.index("DEU"), [y >= 2005 for y in range(1991, 2020)]] = 1.0
    out["germany"] = real_case(Ye, Dg, rng)
    # the same 2005 step given to each country in turn: its CR1 t statistic and estimate
    Yt = W.demean2(Ye)
    placements = []
    for i, c in enumerate(codes):
        Dc = np.zeros_like(Ye)
        Dc[i, [y >= 2005 for y in range(1991, 2020)]] = 1.0
        f = W.fit(Yt, W.demean2(Dc))
        placements.append({"country": c, "b": f.b, "t": f.t_cr1, "p_cr1": f.p_cr1})
    out["germany_placements"] = placements
    i = codes.index("DEU")
    out["germany_levels"] = {str(y): [float(Ye[i, y - 1991]), float(np.delete(Ye, i, 0)[:, y - 1991].mean())]
                             for y in (1991, 2000, 2005, 2010, 2019)}  # fmt: skip
    return out


def report(s: dict) -> None:
    print(f"Penn World Table 10.01, growth years {s['years'][0]}-{s['years'][1]}")
    print(f"21-country sample: {' '.join(s['countries_21'])}")
    print(f"large sample: {len(s['countries_big'])} countries (complete 1969-2019, at least 1 million people in 1969)")
    g = s["growth_21"]
    print(
        f"growth of real GDP per person, 21 countries: mean {g['mean']:.2f}%, sd {g['sd']:.2f}, sd of country means "
        f"{g['sd_country_means']:.2f}, median within-country AR(1) of demeaned growth {g['median_ar1_within']:.2f}"
    )
    v = s["growth_sd_by_country"]
    print(
        f"standard deviation of each country's growth, 1970-2019: median {v['median_21']:.2f} among the 21 "
        f"(largest {v['max_21']:.2f}), median {v['median_big']:.2f} among the {len(s['countries_big'])}, of which "
        f"{v['n_big_above_max_21']} exceed the largest of the 21"
    )
    print("  most volatile: " + ", ".join(f"{c} {x:.2f}" for c, x in v["most_volatile"]))

    def table(name, rows):
        print(f"\n{name}: rejection rates at 5% (placebo draws per row in 'reps')")
        print("   G  G1 effect  reps   conv    CR1    WCR    WCU     RI   sd(b)  meanSE_CR1  meanSE_conv  sd/SE_CR1")
        for r in rows:
            print(
                f"{r['G']:>4} {r['G1']:>3} {r['effect']:>6.1f} {r['reps']:>5} {r['conventional']:6.3f} {r['cr1']:6.3f} "
                f"{r['wcr']:6.3f} {r['wcu']:6.3f} {r['ri']:6.3f} {r['sd_b']:7.3f} {r['mean_se_cr1']:11.3f} "
                f"{r['mean_se_conv']:12.3f} {r['sd_b'] / r['mean_se_cr1']:10.2f}"
            )

    print("\nshare of the demeaned regressor's sum of squares in the treated countries (adoption in 1995)")
    for key, v in s["leverage_treated_share"].items():
        print(f"  {key}: {v:.3f}")
    print("distinct ways to place the treated countries' rows among 21 countries:", s["ri_assignments_21"])

    table("placebo reforms, 21 countries", s["placebo_21"])
    table("placebo reforms, 10 countries drawn from the 21", s["placebo_10"])
    table(f"placebo reforms, {len(s['countries_big'])} countries", s["placebo_big"])
    table("reforms with a true effect on growth (percentage points), 21 countries", s["power_21"])

    for key, label in (("euro", "euro adoption (1999, Greece 2001) on growth, 1970-2019"),
                       ("germany", "Germany from 2005 (Hartz IV) on the employment rate, 1991-2019")):  # fmt: skip
        r = s[key]
        print(f"\n{label}: treated countries {r['treated']}")
        print(f"  b {r['b']:.3f}, CR1 se {r['se_cr1']:.3f}, conventional se {r['se_conv']:.3f}, t {r['t']:.2f}")
        print(
            f"  p: conventional {r['conventional']:.4f}, CR1 {r['cr1']:.4f}, WCR {r['wcr']:.3f}, WCU {r['wcu']:.3f}, "
            f"RI {r['ri']:.3f} ({'exact over' if r['ri_exact'] else 'random'} {r['ri_assignments']} assignments)"
        )
        print(
            f"  |t*| quantiles 2.5/50/97.5%: WCR {', '.join(f'{x:.2f}' for x in r['wcr_quantiles'])}; "
            f"WCU {', '.join(f'{x:.2f}' for x in r['wcu_quantiles'])}"
        )
        print(f"  share of WCR |t*| within 10% of |t|: {r['share_wcr_within_10pct_of_t']:.3f}")
    print("\nGermany: employment rate (persons engaged per 100 people), Germany and the mean of the other 20")
    for y, (de, rest) in s["germany_levels"].items():
        print(f"  {y}: {de:.1f} and {rest:.1f}")
    print("\nthe 2005 step given to each country in turn (employment rate, 1991-2019), sorted by |t|")
    pl = sorted(s["germany_placements"], key=lambda r: -abs(r["t"]))
    for k, r in enumerate(pl, 1):
        print(f"  {k:>2} {r['country']} b {r['b']:+.2f} t {r['t']:+.2f} CR1 p {r['p_cr1']:.4f}")
    print(f"  countries with CR1 p below 0.05: {sum(r['p_cr1'] < 0.05 for r in pl)} of {len(pl)}")


if __name__ == "__main__":
    s = main()
    OUT.mkdir(exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    report(s)
