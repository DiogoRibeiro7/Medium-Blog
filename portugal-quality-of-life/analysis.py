"""Every number in the article, printed in the order the article uses them.

    python fetch.py && python analysis.py > output.txt

Writes results/results.json for figures.py.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import indicators as ind
from weights import equal_weight_ranking, simplex_ranks

N_DRAWS = 200_000
SEED = 20261201

RESIDENT = ["aic_pc", "life_exp", "homicide", "degree_days", "pm25_deaths", "life_sat"]
INCOMER = ["pli", "life_exp", "homicide", "degree_days", "pm25_deaths"]

LABELS = {
    "gdp_pc": "GDP per head (PPS)",
    "aic_pc": "Consumption per head (PPS)",
    "median_income": "Median disposable income (PPS)",
    "pli": "Price level, household consumption",
    "pli_restaurants": "Price level, restaurants and hotels",
    "pli_housing": "Price level, housing and energy",
    "life_exp": "Life expectancy at birth",
    "healthy_years": "Healthy life years at birth",
    "homicide": "Homicide rate",
    "crime_area": "Crime or vandalism in the area",
    "degree_days": "Heating plus cooling degree days",
    "pm25_deaths": "Premature deaths from PM2.5",
    "life_sat": "Life satisfaction",
    "trust": "Trust in others",
    "hdd": "Heating degree days",
    "cdd": "Cooling degree days",
    "life_sat_2013": "Life satisfaction in 2013",
    "net_migration": "Net migration rate",
    "foreign_nights_pc": "Foreign tourist nights per resident",
    "renewable_electricity": "Renewable share of electricity",
}


SEVENTEEN = [
    "gdp_pc", "aic_pc", "median_income", "pli", "pli_restaurants", "pli_housing", "life_exp", "healthy_years",
    "homicide", "crime_area", "degree_days", "pm25_deaths", "life_sat", "trust", "net_migration",
    "foreign_nights_pc", "renewable_electricity",
]  # fmt: skip


def frame(table: pd.DataFrame, cols: list[str], method: str = "z") -> dict:
    z = ind.scores(table, cols, method)
    res = simplex_ranks(z, N_DRAWS, SEED)
    eq = equal_weight_ranking(z)
    return {
        "n": len(z),
        "first_share": res.first_share(),
        "pt_first": res.rank_share("PT", 1),
        "pt_top3": res.rank_share("PT", 3),
        "pt_top5": res.rank_share("PT", 5),
        "pt_median_rank": res.median_rank("PT"),
        "equal_rank": int(list(eq.index).index("PT") + 1),
        "equal_top": eq.head(6),
        "weights_pt_first": res.weights_when_first("PT"),
        "z_pt": z.loc["PT"],
    }


def main() -> None:
    t, notes = ind.build()
    C, EU = ind.COUNTRIES, ind.EU
    pt = t.loc["PT"]
    out: dict = {"table": t.round(4).reset_index().to_dict(orient="records")}

    print("1. Money")
    for col in ["gdp_pc", "aic_pc", "median_income"]:
        r, n = ind.rank_of(t, col)
        print(f"  {LABELS[col]}: Portugal {pt[col]:,.0f} (EU 27 = {t.loc[EU, col]:,.0f}), rank {r} of {n}")
    below = (t.loc[C, "gdp_pc"] < pt["gdp_pc"]).sum()
    print(f"  Countries with lower GDP per head than Portugal: {below} ({', '.join(t.loc[C][t.loc[C, 'gdp_pc'] < pt['gdp_pc']].index)})")
    print(f"  Median disposable income in PPS, Portugal as share of EU 27: {pt['median_income'] / t.loc[EU, 'median_income']:.0%}")

    print("\n2. What a euro buys")
    for col in ["pli", "pli_restaurants", "pli_housing"]:
        r, n = ind.rank_of(t, col)
        print(f"  {LABELS[col]}: Portugal {pt[col]:.1f} (EU 27 = 100), rank {r} of {n} from cheapest")
    for geo in ["DE", "FR", "NL", "BE", "IE", "AT", "SE", "DK", "NO", "CH", "LU", "ES", "IT"]:
        print(
            f"  A fixed euro income buys {t.loc[geo, 'pli'] / pt['pli'] - 1:+.0%} more household consumption in Portugal than in {ind.NAMES[geo]}; "
            f"{t.loc[geo, 'pli_restaurants'] / pt['pli_restaurants'] - 1:+.0%} more at restaurants and hotels"
        )

    print("\n3. What GDP misses: Portugal's rank on each indicator (1 = best)")
    ranks = {}
    for col in SEVENTEEN:
        r, n = ind.rank_of(t, col)
        ranks[col] = (r, n)
        eu = t.loc[EU, col]
        eu_txt = "n/a" if pd.isna(eu) else f"{eu:,.2f}"
        print(f"  {LABELS[col]:40s} Portugal {pt[col]:>10,.2f}  EU 27 {eu_txt:>10}  rank {r:2d} of {n}")
    out["ranks"] = {k: list(v) for k, v in ranks.items()}
    y0, y1 = notes["degree_days_years"]
    print(f"  Degree days are the {y0}-{y1} average; homicide the 2019-2024 average; net migration the 2019-2024 average")
    milder = t.loc[C, "degree_days"].dropna().sort_values().head(4)
    print("  Mildest climates by degree days: " + ", ".join(f"{ind.NAMES[g]} {v:,.0f}" for g, v in milder.items()))
    print(f"  Portugal heating degree days {pt['hdd']:,.0f}, EU 27 {t.loc[EU, 'hdd']:,.0f} ({pt['hdd'] / t.loc[EU, 'hdd']:.0%} of the EU)")
    print(f"  Portugal premature deaths from PM2.5 per 100,000: {pt['pm25_deaths']:.0f}, EU 27 {t.loc[EU, 'pm25_deaths']:.0f}")
    print(
        f"  Portugal life expectancy {pt['life_exp']:.1f}, EU 27 {t.loc[EU, 'life_exp']:.1f}; healthy life years {pt['healthy_years']:.1f}, EU 27 {t.loc[EU, 'healthy_years']:.1f}"
    )

    print("\n4. Life satisfaction, 0-10")
    ls = t.loc[C, ["life_sat_2013", "life_sat"]].dropna()
    ls["change"] = ls["life_sat"] - ls["life_sat_2013"]
    low13 = ls["life_sat_2013"].rank(method="min")
    print(
        f"  Portugal 2013 {pt['life_sat_2013']:.1f} (rank from bottom {int(low13['PT'])} of {len(ls)}), 2025 {pt['life_sat']:.1f}; EU 27 {t.loc[EU, 'life_sat_2013']:.1f} -> {t.loc[EU, 'life_sat']:.1f}"
    )
    top_change = ls["change"].sort_values(ascending=False)
    print("  Largest rises 2013 to 2025: " + ", ".join(f"{ind.NAMES[g]} {v:+.1f}" for g, v in top_change.head(5).items()))
    print(f"  Portugal's rise ranks {int(top_change.rank(ascending=False, method='min')['PT'])} of {len(ls)}")
    out["life_sat"] = ls.round(3).reset_index().to_dict(orient="records")

    print("\n5. Revealed preference")
    nm = t.loc[C, ["net_migration", "gdp_pc"]].dropna()
    order = nm["net_migration"].sort_values(ascending=False)
    print("  Highest net migration, 2019-2024 average per 1,000: " + ", ".join(f"{ind.NAMES[g]} {v:.1f}" for g, v in order.head(5).items()))
    print(f"  EU 27 net migration {t.loc[EU, 'net_migration']:.1f} per 1,000")
    x = np.log(nm["gdp_pc"].to_numpy())
    y = nm["net_migration"].to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    resid = pd.Series(y - (intercept + slope * x), index=nm.index).sort_values(ascending=False)
    print(
        f"  Line across countries: net migration = {intercept:.1f} + {slope:.1f} x log(GDP per head); Portugal predicted {intercept + slope * np.log(pt['gdp_pc']):.1f}, observed {pt['net_migration']:.1f}"
    )
    print("  Largest residuals: " + ", ".join(f"{ind.NAMES[g]} {v:+.1f}" for g, v in resid.head(4).items()))
    out["migration_fit"] = {"slope": slope, "intercept": intercept}
    r, n = ind.rank_of(t, "foreign_nights_pc")
    print(
        f"  Foreign tourist nights per resident, 2024: Portugal {pt['foreign_nights_pc']:.1f}, EU 27 {t.loc[EU, 'foreign_nights_pc']:.1f}, rank {r} of {n}"
    )

    print("\n6. Every weighting: which country comes first")
    frames = {"resident": RESIDENT, "incomer": INCOMER}
    out["frames"] = {}
    for name, cols in frames.items():
        f = frame(t, cols)
        fs = f["first_share"]
        print(f"  {name} frame, {f['n']} countries, indicators: {', '.join(LABELS[c] for c in cols)}")
        print("    share of weightings won: " + ", ".join(f"{ind.NAMES[g]} {v:.1%}" for g, v in fs[fs > 0.005].items()))
        print(
            f"    Portugal first {f['pt_first']:.1%}, top three {f['pt_top3']:.1%}, top five {f['pt_top5']:.1%}, median rank {f['pt_median_rank']:.0f}"
        )
        print(f"    equal weights: Portugal rank {f['equal_rank']}; top six " + ", ".join(ind.NAMES[g] for g in f["equal_top"].index))
        wf = f["weights_pt_first"]
        if not wf.isna().all():
            print("    average weights in the draws Portugal wins: " + ", ".join(f"{LABELS[c]} {v:.2f}" for c, v in wf.items()))
        print("    Portugal's standardised scores: " + ", ".join(f"{LABELS[c]} {v:+.2f}" for c, v in f["z_pt"].items()))
        out["frames"][name] = {"cols": cols, "first_share": fs.round(5).to_dict(), "pt_first": f["pt_first"], "equal_rank": f["equal_rank"]}

    print("\n7. Does the incomer result survive other choices?")
    variants = [
        ("base", INCOMER, "z"),
        ("add restaurant prices", INCOMER + ["pli_restaurants"], "z"),
        ("crime in the area for homicide", ["pli", "life_exp", "crime_area", "degree_days", "pm25_deaths"], "z"),
        ("heating degree days only", ["pli", "life_exp", "homicide", "hdd", "pm25_deaths"], "z"),
        ("healthy life years for life expectancy", ["pli", "healthy_years", "homicide", "degree_days", "pm25_deaths"], "z"),
        ("add life satisfaction", INCOMER + ["life_sat"], "z"),
        ("add trust in others", INCOMER + ["trust"], "z"),
        ("add housing and energy prices", INCOMER + ["pli_housing"], "z"),
        ("drop the climate", ["pli", "life_exp", "homicide", "pm25_deaths"], "z"),
        ("min-max scaling", INCOMER, "minmax"),
        ("percentile ranks", INCOMER, "rank"),
    ]
    out["variants"] = []
    for label, cols, method in variants:
        f = frame(t, cols, method)
        top = f["first_share"].index[0]
        print(
            f"  {label:42s} Portugal first {f['pt_first']:6.1%}, equal-weight rank {f['equal_rank']:2d}, most frequent winner {ind.NAMES[top]} ({f['first_share'].iloc[0]:.1%})"
        )
        out["variants"].append(
            {"label": label, "pt_first": f["pt_first"], "equal_rank": f["equal_rank"], "winner": top, "winner_share": float(f["first_share"].iloc[0])}
        )

    print("\n8. Does the resident result survive other choices?")
    rvariants = [
        ("base", RESIDENT, "z"),
        ("median income for consumption", ["median_income", "life_exp", "homicide", "degree_days", "pm25_deaths", "life_sat"], "z"),
        ("GDP for consumption", ["gdp_pc", "life_exp", "homicide", "degree_days", "pm25_deaths", "life_sat"], "z"),
        ("drop life satisfaction", RESIDENT[:-1], "z"),
        ("percentile ranks", RESIDENT, "rank"),
    ]
    for label, cols, method in rvariants:
        f = frame(t, cols, method)
        top = f["first_share"].index[0]
        print(
            f"  {label:42s} Portugal first {f['pt_first']:6.1%}, equal-weight rank {f['equal_rank']:2d}, most frequent winner {ind.NAMES[top]} ({f['first_share'].iloc[0]:.1%})"
        )

    print("\n9. Other values quoted in the text")
    f = frame(t, RESIDENT)
    z = ind.scores(t, RESIDENT)
    print("  Local-income frame, equal weights, top nine: " + ", ".join(ind.NAMES[g] for g in equal_weight_ranking(z).index[:9]))
    z = ind.scores(t, INCOMER)
    print(
        "  Outside-income frame, countries above the average on all five measures: " + ", ".join(ind.NAMES[g] for g in z[(z > 0).all(axis=1)].index)
    )
    for g in ["ES", "MT", "IT", "FI"]:
        print(f"    {ind.NAMES[g]} standardised scores: " + ", ".join(f"{LABELS[c]} {v:+.2f}" for c, v in z.loc[g].items()))
    p = ind.load("prc_ppp_ind")
    gdp = p[(p["na_item"] == "VI_PPS_EU27_2020_HAB") & (p["ppp_cat"] == "GDP")]
    for g in ["PT", "LT"]:
        print(f"  GDP per head (PPS, EU 27 = 100), {ind.NAMES[g]}: 2015 {ind.at_year(gdp, 2015)[g]:.0f}, 2024 {ind.at_year(gdp, 2024)[g]:.0f}")

    def show(col: str, geos: list[str], fmt: str = ".2f") -> None:
        print(f"  {LABELS[col]}: " + ", ".join(f"{ind.NAMES[g]} {t.loc[g, col]:{fmt}}" for g in geos))

    show("life_exp", ["ES", "IT", "CH", "SE", "NO", "PT"], ".1f")
    show("healthy_years", ["IT", "EL", "PT"], ".1f")
    show("homicide", ["ES", "DE", "IT", "NL", "PT", "FI", "BE", "FR", "EE", "LV", "LT"])
    show("cdd", ["PT", "CY", "BG", "RO"], ".0f")
    show("degree_days", ["BG", "RO", "HR", "HU", "SI", "EL", "ES", "MT", "CY", "PT"], ".0f")
    show("pli", ["BG", "RO", "HR", "HU", "SI", "EL", "ES", "MT", "CY", "IT", "PT"], ".1f")
    show("pm25_deaths", ["ES", "MT", "IT", "FI", "PT"], ".0f")
    show("foreign_nights_pc", ["HR", "MT", "CY", "EL", "AT", "ES", "SI", "PT", "IT", "FR"], ".1f")
    show("trust", ["RO", "FI", "PL", "IE", "NL", "DE", "PT", "EL", "FR", "CY"], ".1f")
    show("life_sat_2013", ["BG", "HU", "PT", "EL", "CY"], ".1f")

    print("\n10. What makes the runners-up first (outside-income frame)")
    res = simplex_ranks(ind.scores(t, INCOMER), N_DRAWS, SEED)
    for g in ["PT", "ES", "IT", "MT", "FI", "IE", "SE"]:
        wf = res.weights_when_first(g)
        print(
            f"  {ind.NAMES[g]} first in {res.rank_share(g, 1):.1%}; average weights when first: "
            + ", ".join(f"{LABELS[c]} {v:.2f}" for c, v in wf.items())
        )
    print("\n11. A pension of EUR 2,000 a month spent in Portugal buys the household consumption that would cost, elsewhere:")
    for g in ["DE", "FR", "NL", "BE", "IE", "AT", "SE", "DK", "NO", "CH", "LU", "ES", "IT"]:
        print(f"  {ind.NAMES[g]}: EUR {2000 * t.loc[g, 'pli'] / pt['pli']:,.0f}")

    import pathlib

    pathlib.Path("results").mkdir(exist_ok=True)
    pathlib.Path("results/results.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
