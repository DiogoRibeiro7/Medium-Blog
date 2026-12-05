"""Every number in the article: the merit-order effect of wind and solar on day-ahead prices in Germany and ERCOT,
estimated by OLS and by two-stage least squares with ERA5 weather as the instrument.

    python fetch.py build && python merit_numbers.py > output.txt

Writes results/results.json for figures.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import iv_core as ic
from panels import ROLES, build_panel, lead

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
NAMES = {"de": "Germany", "tx": "ERCOT"}
UNIT = {"de": "EUR/MWh", "tx": "USD/MWh"}
TEMP_KNOTS = (0.0, 8.0, 16.0, 22.0, 27.0, 31.0)  # degrees C, hinges of a piecewise-linear temperature effect


@dataclass
class Spec:
    """One regression: outcome, endogenous regressors, excluded instruments, controls."""

    y: str = "price"
    endog: tuple[str, ...] = ("wind", "solar")
    inst: tuple[str, ...] = ("wind_idx", "solar_idx")
    controls: str = "load"  # "load", "temp" or "none"
    extra_exog: tuple[str, ...] = ()
    by_year: bool = True  # instruments and controls interacted with year
    method: str = "iv"


def control_matrix(d: pd.DataFrame, kind: str, years: list[int]) -> list[np.ndarray]:
    cols: list[np.ndarray] = []
    yr = d["year"].to_numpy()
    if kind == "load":
        load = d["load"].to_numpy()
        for y in years:
            m = (yr == y).astype(float)
            cols += [load * m, load**2 * m]
    elif kind == "temp":
        t = d["temp"].to_numpy()
        basis = [t] + [np.maximum(t - k, 0.0) for k in TEMP_KNOTS]
        for y in years:
            m = (yr == y).astype(float)
            cols += [b * m for b in basis]
    return cols


def fit(d: pd.DataFrame, s: Spec) -> ic.IVFit:
    """Estimate ``s`` on the hours in ``d`` with week, hour-by-month and hour-by-day-type fixed effects."""
    need = [s.y, *s.endog, *s.inst, *s.extra_exog, "load", "temp"]
    d = d.dropna(subset=need)
    years = sorted(d["year"].unique())
    inter = s.by_year and len(years) > 1
    yr = d["year"].to_numpy()

    def by_year(c: str) -> list[np.ndarray]:
        v = d[c].to_numpy(dtype=float)
        return [v * (yr == y) for y in years] if inter else [v]

    z = [col for c in s.inst for col in by_year(c)]
    w = control_matrix(d, s.controls, years if inter else [years[0]])
    w += [col for c in s.extra_exog for col in by_year(c)]
    hm = d["hour"].to_numpy() * 100 + d["month"].to_numpy()
    hd = d["hour"].to_numpy() * 10 + d["daytype"].to_numpy()
    groups = [d["week"].to_numpy(), hm, hd]
    k_abs = ic.fe_rank(groups)
    arr = np.column_stack([d[s.y].to_numpy(), d[list(s.endog)].to_numpy(), *z, *w])
    a = ic.absorb(arr, groups)
    ne, nz = len(s.endog), len(z)
    y_, x_, z_, w_ = a[:, 0], a[:, 1 : 1 + ne], a[:, 1 + ne : 1 + ne + nz], a[:, 1 + ne + nz :]
    keep = np.abs(w_).max(axis=0) > 1e-9 if w_.shape[1] else np.zeros(0, bool)
    w_ = w_[:, keep]
    if s.method == "ols":
        return ic.ols(y_, x_, w=w_, clusters=d["week"].to_numpy(), names=list(s.endog), k_absorbed=k_abs)
    return ic.tsls(y_, x_, z_, w=w_, clusters=d["week"].to_numpy(), names=list(s.endog), k_absorbed=k_abs)


def fmt(fit: ic.IVFit, name: str) -> str:
    b, se = fit.get(name)
    return f"{b:8.2f} ({se:.2f})"


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    res: dict = {}
    panels = {m: build_panel(m) for m in ("de", "tx")}
    main_sample = {"de": panels["de"], "tx": panels["tx"][~panels["tx"]["uri"]]}
    full_inst = {"de": ("wind_idx", "off_idx", "solar_idx"), "tx": ("wind_idx", "solar_idx")}

    print("Merit-order effect of wind and solar, Germany and ERCOT, 1 January 2015 to 30 September 2025")
    print("Coefficients are price changes per GW of hourly output; standard errors clustered by week in brackets.")

    # 1. The data
    print("\n1. Hours, prices and output by year")
    res["years"] = {}
    for m, d in main_sample.items():
        print(f"\n{NAMES[m]} ({UNIT[m]}, GW)")
        print(" year  hours  price  median  neg.share  wind  solar  load  wind/load")
        rows = []
        for y, g in d.groupby("year"):
            r = {
                "year": int(y),
                "hours": int(g["price"].notna().sum()),
                "price": float(g["price"].mean()),
                "median": float(g["price"].median()),
                "neg": float((g["price"] < 0).mean()),
                "wind": float(g["wind"].mean()),
                "solar": float(g["solar"].mean()),
                "load": float(g["load"].mean()),
            }
            rows.append(r)
            print(
                f" {y}  {r['hours']:5d}  {r['price']:6.1f}  {r['median']:6.1f}  {r['neg']:9.3f}  {r['wind']:5.1f}"
                f"  {r['solar']:5.1f}  {r['load']:4.1f}  {r['wind'] / r['load']:9.3f}"
            )
        res["years"][m] = rows
        if m == "tx":
            u = panels["tx"][panels["tx"]["uri"]]
            print(f" set aside, 10-20 February 2021: {len(u)} hours, mean price {u['price'].mean():.0f}")

    # 2. Pooled estimates
    print("\n2. Pooled over every year: OLS and 2SLS, wind and solar (instruments and controls interacted with year)")
    res["pooled"] = {}
    for m, d in main_sample.items():
        ols = fit(d, Spec(method="ols"))
        iv = fit(d, Spec(inst=full_inst[m]))
        ivt = fit(d, Spec(inst=full_inst[m], controls="temp"))
        print(f"\n{NAMES[m]}: {ols.nobs} hours, {ols.nclusters} weeks")
        print(f"  OLS, load controls:            wind {fmt(ols, 'wind')}  solar {fmt(ols, 'solar')}")
        print(f"  2SLS, load controls:           wind {fmt(iv, 'wind')}  solar {fmt(iv, 'solar')}")
        print(f"  2SLS, temperature controls:    wind {fmt(ivt, 'wind')}  solar {fmt(ivt, 'solar')}")
        fs = ", ".join(f"{k} {v:.0f}" for k, v in iv.sw_f.items())
        print(f"  first stage, Sanderson-Windmeijer F: {fs}; {len(full_inst[m]) * 11} excluded instruments")
        if iv.j_stat is not None:
            print(f"  Hansen J {iv.j_stat:.1f} on {iv.j_df} df, p = {iv.j_pvalue:.3g}")
        res["pooled"][m] = {
            "ols": [ols.get("wind"), ols.get("solar")],
            "iv": [iv.get("wind"), iv.get("solar")],
            "iv_temp": [ivt.get("wind"), ivt.get("solar")],
            "sw_f": iv.sw_f,
        }

    print("\n2b. Pooled, with the price expressed as % of its own year's mean (coefficients in % per GW)")
    res["pooled_rel"] = {}
    for m, d in main_sample.items():
        d = d.assign(price_rel=100 * d["price"] / d.groupby("year")["price"].transform("mean"))
        rel = fit(d, Spec(y="price_rel", inst=full_inst[m]))
        print(f"  {NAMES[m]}: wind {fmt(rel, 'wind')}  solar {fmt(rel, 'solar')}")
        res["pooled_rel"][m] = [rel.get("wind"), rel.get("solar")]

    # 2c. The first stage as a picture: wind output against the weather index, early and late
    print("\n2c. First stage: mean wind output at two values of the weather index, 2016 and 2024")
    res["first_stage"] = {}
    for m, d in main_sample.items():
        out = {}
        for y in (2016, 2024):
            g = d[d["year"] == y].dropna(subset=["wind", "wind_idx"])
            q = pd.qcut(g["wind_idx"].rank(method="first"), 20, labels=False)
            b = g.groupby(q)[["wind_idx", "wind"]].mean()
            out[str(y)] = {"idx": b["wind_idx"].round(4).tolist(), "wind": b["wind"].round(3).tolist()}
            lo, hi = (np.interp(x, b["wind_idx"], b["wind"]) for x in (0.05, 0.5))
            print(f"  first stage {NAMES[m]} {y}: weather index 0.05 -> wind {lo:.1f} GW, 0.50 -> {hi:.1f} GW")
        res["first_stage"][m] = out

    # 2d. The ratio behind 2SLS, with one instrument: Germany 2024, onshore-and-offshore wind instrumented by the
    # onshore weather index alone, irradiance held as an exogenous control
    print("\n2d. One instrument, one year (Germany 2024): reduced form / first stage = 2SLS")
    g = main_sample["de"][main_sample["de"]["year"] == 2024]
    one = {"endog": ("wind",), "inst": ("wind_idx",), "extra_exog": ("solar_idx",), "by_year": False}
    rf = fit(g, Spec(endog=("wind_idx",), inst=("wind_idx",), extra_exog=("solar_idx",), by_year=False, method="ols"))
    fs = fit(
        g,
        Spec(y="wind", endog=("wind_idx",), inst=("wind_idx",), extra_exog=("solar_idx",), by_year=False, method="ols"),
    )
    iv1 = fit(g, Spec(**one))
    b_rf, b_fs = rf.get("wind_idx")[0], fs.get("wind_idx")[0]
    print(f"  reduced form, price on the wind index: {fmt(rf, 'wind_idx').strip()} EUR/MWh per unit of the index")
    print(f"  first stage, wind output on the wind index: {fmt(fs, 'wind_idx').strip()} GW per unit of the index")
    print(f"  ratio {b_rf / b_fs:.2f}; 2SLS {fmt(iv1, 'wind').strip()}")
    res["wald_2024"] = {"rf": rf.get("wind_idx"), "fs": fs.get("wind_idx"), "iv": iv1.get("wind")}

    # 3. Year by year
    print("\n3. Year by year: OLS and 2SLS coefficients, and the 2SLS wind effect as % of the mean price")
    res["by_year"] = {}
    for m, d in main_sample.items():
        print(f"\n{NAMES[m]}")
        print(" year   OLS wind          2SLS wind         OLS solar         2SLS solar      F wind  F solar  %/GW")
        rows = []
        for y, g in d.groupby("year"):
            o = fit(g, Spec(method="ols", by_year=False))
            v = fit(g, Spec(inst=full_inst[m], by_year=False))
            pct = 100 * v.get("wind")[0] / g["price"].mean()
            print(
                f" {y}  {fmt(o, 'wind')}  {fmt(v, 'wind')}  {fmt(o, 'solar')}  {fmt(v, 'solar')}"
                f"  {v.sw_f['wind']:6.0f}  {v.sw_f['solar']:6.0f}  {pct:5.2f}"
            )
            rows.append(
                {
                    "year": int(y),
                    "ols_wind": o.get("wind"),
                    "iv_wind": v.get("wind"),
                    "ols_solar": o.get("solar"),
                    "iv_solar": v.get("solar"),
                    "mean_price": float(g["price"].mean()),
                    "f_wind": v.sw_f["wind"],
                    "f_solar": v.sw_f["solar"],
                }
            )
        res["by_year"][m] = rows

    # 4. Which wind does the day-ahead price see? Germany: realised output against the operators' forecast
    print("\n4. Germany: realised output against the day-ahead forecast the auction saw")
    d = main_sample["de"]
    fc = Spec(endog=("wind_fc", "solar_fc"), inst=full_inst["de"])
    o_fc = fit(d, Spec(endog=("wind_fc", "solar_fc"), method="ols"))
    v_fc = fit(d, fc)
    err = d["wind"] - d["wind_fc"]
    print(f"  forecast error of wind (realised - forecast): mean {err.mean():.2f} GW, sd {err.std():.2f} GW")
    print(f"  correlation of realised and forecast wind: {d[['wind', 'wind_fc']].corr().iloc[0, 1]:.3f}")
    print(f"  OLS on the forecast:   wind {fmt(o_fc, 'wind_fc')}  solar {fmt(o_fc, 'solar_fc')}")
    print(f"  2SLS, forecast instrumented by weather: wind {fmt(v_fc, 'wind_fc')}  solar {fmt(v_fc, 'solar_fc')}")
    res["forecast"] = {"ols": o_fc.get("wind_fc"), "iv": v_fc.get("wind_fc")}
    rows = []
    for y, g in d.groupby("year"):
        a = fit(g, Spec(endog=("wind_fc", "solar_fc"), method="ols", by_year=False))
        b = fit(g, Spec(endog=("wind_fc", "solar_fc"), inst=full_inst["de"], by_year=False))
        rows.append({"year": int(y), "ols_fc": a.get("wind_fc"), "iv_fc": b.get("wind_fc")})
        print(f"  {y}: OLS forecast {fmt(a, 'wind_fc')}, 2SLS forecast {fmt(b, 'wind_fc')}")
    res["forecast"]["by_year"] = rows

    # 5. Each weather cell as its own instrument
    print("\n5. One grid cell at a time as the wind instrument (solar instrumented as before)")
    res["sites"] = {}
    for m, d in main_sample.items():
        rows = []
        for s in ROLES[m]["wind"] + ROLES[m].get("offshore", []):
            v = fit(d, Spec(inst=(f"pc_{s}", "solar_idx")))
            rows.append({"site": s, "iv": v.get("wind"), "f": v.sw_f["wind"]})
            print(f"  {NAMES[m]:8s} {s:6s} wind {fmt(v, 'wind')}  F {v.sw_f['wind']:.0f}")
        res["sites"][m] = rows

    # 6. Threats to the exclusion restriction
    print("\n6. Checks on the exclusion restriction")
    res["checks"] = {}
    d = main_sample["de"]
    nb = fit(d, Spec(inst=full_inst["de"], extra_exog=("nbr_idx",)))
    print(f"  Germany, holding Danish and Dutch wind fixed: wind {fmt(nb, 'wind')}  solar {fmt(nb, 'solar')}")
    imp = fit(d, Spec(y="net_import", inst=full_inst["de"]))
    print(f"  Germany, net imports (GW) per GW: wind {fmt(imp, 'wind')}  solar {fmt(imp, 'solar')}")
    res["checks"]["de_neighbour"] = nb.get("wind")
    res["checks"]["de_net_import"] = [imp.get("wind"), imp.get("solar")]
    for m, d in main_sample.items():
        cols = list(full_inst[m])
        dl = d.join(lead(d, cols, 168))
        rf = fit(
            dl,
            Spec(endog=tuple(f"{c}_lead168" for c in cols), inst=tuple(f"{c}_lead168" for c in cols), method="ols"),
        )
        rf_now = fit(d, Spec(endog=tuple(cols), inst=tuple(cols), method="ols"))
        line = ", ".join(f"{c} {fmt(rf, c + '_lead168').strip()}" for c in cols)
        now = ", ".join(f"{c} {fmt(rf_now, c).strip()}" for c in cols)
        print(f"  {NAMES[m]}, price on this hour's weather (reduced form): {now}")
        print(f"  {NAMES[m]}, price on the weather one week later (placebo): {line}")
        res["checks"][f"{m}_placebo"] = {c: rf.get(c + "_lead168") for c in cols}
        res["checks"][f"{m}_reduced"] = {c: rf_now.get(c) for c in cols}
    d = panels["tx"]
    uri = fit(d, Spec(inst=full_inst["tx"]))
    print(f"  ERCOT with 10-20 February 2021 kept: wind {fmt(uri, 'wind')}  solar {fmt(uri, 'solar')}")
    res["checks"]["tx_with_uri"] = uri.get("wind")

    # 7. Curtailment: output short of what the weather predicts, by price
    print("\n7. Realised wind minus the mean output of hours with the same weather, by day-ahead price band")
    print("   (same weather: same twentieth of the weather index within the year; in brackets, the same tenth")
    print("   within the month and year)")
    res["shortfall"] = {}
    bands = [-np.inf, -10, 0, 10, 20, 40, 80, np.inf]
    for m, d in main_sample.items():
        g = d.dropna(subset=["price", "wind", "wind_idx"]).copy()
        rank = g["wind_idx"].rank(method="first")
        g["v20"] = rank.groupby(g["year"]).transform(lambda r: pd.qcut(r, 20, labels=False))
        g["v10"] = rank.groupby([g["year"], g["month"]]).transform(lambda r: pd.qcut(r, 10, labels=False))
        g["resid"] = g["wind"] - g.groupby(["year", "v20"])["wind"].transform("mean")
        g["resid_m"] = g["wind"] - g.groupby(["year", "month", "v10"])["wind"].transform("mean")
        g["band"] = pd.cut(g["price"], bands, right=False)
        tab = (
            g.groupby("band", observed=True)[["resid", "resid_m"]]
            .mean()
            .join(g.groupby("band", observed=True).size().rename("count"))
        )
        neg = (g["price"] < 0).sum()
        print(f"  {NAMES[m]}: {neg} hours with a negative price ({100 * neg / len(g):.1f}% of {len(g)})")
        rows = []
        for b, r in tab.iterrows():
            print(f"    price in {b}: {r['count']:6.0f} hours, shortfall {r['resid']:+.2f} GW ({r['resid_m']:+.2f})")
            rows.append({"band": str(b), "hours": int(r["count"]), "resid": float(r["resid"])})
        res["shortfall"][m] = rows

    # 8. Where in the load distribution
    print("\n8. 2SLS wind effect by load quintile within year, 2023 to 2025")
    res["load_bands"] = {}
    for m, d in main_sample.items():
        g = d[d["year"] >= 2023].copy()
        g["band"] = g.groupby("year")["load"].transform(lambda s: pd.qcut(s, 5, labels=False))
        rows = []
        for t in range(5):
            v = fit(g[g["band"] == t], Spec(inst=full_inst[m]))
            lo, hi = g.loc[g["band"] == t, "load"].quantile([0.0, 1.0])
            print(f"  {NAMES[m]} load {lo:5.1f}-{hi:5.1f} GW: wind {fmt(v, 'wind')}  solar {fmt(v, 'solar')}")
            rows.append({"band": t, "lo": float(lo), "hi": float(hi), "iv": v.get("wind"), "solar": v.get("solar")})
        res["load_bands"][m] = rows

    # 9. ERCOT hubs
    print("\n9. ERCOT: the same 2SLS at the West and Houston hubs")
    for hub in ("price_west", "price_houston"):
        v = fit(main_sample["tx"], Spec(y=hub, inst=full_inst["tx"]))
        print(f"  {hub}: wind {fmt(v, 'wind')}  solar {fmt(v, 'solar')}")
        res["checks"][f"tx_{hub}"] = v.get("wind")

    (RESULTS / "results.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
