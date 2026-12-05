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
TEMP_BIN = 2.0  # degrees C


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
        b = np.floor(d["temp"].to_numpy() / TEMP_BIN).astype(int)
        levels = np.unique(b)
        for y in years:
            m = yr == y
            for lv in levels[1:]:
                col = ((b == lv) & m).astype(float)
                if col.sum() > 0:
                    cols.append(col)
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
    k_abs = sum(len(np.unique(g)) for g in groups) - 2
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
    print("\n7. Realised wind minus the wind the weather predicts (first-stage residual), by day-ahead price band")
    res["shortfall"] = {}
    for m, d in main_sample.items():
        g = d.dropna(subset=["price", "wind", "wind_idx", "solar_idx"]).copy()
        X = np.column_stack(
            [g["wind_idx"] * (g["year"] == y) for y in sorted(g["year"].unique())]
            + [pd.get_dummies(g["year"]).to_numpy(float)]
        )
        coef, *_ = np.linalg.lstsq(X, g["wind"].to_numpy(), rcond=None)
        g["resid"] = g["wind"].to_numpy() - X @ coef
        bands = [-np.inf, -10, 0, 10, 20, 40, 80, np.inf]
        g["band"] = pd.cut(g["price"], bands, right=False)
        tab = g.groupby("band", observed=True)["resid"].agg(["mean", "count"])
        print(f"  {NAMES[m]}:")
        rows = []
        for b, r in tab.iterrows():
            print(f"    price in {b}: {r['count']:6.0f} hours, mean shortfall {r['mean']:+.2f} GW")
            rows.append({"band": str(b), "hours": int(r["count"]), "resid": float(r["mean"])})
        res["shortfall"][m] = rows

    # 8. Where in the load distribution
    print("\n8. 2SLS wind effect by load tercile within year, 2023 to 2025")
    res["load_bands"] = {}
    for m, d in main_sample.items():
        g = d[d["year"] >= 2023].copy()
        g["tercile"] = g.groupby("year")["load"].transform(lambda s: pd.qcut(s, 3, labels=False))
        rows = []
        for t in range(3):
            v = fit(g[g["tercile"] == t], Spec(inst=full_inst[m]))
            lo, hi = g.loc[g["tercile"] == t, "load"].quantile([0.0, 1.0])
            print(f"  {NAMES[m]} load {lo:5.1f}-{hi:5.1f} GW: wind {fmt(v, 'wind')}  solar {fmt(v, 'solar')}")
            rows.append({"tercile": t, "lo": float(lo), "hi": float(hi), "iv": v.get("wind"), "solar": v.get("solar")})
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
