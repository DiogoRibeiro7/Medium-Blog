"""Every number in the article, printed in the order the article uses them.

    python fetch.py                          # download, verify, reduce (once)
    python solar_numbers.py > output.txt     # also writes results/results.json for figures.py

Years are calendar years. Fits use the yearly adopters from 2000 to 2025, the last complete year in both registers
(the Marktstammdatenregister export runs to September 2026, Tracking the Sun to December 2025). Year k of a fit is
calendar year 2000 + k.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import data
import diffusion as dif

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
Y0, Y1 = data.FIRST_YEAR, data.LAST_YEAR
YEARS = list(range(Y0, Y1 + 1))
CURVES = ("bass", "logistic", "gompertz")
FIRST_CUTOFF = 10  # forecasts start after ten years of data (2000-2009)
HORIZON = 3
REGION_CUTOFF = 2021  # region forecasts use 2000-2021 and are scored on 2022-2025
TWO_WAVE_TAUS = range(8, 23)  # second launch between 2008 and 2022
T0 = time.perf_counter()


def n(x: float) -> str:
    return f"{x:,.0f}"


def sig(x: float) -> str:
    """A fitted quantity, to three significant digits: the optimiser does not pin down more on every machine."""
    return f"{float(f'{x:.3g}'):,.0f}" if abs(x) >= 1000 else f"{x:.3g}"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def g(x: float, d: int = 3) -> str:
    return f"{x:.{d}g}"


def line(*parts: object) -> None:
    print(" ".join(str(p) for p in parts))


def head(title: str) -> None:
    print(f"{time.perf_counter() - T0:7.1f}s {title}", file=sys.stderr, flush=True)
    print()
    print(f"== {title} ==")


def describe_fit(name: str, f: dif.Fit, seen: float) -> dict:
    p = f.params
    peak = dif.peak_year(f)
    if f.at_cap:
        m_txt = "at the cap (not bounded by the data)"
    elif f.at_floor:
        m_txt = f"{n(seen)}, on its floor (the adopters already seen)"
    else:
        m_txt = f"{sig(p['m'])} (se {sig(f.m_se)})"
    c = dif.CURVES[f.curve]
    edge = [
        k
        for k, lo, hi in zip(c.names[1:], c.lower[1:], c.upper[1:], strict=True)
        if p[k] <= lo * 1.001 + 1e-12 or p[k] >= hi * 0.999
    ]
    rest = ", ".join(f"{k} {g(v)}" for k, v in p.items() if k != "m")
    if edge:
        rest += f" ({', '.join(edge)} on a bound)"
    peak_txt = f"peak in {Y0 + peak:.1f}" if peak is not None else "no interior peak"
    line(f"{name} {f.curve}: m {m_txt}, m / adopters seen {p['m'] / seen:.3g}, {rest}, {peak_txt}, RMSE {sig(f.rmse)} a year")
    return {
        "curve": f.curve,
        "params": p,
        "m_se": f.m_se,
        "at_cap": f.at_cap,
        "at_floor": f.at_floor,
        "rmse": f.rmse,
        "fitted": f.increments(len(YEARS)).tolist(),
        "peak": None if peak is None else Y0 + peak,
    }


def plain(o: object) -> object:
    """JSON for numpy and pandas scalars."""
    if o is pd.NA:
        return None
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def ape(df: pd.DataFrame) -> pd.Series:
    return (df["pred"] - df["actual"]).abs() / df["actual"]


def forecast_scores(name: str, forecasts: list) -> dict:
    fc = pd.DataFrame(forecasts)
    fc["ape"] = ape(fc)
    naive = fc[fc.model == "naive"].set_index(["cutoff", "h"])["ape"]
    out = {}
    for h in range(1, HORIZON + 1):
        parts = []
        for model in ("naive", *CURVES):
            s = fc[(fc.model == model) & (fc.h == h)].set_index(["cutoff", "h"])["ape"]
            beat = "" if model == "naive" else f", beats naive in {int((s < naive.loc[s.index]).sum())} of {len(s)}"
            parts.append(f"{model} median APE {pct(s.median(), 0)}{beat}")
            out.setdefault(model, {})[h] = float(s.median())
        line(f"{name} h={h} ({len(s)} cut-offs, last year seen {Y0 + FIRST_CUTOFF - 1} to {Y1 - h}):", "; ".join(parts))
    return out


def region_study(name: str, units: pd.DataFrame, region: str, min_total: int) -> dict:
    """Bass by region, and region forecasts for 2022-2025 made with data to 2021."""
    tab = units.groupby([region, "year"], observed=True).size().unstack(fill_value=0)
    tab = tab.reindex(columns=YEARS, fill_value=0)
    tab = tab[tab.sum(axis=1) >= min_total]
    fits = []
    for r, row in tab.iterrows():
        f = dif.fit("bass", row.to_numpy(float), quick=True)
        peak = dif.peak_year(f)
        fits.append(
            {
                "region": r,
                "total": float(row.sum()),
                "at_cap": f.at_cap,
                "at_floor": f.at_floor,
                "p": f.params["p"],
                "q": f.params["q"],
                "p_floor": f.params["p"] <= 1.001e-7,
                "m_ratio": f.params["m"] / row.sum(),
                "peak": None if peak is None else Y0 + peak,
            }
        )
    fr = pd.DataFrame(fits)
    ok = fr[~fr.at_cap & ~fr.at_floor]
    line(
        f"{name}: {len(fr)} regions with at least {n(min_total)} units 2000-2025; m at the cap in {int(fr.at_cap.sum())},"
        f" on its floor in {int(fr.at_floor.sum())}, inside in {len(ok)},"
        f" of which p on its floor (1e-7) in {int(ok.p_floor.sum())}"
    )
    if len(ok) >= 4:
        q25, q50, q75 = ok.q.quantile([0.25, 0.5, 0.75])
        p25, p50, p75 = ok.p.quantile([0.25, 0.5, 0.75])
        line(
            f"{name} (m inside its bounds): q median {g(q50)} (quartiles {g(q25)} to {g(q75)}), p median {g(p50)}"
            f" ({g(p25)} to {g(p75)}), m / units seen median {ok.m_ratio.median():.2f}"
        )
        pk = ok.peak.dropna()
        line(
            f"{name} (m inside its bounds): Bass peak year median {pk.median():.1f}, {int((pk < 2015).sum())} before 2015,"
            f" {int((pk >= 2020).sum())} in 2020 or later"
        )

    cut = REGION_CUTOFF - Y0 + 1
    hz = Y1 - REGION_CUTOFF
    actual = tab.iloc[:, cut:].to_numpy(float)
    nat = dif.fit("bass", tab.sum().to_numpy(float)[:cut])
    share = tab.iloc[:, cut - 3 : cut].sum(axis=1) / tab.iloc[:, cut - 3 : cut].to_numpy().sum()
    preds = {
        "bottom-up Bass": np.vstack(
            [dif.fit("bass", row.to_numpy(float)[:cut], quick=True).increments(hz, start=cut) for _, row in tab.iterrows()]
        ),
        "top-down Bass": np.outer(share.to_numpy(), nat.increments(hz, start=cut)),
        "naive": np.repeat(tab.iloc[:, cut - 1].to_numpy(float)[:, None], hz, axis=1),
    }
    scores = {}
    for model, pr in preds.items():
        wape = np.abs(pr - actual).sum(axis=0) / actual.sum(axis=0)
        total = pr.sum(axis=0) / actual.sum(axis=0) - 1
        scores[model] = {"wape": wape.tolist(), "total_error": total.tolist()}
        line(
            f"{name} forecasts from data to {REGION_CUTOFF}, {model}: WAPE "
            + ", ".join(f"{REGION_CUTOFF + k + 1} {pct(w, 0)}" for k, w in enumerate(wape))
            + "; total vs actual "
            + ", ".join(f"{REGION_CUTOFF + k + 1} {t:+.0%}" for k, t in enumerate(total))
        )
    return {"fits": fr.to_dict("records"), "scores": scores}


def main() -> int:
    RES.mkdir(exist_ok=True)
    out: dict = {"years": YEARS}
    m = data.load_mastr()
    tts = data.load_tts()
    res = data.residential_tts(tts)
    eia = data.load_eia()

    head("1. The German register")
    line(f"MaStR solar units in the export of 1 October 2026: {n(len(m))}")
    status = m.status.value_counts()
    line(
        "status:",
        ", ".join(f"{k} {n(v)}" for k, v in status.items()),
        "(35 operating, 31 planned, 37 temporarily, 38 permanently closed)",
    )
    kinds = m.kind.value_counts()
    line("kind:", ", ".join(f"{k} {n(v)}" for k, v in kinds.items()), "(853 building, 2961 plug-in, 852 ground, 2484 other)")
    home = m[(m.kind == data.HOUSEHOLD_KIND) & (m.use == data.HOUSEHOLD_USE)]
    plug = m[m.kind == data.PLUGIN_KIND]
    line(
        f"household rooftop units (building, household use): {n(len(home))},"
        f" {pct(len(home) / (m.kind == '853').sum())} of building units,"
        f" median {home.kw.median():.2f} kW, 90th percentile {home.kw.quantile(0.9):.2f} kW,"
        f" {pct((home.kw > 30).mean(), 2)} above 30 kW"
    )
    line(
        f"plug-in units: {n(len(plug))}, median {plug.kw.median():.2f} kW;"
        f" plug-in units without a building use: {n((plug.use == '').sum())}"
    )
    line(f"units with a commissioning month: {n(m.cm.notna().sum())}; without (all planned): {n(m.cm.isna().sum())}")
    line(
        f"household rooftop units commissioned before 2000: {n((home.year < Y0).sum())};"
        f" in January-September 2026: {n((home.year == 2026).sum())}"
    )

    head("2. The American sample and its coverage")
    line(
        f"Tracking the Sun systems: {n(len(tts))}; residential segments: {n(tts.segment.isin(data.RESIDENTIAL).sum())};"
        f" flagged as expansions: {n((tts.segment.isin(data.RESIDENTIAL) & tts.expansion.fillna(False).astype(bool)).sum())};"
        f" residential systems counted: {n(len(res))}"
    )
    states = res.state.astype(str).value_counts()
    line(f"states with residential systems: {len(states)}; California {n(states['CA'])} ({pct(states['CA'] / len(res))})")
    line(f"first and last installation year: {int(res.year.min())}, {int(res.year.max())}")
    known = res.tpo.notna()
    line(f"third-party owned among residential systems with ownership known ({n(known.sum())}): {pct(res.tpo[known].mean())}")
    us_eia = eia.groupby("year").eia.sum()
    line("EIA-861 residential photovoltaic net-metering count, all states:", ", ".join(f"{y} {n(v)}" for y, v in us_eia.items()))
    line(
        "Tracking the Sun residential systems to 2025 over the EIA-861 count of 2025:"
        f" {len(res[res.year <= Y1]) / us_eia[Y1]:.2f}"
    )
    cov = data.coverage(res, eia)
    stable = data.stable_states(cov)
    w = cov.pivot(index="state", columns="year", values="ratio")
    lo, hi = data.COVERAGE_BAND
    line(f"states within {lo}-{hi} of the EIA count in every year 2013-2025: {', '.join(stable)}")
    for s in stable:
        line(
            f"  {s}: ratio from {w.loc[s, list(data.COVERAGE_YEARS)].min():.2f}"
            f" to {w.loc[s, list(data.COVERAGE_YEARS)].max():.2f},"
            f" EIA count 2025 {n(cov[(cov.state == s) & (cov.year == Y1)].eia.iloc[0])}"
        )
    in_tts = sorted(set(states.index))
    for s in in_tts:
        if s in stable or s not in w.index:
            continue
        line(f"  outside the band: {s} ratio 2013 {w.loc[s, 2013]:.2f}, 2019 {w.loc[s, 2019]:.2f}, 2025 {w.loc[s, 2025]:.2f}")
    share_stable = cov[(cov.year == Y1) & cov.state.isin(stable)].eia.sum() / us_eia[Y1]
    line(f"the stable states hold {pct(share_stable)} of the EIA-861 count of 2025")
    out["coverage"] = cov.to_dict("records")
    out["stable_states"] = stable

    head("3. Yearly adopters, 2000-2025")
    us_units = res[res.state.isin(stable)]
    ca_units = res[res.state == "CA"]
    series = {
        "de": data.yearly(home.year),
        "us": data.yearly(us_units.year),
        "ca": data.yearly(ca_units.year),
        "de_plug": data.yearly(plug.year, 2019, Y1),
    }
    labels = {
        "de": "Germany household rooftop",
        "us": "US stable states residential",
        "ca": "California residential",
        "de_plug": "Germany plug-in",
    }
    for k, s in series.items():
        line(f"{labels[k]}:", ", ".join(f"{y} {n(v)}" for y, v in s.items()))
        top = s.idxmax()
        line(f"  peak {top} ({n(s.max())}), total {n(s.sum())}, 2025 / peak {s.iloc[-1] / s.max():.2f}")
    de = series["de"]
    trough = de.loc[2012:2019].idxmin()
    line(
        f"Germany first wave: peak {de.loc[:2015].idxmax()} ({n(de.loc[:2015].max())}), trough {trough} ({n(de[trough])}),"
        f" trough / first peak {de[trough] / de.loc[:2015].max():.2f}"
    )
    ca = series["ca"]
    line(
        f"California: 2016 {n(ca[2016])}, 2017 {n(ca[2017])} ({ca[2017] / ca[2016] - 1:+.0%}), 2023 {n(ca[2023])},"
        f" 2024 {n(ca[2024])} ({ca[2024] / ca[2023] - 1:+.0%})"
    )
    out["series"] = {k: v.tolist() for k, v in series.items()}
    out["de_2026_partial"] = int((home.year == 2026).sum())
    out["de_plug_2026_partial"] = int((plug.year == 2026).sum())

    head("4. One curve for the whole period")
    out["fits"] = {}
    for k in ("de", "us"):
        y = series[k].to_numpy(float)
        out["fits"][k] = {}
        for curve in CURVES:
            out["fits"][k][curve] = describe_fit(labels[k], dif.fit(curve, y), y.sum())
        best = min(((dif.fit_two_waves(y, t), t) for t in TWO_WAVE_TAUS), key=lambda ft: ft[0].sse)
        f2, tau = best
        p = f2.params
        single = dif.fit("bass", y)
        line(
            f"{labels[k]} two Bass waves: second launch {Y0 + tau}, m1 {sig(p['m1'])} (p1 {g(p['p1'])}, q1 {g(p['q1'])}),"
            f" m2 {sig(p['m2'])} (p2 {g(p['p2'])}, q2 {g(p['q2'])}), RMSE {sig(f2.rmse)} a year,"
            f" {f2.sse / single.sse:.2f} of the one-wave Bass sum of squares;"
            f" BIC one wave {dif.bic(single, 3):.1f}, two waves {dif.bic(f2, 7):.1f} (launch year counted as a parameter)"
        )
        line(
            f"{labels[k]} two waves, second launch year by sum of squares:",
            ", ".join(f"{Y0 + t} {dif.fit_two_waves(y, t).sse / single.sse:.2f}" for t in (tau - 2, tau - 1, tau + 1, tau + 2)),
        )
        out["fits"][k]["two_waves"] = {"tau": Y0 + tau, "params": p, "fitted": f2.extra["fitted"], "rmse": f2.rmse}

    head("5. The ceiling as the data arrive")
    out["rolling"] = {}
    out["forecasts"] = {}
    for k in ("de", "us"):
        y = series[k].to_numpy(float)
        fits, fc = dif.rolling(y, 6, HORIZON)
        fr = pd.DataFrame(fits)
        b = fr[fr.curve == "bass"].copy()
        b["last"] = Y0 + b.cutoff - 1
        b["ratio"] = b.m / b.seen
        total = float(y.sum())
        for _, r in b.iterrows():
            if r.at_cap:
                txt = "at the cap"
            elif r.at_floor:
                txt = f"{n(r.seen)}, on its floor, {r.seen / total:.2f} x installed by 2025"
            else:
                txt = f"{sig(r.m)} ({r.ratio:.3g} x seen, {r.m / total:.3g} x installed by 2025)"
            pf = " (on its floor)" if r.p <= 1.001e-7 else ""
            line(f"{labels[k]} Bass with data to {int(r['last'])}: seen {n(r.seen)}, m {txt}, p {g(r.p)}{pf}, q {g(r.q)}")
        inner = b[~b.at_cap & ~b.at_floor]
        below = b[~b.at_cap & (b.m < total)]
        line(
            f"{labels[k]}: of {len(b)} cut-offs (data to 2005 ... 2025), m at the cap {int(b.at_cap.sum())}, on its floor"
            f" {int(b.at_floor.sum())}, inside {len(inner)}; ceilings below the {n(total)} units installed by 2025:"
            f" {len(below[below['last'] < Y1])} of the {int((~b.at_cap & (b['last'] < Y1)).sum())} bounded ones before 2025"
        )
        out.setdefault("installed_2025", {})[k] = total
        out["rolling"][k] = fr.to_dict("records")
        fc = [r for r in fc if r["cutoff"] >= FIRST_CUTOFF]
        out["forecasts"][k] = forecast_scores(labels[k], fc)

    head("6. Price in the generalised Bass model (California)")
    host = ca_units[(ca_units.tpo == False) & (ca_units.kw > 0) & (ca_units.price > 0)]  # noqa: E712
    ppw = host.price / (host.kw * 1000)
    host = host.assign(ppw=ppw)[(ppw >= 1) & (ppw <= 25)]
    price = host.groupby("year").ppw.median().reindex(YEARS)
    count = host.groupby("year").size().reindex(YEARS, fill_value=0)
    line(f"host-owned California systems with a price between 1 and 25 dollars a watt: {n(len(host))}")
    line("median price, nominal dollars per watt DC:", ", ".join(f"{y} {v:.2f}" for y, v in price.items()))
    line("systems behind each median:", ", ".join(f"{y} {n(v)}" for y, v in count.items()))
    yca = ca.to_numpy(float)
    bass_ca = dif.fit("bass", yca)
    gbm = dif.fit_gbm(yca, price.to_numpy(float))
    gp = gbm.params
    line(
        f"California Bass: m {sig(bass_ca.params['m'])}, p {g(bass_ca.params['p'])}, q {g(bass_ca.params['q'])},"
        f" RMSE {sig(bass_ca.rmse)}"
    )
    line(
        f"California generalised Bass: m {sig(gp['m'])}, p {g(gp['p'])}, q {g(gp['q'])}, beta {gp['beta']:.2f},"
        f" RMSE {sig(gbm.rmse)}, {gbm.sse / bass_ca.sse:.2f} of the Bass sum of squares"
    )
    line(
        f"price change 2000-2025: {price[Y1] / price[Y0] - 1:+.0%}; 2016-2017: {price[2017] / price[2016] - 1:+.0%};"
        f" 2023-2024: {price[2024] / price[2023] - 1:+.0%}"
    )
    out["gbm_ca"] = {
        "price": price.tolist(),
        "bass": bass_ca.increments(len(YEARS)).tolist(),
        "gbm": gbm.extra["fitted"],
        "beta": gp["beta"],
    }

    head("7. A second product: plug-in units")
    yp = series["de_plug"].to_numpy(float)
    fits, _ = dif.rolling(yp, 4, 0, curves=("bass",))
    for r in fits:
        txt = (
            "at the cap"
            if r["at_cap"]
            else f"{sig(r['m'])} ({r['m'] / r['seen']:.3g} x seen{', on its floor' if r['at_floor'] else ''})"
        )
        line(f"plug-in Bass with data 2019-{2019 + r['cutoff'] - 1}: seen {n(r['seen'])}, m {txt}, p {g(r['p'])}, q {g(r['q'])}")
    out["plug_rolling"] = fits

    head("8. Regions")
    home_k = home.dropna(subset=["kreis"])
    ca_z = ca_units.assign(zip3=(ca_units.zip // 100).astype("Int64")).dropna(subset=["zip3"])
    out["regions"] = {
        "de": region_study("German Kreise", home_k, "kreis", 1000),
        "ca": region_study("California 3-digit zip areas", ca_z, "zip3", 1000),
    }
    line(
        f"German Kreise with household rooftop units: {home_k.kreis.nunique()}; Californian 3-digit zip areas with systems:"
        f" {ca_z.zip3.nunique()}; Californian systems without a usable zip code: {n(ca_units.zip.isna().sum())}"
    )

    head("9. Late registration in the German register")
    out["lag"] = {}
    last_month = 2026 * 12 + 8  # September 2026, the last full month of the export
    line(
        "only registered units are in the register: the shares below are among units registered by 1 October 2026,"
        " and a cohort's curve stops at the longest lag every unit of it could have had"
    )
    for name, units in (("household rooftop", home), ("plug-in", plug)):
        u = units[units.year.between(2020, Y1 - 1) & units.rm.notna()]
        lag = (u.rm - u.cm).astype(float)
        line(
            f"{name} units commissioned 2020-2024: {n(len(u))};"
            f" registered before the commissioning month {pct((lag < 0).mean())};"
            f" in it or earlier {pct((lag <= 0).mean())}; within 1 month {pct((lag <= 1).mean())};"
            f" within 3 {pct((lag <= 3).mean())};"
            f" within 12 {pct((lag <= 12).mean())}; median lag {lag.median():.0f} months"
        )
        by = {}
        for yr in range(2020, Y1 + 1):
            uy = units[(units.year == yr) & units.rm.notna()]
            lg = (uy.rm - uy.cm).astype(float)
            full = min(24, last_month - (yr * 12 + 11))
            by[yr] = [float((lg <= k).mean()) for k in range(0, full + 1)]
        out["lag"][name] = {str(k): v for k, v in by.items()}
        for yr in (2023, 2024, 2025):
            uy = units[units.year == yr]
            cutoff = (yr + 1) * 12 + 0  # registered by the end of January of the following year
            known = int((uy.rm <= cutoff).sum())
            line(
                f"{name} {yr}: {n(known)} registered by the end of January {yr + 1}, {n(len(uy))} by September 2026"
                f" ({len(uy) / known - 1:+.1%})"
            )

    head("10. A complement inside the diffusion")
    st = home[home.year.between(2013, Y1)].groupby("year").storage.mean()
    line(
        "German household rooftop units with a storage unit at the same place, by year:",
        ", ".join(f"{y} {pct(v, 0)}" for y, v in st.items()),
    )
    cb = ca_units[ca_units.year.between(2013, Y1)].assign(b=lambda d: d.battery_kw.fillna(0) > 0).groupby("year").b.mean()
    line("Californian residential systems with a battery, by year:", ", ".join(f"{y} {pct(v, 0)}" for y, v in cb.items()))
    fi = home[home.year.between(2005, Y1) & (home.feed_in != "")].groupby("year").feed_in.apply(lambda s: (s == "689").mean())
    line(
        "German household rooftop units with partial feed-in (self-consumption), by year:",
        ", ".join(f"{y} {pct(v, 0)}" for y, v in fi.items()),
    )
    out["storage_de"] = {int(k): float(v) for k, v in st.items()}
    out["battery_ca"] = {int(k): float(v) for k, v in cb.items()}

    (RES / "results.json").write_text(json.dumps(out, default=plain) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
