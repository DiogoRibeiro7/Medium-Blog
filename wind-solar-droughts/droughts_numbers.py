"""Every number in the article, printed in order; tables and series for the figures go to results/.

    python droughts_numbers.py > output.txt

Reads the daily tables that ``fetch.py build`` writes to ``derived/``: hourly capacity factors averaged
to days for 28 European countries (University of Reading, 2017 fleet) and 13 US regions (PNNL, 2020 fleet).
The comparison uses the 40 calendar years both cover, 1980 to 2019.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import droughts_core as dc
from regions import EU_CENTRES, US_NAMES, eu_code

HERE = Path(__file__).resolve().parent
DERIVED = HERE / "derived"
RESULTS = HERE / "results"
START, END = "1980-01-01", "2019-12-31"
THETA = 0.5  # a drought day: output below half of the region's own long-run mean
THETAS = (0.3, 0.4, 0.5, 0.6)
Q = 0.1
SEED = 20261205
MIN_GW = 0.25  # US regions need at least this much of each technology


def ratio(a: float, b: float) -> str:
    return f"{a / b:.2f}" if b > 0 else "n/a"


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def load() -> dict[str, dict]:
    eu = pd.read_csv(DERIVED / "eu_daily.csv.gz", parse_dates=["date"])
    eu["code"] = eu["region"].map(eu_code)
    unmapped = sorted(eu.loc[eu.code.isna(), "region"].unique())
    eu = eu.dropna(subset=["code"])
    us = pd.read_csv(DERIVED / "us_daily.csv.gz", parse_dates=["date"])
    us_meta = pd.read_csv(DERIVED / "us_regions.csv")
    out = {}
    for name, df, key in (("Europe", eu, "code"), ("US", us, "region")):
        df = df[(df.date >= START) & (df.date <= END)]
        w = df.pivot(index="date", columns=key, values="wind_cf").sort_index()
        s = df.pivot(index="date", columns=key, values="solar_cf").sort_index()
        out[name] = {"wind": w, "solar": s}
    out["Europe"]["unmapped"] = unmapped
    us_all = out["US"]
    out["US48_fleet"] = {"wind": us_all["wind"].pop("US48"), "solar": us_all["solar"].pop("US48")}
    # A region enters the comparison only if it has at least MIN_GW of both wind and solar in the 2020 fleet
    cap = us_meta.pivot(index="region", columns="tech", values="capacity_mw").fillna(0) / 1e3
    keep = [r for r in us_all["wind"].columns if r in cap.index and cap.loc[r].min() >= MIN_GW]
    out["US"]["dropped"] = sorted(set(us_all["solar"].columns) - set(keep))
    us_all["wind"], us_all["solar"] = us_all["wind"][keep], us_all["solar"][keep]
    # Codes overlap between the two lists (SE is Sweden and the US Southeast), so centres are kept per continent
    out["Europe"]["centres"] = {c: EU_CENTRES[c][1:] for c in out["Europe"]["wind"].columns}
    out["US"]["centres"] = {
        r: (float(np.average(g.lat, weights=g.capacity_mw)), float(np.average(g.lon, weights=g.capacity_mw)))
        for r, g in us_meta.groupby("region")
        if r != "US48"
    }
    out["us_meta"] = us_meta
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    RESULTS.mkdir(exist_ok=True)
    d = load()
    res: dict = {}

    print("WIND AND SOLAR DROUGHTS, EUROPE AND THE CONTIGUOUS US, 1980-2019")
    print()
    print("1. DATA")
    for cont in ("Europe", "US"):
        w, s = d[cont]["wind"], d[cont]["solar"]
        n_missing = int(w.isna().sum().sum() + s.isna().sum().sum())
        print(
            f"{cont}: {w.shape[1]} regions, {w.shape[0]} days ({w.index.min().date()} to {w.index.max().date()}),"
            f" missing region-days {n_missing}"
        )
    print(f"Europe labels not mapped to a country: {d['Europe']['unmapped']}")
    print(f"US regions left out (under {MIN_GW} GW of wind or of solar): {d['US']['dropped']}")
    meta = d["us_meta"]
    cap = meta.groupby("tech").capacity_mw.sum()
    print(f"US fleet (EIA-860 2020): wind {cap['wind'] / 1e3:.1f} GW, solar {cap['solar'] / 1e3:.1f} GW")
    tab = meta.pivot(index="region", columns="tech", values="capacity_mw").fillna(0)
    print("US regions, capacity in GW (wind, solar):")
    for r, row in tab.iterrows():
        print(f"  {r:5s} {US_NAMES.get(r, r):14s} {row.get('wind', 0) / 1e3:6.1f} {row.get('solar', 0) / 1e3:6.1f}")
    print()

    # The PNNL files hold 8,760 hours a year, so in leap years the last one or two US days are incomplete;
    # they are filled by linear interpolation in time so that runs are not broken.
    for cont in ("Europe", "US", "US48_fleet"):
        for tech in ("wind", "solar"):
            x = d[cont][tech]
            n = int(x.isna().sum().sum())
            if n:
                d[cont][tech] = x.interpolate(limit=3, limit_direction="both")
                print(f"{cont} {tech}: {n} region-days filled by interpolation (leap-year ends)")

    print("2. MEANS AND THE SEASONAL CYCLE")
    res["means"] = {}
    for cont in ("Europe", "US"):
        w, s = d[cont]["wind"], d[cont]["solar"]
        e = (w + s) / 2
        pool_w, pool_s = w.mean(axis=1), s.mean(axis=1)
        pool_e = (pool_w + pool_s) / 2
        mw, ms = w.mean(), s.mean()

        def nm(code: str, cont: str = cont) -> str:
            return EU_CENTRES[code][0] if cont == "Europe" else US_NAMES[code]

        print(
            f"{cont}: mean wind CF median region {mw.median():.3f} (range {mw.min():.3f} {nm(mw.idxmin())}-"
            f"{mw.max():.3f} {nm(mw.idxmax())}), solar {ms.median():.3f} ({ms.min():.3f} {nm(ms.idxmin())}-"
            f"{ms.max():.3f} {nm(ms.idxmax())})"
        )
        month = e.index.month
        mon_w = pool_w.groupby(month).mean()
        mon_s = pool_s.groupby(month).mean()
        mon_e = pool_e.groupby(month).mean()
        print(
            f"  pooled (equal capacity per region): wind {pool_w.mean():.3f}, solar {pool_s.mean():.3f};"
            f" wind peak month {mon_w.idxmax()} ({mon_w.max():.3f}) low {mon_w.idxmin()} ({mon_w.min():.3f});"
            f" solar peak {mon_s.idxmax()} ({mon_s.max():.3f}) low {mon_s.idxmin()} ({mon_s.min():.3f})"
        )
        print(
            f"  pooled combined output by month: max {mon_e.idxmax()} ({mon_e.max():.3f}), min {mon_e.idxmin()}"
            f" ({mon_e.min():.3f}), ratio max/min {mon_e.max() / mon_e.min():.2f}"
        )
        # drought days by month, region-level
        dd = e.lt(THETA * e.mean())
        share_by_month = dd.groupby(month).mean()  # month x region
        res["means"][cont] = {
            "month_drought_median": share_by_month.median(axis=1).round(4).tolist(),
            "month_drought_q10": share_by_month.quantile(0.1, axis=1).round(4).tolist(),
            "month_drought_q90": share_by_month.quantile(0.9, axis=1).round(4).tolist(),
            "month_wind": mon_w.round(4).tolist(),
            "month_solar": mon_s.round(4).tolist(),
        }
        tot = dd.mean()
        winter = dd[np.isin(month, [11, 12, 1, 2])].sum() / dd.sum()
        print(
            f"  drought days (theta {THETA}): median region {pct(tot.median())} of days"
            f" (range {pct(tot.min())}-{pct(tot.max())}); share falling in Nov-Feb, median region"
            f" {pct(winter.median())}"
        )
        sm = share_by_month.median(axis=1)
        print("  median region's drought-day share by month: " + " ".join(f"{m}:{pct(v, 0)}" for m, v in sm.items()))
    print()

    print("3. DEPENDENCE BETWEEN WIND AND SOLAR IN THE SAME REGION")
    res["copula"] = {}
    for cont in ("Europe", "US"):
        w, s = d[cont]["wind"], d[cont]["solar"]
        month = w.index.month.to_numpy()
        rows = []
        for r in w.columns:
            x, y = w[r].to_numpy(), s[r].to_numpy()
            raw_rho = float(pd.Series(x).corr(pd.Series(y), method="spearman"))
            u, v = dc.monthly_pseudo_obs(x, month), dc.monthly_pseudo_obs(y, month)
            within_rho = float(pd.Series(u).corr(pd.Series(v), method="spearman"))
            p_emp = dc.joint_low_prob(u, v, Q)
            rho_n = dc.normal_scores_corr(u, v)
            p_gauss = dc.gaussian_joint_low(rho_n, Q)
            lo, hi = dc.block_bootstrap_ci(lambda a, b: dc.joint_low_prob(a, b, Q) / Q**2, (u, v), 30, 300, rng)
            p05 = dc.joint_low_prob(u, v, 0.05)
            rows.append(
                {
                    "region": r,
                    "spearman_raw": raw_rho,
                    "spearman_within_month": within_rho,
                    "ratio_q10": p_emp / Q**2,
                    "ratio_q10_lo": lo,
                    "ratio_q10_hi": hi,
                    "ratio_gauss_q10": p_gauss / Q**2,
                    "ratio_q05": p05 / 0.05**2,
                    "ratio_gauss_q05": dc.gaussian_joint_low(rho_n, 0.05) / 0.05**2,
                }
            )
        t = pd.DataFrame(rows).set_index("region")
        t.round(4).to_csv(RESULTS / f"copula_{cont.lower()}.csv")
        res["copula"][cont] = t.round(4).reset_index().to_dict(orient="records")
        print(
            f"{cont}: Spearman wind-solar, raw daily: median {t.spearman_raw.median():+.2f}"
            f" (range {t.spearman_raw.min():+.2f} to {t.spearman_raw.max():+.2f}); within month: median"
            f" {t.spearman_within_month.median():+.2f} ({t.spearman_within_month.min():+.2f} to"
            f" {t.spearman_within_month.max():+.2f})"
        )
        print(
            f"  joint lowest-decile days relative to independence (q=0.10): median {t.ratio_q10.median():.2f}"
            f" (range {t.ratio_q10.min():.2f}-{t.ratio_q10.max():.2f}); regions with 90% interval above 1:"
            f" {int((t.ratio_q10_lo > 1).sum())} of {len(t)}, below 1: {int((t.ratio_q10_hi < 1).sum())}"
        )
        print(
            f"  Gaussian copula with the same normal-scores correlation: median {t.ratio_gauss_q10.median():.2f};"
            f" empirical/Gaussian median {(t.ratio_q10 / t.ratio_gauss_q10).median():.2f}"
        )
        print(
            f"  at q=0.05: empirical median {t.ratio_q05.median():.2f}, Gaussian median"
            f" {t.ratio_gauss_q05.median():.2f}"
        )
        top = t.spearman_raw.idxmax()
        print(
            f"  largest raw correlation: {EU_CENTRES[top][0] if cont == 'Europe' else US_NAMES[top]}"
            f" {t.loc[top, 'spearman_raw']:+.2f} raw, {t.loc[top, 'spearman_within_month']:+.2f} within month"
        )
        below10 = int((t.ratio_q10 < t.ratio_gauss_q10).sum())
        below05 = int((t.ratio_q05 < t.ratio_gauss_q05).sum())
        print(
            f"  regions where the observed ratio is below the Gaussian one: {below10} of {len(t)} at q=0.10,"
            f" {below05} at q=0.05"
        )
        for r in t.sort_values("ratio_q10").index[[0, 1, -2, -1]]:
            nm = EU_CENTRES[r][0] if cont == "Europe" else US_NAMES[r]
            print(
                f"  {nm}: ratio {t.loc[r, 'ratio_q10']:.2f} [{t.loc[r, 'ratio_q10_lo']:.2f},"
                f" {t.loc[r, 'ratio_q10_hi']:.2f}], Gaussian {t.loc[r, 'ratio_gauss_q10']:.2f}; at q=0.05"
                f" {t.loc[r, 'ratio_q05']:.2f} against Gaussian {t.loc[r, 'ratio_gauss_q05']:.2f};"
                f" within-month rho {t.loc[r, 'spearman_within_month']:+.2f}"
            )
    print()

    print("4. HOW LONG DROUGHTS LAST, AND WHETHER A ONE-DAY-MEMORY CHAIN KNOWS IT")
    res["runs"] = {}
    ks_test = [3, 5, 7, 10]
    ks = np.arange(1, 16)
    for cont in ("Europe", "US"):
        w, s = d[cont]["wind"], d[cont]["solar"]
        e = (w + s) / 2
        month = e.index.month.to_numpy()
        rows, all_lens, hom_lens, sea_lens = [], [], [], []
        for r in e.columns:
            flag = (e[r] < THETA * e[r].mean()).to_numpy()
            starts, lens = dc.runs(flag)
            all_lens.append(lens)
            hom = dc.long_run_test(flag, ks_test, 300, rng)
            sea = dc.long_run_test(flag, ks_test, 300, rng, month=month)
            for store, mon in ((hom_lens, None), (sea_lens, month)):
                p01, p11 = dc.transition_probs(flag, mon)
                for path in dc.simulate_chain(p01, p11, float(flag.mean()), 40, rng):
                    store.append(dc.runs(path)[1])
            i = int(np.argmax(lens)) if len(lens) else 0
            row = {
                "region": r,
                "days_per_year": float(flag.mean() * 365.25),
                "events_per_year": float(len(lens) / 40),
                "mean_len": float(lens.mean()) if len(lens) else 0.0,
                "max_len": int(lens.max()) if len(lens) else 0,
                "max_start": str(e.index[starts[i]].date()) if len(lens) else "",
                "p11": dc.fit_markov2(flag).p11,
            }
            for k in ks_test:
                row[f"obs{k}"] = hom[k]["observed"]
                row[f"hom{k}"] = hom[k]["chain_mean"]
                row[f"hom_p{k}"] = hom[k]["p_value"]
                row[f"sea{k}"] = sea[k]["chain_mean"]
                row[f"sea_p{k}"] = sea[k]["p_value"]
            rows.append(row)
        t = pd.DataFrame(rows).set_index("region")
        t.round(4).to_csv(RESULTS / f"runs_{cont.lower()}.csv")
        lens = np.concatenate(all_lens)
        hl, sl = np.concatenate(hom_lens), np.concatenate(sea_lens)
        surv = [float(np.mean(lens >= k)) for k in ks]
        res["runs"][cont] = {
            "table": t.round(4).reset_index().to_dict(orient="records"),
            "survival_k": ks.tolist(),
            "survival_obs": surv,
            "survival_hom": [float(np.mean(hl >= k)) for k in ks],
            "survival_sea": [float(np.mean(sl >= k)) for k in ks],
        }
        print(
            f"{cont}: drought days per year, median region {t.days_per_year.median():.1f}"
            f" (range {t.days_per_year.min():.1f}-{t.days_per_year.max():.1f}); spells per year median"
            f" {t.events_per_year.median():.1f}; mean spell length median {t.mean_len.median():.2f} days"
        )

        def label(code: str, cont: str = cont) -> str:
            return EU_CENTRES[code][0] if cont == "Europe" else US_NAMES[code]

        long10 = t[t.obs10 > 0].obs10.sort_values(ascending=False)
        print(
            f"  most drought days: {label(t.days_per_year.idxmax())}; spells of 10+ days by region: "
            + ", ".join(f"{label(r)} {int(v)}" for r, v in long10.items())
        )
        i = t.max_len.idxmax()
        nm = label(i)
        print(
            f"  longest single drought: median region {t.max_len.median():.0f} days, longest anywhere"
            f" {t.max_len.max()} days ({nm}, from {t.loc[i, 'max_start']})"
        )
        for k in ks_test:
            print(
                f"  spells of {k}+ days, all regions: observed {int(t[f'obs{k}'].sum())};"
                f" homogeneous chain {t[f'hom{k}'].sum():.0f} (ratio {ratio(t[f'obs{k}'].sum(), t[f'hom{k}'].sum())},"
                f" regions p<0.05 {int((t[f'hom_p{k}'] < 0.05).sum())} of {len(t)});"
                f" seasonal chain {t[f'sea{k}'].sum():.0f} (ratio {ratio(t[f'obs{k}'].sum(), t[f'sea{k}'].sum())},"
                f" regions p<0.05 {int((t[f'sea_p{k}'] < 0.05).sum())})"
            )
        print(
            "  share of drought spells lasting at least k days (all regions): "
            + " ".join(f"{k}:{pct(v)}" for k, v in zip(ks[:10], surv[:10], strict=True))
        )
        print(
            "  sensitivity, median region's drought days per year by threshold: "
            + " ".join(f"{th}:{((e < th * e.mean()).mean().median() * 365.25):.1f}" for th in THETAS)
        )
    print()

    print("5. GEOGRAPHY: SHARED DROUGHTS AND POOLING")
    res["space"] = {}
    for cont in ("Europe", "US"):
        w, s = d[cont]["wind"], d[cont]["solar"]
        e = (w + s) / 2
        month = e.index.month.to_numpy()
        U = {r: dc.monthly_pseudo_obs(e[r].to_numpy(), month) for r in e.columns}
        Uw = {r: dc.monthly_pseudo_obs(w[r].to_numpy(), month) for r in e.columns}
        regs = list(e.columns)
        pairs = []
        for i, a in enumerate(regs):
            for b in regs[i + 1 :]:
                (la, oa), (lb, ob) = d[cont]["centres"][a], d[cont]["centres"][b]
                dist = float(dc.haversine_km(la, oa, lb, ob))
                pairs.append(
                    {
                        "a": a,
                        "b": b,
                        "km": dist,
                        "lambda_e": dc.lower_tail_coef(U[a], U[b], Q),
                        "lambda_w": dc.lower_tail_coef(Uw[a], Uw[b], Q),
                        "both_drought": float(np.mean((e[a] < THETA * e[a].mean()) & (e[b] < THETA * e[b].mean()))),
                    }
                )
        pt = pd.DataFrame(pairs)
        pt.round(4).to_csv(RESULTS / f"pairs_{cont.lower()}.csv", index=False)
        a_e, L_e = dc.fit_exp_decay(pt.km.to_numpy(), pt.lambda_e.to_numpy(), floor=Q)
        a_w, L_w = dc.fit_exp_decay(pt.km.to_numpy(), pt.lambda_w.to_numpy(), floor=Q)
        _, L_nofloor = dc.fit_exp_decay(pt.km.to_numpy(), pt.lambda_e.to_numpy())
        near = pt[pt.km < 1000].lambda_e.mean()
        far = pt[pt.km > 2500].lambda_e.mean()
        print(
            f"{cont}: {len(pt)} pairs, distance {pt.km.min():.0f}-{pt.km.max():.0f} km; tail coefficient of"
            f" combined output at q=0.10 (0.10 = independence): under 1000 km {near:.2f}, over 2500 km {far:.2f}"
        )
        print(
            f"  exponential fit lambda = {Q} + a exp(-d/L): combined a={a_e:.2f} L={L_e:.0f} km; wind alone a={a_w:.2f}"
            f" L={L_w:.0f} km"
        )
        bins = [0, 500, 1000, 1500, 2500, 10000]
        binned = pt.groupby(pd.cut(pt.km, bins), observed=True).lambda_e.agg(["mean", "count"])
        print(
            "  tail coefficient by distance band (mean, pairs): "
            + "; ".join(f"{iv.left:.0f}-{iv.right:.0f} km {m:.2f} ({int(n)})" for iv, (m, n) in binned.iterrows())
        )
        print(
            f"  excess over independence halves every {L_e * np.log(2):.0f} km (combined), {L_w * np.log(2):.0f} km"
            f" (wind); nearest pair {pt.km.min():.0f} km, median pair {pt.km.median():.0f} km;"
            f" without the floor at independence the fit would give L={L_nofloor:.0f} km"
        )
        pool_sizes = list(range(1, len(regs) + 1))
        curve = dc.pooling_curve(e.to_numpy(), THETA, pool_sizes, 200, rng)
        full = e.mean(axis=1)
        full_flag = (full < THETA * full.mean()).to_numpy()
        _, fl = dc.runs(full_flag)
        print(
            "  drought days per year when k regions are pooled with equal capacity: "
            + " ".join(f"{k}:{curve[k] * 365.25:.1f}" for k in pool_sizes if k in (1, 2, 3, 5, 8, 13, 20, 28))
        )
        print(
            f"  whole continent pooled: {full_flag.mean() * 365.25:.1f} drought days per year,"
            f" {len(fl) / 40:.2f} events per year, longest {fl.max() if len(fl) else 0} days"
        )
        res["space"][cont] = {
            "pairs": pt.round(4).to_dict(orient="records"),
            "fit_e": [a_e, L_e],
            "fit_w": [a_w, L_w],
            "pooling": {str(k): v for k, v in curve.items()},
            "full_days_per_year": float(full_flag.mean() * 365.25),
        }
        d[cont]["pool"] = full
    fleet = (d["US48_fleet"]["wind"] + d["US48_fleet"]["solar"]) / 2
    ff = (fleet < THETA * fleet.mean()).to_numpy()
    print(f"US with the actual 2020 fleet weights (not equal per region): {ff.mean() * 365.25:.1f} drought days/year")
    print()

    print("6. THE WORST WEEK: EXTREME VALUES OF 7-DAY OUTPUT")
    res["extremes"] = {}
    for cont in ("Europe", "US"):
        pool = d[cont]["pool"]
        rel = pool / pool.mean()
        r7 = pd.Series(dc.rolling_mean(rel.to_numpy(), 7), index=rel.index)
        wy = np.where(r7.index.month >= 7, r7.index.year, r7.index.year - 1)
        mask = (wy >= 1980) & (wy <= 2018)  # complete July-June years
        years, mins = dc.annual_minima(r7.to_numpy()[mask], wy[mask])
        when = [r7[(wy == y)].idxmin().strftime("%Y-%m-%d") for y in years]
        params = dc.gev_min_fit(mins)
        rl = {T: dc.gev_min_return_level(params, T) for T in (2, 10, 20, 50)}
        ci = {T: dc.year_bootstrap_return_level(mins, T, 500, rng) for T in (10, 50)}
        worst = int(np.argmin(mins))
        months = pd.Series(pd.to_datetime(when)).dt.month.value_counts().sort_index()
        print(
            f"{cont} (whole continent, equal capacity): worst 7-day mean output each July-June year,"
            f" {len(mins)} years: median {np.median(mins):.2f} of the long-run mean, lowest {mins[worst]:.2f}"
            f" (week ending {when[worst]})"
        )
        print(f"  months of the yearly minimum: { ({int(k): int(v) for k, v in months.items()}) }")
        print(
            f"  GEV shape (scipy c) {params[0]:+.3f}; return levels: 2-yr {rl[2]:.3f}, 10-yr {rl[10]:.3f}"
            f" [90% {ci[10][0]:.3f}, {ci[10][1]:.3f}], 20-yr {rl[20]:.3f}, 50-yr {rl[50]:.3f}"
            f" [90% {ci[50][0]:.3f}, {ci[50][1]:.3f}]"
        )
        res["extremes"][cont] = {
            "years": years.tolist(),
            "minima": np.round(mins, 4).tolist(),
            "when": when,
            "gev": params,
            "return_levels": rl,
        }
    print()

    print("7. TREND OVER 1980-2019 (FIXED FLEETS, SO WEATHER ONLY)")
    for cont in ("Europe", "US"):
        pool = d[cont]["pool"]
        flag = pool < THETA * pool.mean()
        per_year = flag.groupby(flag.index.year).sum().to_numpy(dtype=float)
        if np.ptp(per_year) == 0:
            print(f"{cont}: whole-continent drought days per year constant at {per_year[0]:.0f}; no trend test")
            continue
        tau, p, slope = dc.mann_kendall_perm(per_year, 2000, rng)
        w, s = d[cont]["wind"], d[cont]["solar"]
        e = (w + s) / 2
        reg_counts = e.lt(THETA * e.mean()).groupby(e.index.year).sum()
        taus = [
            dc.mann_kendall_perm(reg_counts[c].to_numpy(dtype=float), 200, rng)
            for c in reg_counts.columns
            if np.ptp(reg_counts[c].to_numpy()) > 0
        ]
        n_sig = sum(1 for t_, p_, _ in taus if p_ < 0.05)
        n_up = sum(1 for t_, _, _ in taus if t_ > 0)
        print(
            f"{cont}: whole-continent drought days per year, mean {per_year.mean():.1f}; Kendall tau {tau:+.2f},"
            f" permutation p {p:.3f}, Theil-Sen {slope * 10:+.2f} days per decade; regions with p<0.05:"
            f" {n_sig} of {len(taus)}, regions with an upward tau: {n_up}"
        )
    print()

    (RESULTS / "results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
