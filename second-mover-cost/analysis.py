"""Print every number of the article, section by section, and write results/results.json for the figures.

    OPENBLAS_NUM_THREADS=1 python analysis.py > output.txt

Sections:
 1. The panel: rows, dates, organizations, the late-dated rows.
 2. Frontier records on four benchmarks: who set each, when, at what price.
 3. Kaplan-Meier: months from a record until a rival matches it, until it costs half, until it costs a tenth.
 4. Who follows: the first model of each other organization to reach each record, its lag and price ratio.
 5. The follower discount curve: cheapest price of each record level, months after the record.
 6. Price of a fixed capability: annual decline at fixed thresholds, with model-bootstrap intervals.
 7. Robustness: tolerance of three points, and the panel without its late-dated rows.
 8. Model-resampling ranges for the Kaplan-Meier medians (model-selection sensitivity, not coverage).
 9. Google's own followers, 2025-2026: Gemini 3 Pro to 3 Flash, 3 Flash to 3.5 Flash, Carbon to Neon.
10. The training side: compute of a follower against the pioneer's next run, and the scale of capital spending.
11. Censoring and calendar time: fixed follow-up horizons, and records before 2024 against 2024-2025.
12. Records dated no earlier than their benchmark's public release.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import methods as M
import panel

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SEED = 20261208
BOOT = 500
LAGS = (0, 3, 6, 9, 12, 18, 24)
RISK_TIMES = (0, 3, 6, 9, 12, 15, 18, 21, 24)
HORIZONS = (6, 12)
ERA_SPLIT = pd.Timestamp("2024-01-01")
THRESHOLDS = {"MMLU": (60, 70, 80, 85), "GPQA Diamond": (30, 40, 50), "MATH-500": (50, 70, 80), "MATH 5": (20, 40)}
MIN_POINTS = 5
EVENT_ORDER = ("rival_parity", "half_price", "tenth_price", "half_price_same_org", "half_price_other_org")


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def follower_tables(p: pd.DataFrame, end: pd.Timestamp, delta: float = 0.0) -> pd.DataFrame:
    return pd.concat([M.follower_table(p, b, end, delta) for b in panel.BENCHMARKS], ignore_index=True)


def km_summary(ft: pd.DataFrame) -> dict[str, dict[str, float]]:
    out = {}
    for ev in EVENT_ORDER:
        km = M.kaplan_meier(ft[f"{ev}_months"].to_numpy(), ft[f"{ev}_observed"].to_numpy())
        out[ev] = {
            "records": int(len(ft)),
            "observed": int(ft[f"{ev}_observed"].sum()),
            "median_months": M.km_median(km),
            "share_waiting_at_6": M.km_survival_at(km, 6),
            "share_waiting_at_12": M.km_survival_at(km, 12),
        }
    return out


def print_km(summary: dict[str, dict[str, float]], indent: str = "  ") -> None:
    for ev, s in summary.items():
        print(
            f"{indent}{ev:22s} events {s['observed']:2d} of {s['records']:2d}, median {s['median_months']:4.1f} months, "
            f"still waiting at 6 months {pct(s['share_waiting_at_6'])}, at 12 months {pct(s['share_waiting_at_12'])}"
        )


def first_by_org(p: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for b in panel.BENCHMARKS:
        q = p.dropna(subset=[b])
        for _, r in M.records(p, b).iterrows():
            later = q[(q["date"] >= r["date"]) & (q[b] >= r["score"]) & (q["organization"] != r["organization"])]
            for org, g in later.sort_values(["date", "price", "model"]).groupby("organization"):
                f = g.iloc[0]
                rows.append(
                    {
                        "benchmark": b,
                        "record_model": r["model"],
                        "record_org": r["organization"],
                        "organization": org,
                        "model": f["model"],
                        "open_weight": bool(f["open_weight"]),
                        "months": M.months_between(r["date"], f["date"]),
                        "price_ratio": f["price"] / r["price"],
                    }
                )
    return pd.DataFrame(rows)


def discount_curve(p: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for b in panel.BENCHMARKS:
        for _, r in M.records(p, b).iterrows():
            for lag in LAGS:
                rows.append({"benchmark": b, "record_model": r["model"], "lag": lag, "ratio": M.price_ratio_after(p, b, r, lag, end)})
    return pd.DataFrame(rows)


def declines(p: pd.DataFrame) -> list[dict[str, float]]:
    out = []
    for b, ths in THRESHOLDS.items():
        for t in ths:
            pts = M.new_lows(p, b, t)
            out.append(
                {"benchmark": b, "threshold": t, "points": len(pts), "factor": M.annual_decline(pts) if len(pts) >= MIN_POINTS else float("nan")}
            )
    return out


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    P = panel.epoch_panel()
    end = P["date"].max()
    res: dict[str, object] = {"end": str(end.date())}

    print("1. THE PANEL")
    print(f"Rows (model x price x date): {len(P)}; models: {P['model'].nunique()}; organizations: {P['organization'].nunique()}")
    print(f"Dates from {P['date'].min().date()} to {end.date()}")
    for b in panel.BENCHMARKS:
        print(f"  {b:13s} rows with a score: {P[b].notna().sum()}")
    print(f"Rows dated later than the model's release (price observations): {int(P['late_dated'].sum())}")
    print("Rows by organization: " + ", ".join(f"{k} {v}" for k, v in P["organization"].value_counts().items()))
    print(f"Open-weight rows (priced by third-party hosts): {int(P['open_weight'].sum())}")

    print("\n2. FRONTIER RECORDS")
    recs = pd.concat([M.records(P, b) for b in panel.BENCHMARKS], ignore_index=True)
    for _, r in recs.iterrows():
        print(
            f"  {r['benchmark']:13s} {r['date'].date()} {r['model']:28s} {r['organization']:10s} score {r['score']:5.1f}  ${r['price']:.2f} per M tokens"
        )
    print(f"Records: {len(recs)}; by organization: " + ", ".join(f"{k} {v}" for k, v in recs["organization"].value_counts().items()))
    res["records"] = recs.assign(date=recs["date"].dt.strftime("%Y-%m-%d")).to_dict(orient="records")

    print("\n3. KAPLAN-MEIER, ALL FOUR BENCHMARKS POOLED (tolerance 0 points)")
    ft = follower_tables(P, end)
    for ev, text in M.FOLLOWER_EVENTS.items():
        print(f"  {ev}: {text}")
    km0 = km_summary(ft)
    print_km(km0)
    print("By benchmark:")
    for b in panel.BENCHMARKS:
        print(f" {b}")
        print_km(km_summary(ft[ft["benchmark"] == b]), indent="   ")
    curves, km_data = {}, {}
    print("Numbers at risk (records still followed, event or censoring not yet reached), months " + " ".join(f"{t:>3d}" for t in RISK_TIMES))
    for ev in ("rival_parity", "half_price", "tenth_price"):
        t, e = ft[f"{ev}_months"].to_numpy(), ft[f"{ev}_observed"].to_numpy()
        km = M.kaplan_meier(t, e)
        curves[ev] = km.to_dict(orient="list")
        km_data[ev] = {"months": t.tolist(), "observed": e.tolist(), "at_risk": [M.at_risk(t, u) for u in RISK_TIMES]}
        print(f"  {ev:12s} " + " ".join(f"{n:>3d}" for n in km_data[ev]["at_risk"]))
        cens = sorted(t[~e])
        print(
            f"  {'':12s} censored at {', '.join(f'{c:.1f}' for c in cens)} months; last event at {km['months'].iloc[-1]:.1f} months with {int(km['at_risk'].iloc[-1])} at risk"
        )
    res["km_curves"] = curves
    res["km_data"] = km_data
    res["risk_times"] = list(RISK_TIMES)
    rivals = ft[ft["rival_parity_observed"]]
    ow = P.drop_duplicates("model").set_index("model")["open_weight"]
    n_open = int(rivals["rival_parity_model"].map(ow).sum())
    halved = ft[ft["half_price_observed"]]
    own = int((halved["half_price_model"].map(panel.organization) == halved["organization"]).sum())
    print(f"First model at half the record price came from the pioneer's own organization in {own} of {len(halved)} halved records")
    print(
        f"First rival to match a record: open-weight model in {n_open} of {len(rivals)} cases; by organization: "
        + ", ".join(f"{k} {v}" for k, v in rivals["rival_parity_model"].map(panel.organization).value_counts().items())
    )
    res["km"] = km0
    print("Record by record (months; * = still waiting when the panel ends):")
    for _, r in ft.iterrows():
        cells = []
        for ev in ("rival_parity", "half_price", "tenth_price"):
            star = "" if r[f"{ev}_observed"] else "*"
            cells.append(f"{ev} {r[f'{ev}_months']:4.1f}{star} ({r[f'{ev}_model'] or '-'})")
        print(f"  {r['benchmark']:13s} {r['model']:26s} " + "; ".join(cells))

    print("\n4. WHO FOLLOWS: first model of each other organization to reach each record")
    fb = first_by_org(P)
    g = (
        fb.groupby("organization")
        .agg(times=("months", "size"), median_months=("months", "median"), median_price_ratio=("price_ratio", "median"))
        .sort_values("times", ascending=False)
    )
    for org, r in g.iterrows():
        print(
            f"  {org:11s} reached {int(r['times']):2d} records, median {r['median_months']:4.1f} months later, median price {r['median_price_ratio']:.3f} of the record price (1/{1 / r['median_price_ratio']:.0f})"
        )
    cheapest = fb.loc[fb.groupby(["benchmark", "record_model"])["price_ratio"].idxmin()]
    print(
        "Cheapest first follower of each record, by organization: "
        + ", ".join(f"{k} {v}" for k, v in cheapest["organization"].value_counts().items())
    )
    n_open_cheapest = int(cheapest["open_weight"].sum())
    print(f"Cheapest first follower is an open-weight model in {n_open_cheapest} of {len(cheapest)} records reached by another organization")
    print(
        "  (lags and price ratios in this section are over the records each organization reached within the panel, so they are conditional on following and not comparable with the Kaplan-Meier medians)"
    )
    goog = fb[fb["organization"] == "Google"].sort_values("months")
    n_flash = int(goog["model"].str.contains("Flash").sum())
    print(
        f"Google matched {len(goog)} records: {n_flash} with a Flash model, {len(goog) - n_flash} with a Pro model; median price ratio of the Flash matches {goog[goog['model'].str.contains('Flash')]['price_ratio'].median():.3f}"
    )
    print(f"Google matches within 12 months of the record: {int((goog['months'] <= 12).sum())} of {len(goog)}")
    print("Google's first matches:")
    for _, r in goog.iterrows():
        print(
            f"  {r['benchmark']:13s} {r['record_model']:26s} matched by {r['model']:26s} {r['months']:4.1f} months later at {r['price_ratio']:.3f} of the price"
        )
    res["first_by_org"] = fb.to_dict(orient="records")

    print("\n5. FOLLOWER DISCOUNT CURVE: cheapest price of the record level after L months / record price")
    dc = discount_curve(P, end)
    curve = []
    for lag in LAGS:
        v = dc[dc["lag"] == lag]["ratio"].dropna().to_numpy()
        if v.size == 0:
            continue
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        curve.append({"lag": lag, "n": int(v.size), "q1": q1, "median": med, "q3": q3})
        print(f"  {lag:2d} months: records followed this long {v.size:2d}, median ratio {med:.3f}, quartiles {q1:.3f} to {q3:.3f}")
    res["discount_curve"] = curve
    res["discount_points"] = dc.dropna().to_dict(orient="records")

    print("\n6. PRICE OF A FIXED CAPABILITY: annual decline of the cheapest model at or above a threshold")
    rng = np.random.default_rng(SEED)
    base = declines(P)
    boot = np.full((BOOT, len(base)), np.nan)
    for i in range(BOOT):
        Q = M.resample_models(P, rng)
        boot[i] = [d["factor"] for d in declines(Q)]
    dec = []
    for j, d in enumerate(base):
        col = boot[:, j]
        col = col[np.isfinite(col)]
        lo, hi = np.percentile(col, [5, 95]) if col.size >= BOOT // 2 else (np.nan, np.nan)
        d = {**d, "lo90": float(lo), "hi90": float(hi), "valid_replicates": int(col.size)}
        dec.append(d)
        if np.isfinite(d["factor"]) and np.isfinite(lo):
            print(
                f"  {d['benchmark']:13s} >= {d['threshold']:3d}: {d['points']} new lows, {d['factor']:7.1f}x per year, 90% bootstrap interval {lo:6.1f}x to {hi:8.1f}x"
            )
        elif np.isfinite(d["factor"]):
            print(
                f"  {d['benchmark']:13s} >= {d['threshold']:3d}: {d['points']} new lows, {d['factor']:7.1f}x per year, no interval (fewer than half the replicates have {MIN_POINTS} new lows)"
            )
        else:
            print(f"  {d['benchmark']:13s} >= {d['threshold']:3d}: {d['points']} new lows, too few to fit (need {MIN_POINTS})")
    fitted = [d["factor"] for d in dec if np.isfinite(d["factor"])]
    print(f"Thresholds fitted: {len(fitted)}; median factor {np.median(fitted):.0f}x per year; range {min(fitted):.0f}x to {max(fitted):.0f}x")
    res["declines"] = dec
    res["median_decline"] = float(np.median(fitted))
    staircase = M.new_lows(P, "GPQA Diamond", 50)
    res["staircase_gpqa50"] = staircase[["model", "price"]].assign(date=staircase["date"].dt.strftime("%Y-%m-%d")).to_dict(orient="records")

    print("\n7. ROBUSTNESS")
    print(" Tolerance of 3 points (a follower counts if it scores at least the record minus 3):")
    km3 = km_summary(follower_tables(P, end, delta=3.0))
    print_km(km3, indent="   ")
    Pn = P[~P["late_dated"]].reset_index(drop=True)
    print(f" Without the {int(P['late_dated'].sum())} late-dated rows ({len(Pn)} rows left):")
    kmn = km_summary(follower_tables(Pn, end))
    print_km(kmn, indent="   ")
    print(" Open-weight rows removed (records and followers alike):")
    Pp = P[~P["open_weight"]].reset_index(drop=True)
    kmp = km_summary(follower_tables(Pp, end))
    print_km(kmp, indent="   ")
    res["robust"] = {"delta3": km3, "no_late_rows": kmn, "proprietary_only": kmp}

    print("\n8. MODEL BOOTSTRAP OF THE KAPLAN-MEIER MEDIANS (models drawn with replacement, all their rows kept)")
    rng = np.random.default_rng(SEED + 1)
    meds = {ev: [] for ev in ("rival_parity", "half_price", "tenth_price")}
    distinct = []
    for _ in range(BOOT):
        Q = M.resample_models(P, rng)
        distinct.append(Q["model"].nunique())
        s = km_summary(follower_tables(Q, end))
        for ev in meds:
            meds[ev].append(s[ev]["median_months"])
    boot_ci = {}
    for ev, v in meds.items():
        v = np.asarray(v)
        ok = v[np.isfinite(v)]
        lo, hi = np.percentile(ok, [5, 95])
        boot_ci[ev] = {"lo90": float(lo), "hi90": float(hi), "defined": int(ok.size)}
        print(
            f"  {ev:12s} median {km0[ev]['median_months']:4.1f} months, 90% bootstrap interval {lo:4.1f} to {hi:4.1f} ({ok.size} of {BOOT} replicates reach a median)"
        )
    n_models = P["model"].nunique()
    print(
        f"  Distinct models per replicate: mean {np.mean(distinct):.1f} of {n_models} (expected {n_models * (1 - (1 - 1 / n_models) ** n_models):.1f}); "
        "a second copy of a model changes no record, follower or minimum price, so each range is a model-selection sensitivity range, not an interval with known coverage"
    )
    res["boot_ci"] = boot_ci
    res["boot_distinct_models"] = float(np.mean(distinct))

    print("\n9. GOOGLE'S OWN FOLLOWERS, 2025-2026 (Artificial Analysis, from the registry anchors)")
    mo = panel.model_observations()
    a = panel.anchors()

    def obs(model: str, as_of: str, setting: str) -> pd.Series:
        m = mo[(mo["model"] == model) & (mo["index_as_of"] == pd.Timestamp(as_of)) & (mo["setting"] == setting)]
        if len(m) != 1:
            raise ValueError(f"expected one row for {model} {as_of} {setting}")
        return m.iloc[0]

    pro3, flash3 = obs("Gemini 3 Pro Preview", "2025-12-16", "high"), obs("Gemini 3 Flash Preview", "2025-12-16", "reasoning")
    flash35 = obs("Gemini 3.5 Flash", "2026-05-19", "high")
    carbon, neon = obs("Gemini 4 Carbon", "2026-11-18", "high"), obs("Gemini 4 Neon", "2026-11-18", "xhigh")
    carbon_oct = obs("Gemini 4 Carbon", "2026-10-28", "high")
    rate_epoch, rate_sota = a["epoch_fixed_performance_price_decline"], a["epoch_price_decline_at_sota"]
    pairs = [
        {
            "pair": "Gemini 3 Pro -> 3 Flash",
            "days": (flash3["release_date"] - pro3["release_date"]).days,
            "score_change": flash3["aa_intelligence_index"] - pro3["aa_intelligence_index"],
            "cost_ratio": 0.5,
            "cost_note": "Artificial Analysis: '2x cheaper' to run its index",
        },
        {
            "pair": "Gemini 4 Carbon -> 4 Neon",
            "days": (neon["release_date"] - carbon["release_date"]).days,
            "score_change": neon["aa_intelligence_index"] - carbon["aa_intelligence_index"],
            "cost_ratio": neon["cost_per_index_task_usd"] / carbon["cost_per_index_task_usd"],
            "cost_note": f"${neon['cost_per_index_task_usd']:.2f} against ${carbon['cost_per_index_task_usd']:.2f} per index task",
        },
        {
            "pair": "Gemini 3 Flash -> 3.5 Flash",
            "days": (flash35["release_date"] - flash3["release_date"]).days,
            "score_change": 9.0,
            "cost_ratio": 5.0,
            "cost_note": "Artificial Analysis: 'over 5x more costly' to run its index (a lower bound); +9 points on the May 2026 index",
        },
    ]
    for q in pairs:
        q["trend_ratio_13x"] = 1 - M.trend_discount(rate_epoch, q["days"])
        q["trend_ratio_75x"] = 1 - M.trend_discount(rate_sota, q["days"])
        q["panel_trend_ratio"] = res["median_decline"] ** (-q["days"] / 365.25)
        print(
            f"  {q['pair']:28s} {q['days']:3d} days later, index {q['score_change']:+.0f} points, cost ratio {q['cost_ratio']:.2f} ({q['cost_note']})"
        )
        print(
            f"  {'':28s} the price of a fixed capability over that many days: x{q['trend_ratio_13x']:.2f} at Epoch's 13x a year, "
            f"x{q['trend_ratio_75x']:.2f} at its 75x a year for new state of the art, x{q['panel_trend_ratio']:.2f} at this panel's median {res['median_decline']:.0f}x"
        )
    token_ratio = (neon["output_usd_per_mtok"] / carbon["output_usd_per_mtok"], neon["input_usd_per_mtok"] / carbon["input_usd_per_mtok"])
    tokens = a["aa_neon_output_tokens_vs_carbon"]
    print(
        f"  Neon's token prices are {token_ratio[0]:.2f} of Carbon's (input {token_ratio[1]:.2f}); it uses {tokens:.2f}x the output tokens; output-side product {token_ratio[0] * tokens:.3f}"
    )
    print(
        f"  Measured cost ratio {pairs[1]['cost_ratio']:.3f}: Neon's discount is {pct(1 - pairs[1]['cost_ratio'])}, of which the price list explains all and token use takes some back"
    )
    print(
        f"  Carbon's own index score moved from {carbon_oct['aa_intelligence_index']:.0f} (28 October) to {carbon['aa_intelligence_index']:.0f} (18 November) without a new model"
    )
    print(
        "  Coding-agent cost per task (18 November): Neon "
        f"${a['aa_coding_cost_gemini_4_neon']:.2f}, Claude Opus 5.5 ${a['aa_coding_cost_claude_opus_5_5']:.2f} "
        f"({a['aa_coding_cost_gemini_4_neon'] / a['aa_coding_cost_claude_opus_5_5']:.2f} of it), Claude Fable 5.2 ${a['aa_coding_cost_claude_fable_5_2']:.2f} "
        f"({a['aa_coding_cost_gemini_4_neon'] / a['aa_coding_cost_claude_fable_5_2']:.2f} of it)"
    )
    res["google_pairs"] = pairs

    print("\n10. THE TRAINING SIDE AND THE CAPITAL BILL")
    grow, eff = a["epoch_frontier_training_compute_growth"], a["epoch_pretraining_compute_efficiency"]
    gaps = []
    for y in (0.25, 0.5, 1.0, 1.5, 2.0):
        g_ = M.compute_gap(y, grow, eff)
        gaps.append({"years": y, **g_})
        print(
            f"  {y:4.2f} years behind: follower needs {g_['follower']:.3f} of the pioneer's compute; the pioneer's next run uses {g_['pioneer_next']:.2f}x; ratio {g_['ratio']:.1f}"
        )
    res["compute_gap"] = gaps
    cost_growth = a["epoch_frontier_training_cost_growth"]
    print(f"  Frontier training cost grows {cost_growth:.1f}x a year (amortized hardware and energy, Epoch)")
    capex25 = a["alphabet_capex_2025"]
    g26 = (a["alphabet_capex_2026_guidance_jul_low"] + a["alphabet_capex_2026_guidance_jul_high"]) / 2
    ds = a["deepseek_v3_training_cost"]
    print(
        f"  Alphabet capex: 2025 ${capex25:.2f}bn; 2026 guidance ${a['alphabet_capex_2026_guidance_feb_low']:.0f}-{a['alphabet_capex_2026_guidance_feb_high']:.0f}bn in February, ${a['alphabet_capex_2026_guidance_jul_low']:.0f}-{a['alphabet_capex_2026_guidance_jul_high']:.0f}bn in July (midpoint ${g26:.0f}bn, {g26 / capex25:.2f}x 2025)"
    )
    print(f"  Q3 2026 capex ${a['alphabet_capex_q3_2026']:.1f}bn; trailing twelve months to Q3 2026 ${a['alphabet_capex_ttm_q3_2026']:.1f}bn")
    print(
        f"  DeepSeek-V3 final training run ${ds:.3f}M ({a['deepseek_v3_gpu_hours']:.3f}M H800 hours at $2): the 2026 capex midpoint is {g26 * 1e3 / ds:,.0f} such runs; one quarter of Alphabet capex (Q3 2026) is {a['alphabet_capex_q3_2026'] * 1e3 / ds:,.0f}"
    )
    res["capex"] = {"2025": capex25, "2026_mid": g26, "deepseek_run_musd": ds}
    print(
        "  These ratios compare scale only: Alphabet does not report how capital spending divides between training and serving, and a rental price for GPU hours is not a capital cost"
    )
    print(
        f"  Same-capability compute after one year: {M.compute_gap(1.0, grow, eff)['follower']:.3f} of the original run ({eff:.0f}x less); the {M.compute_gap(1.0, grow, eff)['ratio']:.0f}x gap compares the old frontier with the next one"
    )

    print("\n11. CENSORING AND CALENDAR TIME")
    early, late = ft[ft["date"] < ERA_SPLIT], ft[ft["date"] >= ERA_SPLIT]
    print(
        f"  Potential follow-up (record date to {end.date()}): records set before 2024 ({len(early)}) {early['followup_months'].min():.1f} to {early['followup_months'].max():.1f} months; "
        f"records of 2024-2025 ({len(late)}) {late['followup_months'].min():.1f} to {late['followup_months'].max():.1f} months"
    )
    print(" Fixed follow-up: only records with at least H months of potential follow-up, each observed for all H months (no censoring before H)")
    fixed = {}
    for h in HORIZONS:
        for ev in ("rival_parity", "half_price", "tenth_price"):
            n, k = M.followed_within(ft, ev, h)
            ne, ke = M.followed_within(early, ev, h)
            nl, kl = M.followed_within(late, ev, h)
            km = M.kaplan_meier(ft[f"{ev}_months"].to_numpy(), ft[f"{ev}_observed"].to_numpy())
            fixed[f"{ev}_{h}"] = {
                "n": n,
                "followed": k,
                "n_early": ne,
                "followed_early": ke,
                "n_late": nl,
                "followed_late": kl,
                "km_waiting": M.km_survival_at(km, h),
            }
            late_txt = f"records of 2024-2025 {kl} of {nl}" if nl else "no record of 2024-2025 has that much follow-up"
            print(
                f"  H = {h:2d} {ev:12s} followed within H: {k:2d} of {n:2d} (still waiting {pct(1 - k / n)}; pooled Kaplan-Meier {pct(M.km_survival_at(km, h))}); "
                f"records before 2024 {ke} of {ne}, {late_txt}"
            )
    for name, g in (("before 2024", early), ("2024-2025", late)):
        el = g[g["followup_months"] >= HORIZONS[0]]
        hit = el[el["rival_parity_observed"] & (el["rival_parity_months"] <= HORIZONS[0])]
        print(
            f"  Dependence, {name}, {HORIZONS[0]}-month horizon: {len(el)} records from {el['model'].nunique()} pioneer models; "
            f"{len(hit)} matched within {HORIZONS[0]} months by {hit['rival_parity_model'].nunique()} distinct rival models"
        )
    print(
        f" By era (Kaplan-Meier within each era; every record set before 2024 has at least {early['followup_months'].min():.0f} months of follow-up)"
    )
    eras = {}
    for name, g in (("before 2024", early), ("2024-2025", late)):
        eras[name] = km_summary(g)
        print(f"  {name}:")
        print_km({ev: eras[name][ev] for ev in ("rival_parity", "half_price", "tenth_price")}, indent="   ")
    res["calendar"] = {
        "fixed": fixed,
        "eras": eras,
        "points": ft[["benchmark", "model", "date", "followup_months", "rival_parity_months", "rival_parity_observed"]]
        .assign(date=ft["date"].dt.strftime("%Y-%m-%d"))
        .to_dict(orient="records"),
    }

    print("\n12. RECORDS DATED NO EARLIER THAN THE BENCHMARK'S PUBLIC RELEASE")
    for b, d in panel.BENCHMARK_RELEASED.items():
        n_before = int((M.records(P, b)["date"] < d).sum())
        print(f"  {b:13s} released {d.date()}; records set before its release: {n_before}")
    fr = pd.concat([M.follower_table(M.from_benchmark_release(P, b, d), b, end) for b, d in panel.BENCHMARK_RELEASED.items()], ignore_index=True)
    changed = fr[fr["benchmark"] == "GPQA Diamond"].head(2)
    for _, r in changed.iterrows():
        print(f"  GPQA Diamond record as observable: {r['date'].date()} {r['model']} score {r['score']:.1f} at ${r['price']:.2f}")
    kmr = km_summary(fr)
    print(f"  {len(fr)} records:")
    print_km(kmr, indent="   ")
    res["benchmark_dated"] = kmr

    (RESULTS / "results.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
