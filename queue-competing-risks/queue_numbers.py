"""Every number in the article, printed in the order the article uses them.

    python fetch.py && python queue_numbers.py > output.txt

Also writes results/results.pkl for figures.py.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import prep
from competing import aalen_johansen, cox, logit, median_time, naive_incidence
from fetch import fetch_all

HERE = Path(__file__).resolve().parent
TIMES = (1, 2, 3, 5, 10, 15)
GRID = np.linspace(0, 20, 401)
BOOT = 500
SEED = 20261207
US_TECHS = ["Solar", "Wind", "Battery", "Solar+battery", "Gas", "Offshore wind", "Other"]
GB_TECHS = ["Solar", "Wind", "Battery", "Offshore wind", "Other"]
PERIODS = [(2000, 2004), (2005, 2009), (2010, 2014), (2015, 2017), (2018, 2020), (2021, 2026)]
REF_PERIOD = "2010-2014"
MIN_FOLLOWED = 0.5  # a cohort's curve is reported at a horizon only if half its entries could be followed that long
MODEL_LAST_ENTRY = 2020  # regression samples: entries 2000-2020, the cohorts followed at least five years


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def period(year: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=year.index, dtype="object")
    for a, b in PERIODS:
        out[(year >= a) & (year <= b)] = f"{a}-{b}" if b < 2026 else f"{a}-"
    return out


def curves(df: pd.DataFrame, outcomes: dict[int, str], weights: bool = False) -> dict:
    inc = aalen_johansen(df.t.to_numpy(), df.event.to_numpy(), df.mw.to_numpy() if weights else None)
    return {
        "grid": GRID,
        "cif": {k: np.array([inc.at(k, x) for x in GRID]) for k in outcomes},
        "waiting": np.array([inc.waiting(x) for x in GRID]),
        "inc": inc,
    }


def table(df: pd.DataFrame, outcomes: dict[int, str], label: str, weights: bool = False) -> dict:
    c = curves(df, outcomes, weights)
    inc = c["inc"]
    print(f"  {label}: {len(df)} projects" + (f", {df.mw.sum() / 1000:.1f} GW" if weights else ""))
    for k, name in outcomes.items():
        print(f"    {name:12s}" + "  ".join(f"{x:>2}y {pct(inc.at(k, x)):>6}" for x in TIMES))
    print(f"    {'waiting':12s}" + "  ".join(f"{x:>2}y {pct(inc.waiting(x)):>6}" for x in TIMES))
    return c


def bootstrap_built(df: pd.DataFrame, at: tuple[float, ...], seed: int) -> dict[float, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    t, e = df.t.to_numpy(), df.event.to_numpy()
    draws = []
    for _ in range(BOOT):
        i = rng.integers(0, len(t), len(t))
        inc = aalen_johansen(t[i], e[i])
        draws.append([inc.at(1, x) for x in at])
    d = np.array(draws)
    return {x: (float(np.percentile(d[:, j], 2.5)), float(np.percentile(d[:, j], 97.5))) for j, x in enumerate(at)}


def dummies(df: pd.DataFrame, col: str, ref: str, levels: list[str]) -> tuple[np.ndarray, list[str]]:
    cols = [lv for lv in levels if lv != ref]
    return np.column_stack([(df[col] == lv).to_numpy(float) for lv in cols]), [f"{col}: {lv}" for lv in cols]


def design(df: pd.DataFrame, place: str, place_ref: str, techs: list[str]) -> tuple[np.ndarray, list[str]]:
    parts, names = [], []
    for col, ref, levels in (
        ("tech", "Solar", techs),
        ("period", REF_PERIOD, [f"{a}-{b}" if b < 2026 else f"{a}-" for a, b in PERIODS]),
        (place, place_ref, sorted(df[place].unique())),
    ):
        x, n = dummies(df, col, ref, levels)
        parts.append(x)
        names += n
    parts.append(np.log(df.mw.to_numpy())[:, None])
    names.append("log MW")
    x = np.hstack(parts)
    keep = x.std(axis=0) > 0  # a level absent from this subset has no column
    return x[:, keep], [n for n, k in zip(names, keep, strict=True) if k]


def print_hr(fit, label: str) -> list:
    print(f"  {label}: {fit.n} projects, {fit.events} events")
    rows = fit.hazard_ratios()
    for name, hr, lo, hi, p in rows:
        print(f"    {name:28s} HR {hr:6.2f}  [{lo:5.2f}, {hi:5.2f}]  p {p:.3g}")
        if name == "log MW":
            print(f"    {'  per doubling of capacity':28s} HR {hr ** np.log(2):6.2f}")
    return rows


def main() -> int:
    paths = fetch_all()
    log: list[str] = []
    us_all = prep.united_states(paths["lbnl/lbnl_ix_queue_data_file_thru2025.xlsx"], log)
    us = prep.us_timed(us_all, log)
    gb = prep.great_britain(paths["desnz/REPD_Publication_Q3_2026.csv"], log)
    tec = prep.tec_register(paths["neso/tec-register-2026-12-04.csv"], log)
    print("Competing risks from application to operation: US interconnection queues and the GB planning pipeline")
    print("=" * 100)
    print("\n".join(log))
    results: dict = {}

    us = us[us.entry_year >= 2000].copy()
    gb = gb[gb.entry_year >= 2000].copy()
    for df in (us, gb):
        df["period"] = period(df.entry_year)
    end_gb = gb.attrs.get("end_of_data")
    print(f"\nsamples from 2000: US {len(us)} requests ({us.mw.sum() / 1000:.0f} GW), end of data 2025-12-31;")
    print(f"  GB {len(gb)} projects ({gb.mw.sum() / 1000:.0f} GW), end of data {end_gb.date()}")
    print(
        "  US outcomes: "
        + ", ".join(
            f"{prep.US_OUTCOMES.get(k, 'waiting')} {v}" for k, v in us.event.value_counts().sort_index().items()
        )
    )
    print(
        "  GB outcomes: "
        + ", ".join(
            f"{prep.GB_OUTCOMES.get(k, 'waiting')} {v}" for k, v in gb.event.value_counts().sort_index().items()
        )
    )
    n_approx = int(gb.approx_date.sum())
    print(f"  GB outcome dates that stand in for an undated event: {n_approx} ({pct(gb.approx_date.mean())})")

    print(f"\n{'=' * 100}\nCumulative incidence (Aalen-Johansen), years from request or application\n{'=' * 100}")
    results["us_curves"] = table(us, prep.US_OUTCOMES, "US, CAISO + MISO + PJM, requests")
    results["gb_curves"] = table(gb, prep.GB_OUTCOMES, "GB, REPD projects of 1 MW or more")
    gb_two = gb.assign(event=np.where(gb.event > 1, 2, gb.event))
    table(gb_two, {1: "operational", 2: "not built"}, "GB, every exit other than operation together")
    ci_us = bootstrap_built(us, (5, 10), SEED)
    ci_gb = bootstrap_built(gb, (5, 10), SEED + 1)
    print(
        f"  95% bootstrap intervals of the share operational ({BOOT} resamples of projects): US 5y "
        + f"{pct(ci_us[5][0])}-{pct(ci_us[5][1])}, 10y {pct(ci_us[10][0])}-{pct(ci_us[10][1])}; GB 5y "
        + f"{pct(ci_gb[5][0])}-{pct(ci_gb[5][1])}, 10y {pct(ci_gb[10][0])}-{pct(ci_gb[10][1])}"
    )
    print("\n  weighted by capacity (share of MW):")
    results["us_curves_mw"] = table(us, prep.US_OUTCOMES, "US by MW", weights=True)
    results["gb_curves_mw"] = table(gb, prep.GB_OUTCOMES, "GB by MW", weights=True)

    print(
        f"\n{'=' * 100}\nThe naive estimate: 1 - Kaplan-Meier with the other outcomes treated as censoring\n{'=' * 100}"
    )
    naive = {}
    for name, df in (("US", us), ("GB", gb)):
        inc = results[f"{name.lower()}_curves"]["inc"]
        vals = []
        for x in (5, 10, 15):
            nv = naive_incidence(df.t.to_numpy(), df.event.to_numpy(), 1, x)
            vals.append((x, nv, inc.at(1, x)))
        print(f"  {name}: " + "; ".join(f"{x}y naive {pct(nv)} vs Aalen-Johansen {pct(aj)}" for x, nv, aj in vals))
        naive[name] = np.array([naive_incidence(df.t.to_numpy(), df.event.to_numpy(), 1, x) for x in GRID])
    results["naive"] = naive

    print(f"\n{'=' * 100}\nHow long: durations of the projects that reached each outcome (years)\n{'=' * 100}")
    for name, df, outs in (("US", us, prep.US_OUTCOMES), ("GB", gb, prep.GB_OUTCOMES)):
        print(f"  {name}: " + ", ".join(f"{o} median {median_time(df.t, df.event, k):.2f}" for k, o in outs.items()))
    built = gb[(gb.event == 1) & gb.t_grant.notna() & (gb.t_grant >= 0) & (gb.t_grant <= gb.t)]
    print(
        f"  GB built: median {built.t_grant.median():.2f} years from application to permission and"
        f" {(built.t - built.t_grant).median():.2f} from permission to operation ({len(built)} projects)"
    )
    for name, df in (("GB", gb), ("US", us)):
        built_p = df[df.event == 1].groupby("period").t
        print(
            f"  {name} median years to operation by period of entry (projects built so far): "
            + ", ".join(
                f"{k} {v:.2f} ({n})" for (k, v), n in zip(built_p.median().items(), built_p.size(), strict=True)
            )
        )

    print(f"\n{'=' * 100}\nBy period of entry: share operational and share out without being built\n{'=' * 100}")
    cohorts, cohort_curves = {}, {}
    for name, df, last_day in (("US", us, prep.US_END), ("GB", gb, end_gb)):
        rows, cohort_curves[name] = [], {}
        for p, g in df.groupby("period"):
            inc = aalen_johansen(g.t.to_numpy(), np.where(g.event > 1, 2, g.event))
            reach = (last_day - g.entry).dt.days / 365.25
            followed = np.array([float((reach >= x).mean()) >= MIN_FOLLOWED for x in GRID])
            cohort_curves[name][p] = np.where(followed, [inc.at(1, x) for x in GRID], np.nan)
            ok = {x: float((reach >= x).mean()) >= MIN_FOLLOWED for x in (2, 3, 5, 10)}
            built = {x: inc.at(1, x) if ok[x] else np.nan for x in ok}
            gone = {x: inc.at(2, x) if ok[x] else np.nan for x in ok}
            rows.append(
                {
                    "period": p,
                    "n": len(g),
                    **{f"built_{x}": v for x, v in built.items()},
                    **{f"out_{x}": v for x, v in gone.items()},
                }
            )
            show = {x: pct(built[x]) if ok[x] else "n/a" for x in ok}
            show_out = {x: pct(gone[x]) if ok[x] else "n/a" for x in ok}
            print(
                f"  {name} {p:9s} {len(g):5d}  operational "
                + ", ".join(f"{x}y {v}" for x, v in show.items())
                + ";  out without being built "
                + ", ".join(f"{x}y {v}" for x, v in show_out.items())
                + f";  still waiting 5y {pct(inc.waiting(5)) if ok[5] else 'n/a'}"
            )
        cohorts[name] = pd.DataFrame(rows)
    results["cohorts"] = cohorts
    results["cohort_curves"] = cohort_curves

    print(f"\n{'=' * 100}\nBy technology: share operational\n{'=' * 100}")
    techs = {}
    for name, df in (("US", us), ("GB", gb)):
        rows = []
        for tname, g in df.groupby("tech"):
            inc = aalen_johansen(g.t.to_numpy(), np.where(g.event > 1, 2, g.event))
            rows.append(
                {"tech": tname, "n": len(g), "built_5": inc.at(1, 5), "built_10": inc.at(1, 10), "out_5": inc.at(2, 5)}
            )
            print(
                f"  {name} {tname:14s} {len(g):5d}  operational 5y {pct(inc.at(1, 5))}, 10y {pct(inc.at(1, 10))};"
                f" out 5y {pct(inc.at(2, 5))}, 10y {pct(inc.at(2, 10))}"
            )
        techs[name] = pd.DataFrame(rows)
    results["techs"] = techs
    for name, df in (("US", us), ("GB", gb)):
        mix = pd.crosstab(df.period, df.tech, normalize="index")
        print(f"  {name} technology mix by period of entry (share of projects):")
        for p, row in mix.iterrows():
            print(f"    {p:9s} " + ", ".join(f"{k} {pct(v)}" for k, v in row.items() if v > 0))

    print(f"\n{'=' * 100}\nBy place: share operational\n{'=' * 100}")
    places = {}
    for name, df, col in (("US", us, "region"), ("GB", gb, "country")):
        rows = []
        for pl, g in df.groupby(col):
            inc = aalen_johansen(g.t.to_numpy(), np.where(g.event > 1, 2, g.event))
            rows.append({"place": pl, "n": len(g), "built_5": inc.at(1, 5), "built_10": inc.at(1, 10)})
            print(f"  {name} {pl:16s} {len(g):5d}  operational 5y {pct(inc.at(1, 5))}, 10y {pct(inc.at(1, 10))}")
        places[name] = pd.DataFrame(rows)
    results["places"] = places
    old = us_all[(us_all.entry_year >= 2000) & (us_all.entry_year <= 2015)]
    shares = pd.crosstab(old.region, old.event.map({0: "waiting", 1: "operational", 2: "withdrawn"}), normalize="index")
    print("  every US region, requests of 2000-2015, status at the end of 2025 (no dates needed):")
    for reg, row in shares.iterrows():
        print(
            f"    {reg:10s} {int((old.region == reg).sum()):5d}  operational {pct(row.get('operational', 0))},"
            f" withdrawn {pct(row.get('withdrawn', 0))}, waiting {pct(row.get('waiting', 0))}"
        )
    results["us_regions_old"] = shares

    print(f"\n{'=' * 100}\nCause-specific Cox models, entries 2000-{MODEL_LAST_ENTRY}")
    print(f"reference levels: solar, {REF_PERIOD}, PJM or England; log MW per unit of log capacity\n{'=' * 100}")
    hr = {}
    us_m = us[(us.mw > 0) & (us.entry_year <= MODEL_LAST_ENTRY)]
    x, names = design(us_m, "region", "PJM", US_TECHS)
    for k, o in prep.US_OUTCOMES.items():
        hr[("US", o)] = print_hr(cox(us_m.t.to_numpy(), (us_m.event == k).to_numpy(int), x, names), f"US {o}")
    gb_m = gb[(gb.mw > 0) & (gb.entry_year <= MODEL_LAST_ENTRY)]
    x, names = design(gb_m, "country", "England", GB_TECHS)
    for k, o in prep.GB_OUTCOMES.items():
        if o in ("operational", "refused", "lapsed"):
            hr[("GB", o)] = print_hr(cox(gb_m.t.to_numpy(), (gb_m.event == k).to_numpy(int), x, names), f"GB {o}")
    results["hr"] = hr

    print(f"\n{'=' * 100}\nOperational within five years, entries 2000-{MODEL_LAST_ENTRY} (logistic regression)")
    print("every entry in these samples was followed at least five years; 'standardised' is the average prediction")
    print(f"with every entry set to that technology, other covariates as observed\n{'=' * 100}")
    logits = {}
    for name, df, place, ref, techs_ in (
        ("US", us_m, "region", "PJM", US_TECHS),
        ("GB", gb_m, "country", "England", GB_TECHS),
    ):
        y_all = (df.event == 1) & (df.t <= 5)
        hits = y_all.groupby(df.tech).sum()
        empty = [t for t in techs_ if t != "Other" and hits.get(t, 0) == 0]
        sub = df.assign(tech=df.tech.where(~df.tech.isin(empty), "Other"))
        techs_ = [t for t in techs_ if t not in empty]
        if empty:
            print(f"  {name}: no entry of {', '.join(empty)} was operational within five years; folded into Other")
        y = y_all.to_numpy(float)
        x, names = design(sub, place, ref, techs_)
        xc = np.column_stack([np.ones(len(sub)), x])
        fit = logit(y, xc, ["const"] + names)
        print(f"  {name}: {len(sub)} entries, {pct(y.mean())} operational within five years")
        logits[name] = {}
        for tname in techs_:
            xt = xc.copy()
            cols = [i + 1 for i, n in enumerate(names) if n.startswith("tech: ")]
            xt[:, cols] = 0.0
            if tname != "Solar":
                if f"tech: {tname}" not in names:
                    continue
                xt[:, 1 + names.index(f"tech: {tname}")] = 1.0
            n_t = int((sub.tech == tname).sum())
            obs = float(y[(sub.tech == tname).to_numpy()].mean())
            std = float(fit.predict(xt).mean())
            logits[name][tname] = {"standardised": std, "observed": obs, "n": n_t}
            print(f"    {tname:14s} standardised {pct(std)}, observed {pct(obs)}  ({n_t} entries)")
        i = names.index("log MW") + 1
        print(
            f"    log MW coefficient {fit.beta[i]:.3f} (odds ratio per doubling {np.exp(fit.beta[i] * np.log(2)):.2f})"
        )

    print(f"\n{'=' * 100}\nSensitivity of the GB curves\n{'=' * 100}")
    slog: list[str] = []
    gb_late = prep.great_britain(paths["desnz/REPD_Publication_Q3_2026.csv"], slog, lapse_overdue=True)
    gb_late = gb_late[gb_late.entry_year >= 2000]
    print("  " + slog[-2])
    inc = aalen_johansen(gb_late.t.to_numpy(), gb_late.event.to_numpy())
    print(
        f"  overdue permissions counted as lapsed: operational 10y {pct(inc.at(1, 10))},"
        f" lapsed 10y {pct(inc.at(4, 10))}, waiting 10y {pct(inc.waiting(10))}"
    )
    cens = gb.assign(event=np.where(gb.approx_date, 0, gb.event))
    inc = aalen_johansen(cens.t.to_numpy(), cens.event.to_numpy())
    print(
        "  lapsed, abandoned and revised projects treated as still waiting at their last record:"
        f" operational 5y {pct(inc.at(1, 5))}, 10y {pct(inc.at(1, 10))}"
    )
    gb150 = prep.great_britain(paths["desnz/REPD_Publication_Q3_2026.csv"], [], min_mw=0.15)
    gb150 = gb150[gb150.entry_year >= 2021]
    gb1 = gb[gb.entry_year >= 2021]
    i150, i1 = (aalen_johansen(d.t.to_numpy(), np.where(d.event > 1, 2, d.event)) for d in (gb150, gb1))
    print(
        f"  applications from 2021, 150 kW and above ({len(gb150)}) vs 1 MW and above ({len(gb1)}): operational 2y"
        f" {pct(i150.at(1, 2))} vs {pct(i1.at(1, 2))}"
    )

    print(f"\n{'=' * 100}\nWhat waits today\n{'=' * 100}")
    act = us_all[us_all.event == 0]
    print(
        f"  US, every region: {len(act)} requests still waiting at the end of 2025, {act.mw.sum() / 1000:.0f} GW;"
        f" entered 2021 or later {pct((act.entry_year >= 2021).mean())}"
    )
    by_t = act.groupby("tech").mw.sum().sort_values(ascending=False) / 1000
    print("    by technology (GW): " + ", ".join(f"{k} {v:.0f}" for k, v in by_t.items()))
    wait_gb = gb[gb.event == 0]
    print(
        f"  GB REPD, 1 MW or more: {len(wait_gb)} projects waiting, {wait_gb.mw.sum() / 1000:.1f} GW: "
        + ", ".join(f"{k} {v}" for k, v in wait_gb.status.value_counts().items())
    )
    ac = wait_gb[wait_gb.status == "Awaiting Construction"]
    granted_year = pd.to_datetime(ac.granted).dt.year
    print(
        f"    awaiting construction: {len(ac)} projects, {ac.mw.sum() / 1000:.1f} GW, permission granted before 2021:"
        f" {int((granted_year < 2021).sum())}"
    )
    fut = tec[tec["Project Status"] != "Built"].copy()
    fut_mw = fut["MW Increase / Decrease"].clip(lower=0)
    print(
        f"  GB TEC register of 4 December 2026: {tec['MW Connected'].sum() / 1000:.1f} GW connected,"
        f" {fut_mw.sum() / 1000:.1f} GW contracted to connect on {fut['Project ID'].nunique()} projects not built"
    )
    st = fut.assign(mw=fut_mw).groupby("Project Status").mw.sum().sort_values(ascending=False) / 1000
    print("    by status (GW): " + ", ".join(f"{k} {v:.1f}" for k, v in st.items()))
    gate = fut.assign(mw=fut_mw, gate=fut["Gate"].map({1.0: "Gate 1", 2.0: "Gate 2"}).fillna("none"))
    gs = gate.groupby("gate").mw.sum() / 1000
    print("    by gate (GW): " + ", ".join(f"{k} {v:.1f}" for k, v in gs.items()))
    yr = fut.assign(mw=fut_mw, y=fut["MW Effective From"].dt.year)
    print(f"    contracted to take effect in 2030 or later: {pct(yr[yr.y >= 2030].mw.sum() / yr.mw.sum())}")
    kind = fut.assign(mw=fut_mw).groupby(fut["Plant Type"].str.contains("Energy Storage", na=False)).mw.sum() / 1000
    print(f"    with storage in the plant type: {kind.get(True, 0):.1f} GW, without: {kind.get(False, 0):.1f} GW")

    results["logits"] = logits
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    for key in ("us_curves", "gb_curves", "us_curves_mw", "gb_curves_mw"):
        results[key].pop("inc", None)
    pd.to_pickle(results, out / "results.pkl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
