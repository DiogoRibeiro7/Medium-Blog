"""Write every number quoted in the article to output.txt."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
DER = HERE / "data" / "derived"
RAW = HERE / "data" / "raw"
OUTPUT = HERE / "output.txt"
POST = ["FL", "GA", "LA", "OK", "SC", "TN", "TX", "UT"]


def rounded(o, nd=3):
    """Round every float in a nested structure, so the summary does not change with platform noise."""
    if isinstance(o, float):
        return round(o, nd)
    if isinstance(o, dict):
        return {k: rounded(v, nd) for k, v in o.items()}
    if isinstance(o, list):
        return [rounded(v, nd) for v in o]
    return o


def f(x, nd=1, sign=False):
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}")


def main() -> str:
    vs = json.loads((RES / "summary_votes_seats.json").read_text())
    ca = json.loads((RES / "causal_summary.json").read_text())
    cf = json.loads((RES / "counterfactual_2026.json").read_text())
    se = json.loads((RES / "sensitivity.json").read_text())
    dist = pd.read_csv(DER / "house_districts_raw_1972_2024.csv")
    seats = dist.groupby("year")["winner"].value_counts().unstack(fill_value=0)
    L = []
    L.append("DATA")
    L.append(f"district rows 1972-2024: {len(dist)}; elections: {dist.year.nunique()}")
    L.append("seats by year (D/R/I): " + "; ".join(
        f"{y} {r.get('D', 0)}/{r.get('R', 0)}/{r.get('I', 0)}" for y, r in seats.iterrows()))
    L.append(f"uncontested districts by year: " + "; ".join(
        f"{y} {int((~g.contested).sum())}" for y, g in dist.groupby("year")))
    L.append("")
    L.append("THE POST'S EIGHT STATES, 2026 (final count, 15 Dec 2026)")
    for r in vs["post_check"]:
        L.append(f"{r['state_po']}: vote {r['vote_pct']}% (post {r['post_vote']}%), seats {r['dem_seats']}/{r['seats']} = "
                 f"{r['seat_pct']}% (post {r['post_seat']}%), symmetric curve {r['expected_dem_seats_symmetric']} seats, "
                 f"proportional {r['proportional_dem_seats']}, gap {f(r['bonus_seats'], 1, True)}, drawer {r['drawer']}")
    L.append(f"sum of gaps, eight states: {f(vs['post_states_bonus_seats'], 1, True)} seats")
    L.append(f"pooled responsiveness rho (year intercepts): {vs['rho_pooled']:.3f}")
    L.append("")
    L.append("2026 INPUTS: FINAL COUNT (15 DEC) AGAINST THE UNOFFICIAL COUNT OF 17 NOV")
    new = pd.read_csv(RAW / "statewide_2026-12-15.csv").set_index("state_po")
    old = pd.read_csv(RAW / "statewide_2026-11-17_unofficial.csv").set_index("state_po")
    share = lambda t: 100 * t.dem_votes / (t.dem_votes + t.rep_votes)
    sn, so = share(new), share(old)
    moved = (sn - so).dropna()
    L.append(f"states: {len(new)}; seats {int(new.dem_seats.sum())} D, {int(new.rep_seats.sum())} R, "
             f"{int(new.pending_seats.sum())} pending; with vote totals: {int(new.dem_votes.notna().sum())} "
             f"(17 Nov: {int(old.dem_votes.notna().sum())}); seat counts changed: "
             f"{int(((new.dem_seats - old.dem_seats) != 0).sum())}")
    L.append("two-party D share moved by 0.2+ points: " + "; ".join(
        f"{st} {so[st]:.1f}->{sn[st]:.1f}" for st in moved[moved.abs() >= 0.2].sort_values().index))
    L.append("post's states, D share 17 Nov -> 15 Dec: " + "; ".join(f"{st} {so[st]:.1f}->{sn[st]:.1f}" for st in POST))
    L.append("certification recorded: " + "; ".join(f"{st}: {c}" for st, c in new.certification.items() if c != "not checked"))
    nat = pd.read_csv(RAW / "national_2026-12-15.csv").iloc[0]
    L.append(f"national 2026 House vote ({nat.as_of}): D {nat.dem_votes:,}, R {nat.rep_votes:,}, "
             f"two-party D share {100 * nat.dem_votes / (nat.dem_votes + nat.rep_votes):.1f}%")
    L.append("")
    L.append("CROSS-STATE CURVE BY YEAR (Democratic seat share at a 50/50 vote; responsiveness)")
    for r in vs["curves"]:
        L.append(f"{r['year']}: {100 * (0.5 + r['bias_at_50']):.1f}% [{100 * (0.5 + r['bias_lo']):.1f}, "
                 f"{100 * (0.5 + r['bias_hi']):.1f}], rho {r['rho']:.2f}, states {r['n_states']}")
    L.append("")
    L.append("NATIONAL UNIFORM-SWING BIAS (seats above 217.5 at 50/50; D vote needed for 218)")
    for r in vs["national"]:
        L.append(f"{r['year']}: {f(r['bias_seats'], 1, True)}; national D share {100 * r['v_nat']:.1f}%; "
                 f"needed {100 * r['dem_vote_needed_for_majority']:.1f}%")
    L.append("")
    p = pd.read_csv(RES / "seat_bonus_state_year.csv")
    p = p[p.seats >= 2]
    p["grp"] = p.drawer.map({"R": "R", "D": "D", "Court": "N", "Commission": "N", "Split": "N"})
    p["us_seats"] = p.bias_us * p.seats
    t = p[p.year <= 2024].pivot_table(index="year", columns="grp", values="us_seats", aggfunc="sum")
    pooled = p[p.v.notna() & p.s.notna()]
    L.append(f"state-elections in the pooled responsiveness fit (2+ seats, 1972-2026): {len(pooled)}")
    q = p[(p.seats >= 5) & (p.year <= 2024)].sort_values(["state_po", "year"]).copy()
    for col in ["bonus_share", "bias_us"]:
        q["d_" + col] = q.groupby("state_po")[col].diff()
    dq = q[["d_bonus_share", "d_bias_us"]].dropna()
    L.append(f"correlation of election-to-election changes, seat bonus vs uniform-swing bias (5+ seats, to 2024): "
             f"{dq.corr().iloc[0, 1]:.3f} (n={len(dq)})")
    L.append("")
    L.append("STATE-LEVEL UNIFORM-SWING BIAS SUMMED BY DRAWER (seats)")
    for y, r in t.iterrows():
        L.append(f"{y}: D {r.get('D', float('nan')):+.1f}, neutral {r.get('N', float('nan')):+.1f}, R {r.get('R', float('nan')):+.1f}")
    b = p.pivot_table(index="year", columns="grp", values="bonus_seats", aggfunc="sum")
    L.append("SEAT BONUS VS CUBE-LAW CURVE SUMMED BY DRAWER (seats; state totals)")
    for y in [2012, 2016, 2018, 2022, 2024, 2026]:
        r = b.loc[y]
        L.append(f"{y}: D {r.get('D'):+.1f}, neutral {r.get('N'):+.1f}, R {r.get('R'):+.1f}, all {p[p.year == y].bonus_seats.sum():+.1f}")
    L.append("")
    sym = pd.read_csv(RES / "national_symmetry.csv")
    sym = sym[sym.year == 2024]
    L.append("2024 MAP AND ITS MIRROR (uniform national swing): " + "; ".join(
        f"{v}%: D {int(r.dem_seats)}, R {int(r.rep_seats_if_rep_had_this_vote)}"
        for v in [50, 56, 57] for r in sym[(100 * sym.dem_vote).round(1) == v].itertuples()))
    L.append("")
    L.append("ZERO SEATS WITH 41%: VOTES, SEATS AND MAPS IN THE SMALL RED STATES")
    pc = {r["state_po"]: r for r in vs["post_check"]}
    cfs = {r["state_po"]: r for r in cf["redraw_2026"]["by_state"]}
    for st in ["OK", "TN", "LA"]:
        r = pc[st]
        L.append(f"{st}: vote {r['vote_pct']}%, seats {r['dem_seats']}/{r['seats']}, proportional {r['proportional_dem_seats']}, "
                 f"symmetric {r['expected_dem_seats_symmetric']}; arithmetic of single-member seats (proportional - symmetric) "
                 f"{r['proportional_dem_seats'] - r['expected_dem_seats_symmetric']:.1f}; shortfall vs symmetric {f(r['bonus_seats'], 1, True)}; "
                 f"2024 map at the 2026 swing ({100 * cfs[st]['swing']:+.1f} pts): {cfs[st]['projected_old_map']} seats ({cfs[st]['status']})")
    b24 = p[(p.year == 2024) & p.state_po.isin(["OK", "TN", "NC", "AL", "TX", "LA", "SC"])].set_index("state_po")
    L.append("2024 uniform-swing bias at a tied statewide vote, seats: " + "; ".join(
        f"{st} {b24.loc[st, 'us_seats']:+.1f} of {int(b24.loc[st, 'seats'])} ({b24.loc[st, 'drawer']})" for st in b24.index))
    imp = pd.read_csv(DER / "house_districts_imputed_1972_2024.csv")
    for st in ["OK", "TN"]:
        g = imp[(imp.year == 2024) & (imp.state_po == st)].sort_values("district")
        sw = cfs[st]["swing"]
        L.append(f"{st} 2024 districts moved by the 2026 swing, D share: " + "; ".join(
            f"{int(r.district)} {100 * (r.v_imp_d + sw):.1f}%" for r in g.itertuples()))
    L.append("")
    L.append("CAUSAL: TWO-WAY FIXED EFFECTS (points of the delegation; 95% CI; states clustered)")
    for k, v in ca.items():
        if k.startswith("twfe"):
            L.append(f"{v['label']}: R {v['R']:+.2f} [{v['R_lo']:+.2f}, {v['R_hi']:+.2f}] p={v['R_p']:.3f}; "
                     f"D {v['D']:+.2f} [{v['D_lo']:+.2f}, {v['D_hi']:+.2f}] p={v['D_p']:.3f}; n={v['n']}, states={v['states']}")
    L.append("CAUSAL: STACKED EVENT STUDY (uniform-swing bias)")
    for k in ["event_us_all", "event_us_post1992", "event_us_pre1992", "event_us_no_low", "event_bonus_all"]:
        e = ca[k]
        L.append(f"{k}: toward D {e['dk_pos']['coef']:+.2f} [{e['dk_pos']['lo']:+.2f}, {e['dk_pos']['hi']:+.2f}], "
                 f"toward R {-e['dk_neg']['coef']:+.2f} [{-e['dk_neg']['hi']:+.2f}, {-e['dk_neg']['lo']:+.2f}] "
                 f"(signed as change in D bias), pre-trend {e['pre_trend_dk']['coef']:+.2f} "
                 f"[{e['pre_trend_dk']['lo']:+.2f}, {e['pre_trend_dk']['hi']:+.2f}]; events toward R {e['n_events_toward_R']}, toward D {e['n_events_toward_D']}")
    ev = pd.read_csv(RES / "event_study_coefs.csv")
    ev92 = pd.read_csv(RES / "event_study_coefs_post1992.csv")
    for name, df in [("all events", ev), ("from 1992", ev92)]:
        L.append(f"event-time coefficients, {name}: " + "; ".join(
            f"k={int(r.k_rel)} {r.coef:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}] n={int(r.n)}" for r in df.itertuples()))
    rows = pd.read_csv(RES / "event_study_rows.csv")
    L.append(f"events: {rows[['state_po', 't0']].drop_duplicates().shape[0]} new plans, "
             f"{rows[rows.dk != 0][['state_po', 't0']].drop_duplicates().shape[0]} with a change in control")
    L.append("national implied seats (post-2000 TWFE x seats drawn): " + json.dumps(rounded(ca["national_sizes_post2000"])))
    L.append("sensitivity: " + json.dumps(rounded(se)))
    L.append("")
    L.append("2026: OLD MAP PROJECTED AT THE 2026 SWING")
    for k, v in cf.items():
        L.append(k + ": " + json.dumps(rounded({a: b for a, b in v.items() if a != "by_state"})))
    for r in cf["redraw_2026"]["by_state"]:
        if r["status"] == "redrawn":
            L.append(f"  {r['state_po']}: old map {r['projected_old_map']} D seats at swing {100 * r['swing']:+.1f} pts; actual {r['actual']}; gap {r['gap']:+d}")
    rb = ca["redraw_2026_bonus"]
    L.append(f"2024->2026 seat-bonus DiD, seven R redraws vs kept maps: {rb['R']:+.2f} pts "
             f"[{rb['R_lo']:+.2f}, {rb['R_hi']:+.2f}] HC1 p={rb['R_p_hc1']:.3f}, permutation p={rb['R_perm_p']:.3f}; "
             f"kept maps mean change {rb['control_mean_change']:+.2f}")
    pl = ca["placebo_2022_2024_bonus"]
    L.append(f"placebo 2022->2024 (TX, FL, OH, TN): {pl['R']:+.2f} [{pl['R_lo']:+.2f}, {pl['R_hi']:+.2f}] p={pl['p']:.2f}")
    txt = "\n".join(L) + "\n"
    OUTPUT.write_text(txt)
    return txt


if __name__ == "__main__":
    print(main())
