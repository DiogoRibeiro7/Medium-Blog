"""Print every number in the article and write results/results.json for the figures.

    python fetch.py                  # the panel, pinned and checked, into data/
    python analysis.py > output.txt  # about 20 seconds

Sections:
  1. Who controls the 114 first-division clubs of 2026/27 (big five and Liga Portugal)
  2. When the current controllers took control, and how
  3. Portugal: founding clubs and investors
  4. The members' majority as a stock: the arithmetic of one recapitalisation
  5. Simulation: members' majority under recurring losses (accept) and insolvency (refuse)
  6. Sensitivity: the members' cash, the noise of player trading, the trigger
  7. The contest for a Champions League place: how much of the prize is spent
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from model import Club, majority_buffer, median_time, share_by, simulate, tullock_symmetric

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "clubs.csv"
RES = HERE / "results"
N_PATHS, YEARS, SEED = 20_000, 20, 20261201
LEAGUES = ["Premier League", "LaLiga", "Serie A", "Bundesliga", "Ligue 1", "Liga Portugal"]
BIG5 = LEAGUES[:5]


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def group_of(r: pd.Series) -> str:
    """Seven groups for the figure: the controller class, with private split by nationality."""
    if r.controller_class == "private":
        if r.controller_type == "corporate":
            return "corporate"
        return "foreign private" if r.foreign == "yes" else "domestic private"
    return {"members": "members", "dispersed": "dispersed", "financial": "funds and investor groups", "state": "state funds", "court": "court"}[
        r.controller_class
    ]


def section_panel(d: pd.DataFrame, out: dict) -> None:
    print("1. WHO CONTROLS THE 114 FIRST-DIVISION CLUBS OF 2026/27")
    print(
        f"clubs: {len(d)}; verified in 2025-2026 sources: {(d.evidence == 'verified').sum()}; long-standing public record: {(d.evidence == 'record').sum()}"
    )
    tab = pd.crosstab(d.league, d.group).reindex(LEAGUES)
    order = ["members", "dispersed", "domestic private", "corporate", "foreign private", "funds and investor groups", "state funds", "court"]
    tab = tab.reindex(columns=[c for c in order if c in tab.columns], fill_value=0)
    print(tab.to_string())
    tot = d.group.value_counts().reindex(tab.columns).fillna(0).astype(int)
    print("all leagues:", ", ".join(f"{k} {v}" for k, v in tot.items()))
    b5 = d[d.league.isin(BIG5)]
    outside = d[d.league.isin(["Premier League", "LaLiga", "Serie A", "Ligue 1"])]
    fin_state_b5 = int(b5.controller_class.isin(["financial", "state"]).sum())
    print(f"big five (96 clubs): funds, investor groups or state funds in control: {fin_state_b5}")
    print(f"big five without the Bundesliga (78 clubs): controller foreign: {(outside.foreign == 'yes').sum()}")
    us = outside[(outside.foreign == "yes") & outside.owner_country.str.contains("USA")]
    print(f"  of which with a US controller (alone or jointly): {len(us)}")
    members = d[d.controller_class == "members"]
    print(
        f"member-controlled: {len(members)} ({', '.join(f'{lg} {n}' for lg, n in members.league.value_counts().reindex(LEAGUES).dropna().astype(int).items())})"
    )
    print(f"member-controlled outside Germany and Portugal: {', '.join(members[~members.league.isin(['Bundesliga', 'Liga Portugal'])].club)}")
    out["panel"] = {
        "table": {lg: {k: int(v) for k, v in row.items()} for lg, row in tab.iterrows()},
        "groups": list(tab.columns),
        "foreign_outside_bundesliga": int((outside.foreign == "yes").sum()),
        "fin_state_big5": fin_state_b5,
    }
    print()


def section_timing(d: pd.DataFrame, out: dict) -> None:
    print("2. WHEN THE CURRENT CONTROLLERS TOOK CONTROL, AND HOW")
    c = d[d.controller_class.isin(["private", "financial", "state", "court"])].copy()
    known = c[c.control_since.notna()].copy()
    known["year"] = known.control_since.astype(int)
    print(f"clubs with a private, financial, state or court controller: {len(c)}; year of control known: {len(known)}")
    for g in ["domestic private", "corporate", "foreign private", "funds and investor groups", "state funds", "court"]:
        k = known[known.group == g]
        if len(k):
            print(
                f"  {g:26s} n={len(k):2d}  median year {np.median(k.year):.0f}  earliest {k.year.min()}  latest {k.year.max()}  since 2020: {(k.year >= 2020).sum()}"
            )
    print(
        f"all: median year {np.median(known.year):.0f}; took control in 2020 or later: {(known.year >= 2020).sum()} of {len(known)}; in 2024 or later: {(known.year >= 2024).sum()}"
    )
    dom = known[known.group.isin(["domestic private", "corporate", "court"])]
    print(f"domestic owners as drawn in Figure 2 (private, corporate, court): n={len(dom)}, median year {np.median(dom.year):.0f}")
    fin = known[known.group == "funds and investor groups"]
    print(f"funds and investor groups: {len(fin)}; earliest {fin.year.min()}; took control in 2020 or later: {(fin.year >= 2020).sum()}")
    distress = c[c.distress_route == "yes"]
    print(f"current controllers that arrived through a distress route (lower bound): {len(distress)} of {len(c)}")
    for _, r in distress.sort_values("control_since").iterrows():
        print(f"  {r.club} ({r.league}, {int(r.control_since)}): {r.route}")
    out["timing"] = {
        "points": [
            {"club": r.club, "league": r.league, "group": r.group, "year": int(r.year), "distress": r.distress_route == "yes"}
            for _, r in known.sort_values("year").iterrows()
        ],
    }
    print()


def section_portugal(d: pd.DataFrame, out: dict) -> None:
    print("3. PORTUGAL: FOUNDING CLUBS AND INVESTORS")
    p = d[d.league == "Liga Portugal"]
    mem = p[p.controller_class == "members"]
    print(
        f"founding club in control: {len(mem)} of {len(p)} (single-shareholder SDUQ: {(mem.controller_type == 'members_sduq').sum()}; club majority in a SAD: {(mem.controller_type == 'members_club_majority_sad').sum()})"
    )
    minority = mem[mem.other_stakes.fillna("") != ""]
    print(f"  of which with an investor minority on record: {len(minority)} ({', '.join(minority.club)})")
    inv = p[p.controller_class != "members"]
    print(
        f"investor in control: {len(inv)}; foreign: {(inv.foreign == 'yes').sum()}; control taken in 2025 or 2026: {(inv.control_since.fillna(0) >= 2025).sum()}"
    )
    for _, r in inv.sort_values("control_since").iterrows():
        yr = "" if pd.isna(r.control_since) else int(r.control_since)
        print(f"  {r.club}: {r.controller} [{yr}]")
    print()


def section_buffer(out: dict) -> None:
    print("4. THE MEMBERS' MAJORITY AS A STOCK (Benfica SAD figures as the illustration)")
    b = Club()
    buf = majority_buffer(b.m0, b.S0)
    print(f"capital S0 = EUR {b.S0:.0f}m, founding club's share m0 = {pct(b.m0)}, equity at start EUR {b.E0:.0f}m")
    print(f"majority buffer (m0 - 1/2) x S0 = EUR {buf:.1f}m of nominal capital")
    for e in (b.theta * b.S0, 0.25 * b.S0, 0.0):
        s_red = max(e, b.floor_frac * b.S0)
        R = b.S0 - e
        need = max(0.0, (0.5 * (s_red + R) - b.m0 * s_red))
        print(
            f"equity EUR {e:5.1f}m: reduction to EUR {s_red:5.1f}m (buffer left EUR {majority_buffer(b.m0, s_red):4.1f}m), issue EUR {R:5.1f}m; "
            f"members' pro-rata share EUR {b.m0 * R:5.1f}m; to keep one half they must pay at least EUR {need:5.1f}m; with EUR {b.c:.0f}m their share becomes {pct((b.m0 * s_red + b.c) / (s_red + R))}"
        )
    out["buffer"] = {"buffer": buf}
    print()


def run(club: Club) -> dict:
    a = simulate(club, N_PATHS, YEARS, SEED, "accept")
    r = simulate(club, N_PATHS, YEARS, SEED, "refuse")
    return {
        "EX": club.mu + club.V * club.q,
        "recap10": share_by(a["first_recap"], 10),
        "lost10": share_by(a["lost"], 10),
        "lost20": share_by(a["lost"], 20),
        "med_lost": median_time(a["lost"], YEARS),
        "ins10": share_by(r["insolvent"], 10),
        "ins20": share_by(r["insolvent"], 20),
        "m20_median": float(np.median(a["m"][:, -1])),
        "paid_mean": float(a["paid"].mean()),
        "_a": a,
    }


def fmt_med(x: float | None) -> str:
    return "beyond 20" if x is None else f"{x:.0f}"


def section_sim(out: dict) -> dict:
    print("5. SIMULATION: RECURRING LOSSES, ONE-WAY DILUTION, OR INSOLVENCY")
    print(
        f"{N_PATHS} paths, {YEARS} seasons, seed {SEED}; Champions League money V = EUR 50m; trading noise sigma = EUR 35m; members' cash c = EUR 5m"
    )
    print("mu = yearly result without Champions League money; q = probability of a Champions League season; E[X] = mu + 50 q")
    grid = []
    base = None
    for mu in (-30.0, -15.0, 0.0):
        for q in (0.3, 0.6):
            res = run(Club(mu=mu, q=q))
            by_year = [float(np.mean((res["_a"]["lost"] > 0) & (res["_a"]["lost"] <= t))) for t in range(YEARS + 1)]
            grid.append({"mu": mu, "q": q, "lost_by_year": by_year, **{k: v for k, v in res.items() if not k.startswith("_")}})
            print(
                f"mu {mu:+5.0f} q {q:.1f} E[X] {res['EX']:+5.0f}: majority lost within 10 seasons {pct(res['lost10'])}, within 20 {pct(res['lost20'])} "
                f"(median season {fmt_med(res['med_lost'])}); members' median share after 20 {pct(res['m20_median'])}; "
                f"if they refuse every recapitalisation, insolvent within 10 {pct(res['ins10'])}, within 20 {pct(res['ins20'])}"
            )
            if mu == -15.0 and q == 0.3:
                base = res
    a = base["_a"]
    print(
        f"break-even case (E[X] = 0): first recapitalisation and loss of the majority happen in the same season on {pct(np.mean((a['lost'] > 0) & (a['lost'] == a['first_recap'])) / max(np.mean(a['lost'] > 0), 1e-12))} of the paths that lose it"
    )
    qs = np.quantile(a["m"], [0.1, 0.25, 0.5, 0.75, 0.9], axis=0)
    out["sim"] = {
        "grid": grid,
        "fan": {"q10": qs[0].tolist(), "q25": qs[1].tolist(), "q50": qs[2].tolist(), "q75": qs[3].tolist(), "q90": qs[4].tolist()},
        "years": YEARS,
    }
    rng = np.random.default_rng(7)
    idx = rng.choice(N_PATHS, 25, replace=False)
    out["sim"]["paths"] = a["m"][idx].tolist()
    out["sim"]["share_lost_by_year"] = [float(np.mean((a["lost"] > 0) & (a["lost"] <= t))) for t in range(YEARS + 1)]
    print()
    return base


def section_sensitivity(out: dict) -> None:
    print("6. SENSITIVITY (break-even case: mu = -15, q = 0.3)")
    rows = []
    for c in (0.0, 5.0, 10.0, 20.0, 1e9):
        res = run(Club(mu=-15.0, q=0.3, c=c))
        label = "pays its full share" if c > 1e6 else f"EUR {c:.0f}m"
        print(
            f"members' cash {label:>20s}: majority lost within 20 seasons {pct(res['lost20'])}; members' mean payment over 20 seasons EUR {res['paid_mean']:.1f}m"
        )
        rows.append({"c": label, "lost20": res["lost20"], "paid_mean": res["paid_mean"]})
    for s in (20.0, 50.0):
        res = run(Club(mu=-15.0, q=0.3, sigma=s))
        print(
            f"trading noise sigma EUR {s:.0f}m: majority lost within 10 {pct(res['lost10'])}, within 20 {pct(res['lost20'])}; refuse: insolvent within 20 {pct(res['ins20'])}"
        )
    res = run(Club(mu=-15.0, q=0.3, theta=0.0))
    print(f"recapitalise only when equity turns negative (theta = 0): majority lost within 10 {pct(res['lost10'])}, within 20 {pct(res['lost20'])}")
    res = run(Club(mu=-15.0, q=0.3, m0=0.85, E0=116.0))
    print(f"members start with 85% (theta = 0.5): majority lost within 10 {pct(res['lost10'])}, within 20 {pct(res['lost20'])}")
    out["sensitivity"] = rows
    print()


def section_contest(out: dict) -> None:
    print("7. THE CONTEST FOR A PLACE: SHARE OF THE PRIZE SPENT IN EQUILIBRIUM (Tullock)")
    V = 50.0
    table = {}
    for n in (2, 3, 4):
        cells = []
        for r in (0.5, 1.0, 1.5, 2.0):
            t = tullock_symmetric(n, r, V)
            cells.append(f"r={r}: {pct(t['dissipated'])}{'' if t['pure'] else ' (no pure equilibrium; full dissipation)'}")
        print(f"n = {n} clubs: " + "; ".join(cells))
    t = tullock_symmetric(3, 1.0, V)
    print(
        f"three clubs, r = 1, prize EUR {V:.0f}m: each spends EUR {t['each']:.1f}m, together EUR {t['total']:.1f}m; each expects to win EUR {V / 3:.1f}m, so expects to keep EUR {V / 3 - t['each']:.1f}m"
    )
    rs = np.linspace(0.05, 2.5, 99)
    for n in (2, 3, 4):
        table[str(n)] = [tullock_symmetric(n, float(r), 1.0)["dissipated"] for r in rs]
    out["contest"] = {"r": rs.tolist(), "dissipated": table}
    print()


def main() -> None:
    d = pd.read_csv(DATA)
    d["group"] = d.apply(group_of, axis=1)
    out: dict = {}
    section_panel(d, out)
    section_timing(d, out)
    section_portugal(d, out)
    section_buffer(out)
    section_sim(out)
    section_sensitivity(out)
    section_contest(out)
    RES.mkdir(exist_ok=True)
    (RES / "results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
