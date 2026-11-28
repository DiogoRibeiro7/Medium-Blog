"""Every number in the article, from the pinned inputs in data/external/.

    python analysis.py > output.txt     # the committed reference output
    python analysis.py --quick          # 99 bootstrap draws instead of 999 (for development only)

Writes results/results.json (not committed), which figures.py reads.

The conjecture under test (the author's): the postwar social contract started to come apart around
the 1964 Civil Rights Act and came apart much faster under Thatcher (from 1979) and Reagan (from
1981). With windows set around those dates (fixed after a first look at the data, not registered in advance), it predicts:

  P1  American measures of political cohesion turn in the mid-1960s (1964-1970).
  P2  Measures of the economic settlement do not turn then, but do turn around 1977-1985, when
      measured as the gap between the United States or Britain and continental and Nordic Europe.
  P3  After the turn, the United States and Britain drift away from Europe further than a
      synthetic Europe fitted on the years before the turn would predict, and by more than
      placebo "treatments" of the European countries themselves.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import core
import panel

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

INDICATORS = {
    "top1": {
        "label": "top 1% share of pre-tax national income",
        "unit": "points",
        "first": 1960,
        "last": 2017,
    },
    "union": {
        "label": "trade union density",
        "unit": "points",
        "first": 1960,
        "last": 2019,
    },
    "life": {
        "label": "life expectancy at birth",
        "unit": "years",
        "first": 1960,
        "last": 2019,
    },
    "wage": {
        "label": "adjusted wage share of GDP",
        "unit": "points",
        "first": 1960,
        "last": 2019,
    },
    "unemp": {
        "label": "unemployment rate",
        "unit": "points",
        "first": 1971,
        "last": 2019,
    },
}
TURN = {"GBR": 1979, "USA": 1981}
WINDOW_1964 = (1964, 1970)
WINDOW_TURN = (1977, 1985)
MAX_GAP = 3  # interior gaps of up to three years are filled by linear interpolation

# Direction the conjecture predicts for the gap (country minus Europe) after the turn.
PREDICTED_SIGN = {"top1": 1, "union": -1, "life": -1, "wage": -1, "unemp": 1}

POLITICAL = {
    "trust_gov": {
        "label": "trusts the federal government most of the time or always (all adults)",
        "first": 1958,
        "last": 2012,
    },
    "dem_black": {
        "label": "Black Americans identifying as Democrats",
        "first": 1952,
        "last": 2016,
    },
    "south_gap": {
        "label": "Democratic identification, white Southerners minus white non-Southerners",
        "first": 1952,
        "last": 2016,
    },
    "vote_white_south": {
        "label": "Democratic share of the two-party presidential vote, white Southerners",
        "first": 1952,
        "last": 2016,
    },
}


def fill_short_gaps(s: pd.Series, max_gap: int = MAX_GAP) -> pd.Series:
    """Linear interpolation of interior runs of missing years no longer than max_gap; longer runs stay missing."""
    filled = s.interpolate(limit_area="inside")
    run_id = s.notna().cumsum()
    run_len = s.isna().groupby(run_id).transform("sum")
    too_long = s.isna() & (run_len > max_gap)
    return filled.mask(too_long)


def interpolated(panel_df: pd.DataFrame, var: str, first: int, last: int) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    w = panel_df[var].unstack("c").reindex(range(first, last + 1))
    filled = w.apply(fill_short_gaps)
    cells = [(c, int(y)) for c in w.columns for y in w.index if pd.isna(w.at[y, c]) and pd.notna(filled.at[y, c])]
    return filled, cells


def in_window(year: float, window: tuple[int, int]) -> bool:
    return window[0] <= year <= window[1]


def kink_summary(y: np.ndarray, t: np.ndarray, reps: int, seed: int, trim: float, min_gap: int) -> dict:
    """Point estimates for 0, 1 and 2 kinks, and sieve-bootstrap draws of the kink dates."""
    fits = [core.fit_kinks(y, t, m, trim, min_gap) for m in (0, 1, 2)]
    b1 = core.bootstrap_kinks_fast(y, t, 1, reps=reps, seed=seed, trim=trim, min_gap=min_gap)
    b2 = core.bootstrap_kinks_fast(y, t, 2, reps=reps, seed=seed + 1, trim=trim, min_gap=min_gap)
    pval = core.bootstrap_no_kink_pvalue(y, t, reps=reps, seed=seed + 2, trim=trim)
    return summarise(fits, b1, b2) | {"p_no_kink": pval}


def summarise(fits: list, b1: np.ndarray, b2: np.ndarray) -> dict:
    lo, hi = np.percentile(b1[:, 0], [5, 95])
    s2 = fits[2].slopes()
    return {
        "kink1": fits[1].kinks[0],
        "kink1_ci90": [float(lo), float(hi)],
        "slopes1": fits[1].slopes(),
        "kinks2": list(fits[2].kinks),
        "slopes2": s2,
        "changes2": [s2[1] - s2[0], s2[2] - s2[1]],
        "bic": [f.bic for f in fits],
        "best_m": int(np.argmin([f.bic for f in fits])),
        "p_turn_1964": core.turn_probability(b2, WINDOW_1964),
        "p_turn_1980": core.turn_probability(b2, WINDOW_TURN),
        "boot_kinks2": b2.tolist(),
    }


def economic_tests(p: pd.DataFrame, reps: int) -> dict:
    out = {}
    seed = 100
    for var, spec in INDICATORS.items():
        first, last = spec["first"], spec["last"]
        w, filled = interpolated(p, var, first, last)
        group = [c for c in panel.EUROPE if c in w.columns and w[c].notna().all()]
        europe = w[group].mean(axis=1)
        t = np.arange(first, last + 1)
        used = set(group) | set(panel.TREATED)
        filled = [(c, y) for c, y in filled if c in used and pd.notna(w.at[y, c])]
        res = {
            "group": group,
            "filled": filled,
            "europe": europe.round(4).tolist(),
            "years": t.tolist(),
            "countries": {},
        }
        seed += 7
        res["europe_kinks"] = kink_summary(europe.to_numpy(), t, reps, seed, trim=0.15, min_gap=6)
        for c in panel.TREATED:
            series = w[c]
            entry = {"level": series.round(4).tolist()}
            if series.isna().any():
                entry["testable"] = False
                entry["missing"] = [int(y) for y in series[series.isna()].index]
                res["countries"][c] = entry
                continue
            entry["testable"] = True
            gap = (series - europe).to_numpy()
            entry["gap"] = gap.round(4).tolist()
            seed += 10
            entry["gap_kinks"] = kink_summary(gap, t, reps, seed, trim=0.15, min_gap=6)
            lv = [core.fit_kinks(series.to_numpy(), t, m) for m in (1, 2)]
            entry["level_kink1"] = lv[0].kinks[0]
            entry["level_kinks2"] = list(lv[1].kinks)
            # synthetic Europe fitted on the years before the turn
            turn = TURN[c]
            pre = t < turn
            main, placebos, pval = core.placebo_rank(series.to_numpy(), w[group].to_numpy(), pre)
            post = t >= turn
            last10 = t > last - 10
            entry["synth"] = {
                "turn": turn,
                "weights": {g: round(float(x), 4) for g, x in zip(group, main.weights, strict=True) if x > 0.005},
                "pre_rmspe": main.pre_rmspe,
                "post_rmspe": main.post_rmspe,
                "ratio": main.ratio,
                "gap_post_mean": float(main.gap[post].mean()),
                "gap_last10_mean": float(main.gap[last10].mean()),
                "gap_last": float(main.gap[-1]),
                "gap_path": main.gap.round(4).tolist(),
                "placebo_paths": {g: pl.gap.round(4).tolist() for g, pl in zip(group, placebos, strict=True)},
                "placebo_pre_rmspe": {g: pl.pre_rmspe for g, pl in zip(group, placebos, strict=True)},
                "placebo_ratios": {g: pl.ratio for g, pl in zip(group, placebos, strict=True)},
                "p_value": pval,
                "min_p": 1 / (1 + len(group)),
            }
            entry["synth"] |= placebo_variants(main, placebos, post, last10)
            # simple difference in differences against the European average
            pre_win = (t >= 1970) & (t < turn)
            entry["did"] = {
                "gap_pre_1970": float(gap[pre_win].mean()),
                "gap_post": float(gap[post].mean()),
                "gap_last10": float(gap[last10].mean()),
                "change_post": float(gap[post].mean() - gap[pre_win].mean()),
                "change_last10": float(gap[last10].mean() - gap[pre_win].mean()),
            }
            # leave one European country out of the average: does the single kink move?
            loo = {}
            for g in group:
                others = [x for x in group if x != g]
                gg = (series - w[others].mean(axis=1)).to_numpy()
                loo[g] = core.fit_kinks(gg, t, 1).kinks[0]
            entry["loo_kink1"] = loo
            res["countries"][c] = entry
        out[var] = res
    return out


def placebo_variants(
    main: core.SynthResult,
    placebos: list[core.SynthResult],
    post: np.ndarray,
    last10: np.ndarray,
) -> dict:
    """Two further permutation p-values.

    ratio_2x: the RMSPE-ratio rank, keeping only placebos whose pre-turn fit is no worse than twice the
              treated unit's (a placebo that was never matched can show a large gap by construction).
    size_2x:  the rank of the absolute mean gap over the last ten years, same placebos.
    """
    keep = [pl for pl in placebos if pl.pre_rmspe <= 2 * main.pre_rmspe]
    ratios = np.array([pl.ratio for pl in keep])
    sizes = np.array([abs(pl.gap[last10].mean()) for pl in keep])
    size = abs(main.gap[last10].mean())
    return {
        "n_placebos_2x": len(keep),
        "p_ratio_2x": (1 + int(np.sum(ratios >= main.ratio))) / (1 + len(keep)),
        "p_size_2x": (1 + int(np.sum(sizes >= size))) / (1 + len(keep)),
    }


def latest_values(p: pd.DataFrame, groups: dict[str, list[str]]) -> dict:
    """Most recent year with data for the United States, the United Kingdom and every European country of the group."""
    out = {}
    for var, group in groups.items():
        w = p[var].unstack("c")
        cols = panel.TREATED + group
        complete = w[cols].dropna()
        if complete.empty:
            continue
        y = int(complete.index.max())
        out[var] = {
            "year": y,
            "USA": float(w.at[y, "USA"]),
            "GBR": float(w.at[y, "GBR"]),
            "Europe": float(w.loc[y, group].mean()),
        }
    return out


def top1_fiscal_check(p: pd.DataFrame) -> dict:
    """Same single-kink test on the fiscal-income top 1% shares (World Wealth and Income Database 2018)."""
    out = {}
    w, _ = interpolated(p, "top1_fisc", 1960, 2010)
    group = [c for c in panel.EUROPE if c in w.columns and w[c].notna().all()]
    t = np.arange(1960, 2011)
    europe = w[group].mean(axis=1)
    for c in panel.TREATED:
        s = w[c]
        if s.isna().any():
            out[c] = {"testable": False, "missing": [int(y) for y in s[s.isna()].index]}
            continue
        out[c] = {
            "testable": True,
            "gap_kink1": core.fit_kinks((s - europe).to_numpy(), t, 1).kinks[0],
            "level_kink1": core.fit_kinks(s.to_numpy(), t, 1).kinks[0],
        }
    out["group"] = group
    return out


# ---------------------------------------------------------------- the American surveys


def survey_arrays(d: pd.DataFrame) -> dict:
    """Per year and series: the 0/1 values and the weights of the respondents who answered."""
    groups = panel.ANES_GROUPS
    spec = {
        "trust_gov": ("all", "trust_gov"),
        "dem_black": ("black", "dem"),
        "dem_white_south": ("white_south", "dem"),
        "dem_white_nonsouth": ("white_nonsouth", "dem"),
        "vote_white_south": ("white_south", "dem_vote"),
        "trust_black": ("black", "trust_gov"),
        "trust_white_south": ("white_south", "trust_gov"),
        "trust_white_nonsouth": ("white_nonsouth", "trust_gov"),
    }
    arrays = {}
    for name, (grp, col) in spec.items():
        sub = groups[grp](d)
        per_year = {}
        for y, g in sub.groupby("year"):
            g = g[[col, "w"]].dropna()
            g = g[g.w > 0]
            if len(g) >= 30:
                per_year[int(y)] = (g[col].to_numpy(), g.w.to_numpy())
        arrays[name] = per_year
    return arrays


def shares_from_arrays(arrays: dict, rng: np.random.Generator | None = None) -> dict[str, pd.Series]:
    out = {}
    for name, per_year in arrays.items():
        vals = {}
        for y, (x, w) in per_year.items():
            if rng is not None:
                idx = rng.integers(0, len(x), len(x))
                x, w = x[idx], w[idx]
            vals[y] = float(np.average(x, weights=w))
        out[name] = pd.Series(vals).sort_index()
    out["south_gap"] = (out["dem_white_south"] - out["dem_white_nonsouth"]).dropna()
    return out


def political_tests(reps: int) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = panel.read_anes()
    arrays = survey_arrays(d)
    point = shares_from_arrays(arrays)
    rng = np.random.default_rng(2026)
    draws = {k: [] for k in POLITICAL}
    for _ in range(reps):
        b = shares_from_arrays(arrays, rng)
        for k, spec in POLITICAL.items():
            draws[k].append(b[k].loc[spec["first"] : spec["last"]].to_numpy())
    out = {}
    for k, spec in POLITICAL.items():
        s = point[k].loc[spec["first"] : spec["last"]]
        t, y = s.index.to_numpy(), s.to_numpy()
        fits = [core.fit_kinks(y, t, m, trim=0.05, min_gap=6) for m in (0, 1, 2)]
        ys = np.column_stack(draws[k])
        b1 = core.KinkGrid(t, 1, trim=0.05).best(ys)
        b2 = core.KinkGrid(t, 2, trim=0.05, min_gap=6).best(ys)
        out[k] = {"years": t.tolist(), "values": y.round(4).tolist()} | summarise(fits, b1, b2)
    # unweighted check of the headline trust numbers
    unweighted = {}
    for y in (1958, 1964, 1980, 1984, 2012):
        g = d[(d.year == y)].trust_gov.dropna()
        unweighted[y] = float(g.mean())
    out["trust_unweighted"] = unweighted
    out["series"] = {k: {int(y): round(float(v), 4) for y, v in s.items()} for k, s in point.items()}
    out["n_respondents"] = int(d.shape[0])
    return out


# ---------------------------------------------------------------- report


def fmt_ci(ci: list[float]) -> str:
    return f"{ci[0]:.0f}-{ci[1]:.0f}"


def report(
    eco: dict,
    pol: dict,
    fisc: dict,
    gss: pd.Series,
    p: pd.DataFrame,
    reps: int,
    latest: dict,
) -> None:
    print("# Social contract break dates: reference output")
    print(f"# bootstrap draws per test: {reps}")
    print()
    print("## Panel")
    for var, res in eco.items():
        spec = INDICATORS[var]
        print(f"{var}: {spec['label']}, {spec['first']}-{spec['last']}; European group ({len(res['group'])}): {', '.join(res['group'])}")
        if res["filled"]:
            print(f"  interpolated cells: {', '.join(f'{c} {y}' for c, y in res['filled'])}")
    print()

    print("## Levels (United States, United Kingdom, European average)")
    for var, res in eco.items():
        years = res["years"]
        w0 = p[var].unstack("c")
        for y in (1960, 1964, 1971, 1979, 1990, 2000, 2007, years[-1]):
            if y not in years:
                continue
            i = years.index(y)
            us = res["countries"]["USA"]["level"][i]
            uk = res["countries"]["GBR"]["level"][i]
            eu = res["europe"][i]
            uk_s = "n/a" if uk is None or (isinstance(uk, float) and np.isnan(uk)) else f"{uk:.1f}"
            print(f"{var} {y}: USA {us:.1f}  GBR {uk_s}  Europe {eu:.1f}")
        if var == "union":
            print(
                "union change 1979 -> 1994: "
                + ", ".join(f"{c} {w0.at[1979, c]:.1f}->{w0.at[1994, c]:.1f} ({w0.at[1994, c] - w0.at[1979, c]:+.1f})" for c in panel.COUNTRIES)
            )
        if var == "life":
            gap = res["countries"]["USA"]["gap"]
            print("life USA minus Europe: " + ", ".join(f"{y} {gap[years.index(y)]:+.2f}" for y in (1960, 1968, 1969, 1979, 1990, 2000, 2010, 2019)))
        if var == "top1":
            for c in panel.TREATED:
                lv = pd.Series(res["countries"][c]["level"], index=years).loc[1960:1985]
                print(f"top1 {c} lowest value 1960-1985: {lv.min():.1f} in {int(lv.idxmin())}")
        # European countries in the first and last year
        w = p[var].unstack("c")
        print(
            f"{var} European countries {years[0]} -> {years[-1]}: "
            + ", ".join(f"{c} {w.at[years[0], c]:.1f}->{w.at[years[-1], c]:.1f}" for c in res["group"])
        )
    print()

    print("## Stage 1: the American political series (ANES cumulative file)")
    print(f"respondents in the file: {pol['n_respondents']}")
    s = pol["series"]
    for k in (
        "trust_gov",
        "trust_black",
        "trust_white_south",
        "trust_white_nonsouth",
        "dem_black",
        "dem_white_south",
        "dem_white_nonsouth",
        "south_gap",
        "vote_white_south",
    ):
        vals = s[k]
        picks = sorted(vals)
        print(f"{k}: " + ", ".join(f"{y} {100 * vals[y]:.1f}" for y in picks))
    print("trust_gov unweighted: " + ", ".join(f"{y} {100 * v:.1f}" for y, v in pol["trust_unweighted"].items()))
    for k, spec in POLITICAL.items():
        r = pol[k]
        print(
            f"{k} ({spec['label']}): single kink {r['kink1']} (90% respondent bootstrap {fmt_ci(r['kink1_ci90'])}); "
            f"slopes {100 * r['slopes1'][0]:.2f} -> {100 * r['slopes1'][1]:.2f} points a year; "
            f"two kinks {r['kinks2']} slopes {', '.join(f'{100 * x:.2f}' for x in r['slopes2'])}; "
            f"BIC choice {r['best_m']} kink(s); P(turn in 1964-1970) {r['p_turn_1964']:.2f}, P(turn in 1977-1985) {r['p_turn_1980']:.2f}"
        )
    print()

    print("## GSS: share saying most people can be trusted")
    print(", ".join(f"{y} {v:.1f}" for y, v in gss.items() if y in (1972, 1973, 1984, 1990, 2000, 2010, 2018)))
    t = gss.index.to_numpy()
    f1 = core.fit_kinks(gss.to_numpy(), t, 1, trim=0.1)
    f0 = core.fit_kinks(gss.to_numpy(), t, 0)
    print(
        f"linear trend {f0.slopes()[0]:.3f} points a year; single kink {f1.kinks[0]} slopes {f1.slopes()[0]:.3f} -> {f1.slopes()[1]:.3f}; BIC 0/1 kinks {f0.bic:.1f} / {f1.bic:.1f}"
    )
    print()

    print("## Stage 2: gaps against Europe (country minus European average)")
    for var, res in eco.items():
        for c in panel.TREATED:
            e = res["countries"][c]
            if not e["testable"]:
                print(f"{var} {c}: not testable, missing {e['missing']}")
                continue
            k = e["gap_kinks"]
            print(
                f"{var} {c}: single kink {k['kink1']} (90% sieve bootstrap {fmt_ci(k['kink1_ci90'])}), slopes {k['slopes1'][0]:.3f} -> {k['slopes1'][1]:.3f} a year; "
                f"p(no kink) {k['p_no_kink']:.3f}; two kinks {k['kinks2']} slopes {', '.join(f'{x:.3f}' for x in k['slopes2'])}; BIC choice {k['best_m']}; "
                f"P(turn in 1964-1970) {k['p_turn_1964']:.2f}, P(turn in 1977-1985) {k['p_turn_1980']:.2f}"
            )
            print(f"   level kink {e['level_kink1']}; two level kinks {e['level_kinks2']}; leave-one-out gap kinks {e['loo_kink1']}")
            d = e["did"]
            print(
                f"   gap vs European average: 1970-{TURN[c] - 1} {d['gap_pre_1970']:.2f}, {TURN[c]}-{res['years'][-1]} {d['gap_post']:.2f}, last ten years {d['gap_last10']:.2f}; "
                f"change {d['change_post']:+.2f} (post), {d['change_last10']:+.2f} (last ten years)"
            )
            sy = e["synth"]
            weights = ", ".join(f"{g} {x:.2f}" for g, x in sorted(sy["weights"].items(), key=lambda kv: -kv[1]))
            print(
                f"   synthetic Europe (fit {res['years'][0]}-{sy['turn'] - 1}): weights {weights}; pre-RMSPE {sy['pre_rmspe']:.2f}; "
                f"gap after {sy['turn']} {sy['gap_post_mean']:+.2f}, last ten years {sy['gap_last10_mean']:+.2f}, final year {sy['gap_last']:+.2f}; "
                f"post/pre RMSPE ratio {sy['ratio']:.1f}; placebo p {sy['p_value']:.3f} (smallest possible {sy['min_p']:.3f})"
            )
            print(
                f"   placebos with a pre-turn fit within twice the treated fit: {sy['n_placebos_2x']}; ratio p {sy['p_ratio_2x']:.3f}; "
                f"size-of-gap p {sy['p_size_2x']:.3f}"
            )
    print()

    print("## Latest year with data for all three (descriptive, outside the test windows)")
    for var, v in latest.items():
        print(f"{var} {v['year']}: USA {v['USA']:.1f}  GBR {v['GBR']:.1f}  Europe {v['Europe']:.1f}")
    print()

    print("## Check: fiscal-income top 1% shares (World Wealth and Income Database 2018), 1960-2010")
    print(f"European group: {', '.join(fisc['group'])}")
    for c in panel.TREATED:
        f = fisc[c]
        if f["testable"]:
            print(f"{c}: gap kink {f['gap_kink1']}, level kink {f['level_kink1']}")
        else:
            print(f"{c}: not testable, missing {f['missing']}")
    print()

    print("## Europe's own turns (European average, levels)")
    for var, res in eco.items():
        k = res["europe_kinks"]
        print(
            f"{var} Europe: two kinks {k['kinks2']} slopes {', '.join(f'{x:.3f}' for x in k['slopes2'])}; single kink {k['kink1']} ({fmt_ci(k['kink1_ci90'])}); "
            f"P(turn in 1964-1970) {k['p_turn_1964']:.2f}, P(turn in 1977-1985) {k['p_turn_1980']:.2f}"
        )
    print()

    print("## United Kingdom life expectancy (descriptive; OECD series has gaps before 1980)")
    res = eco["life"]
    for y in (1960, 1961, 1970, 1971, 1980, 1990, 2000, 2010, 2019):
        i = res["years"].index(y)
        uk = res["countries"]["GBR"]["level"][i]
        if uk is None or np.isnan(uk):
            continue
        print(f"life GBR {y}: {uk:.1f}, Europe {res['europe'][i]:.1f}, gap {uk - res['europe'][i]:+.2f}")
    print()

    print("## Scorecard (P(turn) = share of bootstrap draws of the two-kink model with a kink inside the window)")
    print("P1, American political series, predicted to turn in 1964-1970:")
    for k in POLITICAL:
        r = pol[k]
        print(f"  {k}: P(turn 1964-1970) {r['p_turn_1964']:.2f}; P(turn 1977-1985) {r['p_turn_1980']:.2f}; two kinks {r['kinks2']}")
    print("P2, economic gaps against Europe, predicted not to turn in 1964-1970 but to turn in 1977-1985, in the stated direction:")
    for var, res in eco.items():
        for c in panel.TREATED:
            e = res["countries"][c]
            if not e["testable"]:
                continue
            k = e["gap_kinks"]
            sign = []
            for kk, ch in zip(k["kinks2"], k["changes2"], strict=True):
                if in_window(kk, WINDOW_TURN):
                    ok = (ch > 0) == (PREDICTED_SIGN[var] > 0)
                    sign.append(f"kink {kk} slope change {ch:+.3f} ({'predicted direction' if ok else 'opposite direction'})")
            print(
                f"  {var} {c}: P(turn 1964-1970) {k['p_turn_1964']:.2f}; P(turn 1977-1985) {k['p_turn_1980']:.2f}; "
                + ("; ".join(sign) if sign else "no point-estimate kink in 1977-1985")
            )
    print("P3, synthetic Europe, placebo p-values (post/pre RMSPE ratio rank):")
    for var, res in eco.items():
        for c in panel.TREATED:
            e = res["countries"][c]
            if not e["testable"]:
                continue
            sy = e["synth"]
            ok = (sy["gap_last10_mean"] > 0) == (PREDICTED_SIGN[var] > 0)
            print(
                f"  {var} {c}: gap last ten years {sy['gap_last10_mean']:+.2f} ({'predicted direction' if ok else 'opposite direction'}); "
                f"p {sy['p_value']:.3f} of a smallest possible {sy['min_p']:.3f}; within-2x ratio p {sy['p_ratio_2x']:.3f}, size p {sy['p_size_2x']:.3f}"
            )


def to_jsonable(x):
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    reps = 99 if args.quick else 999
    p = panel.build_panel()
    eco = economic_tests(p, reps)
    fisc = top1_fiscal_check(p)
    pol = political_tests(199 if args.quick else 999)
    gss = panel.read_gss_trust()
    latest = latest_values(p, {var: res["group"] for var, res in eco.items()})
    report(eco, pol, fisc, gss, p, reps, latest)
    RESULTS.mkdir(exist_ok=True)
    blob = {
        "latest": latest,
        "economic": eco,
        "political": pol,
        "fiscal": fisc,
        "gss": {int(k): float(v) for k, v in gss.items()},
        "reps": reps,
    }
    (RESULTS / "results.json").write_text(json.dumps(to_jsonable(blob)))


if __name__ == "__main__":
    main()
