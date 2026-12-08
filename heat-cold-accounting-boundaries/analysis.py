"""Print every number the article uses (output.txt) and write results/results.json for figures.py.

    OPENBLAS_NUM_THREADS=1 python analysis.py > output.txt

Sections:
 1. Reconstruction of the published 854-city heat and cold deaths from the released curves.
 2. Where the cold deaths sit on the curve (moderate against extreme cold), with London aged 75-84.
 3. The warming counterfactual and the season boundary (summer heat only, summer net, full year).
 4. Size of the shift.
 5. The region boundary (Europe, four regions, the United Kingdom, countries) and the year boundary.
 6. The moderate-cold boundary: how much of the avoided cold comes from moderate days, and how much the
    moderate segment would have to shrink for the sign to flip.
 7. The measure boundary: deaths against years of life.
 8. A curve that moves with the climate (adaptation).
 9. The time boundary: more warming on top of today's.
10. The specification curve over all boundaries together.
11. The published numbers this is compared with (constants, not computed).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

import boundaries as B
import inputs

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

DELTA = 1.5  # central uniform warming shift between the counterfactual and the factual climate, degrees C
DELTA_GRID = (0.5, 0.75, 1.0, 1.5, 2.0, 2.5)
WEIGHT_GRID = tuple(np.round(np.linspace(0, 1, 21), 2))
FUTURE_GRID = tuple(np.round(np.arange(0, 4.01, 0.25), 2))
SPEC_WEIGHTS = (1.0, 0.5, 0.0)
SPEC_FUTURE = (0.0, 1.0, 2.0)
SUMMER = (6, 7, 8)
# Stylised shapes of further warming over the year (multipliers by calendar month, mean 1): uniform, summers
# warming 1.5 times and winters 0.5 times the annual mean, and the reverse. Only the extra (future) warming is
# shaped; the counterfactual shift stays uniform.
PATTERNS = {
    "uniform": np.ones(12),
    "summer-weighted": np.array([0.5, 0.5, 1, 1, 1, 1.5, 1.5, 1.5, 1, 1, 1, 0.5]),
    "winter-weighted": np.array([1.5, 1.5, 1, 1, 1, 0.5, 0.5, 0.5, 1, 1, 1, 1.5]),
}
LONDON = "UK001C"
AGE_7584 = 3

# Lomborg (2026), Risk Analysis 46:e70441, and his LinkedIn post of 7 December 2026: published numbers, quoted.
LOMBORG = {
    "summer_heat_2025": 16718,
    "summer_cold_avoided_2025": 4640,
    "summer_net_2025": 11960,
    "year_heat_2025": 17380,
    "year_cold_avoided_2025": 27757,
    "year_net_2025": -10324,
    "uk_heat_2000_2025": 9620,
    "uk_cold_avoided_2000_2025": 92800,
    "uk_net_2000_2025": -83200,
    "masselot_cold_per_year": 130228,
    "masselot_heat_per_year": 13589,
}


def combos() -> dict[tuple[float, str], set[float]]:
    """Shifts s of the factual series (with the shape of the shift over the year) and moderate-cold weights."""
    need: dict[tuple[float, str], set[float]] = {}

    def add(s: float, k: float, pattern: str = "uniform") -> None:
        need.setdefault((round(float(s), 4), pattern if s > 0 else "uniform"), set()).add(round(float(k), 4))

    for d in DELTA_GRID:
        add(-d, 1.0)
        add(0.0, 1.0)
    for k in WEIGHT_GRID:
        add(0.0, k)
        add(-DELTA, k)
    for f, k in itertools.product(FUTURE_GRID, SPEC_WEIGHTS):
        add(f, k)
        add(-DELTA, k)
    for f, pattern in itertools.product(FUTURE_GRID, PATTERNS):
        add(f, 1.0, pattern)
    return need


def aggregate(data: inputs.Inputs) -> tuple[dict[tuple[float, str, float], np.ndarray], dict, np.ndarray]:
    """For every (shift, shape, weight): (n_city, 6, n_age) sums of attributable deaths.

    Components: 0 heat in summer, 1 heat in the other months, 2 cold on extreme days in summer, 3 cold on
    moderate days in summer, 4 cold on extreme days in the other months, 5 cold on moderate days in the other
    months. A day is extreme when its factual temperature is below the city's 2.5th percentile.

    Also returns, for the factual climate and the central counterfactual, each calendar year's heat and cold
    deaths per city, (n_city, n_year, 2, 2): world (factual, counterfactual) by side (heat, cold).
    """
    need = combos()
    months = data.dates.month.to_numpy()
    years = data.dates.year.to_numpy()
    year_list = np.unique(years)
    summer = np.isin(months, SUMMER)
    out = {(s, p, k): np.zeros((len(data.codes), 6, data.coefs.shape[1])) for (s, p), ks in need.items() for k in ks}
    by_year = np.zeros((len(data.codes), year_list.size, 2, 2))
    year_masks = [years == y for y in year_list]
    # Attributable deaths of a calendar year: the annualised daily values times days in the series over days in the year.
    year_scale = np.array([data.temps.shape[1] / m.sum() for m in year_masks])
    london = {}
    for i, code in enumerate(data.codes):
        factual = data.temps[i]
        curve = B.CityCurve.from_series(code, factual, data.coefs[i], data.mmt[i])
        cut = float(np.percentile(factual, B.EXTREME_COLD_PERCENTILE))
        cut_lrr = curve.log_rr(np.array([cut]))[0]
        extreme = factual < cut
        masks = [summer & extreme, summer & ~extreme, ~summer & extreme, ~summer & ~extreme]
        for (s, p), ks in need.items():
            t = factual + s * PATTERNS[p][months - 1]
            lrr0 = curve.log_rr(t)
            for k in ks:
                lrr = B.reweight_moderate_cold(lrr0, t, curve.mmt, cut, cut_lrr, k)
                acc = B.split_attributable(lrr, t, curve.mmt, data.deaths[i])
                agg = out[(s, p, k)][i]
                agg[0] = acc.heat[summer].sum(axis=0)
                agg[1] = acc.heat[~summer].sum(axis=0)
                for j, m in enumerate(masks):
                    agg[2 + j] = acc.cold[m].sum(axis=0)
                if k == 1.0 and s in (0.0, round(-DELTA, 4)):
                    w = 0 if s == 0.0 else 1
                    heat_d, cold_d = acc.heat.sum(axis=1), acc.cold.sum(axis=1)
                    by_year[i, :, w, 0] = [heat_d[m].sum() * f for m, f in zip(year_masks, year_scale, strict=True)]
                    by_year[i, :, w, 1] = [cold_d[m].sum() * f for m, f in zip(year_masks, year_scale, strict=True)]
        if code == LONDON:
            grid = np.linspace(-6, 30, 361)
            london = {
                "grid": grid.tolist(),
                "rr": np.exp(curve.log_rr(grid)[:, AGE_7584]).tolist(),
                "mmt": float(curve.mmt[AGE_7584]),
                "cut": cut,
                "temps": factual.tolist(),
                "share_days_below_mmt": float(np.mean(factual < curve.mmt[AGE_7584])),
                "share_days_below_mmt_by_age": np.mean(factual[:, None] < curve.mmt[None, :], axis=0).tolist(),
                "mmt_by_age": curve.mmt.tolist(),
                "rr_at": {
                    f"{p}": float(np.exp(curve.log_rr(np.array([np.percentile(factual, p)]))[0, AGE_7584])) for p in (1, 2.5, 10, 25, 50, 75, 90, 99)
                },
                "temp_at": {f"{p}": float(np.percentile(factual, p)) for p in (1, 2.5, 10, 25, 50, 75, 90, 99)},
                "rr_shift_example": [
                    float(np.exp(curve.log_rr(np.array([x]))[0, AGE_7584]))
                    for x in (float(np.percentile(factual, 50)), float(np.percentile(factual, 50)) - DELTA)
                ],
            }
    return out, london, by_year


class Ledger:
    """Effects of warming for any combination of boundaries, from the aggregated arrays."""

    def __init__(self, agg: dict[tuple[float, str, float], np.ndarray], data: inputs.Inputs):
        self.agg = agg
        self.data = data
        self.region = data.meta["region"].to_numpy()
        self.country = data.meta["CNTR_CODE"].to_numpy()
        self.pop = data.meta["pop"].to_numpy(dtype=float)

    def cities(self, where: str) -> np.ndarray:
        if where == "Europe":
            return np.ones(len(self.data.codes), dtype=bool)
        if where == "United Kingdom":
            return self.country == "UK"
        if where in ("Northern", "Western", "Eastern", "Southern"):
            return self.region == where
        return self.country == where

    def weights(self, measure: str) -> np.ndarray:
        return np.ones_like(self.data.deaths) if measure == "deaths" else self.data.yll_per_death

    def burden(self, where: str, measure: str = "deaths", k: float = 1.0) -> tuple[float, float]:
        """Heat and cold attributable to temperature in the factual climate (whole year)."""
        a = self.agg[(0.0, "uniform", round(k, 4))][self.cities(where)] * self.weights(measure)[self.cities(where)][:, None, :]
        return float(a[:, 0:2].sum()), float(a[:, 2:6].sum())

    def effect(
        self,
        where: str = "Europe",
        season: str = "year",
        sides: str = "both",
        k: float = 1.0,
        delta: float = DELTA,
        future: float = 0.0,
        measure: str = "deaths",
        pattern: str = "uniform",
    ) -> dict[str, float]:
        """Extra heat, avoided cold and net extra (positive: warming adds) between world A and world B."""
        m = self.cities(where)
        w = self.weights(measure)[m][:, None, :]
        a = self.agg[(round(future, 4), pattern if future > 0 else "uniform", round(k, 4))][m] * w
        b = self.agg[(round(-delta, 4), "uniform", round(k, 4))][m] * w
        heat_idx = [0] if season == "summer" else [0, 1]
        cold_idx = [2, 3] if season == "summer" else [2, 3, 4, 5]
        heat = float(a[:, heat_idx].sum() - b[:, heat_idx].sum())
        cold = float(b[:, cold_idx].sum() - a[:, cold_idx].sum()) if sides == "both" else 0.0
        return {"heat": heat, "cold": cold, "net": heat - cold}

    def cold_by_day_type(self, where: str = "Europe", delta: float = DELTA) -> dict[str, float]:
        m = self.cities(where)
        a = self.agg[(0.0, "uniform", 1.0)][m]
        b = self.agg[(round(-delta, 4), "uniform", 1.0)][m]
        d = b - a
        return {"extreme": float(d[:, [2, 4]].sum()), "moderate": float(d[:, [3, 5]].sum())}

    def per_100k(self, value: float, where: str) -> float:
        return value / self.pop[self.cities(where)].sum() * 1e5


def breakeven(xs: list[float], ys: list[float]) -> float | None:
    """First x where y crosses zero, by linear interpolation; None if it does not."""
    for (x0, y0), (x1, y1) in itertools.pairwise(zip(xs, ys, strict=True)):
        if y0 == 0:
            return x0
        if (y0 < 0) != (y1 < 0):
            return x0 + (x1 - x0) * (0 - y0) / (y1 - y0)
    return None


def fmt(x: float) -> str:
    return f"{x:,.0f}"


def main() -> None:
    data = inputs.load()
    agg, london, by_year = aggregate(data)
    L = Ledger(agg, data)
    res: dict = {"london": london}
    regions = ["Europe", "Northern", "Western", "Eastern", "Southern", "United Kingdom"]

    print("1. Reconstruction of the published results")
    heat0, cold0 = L.burden("Europe")
    pub_heat = data.cityage["excess_heat_est"].to_numpy().reshape(data.deaths.shape)
    pub_cold = data.cityage["excess_cold_est"].to_numpy().reshape(data.deaths.shape)
    mine = agg[(0.0, "uniform", 1.0)]
    rel = max(np.max(np.abs(mine[:, 0:2].sum(1) - pub_heat) / pub_heat), np.max(np.abs(mine[:, 2:6].sum(1) - pub_cold) / pub_cold))
    print(
        f"Cities: {len(data.codes)}; city-age curves: {data.deaths.size}; days per city: {data.temps.shape[1]} ({data.dates[0].date()} to {data.dates[-1].date()})"
    )
    print(f"Largest relative difference from the published city-age heat or cold deaths: {rel:.1e}")
    print(f"Annual temperature-attributable deaths, 1990-2019 climate: heat {fmt(heat0)}, cold {fmt(cold0)}, ratio cold/heat {cold0 / heat0:.1f}")
    print(
        f"Published (Masselot et al. 2023, v2, as quoted by Lomborg 2026): heat {fmt(LOMBORG['masselot_heat_per_year'])}, cold {fmt(LOMBORG['masselot_cold_per_year'])}"
    )
    res["burden"] = {"heat": heat0, "cold": cold0}

    print("\n2. Where the cold deaths sit on the curve")
    ext_burden = float(mine[:, [2, 4]].sum())
    mod_burden = float(mine[:, [3, 5]].sum())
    print(
        f"Cold deaths on extreme days (below each city's 2.5th percentile): {fmt(ext_burden)} ({ext_burden / cold0:.1%}); on moderate days: {fmt(mod_burden)} ({mod_burden / cold0:.1%})"
    )
    summer_cold0 = float(mine[:, 2:4].sum())
    print(f"Cold deaths counted in June-August: {fmt(summer_cold0)} ({summer_cold0 / cold0:.1%} of cold deaths)")
    print(f"London, ages 75-84: minimum mortality temperature {london['mmt']:.2f} C; days below it {london['share_days_below_mmt']:.1%} of 1990-2019")
    print(
        "London minimum by age group: "
        + ", ".join(
            f"{a} {m:.2f} C ({s:.1%} of days below)"
            for a, m, s in zip(inputs.AGE_GROUPS, london["mmt_by_age"], london["share_days_below_mmt_by_age"], strict=True)
        )
    )
    print(
        "London 75-84, relative risk at percentiles of the daily series: "
        + ", ".join(f"p{p} {london['temp_at'][p]:.1f} C -> {rr:.3f}" for p, rr in london["rr_at"].items())
    )
    print(
        f"London 75-84, median day {london['temp_at']['50']:.1f} C: relative risk {london['rr_shift_example'][0]:.3f}; the same day {DELTA} C cooler: {london['rr_shift_example'][1]:.3f}"
    )
    print(f"London extreme-cold cut (2.5th percentile): {london['cut']:.2f} C")

    print(f"\n3. Warming counterfactual (every day {DELTA} C cooler, curve fixed) and the season boundary, Europe")
    ladder = [
        ("Summer, heat only", L.effect(season="summer", sides="heat")),
        ("Summer, heat and cold", L.effect(season="summer")),
        ("Full year, heat and cold", L.effect()),
    ]
    for name, e in ladder:
        print(f"{name}: extra heat {fmt(e['heat'])}, avoided cold {fmt(e['cold'])}, net {fmt(e['net'])}")
    full = L.effect()
    summer_heat = L.effect(season="summer", sides="heat")["heat"]
    summer_cold = L.effect(season="summer")["cold"]
    print(
        f"Share of extra heat deaths in June-August: {summer_heat / full['heat']:.1%}; share of avoided cold deaths outside June-August: {1 - summer_cold / full['cold']:.1%}"
    )
    print(f"Avoided cold per extra heat death, full year: {full['cold'] / full['heat']:.2f}")
    print(
        f"Lomborg 2025 (published): summer heat {fmt(LOMBORG['summer_heat_2025'])}, summer net {fmt(LOMBORG['summer_net_2025'])}, full-year net {fmt(LOMBORG['year_net_2025'])}; avoided cold per extra heat death {LOMBORG['year_cold_avoided_2025'] / LOMBORG['year_heat_2025']:.2f}"
    )
    res["ladder"] = [{"name": n, **e} for n, e in ladder]

    print("\n4. Size of the shift (full year, Europe)")
    shift_rows = []
    for d in DELTA_GRID:
        e = L.effect(delta=d)
        shift_rows.append({"delta": d, **e})
        print(
            f"Shift {d:.2f} C: extra heat {fmt(e['heat'])}, avoided cold {fmt(e['cold'])}, net {fmt(e['net'])}, avoided cold per heat death {e['cold'] / e['heat']:.2f}"
        )
    res["shift"] = shift_rows

    print(f"\n5. The region boundary (shift {DELTA} C, full year)")
    reg_rows = []
    for r in regions:
        e = L.effect(where=r)
        s = L.effect(where=r, season="summer", sides="heat")
        n = int(L.cities(r).sum())
        reg_rows.append({"region": r, "cities": n, **e, "summer_heat": s["heat"], "net_per_100k": L.per_100k(e["net"], r)})
        print(
            f"{r} ({n} cities): extra heat {fmt(e['heat'])}, avoided cold {fmt(e['cold'])}, net {fmt(e['net'])} ({L.per_100k(e['net'], r):+.1f} per 100,000 residents); summer heat only {fmt(s['heat'])}"
        )
    a0, b0 = agg[(0.0, "uniform", 1.0)], agg[(-DELTA, "uniform", 1.0)]
    city_net = (a0[:, 0:2].sum((1, 2)) - b0[:, 0:2].sum((1, 2))) - (b0[:, 2:6].sum((1, 2)) - a0[:, 2:6].sum((1, 2)))
    print(f"Cities with a net reduction: {int((city_net < 0).sum())} of {len(city_net)}")
    countries = sorted(set(L.country))
    crow = []
    for c in countries:
        e = L.effect(where=c)
        f2 = L.effect(where=c, future=2.0)
        crow.append(
            {
                "country": c,
                "name": str(data.meta.loc[L.cities(c), "cntr_name"].iloc[0]),
                "net_per_100k": L.per_100k(e["net"], c),
                "net_per_100k_plus2": L.per_100k(f2["net"], c),
            }
        )
    crow.sort(key=lambda r: r["net_per_100k"])
    print(
        "Net per 100,000 residents by country (today; with 2 C more): "
        + "; ".join(f"{r['country']} {r['net_per_100k']:+.1f} ({r['net_per_100k_plus2']:+.1f})" for r in crow)
    )
    res["regions"] = reg_rows
    res["countries"] = crow

    year_list = sorted(set(data.dates.year))
    # by_year[city, year, world, side]: world 0 factual, 1 counterfactual; side 0 heat, 1 cold.
    extra_heat_y = by_year[:, :, 0, 0] - by_year[:, :, 1, 0]
    avoided_cold_y = by_year[:, :, 1, 1] - by_year[:, :, 0, 1]
    net_y = extra_heat_y - avoided_cold_y
    print(f"\n5b. The year boundary: each calendar year of 1990-2019 on its own (shift {DELTA} C)")
    year_rows = {}
    for r in regions:
        m = L.cities(r)
        ny = net_y[m].sum(axis=0)
        year_rows[r] = {
            "years": year_list,
            "net": ny.tolist(),
            "extra_heat": extra_heat_y[m].sum(axis=0).tolist(),
            "avoided_cold": avoided_cold_y[m].sum(axis=0).tolist(),
        }
        pos = [y for y, v in zip(year_list, ny, strict=True) if v > 0]
        print(f"{r}: net per year from {fmt(ny.min())} to {fmt(ny.max())}; years with a net increase: {', '.join(map(str, pos)) if pos else 'none'}")
    up_cities = (net_y > 0).sum(axis=0)
    worst = int(np.argmax(up_cities))
    print(
        f"Cities with a net increase, by year: lowest {int(up_cities.min())} ({year_list[int(np.argmin(up_cities))]}), highest {int(up_cities.max())} ({year_list[worst]}), median {int(np.median(up_cities))}"
    )
    print("Cities with a net increase in each year: " + ", ".join(f"{y} {int(n)}" for y, n in zip(year_list, up_cities, strict=True)))
    res["years"] = year_rows
    res["years_cities_up"] = up_cities.tolist()

    print("\n6. The moderate-cold boundary")
    split = L.cold_by_day_type()
    tot = split["extreme"] + split["moderate"]
    print(
        f"Avoided cold deaths by day type (Europe): extreme days {fmt(split['extreme'])} ({split['extreme'] / tot:.1%}), moderate days {fmt(split['moderate'])} ({split['moderate'] / tot:.1%})"
    )
    for r in ("United Kingdom", "Southern"):
        sp = L.cold_by_day_type(r)
        print(f"{r}: moderate days {sp['moderate'] / (sp['moderate'] + sp['extreme']):.1%} of avoided cold deaths")
    weight_rows = {}
    for r in regions:
        nets = [L.effect(where=r, k=k)["net"] for k in WEIGHT_GRID]
        be = breakeven(list(WEIGHT_GRID), nets)
        weight_rows[r] = {"weights": list(WEIGHT_GRID), "net": nets, "breakeven": be}
        print(
            f"{r}: net with moderate cold at full weight {fmt(nets[-1])}, at half weight {fmt(nets[10])}, at zero {fmt(nets[0])}; sign flips at weight {f'{be:.2f}' if be is not None else 'never'}"
        )
    res["weights"] = weight_rows
    for k in (0.5, 0.0):
        e = L.effect(k=k)
        print(f"Europe with moderate-cold weight {k}: extra heat {fmt(e['heat'])}, avoided cold {fmt(e['cold'])}, net {fmt(e['net'])}")

    print("\n7. The measure boundary: deaths against years of life (remaining life expectancy at the mean age of death)")
    for r in ("Europe", "United Kingdom", "Southern"):
        d = L.effect(where=r)
        y = L.effect(where=r, measure="yll")
        print(
            f"{r}: deaths net {fmt(d['net'])}; years of life net {fmt(y['net'])}; years per extra heat death {y['heat'] / d['heat']:.2f}, per avoided cold death {y['cold'] / d['cold']:.2f}"
        )
    hb, cb = L.burden("Europe", "yll")
    print(f"Europe, factual burden in years of life: heat {fmt(hb)}, cold {fmt(cb)}, ratio {cb / hb:.1f}")

    print("\n8. A curve that moves with the climate")
    for a in (0.0, 0.5, 1.0):
        eff = (1 - a) * DELTA
        e = L.effect(delta=eff) if eff > 0 else {"heat": 0.0, "cold": 0.0, "net": 0.0}
        print(
            f"Adaptation {a:.1f} (curve of the cooler world moved {a * DELTA:.2f} C): equivalent to a shift of {eff:.2f} C; extra heat {fmt(e['heat'])}, avoided cold {fmt(e['cold'])}, net {fmt(e['net'])}"
        )

    print("\n9. The time boundary: more warming on top of the 1990-2019 climate, against the same counterfactual")
    fut_rows = {}
    for r in regions:
        fut_rows[r] = {}
        for k in SPEC_WEIGHTS:
            nets = [L.effect(where=r, k=k, future=f)["net"] for f in FUTURE_GRID]
            be = breakeven(list(FUTURE_GRID), nets)
            fut_rows[r][str(k)] = {"future": list(FUTURE_GRID), "net": nets, "crossing": be}
        c1 = fut_rows[r]["1.0"]
        print(
            f"{r}: net today {fmt(c1['net'][0])}, with 1 C more {fmt(c1['net'][4])}, with 2 C more {fmt(c1['net'][8])}, with 3 C more {fmt(c1['net'][12])}; sign flips at "
            + ", ".join(
                f"{f'+{fut_rows[r][str(k)]["crossing"]:.2f} C' if fut_rows[r][str(k)]['crossing'] is not None else 'no crossing to +4 C'} (moderate-cold weight {k})"
                for k in SPEC_WEIGHTS
            )
        )
    e2 = L.effect(future=2.0)
    print(f"Europe with 2 C more: extra heat {fmt(e2['heat'])}, avoided cold {fmt(e2['cold'])}")
    e1 = L.effect(future=1.0)
    print(f"Europe with 1 C more: extra heat {fmt(e1['heat'])}, avoided cold {fmt(e1['cold'])}")
    print("Shape of the further warming over the year (full curve):")
    pat_rows = {}
    for r in regions:
        pat_rows[r] = {}
        parts = []
        for p in PATTERNS:
            nets = [L.effect(where=r, future=f, pattern=p)["net"] for f in FUTURE_GRID]
            be = breakeven(list(FUTURE_GRID), nets)
            pat_rows[r][p] = {"future": list(FUTURE_GRID), "net": nets, "crossing": be}
            parts.append(f"{p}: net with 2 C more {fmt(nets[8])}, sign flips at {f'+{be:.2f} C' if be is not None else 'no crossing to +4 C'}")
        print(f"{r}: " + "; ".join(parts))
    res["future"] = fut_rows
    res["patterns"] = pat_rows

    print("\n10. Specification curve over every boundary")
    specs = []
    for season, sides, k, r, f, meas in itertools.product(
        ("summer", "year"), ("heat", "both"), SPEC_WEIGHTS, regions, SPEC_FUTURE, ("deaths", "yll")
    ):
        if sides == "heat" and k != 1.0:
            continue
        e = L.effect(where=r, season=season, sides=sides, k=k, future=f, measure=meas)
        hb, cb = L.burden(r, meas)
        specs.append(
            {"season": season, "sides": sides, "k": k, "region": r, "future": f, "measure": meas, **e, "pct_of_burden": 100 * e["net"] / (hb + cb)}
        )
    nets = np.array([s["net"] for s in specs])
    print(f"Specifications: {len(specs)}; net adds deaths or years in {int((nets > 0).sum())}, removes them in {int((nets < 0).sum())}")
    for key, vals in (
        ("sides", ("heat", "both")),
        ("season", ("summer", "year")),
        ("future", SPEC_FUTURE),
        ("k", SPEC_WEIGHTS),
        ("region", regions),
        ("measure", ("deaths", "yll")),
    ):
        parts = []
        for v in vals:
            sub = np.array([s["net"] for s in specs if s[key] == v])
            parts.append(f"{v}: {int((sub > 0).sum())} of {sub.size} positive")
        print(f"By {key}: " + "; ".join(parts))
    narrow = [s for s in specs if s["sides"] == "both" and s["season"] == "year" and s["k"] == 1.0 and s["future"] == 0.0]
    print(
        f"Lomborg's boundary (heat and cold, full year, full curve, no further warming): {int(sum(s['net'] < 0 for s in narrow))} of {len(narrow)} negative"
    )
    res["specs"] = specs

    print("\n11. Published numbers quoted for comparison (constants)")
    for k, v in LOMBORG.items():
        print(f"{k}: {v:,}")
    uk = L.effect(where="United Kingdom")
    print(
        f"United Kingdom here, per year: extra heat {fmt(uk['heat'])}, avoided cold {fmt(uk['cold'])}; Lomborg's post, per year over 26 years: extra heat {fmt(LOMBORG['uk_heat_2000_2025'] / 26)}, avoided cold {fmt(LOMBORG['uk_cold_avoided_2000_2025'] / 26)}"
    )
    print(
        f"Avoided cold per extra heat death, United Kingdom: here {uk['cold'] / uk['heat']:.1f}, Lomborg's post {LOMBORG['uk_cold_avoided_2000_2025'] / LOMBORG['uk_heat_2000_2025']:.1f}"
    )

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(res, default=float) + "\n")


if __name__ == "__main__":
    main()
