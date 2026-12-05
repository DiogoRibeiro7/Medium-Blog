"""Every number in the article, printed in the order the article uses them.

    python analysis.py > output.txt

Runs the public study DiogoRibeiro7/portugal-gdp-bayesian-revision (installed at a pinned commit) on the
registry files that fetch.py downloaded, with network access disabled, and writes results/results.json
for figures.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from inputs import (
    EUROSTAT,
    WORLD_BANK,
    build_work_tree,
    forbid_network,
    frozen_forecast,
    price_level_index,
    require_one_release,
)

HERE = Path(__file__).resolve().parent
TARGET = 2025
PREVIOUS = 2024
WAGE_DRAWS = 2_000


def pct(x: float, digits: int = 1) -> str:
    return f"{x * 100:.{digits}f}%"


def heading(title: str) -> None:
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)


def main() -> None:
    work = build_work_tree()
    forbid_network()

    from pt_gdp_bayes.admin_records import (
        FIRST_GAP_YEAR,
        CaptureNuisance,
        capture_posterior_from_wage_drift,
        headcount_cross_check,
        wage_drift_frame,
        wage_drift_sensitivity,
    )
    from pt_gdp_bayes.data_sources import (
        default_cache_dir,
        fetch_eurostat_employment_rate,
        fetch_eurostat_national_accounts_wages,
        get_known_value,
        load_admin_remuneration,
        load_known_observations,
    )
    from pt_gdp_bayes.model import backtest_gdp_model, estimate_gdp_posterior_samples
    from pt_gdp_bayes.pipeline import run_analysis
    from pt_gdp_bayes.reconciliation import (
        derive_purchasing_power_parity,
        employment_rate_excess_over_peers,
        population_inside_index,
    )
    from pt_gdp_bayes.revision_history import load_revision_episodes, prior_sensitivity, usable_episodes

    cache = default_cache_dir(work)
    observations = load_known_observations(work / "data" / "known_observations.csv")

    def anchor(name: str, year: int = TARGET) -> float:
        return get_known_value(observations, name, year)

    result = run_analysis(work, n_samples=20_000, write_outputs=False)
    panel = result.panel
    pps = result.pps_inputs.set_index("year")
    out: dict[str, object] = {}

    # ------------------------------------------------------------------------------------------------
    heading("1. TWO POPULATIONS")
    bases = panel.loc[panel["year"].between(2015, TARGET), ["year", "na_population", "resident_population"]].copy()
    bases["gap"] = bases["resident_population"] - bases["na_population"]
    bases["gap_pct"] = bases["resident_population"] / bases["na_population"] - 1
    for row in bases.itertuples():
        print(
            f"{row.year}: national accounts {row.na_population:,.0f}, demographic {row.resident_population:,.0f}, "
            f"gap {row.gap:,.0f} ({pct(row.gap_pct, 2)})"
        )
    print(f"INE resident population at 31 December {TARGET}: {anchor('resident_population'):,.0f}")
    print(f"Foreign residents at 31 December {TARGET}: {anchor('foreign_residents'):,.0f} ({pct(anchor('foreign_resident_share'))})")
    out["bases"] = bases.to_dict("list")

    # ------------------------------------------------------------------------------------------------
    heading("2. WHICH POPULATION IS INSIDE THE INDEX")
    gdp = float(pps.loc[TARGET, "gdp_meur"]) * 1e6
    gdp_pc_eur = float(pps.loc[TARGET, "gdp_pc_eur"])
    inside = population_inside_index(gdp=gdp, gdp_pc_eur=gdp_pc_eur)
    na_pop = float(pps.loc[TARGET, "na_population"])
    demo_pop = float(pps.loc[TARGET, "population_avg"])
    print(f"GDP {TARGET}: {gdp / 1e6:,.1f} million euro. GDP per head in euro (nama_10_pc): {gdp_pc_eur:,.0f}")
    print(f"Population inside the index = GDP / GDP per head = {inside:,.0f}")
    print(f"National-accounts population (nama_10_pe): {na_pop:,.0f}, difference {pct(inside / na_pop - 1, 3)}")
    print(f"Demographic population (demo_gind, average): {demo_pop:,.0f}, difference {pct(inside / demo_pop - 1, 2)}")
    computed_index = float(pps.loc[TARGET, "gdp_pc_pps"] / pps.loc[TARGET, "eu_gdp_pc_pps"] * 100)
    published = float(pps.loc[TARGET, "published_index"])
    ratio = na_pop / demo_pop
    print(f"Index from nama_10_pc (PPS per head, EU27 = 100): {computed_index:.2f}. Headline tec00114: {published:.1f} (last updated July 2026)")
    print(f"Ratio of the two populations: {demo_pop / na_pop:.4f}")
    print(f"Denominator-only correction of the computed index: {computed_index:.2f} x {ratio:.4f} = {computed_index * ratio:.2f}")
    print(
        f"The claim: {anchor('preliminary_gdp_pc_pps_index'):.1f} / {anchor('population_correction_factor'):.3f} "
        f"= {anchor('preliminary_gdp_pc_pps_index') / anchor('population_correction_factor'):.1f} (quoted {anchor('article_corrected_gdp_pc_pps_index'):.1f})"
    )
    ppp = derive_purchasing_power_parity(gdp_pc_eur=gdp_pc_eur, gdp_pc_pps=float(pps.loc[TARGET, "gdp_pc_pps"]))
    print(f"PPP from the two published per-head figures: {ppp:.4f} euro per PPS")
    for label, pop in (("national-accounts", na_pop), ("demographic", demo_pop)):
        circular_ppp = gdp / pop / float(pps.loc[TARGET, "gdp_pc_pps"])
        recovered = gdp / circular_ppp / float(pps.loc[TARGET, "gdp_pc_pps"])
        print(f"Circular route assuming the {label} population: PPP {circular_ppp:.4f}, recovers {recovered:,.0f}")
    print(f"Eurostat GDP price level index, Portugal, EU27 = 100: 2023 {price_level_index(2023):.1f}, 2024 {price_level_index(2024):.1f}")
    out["index"] = {"computed": computed_index, "published": published, "denominator_only": computed_index * ratio, "claim": 77.0}

    # ------------------------------------------------------------------------------------------------
    heading("3. THE UNCOUNTED WORKERS")
    print(f"Uncounted residents, {TARGET} average: {result.uncounted_residents:,.0f}")
    migrant = pd.read_csv(cache / "oecd_employment_by_birthplace_PRT_2005.csv")
    rate = float(migrant.loc[migrant["year"] >= 2022, "foreign_born"].mean()) / 100.0
    print(f"Working-age share of foreign residents (INE): {pct(anchor('migrant_working_age_share'))}")
    print(
        f"OECD employment rate of the foreign-born, mean of 2022 onward: {pct(rate, 2)} (years {sorted(migrant.loc[migrant['year'] >= 2022, 'year'])})"
    )
    print(f"Implied workers: {result.missing_workers:,.0f}")
    output_per_worker = gdp / float(result.na_employment.set_index("year").loc[TARGET, "na_employment"])
    gross = result.missing_workers * output_per_worker * anchor("migrant_relative_productivity")
    print(
        f"Their output at {anchor('migrant_relative_productivity'):.2f} x output per worker ({output_per_worker:,.0f} euro): "
        f"{gross / 1e9:.1f} billion euro, {pct(gross / gdp)} of GDP"
    )
    curve = result.capture_curve
    print(f"Index at capture 0 (accounts missed all of it): {curve['pps_median'].iloc[0]:.2f}")
    print(f"Index at capture 1 (accounts recorded all of it): {curve['pps_median'].iloc[-1]:.2f}")
    out["capture_curve"] = curve[["statistical_capture", "pps_median", "pps_q5", "pps_q95"]].to_dict("list")

    # ------------------------------------------------------------------------------------------------
    heading("4. EXCESS EMPLOYMENT, AND WHY IT IS NOT CAPTURE")
    check = result.employment_check.set_index("year")
    e0, e1 = check.loc[2019, "na_employment"], check.loc[TARGET, "na_employment"]
    p0, p1 = check.loc[2019, "na_population"], check.loc[TARGET, "na_population"]
    print(f"Accounts' employment / accounts' population: 2019 {pct(e0 / p0)}, {TARGET} {pct(e1 / p1)}")
    print(f"Growth 2019-{TARGET}: employment {pct(e1 / e0 - 1)}, population {pct(p1 / p0 - 1)}")
    excess = e1 - e0 * (p1 / p0)
    print(
        f"Employment beyond population-proportional growth: {excess:,.0f}; as a share of the implied workers: {excess / result.missing_workers:.2f}"
    )
    out["excess_share"] = excess / result.missing_workers
    rates = None
    for geo in ("PT", "EU27_2020", "ES", "IE"):
        frame = fetch_eurostat_employment_rate(geo, cache_dir=cache).rename(columns={"employment_rate_pct": geo})
        rates = frame if rates is None else rates.merge(frame, on="year")
    last = int(rates["year"].max())
    print(f"LFS employment rate 15-64, last year available: {last}")
    for geo in ("PT", "EU27_2020", "ES", "IE"):
        r = rates.set_index("year")[geo]
        print(f"  {geo}: 2019 {r.loc[2019]:.1f}, {last} {r.loc[last]:.1f}, change {r.loc[last] - r.loc[2019]:+.1f} pp")
    excess_table = employment_rate_excess_over_peers(rates, country="PT", peers=["EU27_2020", "ES", "IE"], base_year=2019, target_year=last)
    for row in excess_table.itertuples():
        print(f"  Portugal's change minus {row.peer}: {row.excess_pp:+.1f} pp")

    # ------------------------------------------------------------------------------------------------
    heading("5. WAGE DRIFT AGAINST THE SOCIAL SECURITY RECORDS")
    wages = fetch_eurostat_national_accounts_wages(cache_dir=cache)
    gaps = panel[["year", "na_population", "resident_population"]].copy()
    gaps["gap"] = np.where(gaps["year"] >= FIRST_GAP_YEAR, gaps["resident_population"] - gaps["na_population"], 0.0)
    nuisance = CaptureNuisance(
        working_age_share=anchor("migrant_working_age_share"),
        employment_rate=rate,
        relative_wage=anchor("migrant_relative_productivity"),
    )
    frames = {
        v: wage_drift_frame(
            na_wages=wages,
            admin_remuneration=load_admin_remuneration(work / "data" / "admin_remuneration.csv", vintage=v),
            population_gap=gaps,
        )
        for v in ("first_release", "chained")
    }
    trend = capture_posterior_from_wage_drift(frames["first_release"], nuisance=nuisance, n_draws=WAGE_DRAWS)
    level = capture_posterior_from_wage_drift(frames["first_release"], trend=False, nuisance=nuisance, n_draws=WAGE_DRAWS)
    table = trend.table.merge(frames["first_release"][["year", "na_wage_per_employee", "admin_annual_per_job"]], on="year")
    for row in table.itertuples():
        print(
            f"{row.year}: accounts wage per employee {row.na_wage_per_employee:,.0f}, 12 x declared per job {row.admin_annual_per_job:,.0f}, "
            f"R {row.ratio:.4f}, uncounted share {pct(row.uncounted_share, 2)}, drift at phi=0 {pct(np.expm1(row.drift_phi0), 2)}, at phi=1 {pct(np.expm1(row.drift_phi1), 2)}"
        )
    r = table.set_index("year")["ratio"]
    print(
        f"Change in R per year: 2015-2018 {pct((r[2018] / r[2015]) ** (1 / 3) - 1, 2)}, 2018-2021 {pct((r[2021] / r[2018]) ** (1 / 3) - 1, 2)}, 2021-2024 {pct((r[2024] / r[2021]) ** (1 / 3) - 1, 2)}, 2024-2025 {pct(r[2025] / r[2024] - 1, 2)}"
    )
    print(trend.summary())
    print(level.summary())
    print(f"BIC difference, level minus trend: {level.bic - trend.bic:+.1f}")
    print(
        f"Probability mass on phi below 0.25: trend {trend.posterior[trend.phi_grid < 0.25].sum():.2f}, level {level.posterior[level.phi_grid < 0.25].sum():.2f}"
    )
    sensitivity = wage_drift_sensitivity(frames, n_draws=max(300, WAGE_DRAWS // 4))
    for row in sensitivity.itertuples():
        print(f"  {row.vintage:13s} {row.variant:30s} median {row.median:.2f} [{row.q05:.2f}, {row.q95:.2f}] BIC {row.bic:.1f}")
    cross = headcount_cross_check(
        admin_growth=anchor("ss_registered_employees_growth_2019_2023", 2023), na_employees=wages, start_year=2019, end_year=2023
    )
    gap_2023 = float(gaps.set_index("year").loc[2023, "gap"])
    implied_2023 = gap_2023 * nuisance.working_age_share * nuisance.employment_rate * nuisance.employee_share
    print(
        f"Headcount 2019-2023: registered employees {pct(cross['admin_growth'])}, accounts' employees {pct(cross['na_growth'])}, "
        f"{cross['missing_employees']:,.0f} employees in the records and not in the accounts; implied by the population gap {implied_2023:,.0f}"
    )
    out["wage_drift"] = {
        "table": table[["year", "ratio", "uncounted_share", "fitted"]].to_dict("list"),
        "trend": {"median": trend.median, "q05": trend.q05, "q95": trend.q95, "grid": trend.phi_grid.tolist(), "posterior": trend.posterior.tolist()},
        "level": {"median": level.median, "q05": level.q05, "q95": level.q95, "posterior": level.posterior.tolist()},
        "sensitivity": sensitivity.to_dict("list"),
    }
    # Fitted paths of both specifications at their medians, for the figure.
    from pt_gdp_bayes.admin_records import expected_log_drift

    fr = frames["first_release"]
    years = fr["year"].to_numpy(float)
    share = trend.table["uncounted_share"].to_numpy()
    fits = {}
    for name, res, with_trend in (("trend", trend, True), ("level", level, False)):
        X = np.column_stack([np.ones_like(years), years - years.mean()]) if with_trend else np.ones((len(years), 1))
        drift = expected_log_drift(res.median, share, nuisance.relative_wage)
        beta, *_ = np.linalg.lstsq(X, fr["log_ratio"].to_numpy() - drift, rcond=None)
        fits[name] = {"fitted": np.exp(X @ beta + drift).tolist(), "baseline": np.exp(X @ beta).tolist()}
    out["wage_drift"]["fits"] = fits

    # ------------------------------------------------------------------------------------------------
    heading("6. EARLIER REBENCHMARKINGS AND THE PRIOR")
    episodes = load_revision_episodes(work / "data" / "revision_episodes.csv")
    print(f"Episodes documented: {len(episodes)}; with the population effect on GDP stated separately: {len(usable_episodes(episodes))}")
    priors = prior_sensitivity(trend)
    for row in priors.itertuples():
        print(f"  {row.prior:37s} prior mean {row.prior_mean:.2f}, posterior median {row.median:.2f} [{row.q05:.2f}, {row.q95:.2f}]")
    out["priors"] = priors.to_dict("list")

    # ------------------------------------------------------------------------------------------------
    heading("7. THE GDP NOWCAST: NARROWER IS NOT BETTER")
    wb = panel.set_index("year")
    nominal = wb["gdp_current_eur"].pct_change() * 100
    deflator = wb["gdp_deflator_pct"]
    print(f"Mean nominal GDP growth: 1961-1984 {nominal.loc[1961:1984].mean():.1f}%, 1999-{TARGET - 1} {nominal.loc[1999 : TARGET - 1].mean():.1f}%")
    print(f"Mean deflator growth: 1961-1984 {deflator.loc[1961:1984].mean():.1f}%, 1999-{TARGET - 1} {deflator.loc[1999 : TARGET - 1].mean():.1f}%")
    # The history, the 2024 base and the 2025 outturn must share a vintage. The World Bank
    # series predates INE's September 2026 revision; Eurostat's current series includes it.
    # The base year and the outturn must come from one release of one series.
    require_one_release(
        "nowcast base and outturn",
        (WORLD_BANK, "NY.GDP.MKTP.CN.json"),
        (WORLD_BANK, "NY.GDP.DEFL.KD.ZG.json"),
    )
    wb_target = float(wb.loc[TARGET, "gdp_current_eur"])
    wb_previous = float(wb.loc[PREVIOUS, "gdp_current_eur"])
    es_previous = float(pps.loc[PREVIOUS, "gdp_meur"]) * 1e6
    print(
        f"Vintages: World Bank {PREVIOUS} {wb_previous / 1e9:.1f} bn, {TARGET} {wb_target / 1e9:.1f} bn | "
        f"Eurostat (after INE's September 2026 revision) {PREVIOUS} {es_previous / 1e9:.1f} bn, {TARGET} {gdp / 1e9:.1f} bn"
    )
    print("  The nowcast is built on the World Bank history and scored against the World Bank outturn.")
    windows = {"full history": None, "euro era (1999-)": 1999}
    nowcast_rows = {}
    for label, start in windows.items():
        bt = backtest_gdp_model(
            panel, holdout_years=list(range(2010, TARGET)), population_col="na_population", estimation_start_year=start, n_samples=4_000
        )
        bt["width_pct"] = (bt["q_high"] - bt["q_low"]) / bt["actual"] * 100
        misses = bt.loc[~bt["in_interval"], "year"].tolist()
        print(
            f"Back-test 2010-{TARGET - 1}, {label}: mean absolute error {bt['pct_error'].abs().mean():.1f}%, "
            f"coverage of the 90% interval {bt['in_interval'].mean() * 100:.0f}% ({int(bt['in_interval'].sum())} of {len(bt)}), "
            f"mean interval width {bt['width_pct'].mean():.1f}% of GDP; misses {misses}"
        )
        hits = bt.loc[~bt["year"].isin([2011, 2012, 2020, 2022, 2023])]
        print(
            f"  excluding 2011, 2012, 2020, 2022, 2023: coverage {hits['in_interval'].mean() * 100:.0f}% ({len(hits)} years), "
            f"mean absolute error {hits['pct_error'].abs().mean():.1f}%"
        )
        nowcast = estimate_gdp_posterior_samples(
            panel,
            target_year=TARGET,
            population_samples=np.full(20_000, na_pop),
            population_col="na_population",
            known_real_gdp_growth=anchor("real_gdp_growth"),
            estimation_start_year=start,
            n_samples=20_000,
        )
        s = nowcast.gdp_samples
        lo, med, hi = np.quantile(s, [0.05, 0.5, 0.95])
        print(
            f"  {TARGET} conditional nowcast: median {med / 1e9:.1f} bn [{lo / 1e9:.1f}, {hi / 1e9:.1f}], width {(hi - lo) / 1e9:.1f} bn, "
            f"error against {wb_target / 1e9:.1f} bn {(med / wb_target - 1) * 100:+.1f}%, inside {lo <= wb_target <= hi}; "
            f"deflator drawn {np.mean(nowcast.deflator_growth_samples) * 100:.1f}% (sd {np.std(nowcast.deflator_growth_samples) * 100:.1f} pp)"
        )
        nowcast_rows[label] = bt[["year", "actual", "predicted_median", "q_low", "q_high", "in_interval"]].to_dict("list")
    realised_deflator = (wb_target / wb_previous) / (1 + anchor("real_gdp_growth")) - 1
    print(f"Realised {TARGET} deflator implied by World Bank nominal GDP and INE's real growth: {realised_deflator * 100:.1f}%")
    out["backtest"] = nowcast_rows

    # ------------------------------------------------------------------------------------------------
    heading("8. THE PRE-REGISTERED FORECAST OF THE MARCH 2027 REBENCHMARK")
    document = frozen_forecast()
    print(f"Frozen {document['created_utc']}, target year {document['target_year']}")
    registered = {}
    for name, forecast in document["forecasts"].items():
        q = forecast["quantities"]

        def band(key: str, q=q) -> tuple[float, float, float]:
            v = q[key]["quantiles"]
            return v[4], v[49], v[94]

        g, ix, emp, gr = (
            band(f"gdp_{TARGET}_meur"),
            band(f"pps_index_{TARGET}"),
            band(f"na_employment_{TARGET}_ths"),
            band(f"nominal_gdp_growth_{TARGET}_pct"),
        )
        print(
            f"{name:18s} phi {forecast['phi']['median']:.2f} [{forecast['phi']['q05']:.2f}, {forecast['phi']['q95']:.2f}] | "
            f"GDP {g[1]:,.0f} [{g[0]:,.0f}, {g[2]:,.0f}] M EUR ({(g[1] / (gdp / 1e6) - 1) * 100:+.1f}%) | index {ix[1]:.1f} [{ix[0]:.1f}, {ix[2]:.1f}] | "
            f"employment {emp[1]:,.0f} [{emp[0]:,.0f}, {emp[2]:,.0f}] thousand | nominal growth {gr[1]:.1f}% [{gr[0]:.1f}, {gr[2]:.1f}]"
        )
        levels = np.asarray(q[f"pps_index_{TARGET}"]["quantile_levels"])
        values = np.asarray(q[f"pps_index_{TARGET}"]["quantiles"])
        p_fall = float(np.interp(computed_index, values, levels, left=0.0, right=1.0))
        print(f"{'':18s} P(index below the current {computed_index:.2f}), read from the stored quantiles: {p_fall:.3f}")
        registered[name] = {"phi": forecast["phi"], "index": ix, "gdp": g, "p_fall": p_fall}
    require_one_release("current growth and index inputs", (EUROSTAT, "nama_10_gdp_pt.json"), (EUROSTAT, "nama_10_pc_pt_eu27.json"))
    print(f"Current nominal growth {TARGET} (Eurostat, same vintage as the forecast inputs): {(gdp / es_previous - 1) * 100:.1f}%")
    print(f"Current employment {TARGET}: {float(result.na_employment.set_index('year').loc[TARGET, 'na_employment']) / 1e3:,.0f} thousand")
    out["registered"] = registered

    # ------------------------------------------------------------------------------------------------
    heading("9. THE NUMERATOR IS ESTIMATED TOO")
    # The March revision re-estimates GDP with the new population and employment, so part of the
    # numerator moves with the denominator: 1 - phi in the registered model. What the revision adds
    # per uncounted resident depends on how INE values that part. Three valuation rules, each run
    # through the study's own simulation with the trend posterior for phi.
    from pt_gdp_bayes.admin_records import sample_from_grid
    from pt_gdp_bayes.preregistration import ForecastInputs, simulate_rebenchmark

    frozen_inputs = document["inputs"]

    def by_year(key: str) -> dict[int, float]:
        return {int(y): float(v) for y, v in frozen_inputs[key].items()}

    base_inputs = {
        "gdp_meur": by_year("gdp_meur"),
        "na_employment": by_year("na_employment"),
        "na_employees": by_year("na_employees"),
        "na_wages_meur": by_year("na_wages_meur"),
        "na_population": by_year("na_population"),
        "demographic_population": by_year("demographic_population"),
        "published_index": float(frozen_inputs["published_index"]),
        "purchasing_power_parity": float(frozen_inputs["purchasing_power_parity"]),
        "reference_gdp_pc_pps": float(frozen_inputs["reference_gdp_pc_pps"]),
        "working_age_share": float(frozen_inputs["working_age_share"]),
        "employment_rate": float(frozen_inputs["employment_rate"]),
        "employee_share": float(frozen_inputs["employee_share"]),
        "relative_wage": float(frozen_inputs["relative_wage"]),
        "routine_revision_sd": float(frozen_inputs["routine_revision_sd"]),
    }
    gdp_t = base_inputs["gdp_meur"][TARGET]
    nap_t = base_inputs["na_population"][TARGET]
    gap_t = base_inputs["demographic_population"][TARGET] - nap_t
    workers_t = gap_t * base_inputs["working_age_share"] * base_inputs["employment_rate"]
    per_worker = gdp_t / base_inputs["na_employment"][TARGET]
    per_head = gdp_t / nap_t
    population_growth = gap_t / nap_t
    rules = {
        "own output at 0.80 of output per worker (registered)": float(frozen_inputs["relative_productivity"]),
        "output per head, GDP scales with population": gap_t * per_head / (workers_t * per_worker),
        "average output per worker (labour-input method)": 1.0,
    }
    phi_trend = np.clip(sample_from_grid(trend, 20_000), 0.0, 1.0)
    print(
        f"Population added in {TARGET}: {gap_t:,.0f} ({population_growth * 100:.2f}%), implied workers {workers_t:,.0f}. "
        f"Output per worker {per_worker * 1e6:,.0f} EUR, per head {per_head * 1e6:,.0f} EUR."
    )
    print(
        f"phi draws from the trend posterior: median {np.median(phi_trend):.2f} [{np.quantile(phi_trend, 0.05):.2f}, {np.quantile(phi_trend, 0.95):.2f}]"
    )
    numerator = {}
    for label, productivity in rules.items():
        draws = simulate_rebenchmark(
            phi_trend,
            ForecastInputs(**base_inputs, relative_productivity=productivity),
            target_year=TARGET,
            previous_year=PREVIOUS,
        )
        idx = draws[f"pps_index_{TARGET}"]
        added = workers_t * per_worker * productivity / gdp_t
        break_even = 1.0 - population_growth / added
        at_zero = computed_index * (1.0 + added) / (1.0 + population_growth)
        numerator[label] = {
            "relative_productivity": productivity,
            "added_share_at_phi0": added,
            "break_even_phi": break_even,
            "index_at_phi0": at_zero,
            "p_fall": float(np.mean(idx < computed_index)),
            "index": [float(np.quantile(idx, 0.05)), float(np.median(idx)), float(np.quantile(idx, 0.95))],
        }
        r = numerator[label]
        print(
            f"{label}: valued at {productivity:.3f} of output per worker | adds {added * 100:.2f}% of GDP if phi = 0 "
            f"(index {at_zero:.2f}) | index falls unless phi < {break_even:.2f} | "
            f"P(index < {computed_index:.2f}) = {r['p_fall']:.3f} | index {r['index'][1]:.1f} [{r['index'][0]:.1f}, {r['index'][2]:.1f}]"
        )
    print("  Scaling numerator and denominator together leaves GDP per head unchanged at best. Only valuation above")
    print("  output per head can raise it, because the newly counted residents are mostly of working age.")
    out["numerator"] = numerator

    # INE's published method (Destaque of 22 June 2026, "Como se calcula o PIB"): observed activity rests on
    # sources that do not change (IES), and the employment level of the accounts is the Labour Force Survey.
    # The "adicional de emprego" (labour gap) is the LFS level minus the employment seen in firm and
    # administrative sources, and the non-observed output is attached to it. If every job the recalibrated LFS
    # adds lands in the gap, the revision is the added jobs times the value INE assigns to a gap job, and
    # capture no longer enters. The valuation is not published, so it is a grid. `netted` is the share of the
    # added jobs that INE might match to jobs already in the firm and administrative sources.
    print("INE's labour-gap method: every added LFS job enters the gap (phi = 0), valued at v x output per worker")
    zero = np.zeros(20_000)
    gap_rows = {}
    for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        draws = simulate_rebenchmark(zero, ForecastInputs(**base_inputs, relative_productivity=v), target_year=TARGET, previous_year=PREVIOUS)
        idx = draws[f"pps_index_{TARGET}"]
        emp = draws[f"na_employment_{TARGET}_ths"]
        gap_rows[v] = {
            "p_fall": float(np.mean(idx < computed_index)),
            "index": [float(np.quantile(idx, 0.05)), float(np.median(idx)), float(np.quantile(idx, 0.95))],
            "employment_ths": float(np.median(emp)),
        }
        r = gap_rows[v]
        print(
            f"  v = {v:.1f}: index {r['index'][1]:.1f} [{r['index'][0]:.1f}, {r['index'][2]:.1f}], "
            f"P(index < {computed_index:.2f}) = {r['p_fall']:.3f}, employment {r['employment_ths']:,.0f} thousand"
        )
    v_star = population_growth * gdp_t / (workers_t * per_worker)
    print(f"  Break-even valuation with no netting: v = {v_star:.3f} of output per worker (the index falls below it)")
    for netted in (0.25, 0.5):
        print(f"  Break-even if {netted:.0%} of the added jobs are netted against firm-side jobs: v = {v_star / (1 - netted):.3f}")
    out["labour_gap"] = {"by_valuation": gap_rows, "break_even_v": v_star}

    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "results.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
