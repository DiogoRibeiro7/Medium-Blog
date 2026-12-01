"""Every number in the article, printed in the order the article uses them.

    python breaks_numbers.py > output.txt

Section 1 calibrates the break test. Section 2 checks the simulation against theory in a world
without breaks. Sections 3 to 6 are the main design (13 scenarios): accuracy, selection from a
single backtest, interval calibration and the mechanisms behind them. Section 7 is one
replication read the way a single analysis would read it. Section 8 is the robustness design.
The arrays the figures use are written to results/ (not committed).
"""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np

import breaks_core as B

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
N_REPS = 2000
N_BOOT = 2000
N_NULL = 5000
EXAMPLE_KEY = "mean1_220"
ORDER = (*B.METHODS, "oracle")


def header(title: str) -> None:
    print()
    print("=" * 96)
    print(title)
    print("=" * 96)


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def run(sc: B.Scenario, design: B.Design, variant: int, index: int, crit: float) -> dict:
    """Simulate one scenario, forecast with every method and summarise the performance."""
    panel = B.simulate(sc, design, N_REPS, B.seed_for(variant, index))
    fo, so = B.oracle(panel, design)
    fcs: dict[str, B.Forecasts] = {**B.all_forecasts(panel.y, design, crit), "oracle": B.Forecasts(fo, so)}
    targets = design.targets
    post = sc.post_break_mask(targets)
    split = sc.tau is not None and not post.all()
    boot = B.bootstrap_indices(N_REPS, N_BOOT, np.random.SeedSequence(B.MASTER_SEED, spawn_key=(variant, index, 1)))

    err, cov = {}, {}
    for m, fc in fcs.items():
        err[m], cov[m] = B.errors_and_coverage(panel.y, fc, design)

    def rel_block(mask: np.ndarray | None) -> dict[str, list[float]]:
        mo = B.per_replication_mse(err["oracle"], mask)
        return {m: list(B.relative_msfe(B.per_replication_mse(err[m], mask), mo, boot)) for m in ORDER}

    out: dict = {"key": sc.key, "label": sc.label, "tau": sc.tau, "split": bool(split)}
    out["rel"] = rel_block(None)
    if split:
        out["rel_pre"] = rel_block(~post)
        out["rel_post"] = rel_block(post)

    mse_methods = np.vstack([B.per_replication_mse(err[m]) for m in B.METHODS])
    shares = B.win_shares(mse_methods)
    rel = np.array([out["rel"][m][0] for m in B.METHODS])
    best = int(np.argmin(rel))
    out["shares"] = dict(zip(B.METHODS, shares.tolist(), strict=True))
    out["best"] = B.METHODS[best]
    out["p_best"] = float(shares[best])
    out["regret"] = B.selection_regret(shares, rel)
    out["coverage"] = {m: float(cov[m].mean()) for m in ORDER}
    out["coverage_post"] = {m: float(cov[m][:, post].mean()) for m in ORDER}
    out["bias_post"] = {m: float(err[m][:, post].mean()) for m in ORDER}
    # bias-variance split of the post-break MSE, averaged over post-break targets
    mo_post = float(np.mean(err["oracle"][:, post] ** 2))
    out["bias2_post"] = {m: float(np.mean(err[m][:, post].mean(axis=0) ** 2) / mo_post) for m in ORDER}
    out["var_post"] = {m: float(np.mean(err[m][:, post].var(axis=0)) / mo_post) for m in ORDER}
    slope = fcs["ar_expanding"].diagnostics["slope"]
    out["slope_first"], out["slope_last"] = float(slope[:, 0].mean()), float(slope[:, -1].mean())
    d = fcs["ar_break"].diagnostics
    out["reject_by_origin"] = d["reject"].mean(axis=0).tolist()
    out["reject_first"], out["reject_last"] = float(d["reject"][:, 0].mean()), float(d["reject"][:, -1].mean())
    if sc.tau is not None and d["reject"][:, -1].any():
        dev = d["break_obs"][d["reject"][:, -1], -1] - sc.tau
        out["break_date_median_abs_error"] = float(np.median(np.abs(dev)))
    # per-replication ratio rolling / expanding, for the figure on single backtests
    out["_ratio_roll_exp"] = mse_methods[3] / mse_methods[2]
    out["_mse"] = mse_methods
    out["_err"] = err
    out["_panel"] = panel
    out["_fcs"] = fcs
    return out


def print_scenario(res: dict) -> None:
    print(f"\n--- {res['label']} [{res['key']}] ---")
    blocks = [("all targets", res["rel"])]
    if res["split"]:
        blocks += [("targets before the break", res["rel_pre"]), ("targets at or after the break", res["rel_post"])]
    for name, block in blocks:
        print(f"relative MSFE, {name} (95% bootstrap interval):")
        for m in ORDER:
            r, lo, hi = block[m]
            print(f"  {B.METHOD_LABELS[m]:<28} {r:6.3f}  [{lo:.3f}, {hi:.3f}]")
    print(f"population best: {B.METHOD_LABELS[res['best']]}; it wins {pct(res['p_best'])} of single backtests")
    print("win shares: " + ", ".join(f"{m} {pct(res['shares'][m])}" for m in B.METHODS))
    print(f"selection regret (expected relative MSFE of the backtest winner minus the best): {res['regret']:.3f}")
    print("coverage of nominal 90% intervals, all / post-break targets:")
    print("  " + "; ".join(f"{m} {pct(res['coverage'][m])} / {pct(res['coverage_post'][m])}" for m in ORDER))
    print("mean error at post-break targets: " + ", ".join(f"{m} {res['bias_post'][m]:+.3f}" for m in ORDER))
    print(
        "post-break MSE split (bias^2 + variance, in oracle units): "
        + ", ".join(f"{m} {res['bias2_post'][m]:.3f}+{res['var_post'][m]:.3f}" for m in B.METHODS)
    )
    print(f"expanding AR(1) slope, mean at first / last origin: {res['slope_first']:.3f} / {res['slope_last']:.3f}")
    line = f"break test rejects at first / last origin: {pct(res['reject_first'])} / {pct(res['reject_last'])}"
    if "break_date_median_abs_error" in res:
        line += f"; median |estimated - true break date| at last origin {res['break_date_median_abs_error']:.0f}"
    print(line)


def strip(res: dict) -> dict:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    design = B.Design()
    print("Companion numbers for the article on what research means in data science:")
    print("structural breaks and the reliability of common one-step forecasting methods.")
    print(f"Python {platform.python_version()}, numpy {np.__version__}; master seed {B.MASTER_SEED}")
    print(
        f"design: {design.n_obs} observations, burn-in {design.burn_in}, origins {design.first_origin}"
        f"-{design.n_obs - 2} ({len(design.origins)} one-step forecasts), rolling window {design.rolling_window},"
        f" trimming {design.trim:.0%}, intervals {design.level:.0%} (z = {design.z:.4f})"
    )
    print(
        f"replications per scenario {N_REPS:,}; bootstrap resamples {N_BOOT:,}; no-break draws for the test {N_NULL:,}"
    )

    # ---------------------------------------------------------------------------------------
    header("1. The break test: critical value and size")
    crit, null_f = B.null_critical_value(design, N_NULL, 0.6, B.seed_for(99, 0))
    print(f"sup-F 95th percentile with {design.first_origin} regression observations, 15% trimming: {crit:.3f}")
    print(f"sup-F null median {np.median(null_f):.3f}; 99th percentile {np.quantile(null_f, 0.99):.3f}")

    scenarios = B.main_scenarios()
    results = [run(sc, design, 0, i, crit) for i, sc in enumerate(scenarios)]
    by_key = {r["key"]: r for r in results}
    nb = by_key["none"]
    print(
        f"rejection rate in the no-break scenario: first origin {pct(nb['reject_first'])}, "
        f"last {pct(nb['reject_last'])}"
    )
    print(f"share of no-break replications rejected at one or more of the 60 origins: "
          f"{pct(float(nb['_fcs']['ar_break'].diagnostics['reject'].any(axis=1).mean()))}")  # fmt: skip
    h = int(np.ceil(design.trim * design.first_origin))
    print(f"with {design.trim:.0%} trimming the last {h} of {design.first_origin} regression observations cannot be a")
    print(f"break date at the first origin; at the last origin the latest locatable date is observation "
          f"{design.n_obs - 2 - int(np.ceil(design.trim * (design.n_obs - 2))) + 1}")  # fmt: skip

    # ---------------------------------------------------------------------------------------
    header("2. A world without breaks: the simulation against theory")
    phi = 0.6
    print(f"naive: theory 2/(1+phi) = {2 / (1 + phi):.4f}; simulated relative MSFE {nb['rel']['naive'][0]:.4f}")
    print(f"historical mean: theory 1/(1-phi^2) = {1 / (1 - phi**2):.4f}; simulated {nb['rel']['mean'][0]:.4f}")
    print(f"oracle coverage of nominal 90% intervals: {pct(nb['coverage']['oracle'], 2)}")
    print(f"expanding AR(1): relative MSFE {nb['rel']['ar_expanding'][0]:.4f} (parameter estimation error with about")
    print(f"240-300 observations; first-order theory 1 + 2/t gives {1 + 2 / 270:.4f} at t = 270)")
    print(f"rolling AR(1), window {design.rolling_window}: {nb['rel']['ar_rolling'][0]:.4f} (theory 1 + 2/w = "
          f"{1 + 2 / design.rolling_window:.4f})")  # fmt: skip

    # ---------------------------------------------------------------------------------------
    header("3-6. Main design: accuracy, selection, calibration and mechanisms")
    for res in results:
        print_scenario(res)

    print("\nSummary: population-best method and its margin over the expanding-window AR(1):")
    for res in results:
        b = res["best"]
        print(
            f"  {res['label']:<34} best {B.METHOD_LABELS[b]:<26} {res['rel'][b][0]:.3f}; "
            f"expanding {res['rel']['ar_expanding'][0]:.3f}; naive {res['rel']['naive'][0]:.3f}; "
            f"P(single backtest picks it) {pct(res['p_best'])}; regret {res['regret']:.3f}"
        )
    print("\nShare of replications in which the rolling AR(1) beats the expanding AR(1) over the 60 targets:")
    for res in results:
        print(f"  {res['label']:<34} {pct(float(np.mean(res['_ratio_roll_exp'] < 1)))}")

    # ---------------------------------------------------------------------------------------
    header("7. One replication read as a single analysis")
    ex = by_key[EXAMPLE_KEY]
    mse0 = ex["_mse"][:, 0]
    order = np.argsort(np.round(mse0, 12), kind="stable")  # ties (identical forecasts) in method order
    print(f"scenario {ex['label']}; replication 0; MSFE over 60 targets, best first:")
    oracle0 = float(np.mean((ex["_panel"].y[0, design.targets] - ex["_fcs"]["oracle"].mean[0]) ** 2))
    for j in order:
        m = B.METHODS[j]
        print(
            f"  {B.METHOD_LABELS[m]:<28} {mse0[j]:.3f} "
            f"(relative to the oracle in this replication {mse0[j] / oracle0:.3f})"
        )
    w = B.METHODS[order[0]]
    print(
        f"this replication's winner, {B.METHOD_LABELS[w]}, wins {pct(ex['shares'][w])} of the {N_REPS:,} replications;"
    )
    print(f"the population best is {B.METHOD_LABELS[ex['best']]} (relative MSFE {ex['rel'][ex['best']][0]:.3f}); "
          f"the winner's population relative MSFE is {ex['rel'][w][0]:.3f}")  # fmt: skip
    rej0 = ex["_fcs"]["ar_break"].diagnostics["reject"][0]
    same = np.array_equal(ex["_fcs"]["ar_break"].mean[0], ex["_fcs"]["ar_expanding"].mean[0])
    print(f"break test rejected at {int(rej0.sum())} of 60 origins in this replication; "
          f"break-test forecasts identical to the expanding window: {same}")  # fmt: skip
    i_exp, i_rol = B.METHODS.index("ar_expanding"), B.METHODS.index("ar_rolling")
    gap = (mse0[i_rol] - mse0[i_exp]) / mse0[i_exp]
    print(f"rolling minus expanding MSFE in this replication, relative to expanding: {pct(gap, 2)}")
    st, pv = B.diebold_mariano(ex["_err"]["ar_rolling"][:1], ex["_err"]["ar_expanding"][:1])
    print(f"Diebold-Mariano, rolling vs expanding, this replication: statistic {st[0]:+.2f}, p = {pv[0]:.2f}")
    print("Across replications of the same process (rolling vs expanding):")
    print(f"  rolling has the lower MSFE in {pct(float(np.mean(ex['_ratio_roll_exp'] < 1)))};")
    st, pv = B.diebold_mariano(ex["_err"]["ar_rolling"], ex["_err"]["ar_expanding"])
    print(f"  DM rejects equal accuracy at 5% in favour of rolling in {pct(float(np.mean((pv < 0.05) & (st < 0))))},")
    print(f"  in favour of expanding in {pct(float(np.mean((pv < 0.05) & (st > 0))))}")

    header("7b. Can one 60-step backtest tell the expanding and the rolling AR(1) apart?")
    print("share of replications in which DM (5%, two-sided) rejects equal accuracy: favouring rolling / expanding")
    for res in results:
        st, pv = B.diebold_mariano(res["_err"]["ar_rolling"], res["_err"]["ar_expanding"])
        a = float(np.mean((pv < 0.05) & (st < 0)))
        b = float(np.mean((pv < 0.05) & (st > 0)))
        res["dm_roll_exp"] = [a, b]
        print(f"  {res['label']:<34} {pct(a)} / {pct(b)}")

    # ---------------------------------------------------------------------------------------
    header("8. Robustness: persistence, heavy tails, window length")
    robust: dict[str, dict] = {}
    idx = {sc.key: i for i, sc in enumerate(scenarios)}
    for v, (name, (sc_over, de_over)) in enumerate(B.robustness_variants().items(), start=1):
        d = B.Design(**de_over) if de_over else design
        robust[name] = {}
        print(f"\nvariant {name}: scenario changes {sc_over or 'none'}, design changes {de_over or 'none'}")
        for key in B.ROBUSTNESS_KEYS:
            base = scenarios[idx[key]]
            sc = B.Scenario(**{**base.__dict__, **sc_over})
            res = run(sc, d, v, idx[key], crit)
            robust[name][key] = strip(res)
            rel = res["rel"]
            print(
                f"  {sc.label:<26} best {res['best']:<12} "
                + " ".join(f"{m}={rel[m][0]:.3f}" for m in B.METHODS)
                + f" | P(pick best) {pct(res['p_best'])}; coverage exp/roll {pct(res['coverage']['ar_expanding'])}/"
                f"{pct(res['coverage']['ar_rolling'])}; test rejects at first origin {pct(res['reject_first'])}"
            )
            if res["split"]:
                rp = res["rel_post"]
                print("    after the break: " + " ".join(f"{m}={rp[m][0]:.3f}" for m in B.METHODS))

    # ---------------------------------------------------------------------------------------
    summary = {
        "design": {"n_obs": design.n_obs, "first_origin": design.first_origin, "rolling_window": design.rolling_window},
        "critical_value": crit,
        "methods": list(ORDER),
        "labels": B.METHOD_LABELS,
        "main": [strip(r) for r in results],
        "robustness": robust,
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
    np.savez_compressed(
        RESULTS / "example.npz",
        y=ex["_panel"].y[:3],
        targets=design.targets,
        **{f"f_{m}": ex["_fcs"][m].mean[:3] for m in ORDER},
        **{f"s_{m}": ex["_fcs"][m].scale[:3] for m in ORDER},
        ratio=np.vstack([r["_ratio_roll_exp"] for r in results]),
        keys=np.array([r["key"] for r in results]),
    )


if __name__ == "__main__":
    main()
