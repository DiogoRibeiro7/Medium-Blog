"""Calibration checks for the structure-versus-shortfall correlations and the HHI granularity test.

Three questions that the descriptive robustness phase leaves open:

1. How far would the services-share rank correlations move if the set of countries
   changed (bootstrap over countries), and how often would a permutation of the
   shortfalls produce a correlation this large (permutation check)?
2. Do those correlations survive after removing what pre-shock growth and income level
   explain (partial rank correlation)? Services share is also correlated with both.
3. Is the A10 versus A64 rank agreement a granularity effect? The A10 partition is built
   here by summing A64 sections inside one snapshot, so only granularity changes.

The countries are a chosen panel that share shocks, not a random sample. Intervals and
permutation p-values are calibration yardsticks, not inferential claims. Standard
library only; fixed seed.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import eurostat_sectors as euro
import historical_shocks as shocks
import pipeline as p
import robustness as r

Record = dict[str, Any]
SEED = 20261128
BOOTSTRAP = 10_000
PERMUTATIONS = 20_000
YEARS = r.YEARS
# A10 groups expressed as A64 sections; section U is absent from the A64 snapshot.
A10_FROM_A64 = {"A": ("A",), "B-E": ("B", "C", "D", "E"), "F": ("F",), "G-I": ("G", "H", "I"),
                "J": ("J",), "K": ("K",), "L": ("L",), "M_N": ("M", "N"),
                "O-Q": ("O", "P", "Q"), "R-U": ("R", "S", "T")}
A3_FROM_A64 = {"agriculture": ("A",), "industry_and_construction": ("B", "C", "D", "E", "F"),
               "services": tuple("GHIJKLMNOPQRST")}


def solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Solve a small linear system by Gaussian elimination with partial pivoting."""
    n = len(vector)
    rows = [matrix[i][:] + [vector[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda i: abs(rows[i][col]))
        if abs(rows[pivot][col]) < 1e-12:
            raise ValueError("Singular system")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for i in range(col + 1, n):
            factor = rows[i][col] / rows[col][col]
            for j in range(col, n + 1):
                rows[i][j] -= factor * rows[col][j]
    solution = [0.0] * n
    for i in reversed(range(n)):
        solution[i] = (rows[i][n] - sum(rows[i][j] * solution[j] for j in range(i + 1, n))) / rows[i][i]
    return solution


def residuals(y: list[float], controls: list[list[float]]) -> list[float]:
    """Residuals of y after least-squares regression on an intercept and the controls."""
    design = [[1.0, *(c[i] for c in controls)] for i in range(len(y))]
    k = len(design[0])
    xtx = [[math.fsum(row[a] * row[b] for row in design) for b in range(k)] for a in range(k)]
    xty = [math.fsum(row[a] * value for row, value in zip(design, y, strict=True)) for a in range(k)]
    beta = solve(xtx, xty)
    return [value - math.fsum(b * x for b, x in zip(beta, row, strict=True))
            for row, value in zip(design, y, strict=True)]


def partial_spearman(x: list[float], y: list[float], controls: list[list[float]]) -> float | None:
    """Rank-based partial correlation: correlate residuals of the ranks on the control ranks."""
    if not controls:
        return r.spearman(x, y)
    ranked_controls = [r.midranks(c) for c in controls]
    try:
        rx, ry = residuals(r.midranks(x), ranked_controls), residuals(r.midranks(y), ranked_controls)
    except ValueError:
        return None
    return p_pearson(rx, ry)


def p_pearson(x: list[float], y: list[float]) -> float | None:
    """Pearson correlation of two equal-length lists, undefined for constants."""
    mx, my = math.fsum(x) / len(x), math.fsum(y) / len(y)
    xx, yy = math.fsum((a - mx) ** 2 for a in x), math.fsum((b - my) ** 2 for b in y)
    if xx <= 1e-18 or yy <= 1e-18:
        return None
    return math.fsum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / math.sqrt(xx * yy)


def percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated percentile of a sorted list."""
    position = q * (len(sorted_values) - 1)
    low = math.floor(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (position - low) * (sorted_values[high] - sorted_values[low])


def bootstrap_interval(statistic, columns: list[list[float]], rng: random.Random,
                       repetitions: int = BOOTSTRAP) -> tuple[float | None, float | None, int]:
    """Percentile 95% interval from resampling countries; returns (low, high, usable draws)."""
    n = len(columns[0])
    draws = []
    for _ in range(repetitions):
        index = [rng.randrange(n) for _ in range(n)]
        value = statistic(*([column[i] for i in index] for column in columns))
        if value is not None:
            draws.append(value)
    if len(draws) < repetitions // 2:
        return None, None, len(draws)
    draws.sort()
    return percentile(draws, 0.025), percentile(draws, 0.975), len(draws)


def permutation_p(x: list[float], y: list[float], rng: random.Random,
                  repetitions: int = PERMUTATIONS) -> float | None:
    """Two-sided Monte Carlo permutation p-value for the rank correlation."""
    observed = r.spearman(x, y)
    if observed is None:
        return None
    shuffled, count = y[:], 0
    for _ in range(repetitions):
        rng.shuffle(shuffled)
        value = r.spearman(x, shuffled)
        if value is not None and abs(value) >= abs(observed) - 1e-12:
            count += 1
    return (1 + count) / (1 + repetitions)


def structure_panels(wdi: p.Snapshot, metrics: list[Record]) -> list[Record]:
    """One row per country, episode and benchmark with structure, growth and income covariates."""
    structure = {(row["shock"], row["country"]): row for row in shocks.association_rows(wdi, metrics)}
    context = {(row["shock"], row["country"]): row for row in metrics
               if row["metric"] == "real_gdp_per_capita" and row["benchmark"] == "trend_5y"}
    rows = []
    for episode in shocks.SHOCKS:
        panel = r.benchmark_panel(metrics, episode.name, "real_gdp_per_capita")
        common = set.intersection(*(set(values) for values in panel.values()))
        for country in sorted(common):
            base = context.get((episode.name, country))
            level = None if base is None else base["anchor_level"]
            growth = None if base is None else base["trend_annual_growth_pct"]
            if not (r.finite(level) and level > 0 and r.finite(growth)):
                continue
            for model in shocks.MODELS:
                rows.append({"shock": episode.name, "country": country, "benchmark": model,
                             "shortfall": panel[model][country], "log_income": math.log(level),
                             "pre_growth_pct": growth,
                             **{f: structure[episode.name, country][f] for f in r.FEATURES}})
    return rows


def correlation_checks(rows: list[Record], features: tuple[str, ...]) -> list[Record]:
    """Interval, permutation check and partial correlations for each episode and benchmark."""
    results = []
    for episode in shocks.SHOCKS:
        for feature in features:
            for model in shocks.MODELS:
                sample = [row for row in rows if row["shock"] == episode.name
                          and row["benchmark"] == model and r.finite(row[feature])]
                x = [row[feature] for row in sample]
                y = [row["shortfall"] for row in sample]
                growth = [row["pre_growth_pct"] for row in sample]
                income = [row["log_income"] for row in sample]
                rng = random.Random(f"{SEED}/{episode.name}/{feature}/{model}")
                rho = r.spearman(x, y)
                low, high, usable = bootstrap_interval(r.spearman, [x, y], rng)
                record: Record = {
                    "shock": episode.name, "feature": feature, "benchmark": model, "n": len(sample),
                    "spearman": rho, "boot_low": low, "boot_high": high, "boot_draws": usable,
                    "perm_p": permutation_p(x, y, random.Random(f"{SEED}/perm/{episode.name}/{feature}/{model}")),
                    "feature_vs_growth": r.spearman(x, growth), "feature_vs_income": r.spearman(x, income),
                    "partial_growth": partial_spearman(x, y, [growth]),
                    "partial_income": partial_spearman(x, y, [income]),
                    "partial_both": partial_spearman(x, y, [growth, income]),
                }
                lo, hi, _ = bootstrap_interval(lambda a, b, g, i: partial_spearman(a, b, [g, i]),
                                               [x, y, growth, income], rng, 2_000)
                record.update(partial_both_low=lo, partial_both_high=hi)
                results.append(record)
    return results


def merge(values: dict[str, tuple[str, ...]], gva: dict[euro.CellKey, euro.Cell], geo: str, year: int) -> list[float | None]:
    """Sum A64 sections into groups, leaving a group missing if any section is missing."""
    merged = []
    for sections in values.values():
        parts = [euro.get(gva, geo, year, code, "CP_MEUR").value for code in sections]
        merged.append(None if any(v is None for v in parts) else math.fsum(parts))
    return merged


def granularity_ladder(a10: dict[euro.CellKey, euro.Cell], a64: dict[euro.CellKey, euro.Cell]) -> list[Record]:
    """Compare A64 HHI with coarser partitions built from the same A64 snapshot."""
    results = []
    published = {(row["geo"], row["year"]): row["hhi"] for row in euro.concentration_rows("a10", a10)}
    for year in YEARS:
        hhi: dict[str, dict[str, float]] = {"a64": {}, "a10_from_a64": {}, "a3_from_a64": {},
                                            "a10_published": {}, "services_share": {}}
        for geo in euro.GEO:
            if geo == "EU27_2020":
                continue
            total = euro.get(a64, geo, year, "TOTAL", "CP_MEUR").value
            for name, groups in (("a10_from_a64", A10_FROM_A64), ("a3_from_a64", A3_FROM_A64)):
                metric = euro.partition_metrics(merge(groups, a64, geo, year), total)
                if metric["complete_partition"]:
                    hhi[name][geo] = metric["hhi"]
            detailed = euro.partition_metrics(
                [euro.get(a64, geo, year, code, "CP_MEUR").value for code in euro.A64], total)
            if detailed["complete_partition"]:
                hhi["a64"][geo] = detailed["hhi"]
            if r.finite(published.get((geo, year))):
                hhi["a10_published"][geo] = published[geo, year]
            parts = [euro.get(a64, geo, year, code, "CP_MEUR").value for code in A3_FROM_A64["services"]]
            if total and total > 0 and all(v is not None for v in parts):
                hhi["services_share"][geo] = math.fsum(parts) / total
        for first, second in (("a10_from_a64", "a64"), ("a3_from_a64", "a64"),
                              ("a3_from_a64", "a10_from_a64"), ("a10_published", "a64"),
                              ("a10_published", "a10_from_a64"), ("a3_from_a64", "services_share"),
                              ("a10_from_a64", "services_share"), ("a64", "services_share")):
            common = sorted(set(hhi[first]) & set(hhi[second]))
            results.append({"year": year, "first": first, "second": second, "n": len(common),
                            "spearman": r.spearman([hhi[first][g] for g in common],
                                                   [hhi[second][g] for g in common])})
    return results


def run(data_dir: Path, output: Path | None, fetch: bool = False) -> dict[str, list[Record]]:
    """Reproduce the checks from the pinned registry inputs."""
    wdi = p.decode_rows(p.verified_files(p.WDI, data_dir, fetch), p.WDI)
    a10 = euro.decode(euro.load_input("a10", 0, data_dir, fetch), "B1G", ("CP_MEUR",))
    a64 = euro.decode(euro.load_input("a64", 0, data_dir, fetch), "B1G", ("CP_MEUR",))
    _, metrics = shocks.wdi_paths(wdi)
    tables = {
        "structure_checks": correlation_checks(structure_panels(wdi, metrics),
                                               ("services_pct_gdp", "manufacturing_pct_gdp")),
        "granularity_ladder": granularity_ladder(a10, a64),
    }
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        for name, rows in tables.items():
            p.write_csv(output / f"{name}.csv", rows)
    return tables


def report(tables: dict[str, list[Record]]) -> None:
    """Print compact text tables."""
    def f(value: float | None, digits: int = 3) -> str:
        return "  n/a" if value is None else f"{value:+.{digits}f}"
    print("services_pct_gdp: Spearman, 95% bootstrap interval, permutation p, partial (growth | income | both)")
    for row in tables["structure_checks"]:
        if row["feature"] != "services_pct_gdp":
            continue
        print(f"{row['shock']:<17}{row['benchmark']:<9}n={row['n']} rho={f(row['spearman'])} "
              f"[{f(row['boot_low'])},{f(row['boot_high'])}] p={row['perm_p']:.3f} | "
              f"growth={f(row['partial_growth'])} income={f(row['partial_income'])} "
              f"both={f(row['partial_both'])} [{f(row['partial_both_low'])},{f(row['partial_both_high'])}]")
    print("\nservices share vs pre-shock growth and income (benchmark-free):")
    seen = set()
    for row in tables["structure_checks"]:
        key = (row["shock"], row["feature"])
        if row["feature"] == "services_pct_gdp" and key not in seen:
            seen.add(key)
            print(f"{row['shock']:<17}vs growth {f(row['feature_vs_growth'])}  vs log income {f(row['feature_vs_income'])}")
    print("\nmanufacturing_pct_gdp: Spearman, interval, permutation p, partial both")
    for row in tables["structure_checks"]:
        if row["feature"] == "manufacturing_pct_gdp":
            print(f"{row['shock']:<17}{row['benchmark']:<9}n={row['n']} rho={f(row['spearman'])} "
                  f"[{f(row['boot_low'])},{f(row['boot_high'])}] p={row['perm_p']:.3f} | "
                  f"both={f(row['partial_both'])}")
    print("\nHHI rank agreement within one A64 snapshot:")
    for row in tables["granularity_ladder"]:
        print(f"{row['year']} {row['first']:<14}vs {row['second']:<15}n={row['n']} rho={f(row['spearman'])}")


def main() -> None:
    """Run with an optional pinned-source fetch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=p.HERE / "data")
    parser.add_argument("--output", type=Path, default=None, help="optional directory for CSV tables")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    tables = run(args.data_dir, args.output, args.fetch)
    report(tables)
    print(json.dumps({"seed": SEED, "bootstrap": BOOTSTRAP, "permutations": PERMUTATIONS}))


if __name__ == "__main__":
    main()
