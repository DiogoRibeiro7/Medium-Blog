"""Validate the complete real-data grid, summarise within cells, contrast and draw figures.

Usage: python aggregate_real.py CELLS_DIR OUTPUT_DIR
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, stdev
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from real_run import DESIGN, FAMILIES, METRICS, PARENT, POPULATIONS, PHASE_C, candidates, write_tsv  # noqa: E402

Row = dict[str, Any]
KEYS = ("population", "n", "d", "seed", "tier", "family")
CELL = ("population", "n", "d", "tier", "family")
TOL = 1e-12


def key(row: Row, cols: tuple[str, ...] = KEYS) -> tuple[str, ...]:
    return tuple(str(row[c]) for c in cols)


def indexed(rows: list[Row], cols: tuple[str, ...] = KEYS) -> dict[tuple[str, ...], Row]:
    out: dict[tuple[str, ...], Row] = {}
    for r in rows:
        k = key(r, cols)
        if k in out:
            raise ValueError(f"Duplicate row: {k}")
        out[k] = r
    return out


def read(path: Path) -> list[Row]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file, delimiter="\t"))


def finite(row: Row, field: str) -> float:
    x = float(row[field])
    if not math.isfinite(x):
        raise ValueError(f"Nonfinite {field}: {key(row)}")
    return x


def grid() -> set[tuple[str, ...]]:
    return {tuple(map(str, x)) for x in product(POPULATIONS, DESIGN["training_sizes"], DESIGN["dimensions"],
                                                 DESIGN["seeds"], PARENT["tiers"], FAMILIES)}


def validate(results: list[Row], cands: list[Row], resources: list[Row], env: list[Row]) -> None:
    expected = grid()
    res, rsc = indexed(results), indexed(resources)
    if any(set(x) != expected for x in (res, rsc, indexed(env))):
        raise ValueError("Incomplete or unexpected result/resource/environment grid")
    groups: dict[tuple[str, ...], list[Row]] = defaultdict(list)
    for c in cands:
        groups[key(c)].append(c)
    if set(groups) != expected:
        raise ValueError("Incomplete candidate grid")
    splits: dict[tuple[str, ...], set[str]] = defaultdict(set)
    # Each cell builds its table once. Cells of one population must agree on the row count; their
    # digests may differ, because NumPy's vectorised log can differ in the last bit between processor
    # families (deviation recorded in DESIGN.md). Every digest is kept in the manifest.
    tables: dict[tuple[str, ...], set[str]] = defaultdict(set)
    rows: dict[str, set[int]] = defaultdict(set)
    for e in env:
        tables[(e["population"], str(e["n"]), str(e["d"]))].add(e["table_sha256"])
        rows[e["population"]].add(int(e["table_rows"]))
    if any(len(v) != 1 for v in tables.values()) or any(len(v) != 1 for v in rows.values()):
        raise ValueError("A cell used more than one table, or cells of a population differ in rows")
    for k, row in res.items():
        plan = candidates(row["family"])
        cs = sorted(groups[k], key=lambda c: int(c["index"]))
        if [(int(c["index"]), c["candidate"]) for c in cs] != list(enumerate(plan)):
            raise ValueError(f"Candidate inventory mismatch: {k}")
        good = [c for c in cs if c["status"] == "ok"]
        if any(c["status"] == "failed" and (not c["error"] or c["validation_energy"]) for c in cs):
            raise ValueError(f"Unexplained candidate failure: {k}")
        if int(row["valid_candidates"]) != len(good) or int(row["planned_candidates"]) != len(plan):
            raise ValueError(f"Invalid budget inventory: {k}")
        if good:
            best = min(good, key=lambda c: (finite(c, "validation_energy"), int(c["index"])))
            if [c for c in cs if c["selected"] == "True"] != [best] or row["selected_candidate"] != best["candidate"]:
                raise ValueError(f"Selection mismatch: {k}")
        elif row["status"] != "no_valid_candidate":
            raise ValueError(f"Invalid no-candidate result: {k}")
        if row["status"] == "ok":
            for m in METRICS:
                finite(row, m)
        if row["family"] in ("Flow", "Diffusion"):
            steps = PHASE_C["tiers"][row["tier"]]["neural_steps"]
            if any(c["status"] == "ok" and int(c["steps"]) != steps for c in cs):
                raise ValueError(f"Step budget mismatch: {k}")
        sha = row["split_sha256"]
        if any(c["split_sha256"] != sha for c in cs) or rsc[k]["split_sha256"] != sha:
            raise ValueError(f"Split identity mismatch: {k}")
        splits[k[:4]].add(sha)
    if any(len(s) != 1 for s in splits.values()):
        raise ValueError("Families or settings used different splits")


def summarise(results: list[Row], resources: list[Row]) -> list[Row]:
    timing = indexed(resources)
    cells: dict[tuple[str, ...], list[Row]] = defaultdict(list)
    for r in results:
        cells[key(r, CELL)].append(r)
    out = []
    for cell, rows in sorted(cells.items()):
        ok = [r for r in rows if r["status"] == "ok"]
        rec: Row = dict(zip(CELL, cell))
        rec.update(planned=len(rows), completed=len(ok),
                   valid_candidates=sum(int(r["valid_candidates"]) for r in rows),
                   planned_candidates=sum(int(r["planned_candidates"]) for r in rows))
        rec.update({m: mean(finite(r, m) for r in ok) if ok else None for m in METRICS})
        for f in ("fit_wall_s", "fit_cpu_s"):
            rec[f+"_all"] = mean(finite(timing[key(r)], f) for r in rows)
        for f in ("release_wall_s", "release_cpu_s", "large_release_wall_s", "large_release_cpu_s", "peak_rss_bytes"):
            vals = [finite(timing[key(r)], f) for r in ok if timing[key(r)][f]]
            rec[f+"_complete"] = mean(vals) if vals else None
        rec["parameters_mean"] = mean(float(r["parameters"]) for r in ok) if ok else None
        out.append(rec)
    return out


def contrasts(results: list[Row]) -> list[Row]:
    by = indexed(results)
    plan = [("primary", c) for c in DESIGN["primary_contrasts"]]+[("secondary", c) for c in DESIGN["secondary_contrasts"]]
    out = []
    for pop, n, d, tier in product(POPULATIONS, DESIGN["training_sizes"], DESIGN["dimensions"], PARENT["tiers"]):
        for kind, (focal, base) in plan:
            pairs = [(by[(pop, str(n), str(d), str(s), tier, focal)], by[(pop, str(n), str(d), str(s), tier, base)])
                     for s in DESIGN["seeds"]]
            valid = [(a, b) for a, b in pairs if a["status"] == b["status"] == "ok"]
            for metric in DESIGN["contrast_metrics"]:
                delta = [finite(a, metric)-finite(b, metric) for a, b in valid]
                tied = [abs(x) <= TOL*max(1., abs(finite(a, metric)), abs(finite(b, metric))) for x, (a, b) in zip(delta, valid)]
                out.append(dict(population=pop, n=n, d=d, tier=tier, kind=kind, focal=focal, baseline=base, metric=metric,
                                paired_n=len(delta), delta_mean=mean(delta) if delta else None,
                                delta_sd=stdev(delta) if len(delta) > 1 else None,
                                wins=sum(x < 0 and not t for x, t in zip(delta, tied)), ties=sum(tied),
                                losses=sum(x > 0 and not t for x, t in zip(delta, tied))))
    return out


def figures(summary: list[Row], results: list[Row], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    (output/"print").mkdir(exist_ok=True)
    by = indexed(results)
    show = ["Gaussian", "GMM", "KDE", "Mean-only", "LGT", "VAE", "Flow", "Diffusion"]
    colors = {"Gaussian": "#9aa0a6", "GMM": "#5f6368", "KDE": "#202124", "Mean-only": "#8ab4f8", "LGT": "#1a73e8",
              "VAE": "#f9ab00", "Flow": "#d93025", "Diffusion": "#188038"}
    for metric, label in (("structured_energy", "Test energy, first two features"), ("energy", "Test energy, all features")):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
        for col, pop in enumerate(POPULATIONS):
            for r_i, d in enumerate(DESIGN["dimensions"]):
                ax = axes[r_i, col]
                oracle = []
                for j, fam in enumerate(show):
                    for off, n in ((-.17, 128), (.17, 512)):
                        rows = [by[(pop, str(n), d, str(s), "large", fam)] for s in DESIGN["seeds"]]
                        vals = [finite(r, metric) for r in rows if r["status"] == "ok"]
                        ax.scatter([j+off]*len(vals), vals, s=13, color=colors[fam], marker="^" if n == 128 else "o",
                                   linewidths=0, alpha=.9)
                        if vals:
                            ax.plot([j+off-.13, j+off+.13], [mean(vals)]*2, color=colors[fam], lw=2)
                for n in (128, 512):
                    oracle.append(mean(finite(by[(pop, str(n), d, str(s), "large", "Oracle")], metric) for s in DESIGN["seeds"]))
                ax.axhspan(min(oracle), max(oracle), color="#e8f0fe", zorder=0)
                ax.set_yscale("log")
                ax.set_xticks(range(len(show)))
                ax.set_xticklabels(show, rotation=45, ha="right", fontsize=8)
                ax.set_title(f"{pop}, d = {d}", fontsize=10)
                ax.grid(axis="y", color="#eeeeee", lw=.6)
                ax.spines[["top", "right"]].set_visible(False)
                if col == 0:
                    ax.set_ylabel(label, fontsize=9)
        fig.suptitle("Large setting, five seeds. Triangles: 128 training rows, circles: 512. Bars: means. "
                     "Shaded band: range of the two held-out oracle means.", fontsize=10)
        fig.tight_layout()
        fig.savefig(output/f"{metric}-by-family.png", dpi=160)
        fig.savefig(output/"print"/f"{metric}-by-family.pdf", metadata={"CreationDate": None})
        plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, pop in zip(axes, POPULATIONS):
        for fam in show:
            pts = [r for r in summary if r["population"] == pop and r["n"] == "512" and r["d"] == "8"
                   and r["family"] == fam and r["completed"]]
            pts.sort(key=lambda r: list(PARENT["tiers"]).index(r["tier"]))
            ax.plot([r["fit_cpu_s_all"] for r in pts], [r["structured_energy"] for r in pts], marker="o",
                    color=colors[fam], label=fam, lw=1.2, ms=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{pop}, n = 512, d = 8", fontsize=10)
        ax.set_xlabel("Mean fit and search CPU seconds", fontsize=9)
        ax.grid(color="#eeeeee", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean structured test energy", fontsize=9)
    axes[-1].legend(fontsize=7, frameon=False)
    fig.suptitle("Small and large settings joined by a line. Timings compare families only within a cell.", fontsize=10)
    fig.tight_layout()
    fig.savefig(output/"resource-frontier.png", dpi=160)
    fig.savefig(output/"print"/"resource-frontier.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    cells = sorted(p.parent for p in a.inputs.rglob("results.tsv"))
    results = [r for c in cells for r in read(c/"results.tsv")]
    cands = [r for c in cells for r in read(c/"candidates.tsv")]
    resources = [r for c in cells for r in read(c/"resources.tsv")]
    env = [r for c in cells for r in json.loads((c/"environment.json").read_text(encoding="utf-8"))]
    validate(results, cands, resources, env)
    summary = summarise(results, resources)
    for name, rows in [("results", results), ("candidates", cands), ("resources", resources),
                       ("summary", summary), ("paired", contrasts(results))]:
        write_tsv(a.output/(name+".tsv"), rows)
    (a.output/"environment.json").write_text(json.dumps(env, indent=2)+"\n", encoding="utf-8")
    (a.output/"failures.json").write_text(json.dumps({
        "candidates": [r for r in cands if r["status"] != "ok"],
        "results": [r for r in results if r["status"] != "ok"]}, indent=2)+"\n", encoding="utf-8")
    figures(summary, results, a.output/"figures")
    design_sha = hashlib.sha256((HERE/"design.json").read_bytes()).hexdigest()
    if {r["design_sha256"] for r in env} != {design_sha}:
        raise ValueError("Worker design hash does not match the design")
    manifest = {"design_sha256": design_sha,
                "population_tables": {f'{e["population"]} n={e["n"]} d={e["d"]}': {"sha256": e["table_sha256"], "rows": e["table_rows"],
                                      "cpu": e["cpu"]} for e in env},
                "git_commits": sorted({r["git_commit"] for r in env}), "run_ids": sorted({r["run_id"] for r in env}),
                "files": {p.relative_to(a.output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(a.output.rglob("*")) if p.is_file() and p.name != "manifest.json"}}
    (a.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    ok = sum(r["status"] == "ok" for r in results)
    print(f"Validated {len(results)} results, {len(cands)} candidates; completed {ok}/{len(results)}.")


if __name__ == "__main__":
    main()
