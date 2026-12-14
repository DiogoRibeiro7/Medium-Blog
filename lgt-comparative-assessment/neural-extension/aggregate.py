"""Validate the complete Phase C grid, summarise within cells and compare with Phase B.

Usage: python aggregate.py CELLS_DIR OUTPUT_DIR [--archive ../evidence]
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any
import sys

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/"benchmark"))
from data import DESIGN as PARENT  # noqa: E402
from neural_run import FAMILIES, METRICS, PHASE, candidates, write_tsv  # noqa: E402

Row = dict[str, Any]
KEYS = ("law", "n", "d", "seed", "tier", "family")
CELL = ("law", "n", "d", "tier", "family")
TOL = 1e-12


def key(row: Row, columns: tuple[str, ...] = KEYS) -> tuple[str, ...]:
    return tuple(str(row[c]) for c in columns)


def indexed(rows: list[Row], columns: tuple[str, ...] = KEYS) -> dict[tuple[str, ...], Row]:
    out: dict[tuple[str, ...], Row] = {}
    for row in rows:
        k = key(row, columns)
        if k in out:
            raise ValueError(f"Duplicate row: {k}")
        out[k] = row
    return out


def read(path: Path) -> list[Row]:
    delimiter = "\t" if path.suffix == ".tsv" else ","
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file, delimiter=delimiter))


def finite(row: Row, field: str) -> float:
    x = float(row[field])
    if not math.isfinite(x):
        raise ValueError(f"Nonfinite {field}: {key(row)}")
    return x


def validate(results: list[Row], cands: list[Row], resources: list[Row], env: list[Row]) -> None:
    expected = {tuple(map(str, x)) for x in product(
        PARENT["laws"], PARENT["training_sizes"], PARENT["dimensions"], PARENT["seeds"],
        PARENT["tiers"], FAMILIES)}
    res, rsc = indexed(results), indexed(resources)
    if any(set(x) != expected for x in (res, rsc, indexed(env))):
        raise ValueError("Incomplete or unexpected result/resource/environment grid")
    groups: dict[tuple[str, ...], list[Row]] = defaultdict(list)
    for c in cands:
        groups[key(c)].append(c)
    if set(groups) != expected:
        raise ValueError("Incomplete candidate grid")
    shas: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for k, row in res.items():
        plan = candidates(row["family"])
        cs = sorted(groups[k], key=lambda c: int(c["index"]))
        if [(int(c["index"]), c["candidate"]) for c in cs] != list(enumerate(plan)):
            raise ValueError(f"Candidate inventory mismatch: {k}")
        good = [c for c in cs if c["status"] == "ok"]
        chosen = [c for c in cs if c["selected"] == "True"]
        if any(c["status"] == "failed" and (not c["error"] or c["validation_energy"]) for c in cs):
            raise ValueError(f"Unexplained candidate failure: {k}")
        if int(row["planned_candidates"]) != len(plan) or int(row["valid_candidates"]) != len(good):
            raise ValueError(f"Invalid budget inventory: {k}")
        if good:
            best = min(good, key=lambda c: (finite(c, "validation_energy"), int(c["index"])))
            if chosen != [best] or row["selected_candidate"] != best["candidate"]:
                raise ValueError(f"Selection mismatch: {k}")
        elif chosen or row["status"] != "no_valid_candidate":
            raise ValueError(f"Invalid no-candidate result: {k}")
        if row["status"] == "ok":
            for metric in METRICS:
                finite(row, metric)
        if row["family"] in PHASE["new_families"]:
            steps = PHASE["tiers"][row["tier"]]["neural_steps"]
            if any(c["status"] == "ok" and int(c["steps"]) != steps for c in cs):
                raise ValueError(f"Step budget mismatch: {k}")
        sha = row["split_sha256"]
        if any(c["split_sha256"] != sha for c in cs) or rsc[k]["split_sha256"] != sha:
            raise ValueError(f"Split identity mismatch: {k}")
        shas[k[:4]].add(sha)
    if any(len(s) != 1 for s in shas.values()):
        raise ValueError("Families or tiers used different splits")


def summarise(results: list[Row], resources: list[Row]) -> list[Row]:
    timing = indexed(resources)
    cells: dict[tuple[str, ...], list[Row]] = defaultdict(list)
    for row in results:
        cells[key(row, CELL)].append(row)
    out = []
    for cell, rows in sorted(cells.items()):
        ok = [r for r in rows if r["status"] == "ok"]
        rec: Row = dict(zip(CELL, cell))
        rec.update(planned=len(rows), completed=len(ok),
                   valid_candidates=sum(int(r["valid_candidates"]) for r in rows),
                   planned_candidates=sum(int(r["planned_candidates"]) for r in rows))
        rec.update({m: mean(finite(r, m) for r in ok) if ok else None for m in METRICS})
        for field in ("fit_wall_s", "fit_cpu_s"):
            rec[field+"_all"] = mean(finite(timing[key(r)], field) for r in rows)
        for field in ("release_wall_s", "release_cpu_s", "large_release_wall_s", "large_release_cpu_s", "peak_rss_bytes"):
            vals = [finite(timing[key(r)], field) for r in ok if timing[key(r)][field]]
            rec[field+"_complete"] = mean(vals) if vals else None
        rec["parameters_mean"] = mean(float(r["parameters"]) for r in ok) if ok else None
        out.append(rec)
    return out


def contrasts(results: list[Row]) -> list[Row]:
    by = indexed(results)
    out = []
    plan = [("primary", c) for c in PHASE["primary_contrasts"]]+[("secondary", c) for c in PHASE["secondary_contrasts"]]
    for law, n, d, tier in product(PARENT["laws"], PARENT["training_sizes"], PARENT["dimensions"], PARENT["tiers"]):
        for kind, (focal, base) in plan:
            pairs = [(by[(law, str(n), str(d), str(s), tier, focal)], by[(law, str(n), str(d), str(s), tier, base)])
                     for s in PARENT["seeds"]]
            valid = [(a, b) for a, b in pairs if a["status"] == b["status"] == "ok"]
            for metric in PHASE["contrast_metrics"]:
                delta = [finite(a, metric)-finite(b, metric) for a, b in valid]
                tied = [abs(x) <= TOL*max(1., abs(finite(a, metric)), abs(finite(b, metric))) for x, (a, b) in zip(delta, valid)]
                out.append(dict(law=law, n=n, d=d, tier=tier, kind=kind, focal=focal, baseline=base, metric=metric,
                                paired_n=len(delta), delta_mean=mean(delta) if delta else None,
                                delta_sd=stdev(delta) if len(delta) > 1 else None,
                                wins=sum(x < 0 and not t for x, t in zip(delta, tied)), ties=sum(tied),
                                losses=sum(x > 0 and not t for x, t in zip(delta, tied))))
    return out


def archive_check(results: list[Row], archive: Path) -> list[Row]:
    """Compare the Phase C refits of the Phase B families with the archived Phase B rows."""
    old = indexed(read(archive/"results.csv"))
    out = []
    for k, row in sorted(indexed(results).items()):
        if row["family"] not in PHASE["parent_families"]:
            continue
        ref = old[k]
        rec: Row = dict(zip(KEYS, k), split_match=row["split_sha256"] == ref["split_sha256"],
                        status_match=row["status"] == ref["status"],
                        selection_match=row["selected_candidate"] == ref["selected_candidate"])
        for m in PARENT["primary_metrics"]+PARENT["context_metrics"]:
            rec[m+"_abs_diff"] = (abs(finite(row, m)-finite(ref, m))
                                  if row["status"] == ref["status"] == "ok" else None)
        out.append(rec)
    return out


def figures(summary: list[Row], results: list[Row], output: Path) -> None:
    """Medium PNGs and print PDFs from the same evidence."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    (output/"print").mkdir(exist_ok=True)
    show = ["Gaussian", "GMM", "KDE", "Mean-only", "LGT", "VAE", "Flow", "Diffusion"]
    colors = {"Gaussian": "#9aa0a6", "GMM": "#5f6368", "KDE": "#202124", "Mean-only": "#8ab4f8",
              "LGT": "#1a73e8", "VAE": "#f9ab00", "Flow": "#d93025", "Diffusion": "#188038"}
    by = indexed(results)
    for metric, label in (("energy", "Test energy, all coordinates"), ("structured_energy", "Test energy, first two coordinates")):
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharey=False)
        for col, law in enumerate(PARENT["laws"]):
            for row_i, d in enumerate(PARENT["dimensions"]):
                ax = axes[row_i, col]
                for j, fam in enumerate(show):
                    for off, n in ((-.17, 128), (.17, 512)):
                        vals = [finite(by[(law, str(n), str(d), str(s), "large", fam)], metric)
                                for s in PARENT["seeds"] if by[(law, str(n), str(d), str(s), "large", fam)]["status"] == "ok"]
                        ax.scatter([j+off]*len(vals), vals, s=14, color=colors[fam],
                                   marker="o" if n == 512 else "^", alpha=.85, linewidths=0)
                        if vals:
                            ax.plot([j+off-.12, j+off+.12], [mean(vals)]*2, color=colors[fam], lw=2)
                ax.set_yscale("log")
                ax.set_xticks(range(len(show)))
                ax.set_xticklabels(show, rotation=45, ha="right", fontsize=8)
                ax.set_title(f"{law}, d = {d}", fontsize=10)
                ax.grid(axis="y", color="#e8eaed", lw=.6)
                ax.spines[["top", "right"]].set_visible(False)
                if col == 0:
                    ax.set_ylabel(label, fontsize=9)
        fig.suptitle("Large setting, five seeds per cell. Triangles: 128 training rows, circles: 512. Bars: means.", fontsize=10)
        fig.tight_layout()
        fig.savefig(output/f"{metric}-by-family.png", dpi=160)
        fig.savefig(output/"print"/f"{metric}-by-family.pdf", metadata={"CreationDate": None})
        plt.close(fig)
    # Resource frontier within one cell per law (same runner within a cell).
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, law in zip(axes, PARENT["laws"]):
        for fam in show:
            pts = [r for r in summary if r["law"] == law and r["n"] == "512" and r["d"] == "8" and r["family"] == fam and r["completed"]]
            pts.sort(key=lambda r: list(PARENT["tiers"]).index(r["tier"]))
            ax.plot([r["fit_cpu_s_all"] for r in pts], [r["structured_energy"] for r in pts], marker="o",
                    color=colors[fam], label=fam, lw=1.2, ms=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{law}, n = 512, d = 8", fontsize=10)
        ax.set_xlabel("Mean fit and search CPU seconds", fontsize=9)
        ax.grid(color="#e8eaed", lw=.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean structured test energy", fontsize=9)
    axes[-1].legend(fontsize=7, frameon=False)
    fig.suptitle("Small and large settings joined by a line. Timings compare families only within a cell.", fontsize=10)
    fig.tight_layout()
    fig.savefig(output/"resource-frontier.png", dpi=160)
    fig.savefig(output/"print"/"resource-frontier.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, default=HERE.parent/"evidence")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cells = sorted(p.parent for p in args.inputs.rglob("results.tsv"))
    results = [r for c in cells for r in read(c/"results.tsv")]
    cands = [r for c in cells for r in read(c/"candidates.tsv")]
    resources = [r for c in cells for r in read(c/"resources.tsv")]
    env = [r for c in cells for r in json.loads((c/"environment.json").read_text(encoding="utf-8"))]
    validate(results, cands, resources, env)
    summary = summarise(results, resources)
    paired = contrasts(results)
    archive = archive_check(results, args.archive)
    for name, rows in [("results", results), ("candidates", cands), ("resources", resources),
                       ("summary", summary), ("paired", paired), ("archive-check", archive)]:
        write_tsv(args.output/(name+".tsv"), rows)
    (args.output/"environment.json").write_text(json.dumps(env, indent=2)+"\n", encoding="utf-8")
    (args.output/"failures.json").write_text(json.dumps({
        "candidates": [r for r in cands if r["status"] != "ok"],
        "results": [r for r in results if r["status"] != "ok"]}, indent=2)+"\n", encoding="utf-8")
    figures(summary, results, args.output/"figures")
    design_sha = hashlib.sha256((HERE/"design.json").read_bytes()).hexdigest()
    if {r["design_sha256"] for r in env} != {design_sha}:
        raise ValueError("Worker design hash does not match aggregation design")
    manifest = {"design_sha256": design_sha,
                "git_commits": sorted({r["git_commit"] for r in env}),
                "run_ids": sorted({r["run_id"] for r in env}),
                "files": {p.relative_to(args.output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(args.output.rglob("*")) if p.is_file() and p.name != "manifest.json"}}
    (args.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    ok = sum(r["status"] == "ok" for r in results)
    print(f"Validated {len(results)} results, {len(cands)} candidates, {len(paired)} contrasts; completed {ok}/{len(results)}.")
    print(f"Archive check: {sum(r['selection_match'] for r in archive)}/{len(archive)} selections match Phase B.")


if __name__ == "__main__":
    main()
