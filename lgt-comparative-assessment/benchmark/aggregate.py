"""Validate complete frozen-grid artifacts and calculate within-cell contrasts."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import product
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import DESIGN
from run import write_csv

Row = dict[str, Any]
METRICS = DESIGN["primary_metrics"]+DESIGN["secondary_metrics"]+DESIGN["context_metrics"]
KEYS = ("law", "n", "d", "seed", "tier", "family")
CELL = ("law", "n", "d", "tier", "family")


def key(row: Row, columns: tuple[str, ...] = KEYS) -> tuple[str, ...]:
    return tuple(str(row[col]) for col in columns)


def indexed(rows: list[Row], columns: tuple[str, ...] = KEYS) -> dict[tuple[str, ...], Row]:
    out: dict[tuple[str, ...], Row] = {}
    for row in rows:
        k = key(row, columns)
        if k in out:
            raise ValueError(f"Duplicate row: {k}")
        out[k] = row
    return out


def read_csv(path: Path) -> list[Row]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def finite(row: Row, field: str) -> float:
    x = float(row[field])
    if not math.isfinite(x):
        raise ValueError(f"Nonfinite {field}: {key(row)}")
    return x


def validate(results: list[Row], candidates: list[Row], resources: list[Row],
             env: list[Row]) -> None:
    """Require every frozen family, seed, candidate, resource and provenance row."""
    expected = {tuple(map(str, x)) for x in product(
        DESIGN["laws"], DESIGN["training_sizes"], DESIGN["dimensions"], DESIGN["seeds"],
        DESIGN["tiers"], DESIGN["families"])}
    result_map = indexed(results)
    resource_map = indexed(resources)
    if any(set(index) != expected for index in (result_map, resource_map, indexed(env))):
        raise ValueError("Incomplete or unexpected result/resource/environment grid")
    groups: dict[tuple[str, ...], list[Row]] = defaultdict(list)
    fingerprints: dict[tuple[str, ...], set[str]] = defaultdict(set)
    for c in candidates:
        groups[key(c)].append(c)
    if set(groups) != expected:
        raise ValueError("Incomplete candidate grid")
    for k, row in result_map.items():
        plan = DESIGN["candidates"][row["family"]]
        cs = sorted(groups[k], key=lambda c: int(c["index"]))
        if [(int(c["index"]), c["candidate"]) for c in cs] != list(enumerate(plan)):
            raise ValueError(f"Candidate inventory mismatch: {k}")
        if any(c["status"] not in ("ok", "failed") for c in cs):
            raise ValueError(f"Unknown candidate status: {k}")
        if any(c["status"] == "failed" and (not c["error"] or c["validation_energy"]) for c in cs):
            raise ValueError(f"Unexplained candidate failure: {k}")
        good = [c for c in cs if c["status"] == "ok"]
        chosen = [c for c in cs if c["selected"] == "True"]
        if int(row["planned_candidates"]) != len(plan) or int(row["valid_candidates"]) != len(good):
            raise ValueError(f"Invalid budget inventory: {k}")
        if good:
            best = min(good, key=lambda c: (finite(c, "validation_energy"), int(c["index"])))
            if (chosen != [best] or row["selected_candidate"] != best["candidate"]
                    or row["selected_index"] != best["index"]
                    or finite(row, "validation_energy") != finite(best, "validation_energy")):
                raise ValueError(f"Selection mismatch: {k}")
            if row["status"] not in ("ok", "release_failed"):
                raise ValueError(f"Invalid result status: {k}")
        elif chosen or row["status"] != "no_valid_candidate":
            raise ValueError(f"Invalid no-candidate result: {k}")
        if row["status"] == "ok":
            for metric in METRICS:
                finite(row, metric)
        elif any(row[m] for m in METRICS):
            raise ValueError(f"Failed release has performance values: {k}")
        sha = row["split_sha256"]
        if len(sha) != 64 or any(c["split_sha256"] != sha for c in cs) or resource_map[k]["split_sha256"] != sha:
            raise ValueError(f"Split identity mismatch: {k}")
        fingerprints[k[:4]].add(sha)
        for field in ("fit_wall_s", "fit_cpu_s"):
            if finite(resource_map[k], field) < 0:
                raise ValueError(f"Invalid timing: {k}")
    if any(len(s) != 1 for s in fingerprints.values()):
        raise ValueError("Models or tiers used different splits")


def summarize(results: list[Row], resources: list[Row]) -> tuple[list[Row], list[Row]]:
    """Summarise only within cells; keep completion and conditional quality separate."""
    timing = indexed(resources)
    cells: dict[tuple[str, ...], list[Row]] = defaultdict(list)
    for row in results:
        cells[key(row, CELL)].append(row)
    summary: list[Row] = []
    for cell, rows in sorted(cells.items()):
        ok = [r for r in rows if r["status"] == "ok"]
        record: Row = dict(zip(CELL, cell))
        record.update(planned=len(rows), completed=len(ok),
                      valid_candidates=sum(int(r["valid_candidates"]) for r in rows),
                      planned_candidates=sum(int(r["planned_candidates"]) for r in rows))
        record.update({m: mean(finite(r, m) for r in ok) if ok else None for m in METRICS})
        # Fit time includes failed searches. Generation time is conditional on completion.
        for field in ("fit_wall_s", "fit_cpu_s"):
            record[field+"_all"] = mean(finite(timing[key(r)], field) for r in rows)
            record[field+"_complete"] = mean(finite(timing[key(r)], field) for r in ok) if ok else None
        for field in ("release_wall_s", "release_cpu_s", "large_release_wall_s", "large_release_cpu_s",
                      "peak_rss_bytes"):
            vals = [finite(timing[key(r)], field) for r in ok if timing[key(r)][field]]
            record[field+"_complete"] = mean(vals) if vals else None
        summary.append(record)
    by_key = indexed(results)
    paired: list[Row] = []
    for law, n, d, tier in product(DESIGN["laws"], DESIGN["training_sizes"],
                                   DESIGN["dimensions"], DESIGN["tiers"]):
        for focal, baseline in DESIGN["primary_contrasts"]:
            pairs = [(by_key[(law, str(n), str(d), str(seed), tier, focal)],
                      by_key[(law, str(n), str(d), str(seed), tier, baseline)])
                     for seed in DESIGN["seeds"]]
            valid = [(a, b) for a, b in pairs if a["status"] == b["status"] == "ok"]
            for metric in DESIGN["primary_metrics"]:
                delta = [finite(a, metric)-finite(b, metric) for a, b in valid]
                tied = [abs(x) <= 1e-12*max(1., abs(finite(a, metric)), abs(finite(b, metric)))
                        for x, (a, b) in zip(delta, valid)]
                paired.append(dict(law=law, n=n, d=d, tier=tier, focal=focal, baseline=baseline,
                                   metric=metric, paired_n=len(delta),
                                   focal_completed=sum(a["status"] == "ok" for a, _ in pairs),
                                   baseline_completed=sum(b["status"] == "ok" for _, b in pairs),
                                   delta_mean=mean(delta) if delta else None,
                                   delta_sd=stdev(delta) if len(delta) > 1 else None,
                                   wins=sum(x < 0 and not t for x, t in zip(delta, tied)),
                                   ties=sum(tied), losses=sum(x > 0 and not t for x, t in zip(delta, tied))))
    return summary, paired


def figures(summary: list[Row], output: Path) -> None:
    """One high-dimensional cell per law, no averaging across laws or dimensions."""
    output.mkdir(parents=True, exist_ok=True)
    for metric in DESIGN["primary_metrics"]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
        for ax, law in zip(axes, DESIGN["laws"]):
            for family in DESIGN["families"]:
                if family == "Oracle":
                    continue
                rows = [r for r in summary if r["law"] == law and r["n"] == "512"
                        and r["d"] == "8" and r["family"] == family and r["completed"]]
                if not rows:
                    continue
                rows.sort(key=lambda r: list(DESIGN["tiers"]).index(r["tier"]))
                ax.plot([r["fit_wall_s_complete"] for r in rows], [r[metric] for r in rows],
                        marker="o", label=family)
                for r in rows:
                    ax.annotate(r["tier"][0]+f" {r['completed']}/5",
                                (r["fit_wall_s_complete"], r[metric]), fontsize=7)
            ax.set_xscale("log")
            ax.set_title(law)
            ax.set_xlabel("Mean fit/search seconds (completed workers)")
            ax.set_ylabel(metric)
        axes[-1].legend(fontsize=8)
        fig.suptitle("n=512, d=8; resource settings, not equal-runtime budgets")
        fig.savefig(output / (metric+"-frontier.png"), dpi=160)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cells = sorted(p.parent for p in args.inputs.rglob("results.csv"))
    results = [r for cell in cells for r in read_csv(cell/"results.csv")]
    candidates = [r for cell in cells for r in read_csv(cell/"candidates.csv")]
    resources = [r for cell in cells for r in read_csv(cell/"resources.csv")]
    env = [r for cell in cells for r in json.loads((cell/"environment.json").read_text(encoding="utf-8"))]
    validate(results, candidates, resources, env)
    summary, paired = summarize(results, resources)
    for name, rows in [("results", results), ("candidates", candidates), ("resources", resources),
                       ("summary", summary), ("paired", paired)]:
        write_csv(args.output/(name+".csv"), rows)
    (args.output/"environment.json").write_text(json.dumps(env, indent=2)+"\n", encoding="utf-8")
    (args.output/"failures.json").write_text(json.dumps({
        "candidates": [r for r in candidates if r["status"] != "ok"],
        "results": [r for r in results if r["status"] != "ok"],
    }, indent=2)+"\n", encoding="utf-8")
    figures(summary, args.output/"figures")
    # Pin the complete generated bundle; verify these hashes before publication.
    provenance = {
        "design_sha256": hashlib.sha256((Path(__file__).parent/"design.json").read_bytes()).hexdigest(),
        "git_commits": sorted({r["git_commit"] for r in env}),
        "run_ids": sorted({r["run_id"] for r in env}),
        "run_attempts": sorted({r["run_attempt"] for r in env}),
        "files": {p.relative_to(args.output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(args.output.rglob("*")) if p.is_file() and p.name != "manifest.json"},
    }
    if {r["design_sha256"] for r in env} != {provenance["design_sha256"]}:
        raise ValueError("Worker design hash does not match aggregation design")
    if len(provenance["git_commits"]) != 1 or len(provenance["run_ids"]) != 1:
        raise ValueError("Mixed workflow runs or source commits")
    (args.output/"manifest.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf-8")
    print(f"Validated {len(results)} results, {len(candidates)} candidates, {len(paired)} paired contrasts.")
    print(f"Completed releases: {sum(r['status']=='ok' for r in results)}/{len(results)}")


if __name__ == "__main__":
    main()
