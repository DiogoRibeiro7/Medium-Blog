"""Validate the revision C.1 grid and compare it with the committed Phase C evidence.

Usage: python aggregate_c1.py CELLS_DIR OUTPUT_DIR
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import mean, stdev
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from aggregate import finite, indexed, key, read, summarise  # noqa: E402
from neural_run import METRICS, write_tsv  # noqa: E402
from data import DESIGN as PARENT  # noqa: E402

REVISION: dict[str, Any] = json.loads((HERE/"design.json").read_text(encoding="utf-8"))
FAMILY = REVISION["family"]
PHASE_C = HERE.parent/"evidence"
TOL = 1e-12


def validate(results, cands, resources, env, phase_c) -> None:
    expected = {tuple(map(str, x)) for x in product(PARENT["laws"], PARENT["training_sizes"], PARENT["dimensions"],
                                                     PARENT["seeds"], PARENT["tiers"], [FAMILY])}
    res = indexed(results)
    if any(set(x) != expected for x in (res, indexed(resources), indexed(env))):
        raise ValueError("Incomplete or unexpected revision grid")
    groups = defaultdict(list)
    for c in cands:
        groups[key(c)].append(c)
    for k, row in res.items():
        cs = sorted(groups[k], key=lambda c: int(c["index"]))
        if [(int(c["index"]), c["candidate"]) for c in cs] != list(enumerate(REVISION["candidates"])):
            raise ValueError(f"Candidate inventory mismatch: {k}")
        good = [c for c in cs if c["status"] == "ok"]
        if good:
            best = min(good, key=lambda c: (finite(c, "validation_energy"), int(c["index"])))
            if [c for c in cs if c["selected"] == "True"] != [best] or row["selected_candidate"] != best["candidate"]:
                raise ValueError(f"Selection mismatch: {k}")
            if any(int(c["steps"]) != REVISION["tiers"][row["tier"]]["neural_steps"] for c in good):
                raise ValueError(f"Step budget mismatch: {k}")
        ref = phase_c[k[:5]+("LGT",)]
        if row["split_sha256"] != ref["split_sha256"]:
            raise ValueError(f"Split differs from Phase C: {k}")


def contrasts(results, phase_c) -> list[dict]:
    rows = {**indexed(results), **phase_c}
    out = []
    plan = [("primary", c) for c in REVISION["primary_contrasts"]]+[("secondary", c) for c in REVISION["secondary_contrasts"]]
    for law, n, d, tier in product(PARENT["laws"], PARENT["training_sizes"], PARENT["dimensions"], PARENT["tiers"]):
        for kind, (focal, base) in plan:
            pairs = [(rows[(law, str(n), str(d), str(s), tier, focal)], rows[(law, str(n), str(d), str(s), tier, base)])
                     for s in PARENT["seeds"]]
            valid = [(a, b) for a, b in pairs if a["status"] == b["status"] == "ok"]
            for metric in REVISION["contrast_metrics"]:
                delta = [finite(a, metric)-finite(b, metric) for a, b in valid]
                tied = [abs(x) <= TOL*max(1., abs(finite(a, metric)), abs(finite(b, metric))) for x, (a, b) in zip(delta, valid)]
                out.append(dict(law=law, n=n, d=d, tier=tier, kind=kind, focal=focal, baseline=base, metric=metric,
                                paired_n=len(delta), delta_mean=mean(delta) if delta else None,
                                delta_sd=stdev(delta) if len(delta) > 1 else None,
                                wins=sum(x < 0 and not t for x, t in zip(delta, tied)), ties=sum(tied),
                                losses=sum(x > 0 and not t for x, t in zip(delta, tied))))
    return out


def figure(results, phase_c, output: Path) -> None:
    """Structured energy by family, large setting, Phase C families plus Diffusion-clip."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    (output/"print").mkdir(exist_ok=True)
    rows = {**indexed(results), **phase_c}
    show = ["Gaussian", "GMM", "KDE", "Mean-only", "LGT", "VAE", "Flow", "Diffusion", FAMILY]
    names = {FAMILY: "Diffusion,\nclipped"}
    colors = {"Gaussian": "#9aa0a6", "GMM": "#5f6368", "KDE": "#202124", "Mean-only": "#8ab4f8", "LGT": "#1a73e8",
              "VAE": "#f9ab00", "Flow": "#d93025", "Diffusion": "#81c995", FAMILY: "#188038"}
    for metric, label in (("structured_energy", "Test energy, first two coordinates"), ("energy", "Test energy, all coordinates")):
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.8))
        for col, law in enumerate(PARENT["laws"]):
            for r_i, d in enumerate(PARENT["dimensions"]):
                ax = axes[r_i, col]
                oracle = []
                for j, fam in enumerate(show):
                    for off, n in ((-.17, 128), (.17, 512)):
                        vals = [finite(rows[(law, str(n), str(d), str(s), "large", fam)], metric) for s in PARENT["seeds"]]
                        ax.scatter([j+off]*len(vals), vals, s=13, color=colors[fam], marker="^" if n == 128 else "o",
                                   linewidths=0, alpha=.9)
                        ax.plot([j+off-.13, j+off+.13], [mean(vals)]*2, color=colors[fam], lw=2)
                for n in (128, 512):
                    oracle.append(mean(finite(rows[(law, str(n), str(d), str(s), "large", "Oracle")], metric) for s in PARENT["seeds"]))
                ax.axhspan(min(oracle), max(oracle), color="#e8f0fe", zorder=0)
                ax.set_yscale("log")
                ax.set_xticks(range(len(show)))
                ax.set_xticklabels([names.get(f, f) for f in show], rotation=45, ha="right", fontsize=8)
                ax.set_title(f"{law}, d = {d}", fontsize=10)
                ax.grid(axis="y", color="#eeeeee", lw=.6)
                ax.spines[["top", "right"]].set_visible(False)
                if col == 0:
                    ax.set_ylabel(label, fontsize=9)
        fig.suptitle("Large setting, five seeds. Triangles: 128 training rows, circles: 512. Bars: means. "
                     "Shaded band: range of the two held-out oracle means.", fontsize=10)
        fig.tight_layout()
        fig.savefig(output/f"{metric}-with-clipped-diffusion.png", dpi=160)
        fig.savefig(output/"print"/f"{metric}-with-clipped-diffusion.pdf", metadata={"CreationDate": None})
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
    phase_c = indexed(read(PHASE_C/"results.tsv"))
    validate(results, cands, resources, env, phase_c)
    for name, rows in [("results", results), ("candidates", cands), ("resources", resources),
                       ("summary", summarise(results, resources)), ("paired", contrasts(results, phase_c))]:
        write_tsv(a.output/(name+".tsv"), rows)
    (a.output/"environment.json").write_text(json.dumps(env, indent=2)+"\n", encoding="utf-8")
    figure(results, phase_c, a.output/"figures")
    design_sha = hashlib.sha256((HERE/"design.json").read_bytes()).hexdigest()
    if {r["design_sha256"] for r in env} != {design_sha}:
        raise ValueError("Worker design hash does not match the revision design")
    manifest = {"design_sha256": design_sha,
                "phase_c_results_sha256": hashlib.sha256((PHASE_C/"results.tsv").read_bytes()).hexdigest(),
                "git_commits": sorted({r["git_commit"] for r in env}), "run_ids": sorted({r["run_id"] for r in env}),
                "files": {p.relative_to(a.output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(a.output.rglob("*")) if p.is_file() and p.name != "manifest.json"}}
    (a.output/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    ok = sum(r["status"] == "ok" for r in results)
    print(f"Validated {len(results)} revision results, {len(cands)} candidates; completed {ok}/{len(results)}.")


if __name__ == "__main__":
    main()
