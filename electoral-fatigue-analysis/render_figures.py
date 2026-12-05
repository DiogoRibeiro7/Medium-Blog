"""Render frozen ParlGov publication evidence in wide and 117 mm layouts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "results" / "publication-summary.json"
SOURCE_PATHS = ("descriptive/descriptive-summary.json", "models/model-summary.json",
                "robustness/robustness-summary.json")
BLUE = "#235789"
ORANGE = "#B4541B"
GRAY = "#61717D"
HISTORICAL = {
    "historical_pooled_lpm": "Pooled LPM",
    "historical_country_lpm": "Country LPM",
    "historical_both_eras_lpm": "Both-era countries",
    "historical_decade_lpm": "Country + decade LPM",
    "historical_country_logit": "Country logit",
}
ECONOMIC = {
    "economic_pooled_lpm": "Pooled",
    "economic_gdp_country_lpm": "Country + GDP",
    "economic_per_capita_country_lpm": "Country + GDP/person",
    "economic_decade_lpm": "Country + decade + GDP",
}
MODELS = {
    "historical_rate": "Historical rate", "country_only": "Country",
    "tenure_only": "Tenure", "country_tenure": "Country + tenure",
    "gdp_only": "GDP", "tenure_gdp": "Tenure + GDP",
    "country_gdp": "Country + GDP", "country_tenure_gdp": "Country + GDP + tenure",
}


def digest(path: Path) -> str:
    """Hash exact bytes for the figure manifest."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    """Read an object; reject a malformed evidence document."""
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path.name}")
    return value


def project(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    """Select and round only displayed data, not the underlying estimates."""
    return [{k: round(row[k], 9) if type(row[k]) is float else row[k] for k in keys}
            for row in rows]


def projection(d: dict[str, Any], m: dict[str, Any], r: dict[str, Any]) -> dict[str, Any]:
    """Derive the complete publication projection from pipeline summaries."""
    historical, economic, influence = [], [], []
    contrasts = ("contrast", "estimate", "ci95_low", "ci95_high")
    for model in m["models"]:
        name = model["model"]
        meta = {"model": name, "n": model["n"], "clusters": model["country_clusters"]}
        if name in HISTORICAL:
            selected = [x for x in model["contrasts"] if x["unit"] == "probability"
                        and x["contrast"] in ("tenure_pre1990", "tenure_post1990",
                                               "probability_tenure_plus_one_pre1990",
                                               "probability_tenure_plus_one_post1990")]
            historical.extend({**meta, **row} for row in project(selected, contrasts))
        if name in ECONOMIC:
            economic.extend({**meta, **row} for row in project(model["contrasts"], contrasts))
    for sample, contrast in (("historical", "post1990_tenure"), ("economic_common", "tenure")):
        rows = [x for x in r["influence"] if x["sample"] == sample and x["contrast"] == contrast]
        omitted = [x for x in rows if x["omitted_country"] != "NONE"]
        full = next(x for x in rows if x["omitted_country"] == "NONE")
        low, high = min(omitted, key=lambda x: x["estimate"]), max(omitted, key=lambda x: x["estimate"])
        influence.append({"sample": sample, "contrast": contrast,
                          "estimate": round(full["estimate"], 9), "minimum": round(low["estimate"], 9),
                          "maximum": round(high["estimate"], 9), "min_country": low["omitted_country"],
                          "max_country": high["omitted_country"], "omissions": len(omitted)})
    return {
        "coverage": d["coverage"],
        "retention": project([x for x in d["tenure_groups"] if x["sample"] == "all" and x["era"] != "all"],
                             ("era", "prior_elections", "retention_n", "retained", "retention_rate",
                              "wilson95_low", "wilson95_high")),
        "historical": historical, "economic": economic,
        "nonlinear": project([x for x in r["nonlinear"] if x["sample"] == "historical"
                              and x["exposure"] == "tenure_category"], ("era", *contrasts)),
        "influence": influence,
        "metrics": project([x for x in r["metrics"] if x["fold"] == "all"],
                           ("sample", "model", "n", "brier", "log_loss", "auc")),
        "paired": project([x for x in r["paired_differences"] if x["metric"] == "brier" and
                           (x["sample"] == "historical" or (x["candidate"] == "country_tenure_gdp"
                                                            and x["reference"] == "country_gdp"))],
                          ("sample", "candidate", "reference", "n", "difference", "ci95_low", "ci95_high")),
        "bootstrap": project(r["wild_cluster"], ("sample", "contrast", "n", "clusters", "draws", "seed", "bootstrap_p")),
    }


def compare(expected: Any, actual: Any, path: str = "evidence") -> None:
    """Fail on changed membership or estimates outside numerical tolerance."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"Evidence keys changed: {path}")
        for key in expected:
            compare(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            raise ValueError(f"Evidence length changed: {path}")
        for index, (a, b) in enumerate(zip(expected, actual, strict=True)):
            compare(a, b, f"{path}[{index}]")
    elif type(expected) is float and type(actual) in (float, int):
        if not math.isclose(expected, actual, rel_tol=1e-8, abs_tol=5e-8):
            raise ValueError(f"Numerical evidence changed: {path}: {expected} != {actual}")
    elif type(expected) is not type(actual) or expected != actual:
        raise ValueError(f"Evidence changed: {path}: {expected!r} != {actual!r}")


def verify_pilot(evidence: dict[str, Any], pilot: Path) -> dict[str, str]:
    """Check fresh summaries against the reviewed projection and input fingerprints."""
    d, m, r = (read_json(pilot / path) for path in SOURCE_PATHS)
    expected = evidence["provenance"]
    for summary in (d, m, r):
        provenance = summary["provenance"]
        compare({k: v for k, v in expected.items() if k != "companion_commit"},
                {k: v for k, v in provenance.items() if k != "companion_commit"}, "provenance")
        if provenance["companion_commit"] != d["provenance"]["companion_commit"]:
            raise ValueError("Mixed companion revisions")
    for filename, key in (("panel.csv", "panel_sha256"), ("normalized.json", "normalized_sha256"),
                          ("audit.json", "panel_audit_sha256"), ("source-audit.json", "source_audit_sha256")):
        if digest(pilot / filename) != expected[key]:
            raise ValueError(f"Input fingerprint changed: {filename}")
    actual = projection(d, m, r)
    compare({key: evidence[key] for key in actual}, actual)
    return {path: digest(pilot / path) for path in SOURCE_PATHS}


def canvas(print_media: bool, height: float) -> tuple[Figure, Axes]:
    """Create a wide article or 117 mm book figure without resizing text."""
    return plt.subplots(figsize=(117 / 25.4 if print_media else 10.5,
                                height * (0.78 if print_media else 1)), layout="constrained")


def interval(ax: Axes, x: float, y: float, lo: float, hi: float, color: str,
             *, horizontal: bool = True, marker: str = "o", label: str | None = None) -> None:
    """Draw one validated confidence interval in plotted units."""
    if not all(math.isfinite(v) for v in (x, y, lo, hi)) or not lo <= (x if horizontal else y) <= hi:
        raise ValueError("Invalid plotted interval")
    if horizontal:
        ax.errorbar(x, y, xerr=[[x-lo], [hi-x]], fmt=marker, color=color, capsize=3, label=label)
    else:
        ax.errorbar(x, y, yerr=[[y-lo], [hi-y]], fmt=marker, color=color, capsize=3, label=label)


def coverage(e: dict[str, Any], p: bool) -> Figure:
    """Show observed denominators, not an incorrectly nested attrition funnel."""
    fig, ax = canvas(p, 3.8)
    keys = ("total_elections", "known_retention", "known_tenure", "known_tenure_and_retention",
            "vote_change_observed", "complete_gdp_model")
    labels = ("All elections", "Known retention", "Known tenure", "Both known", "Vote change observed", "GDP-model sample")
    values = [e["coverage"][key] for key in keys]
    bars = ax.barh(labels, values, color=[GRAY]*3+[BLUE, GRAY, ORANGE])
    ax.bar_label(bars, padding=3)
    ax.set(xlim=(0, max(values)*1.16), xlabel="Elections", title="Coverage of the historical pilot")
    ax.invert_yaxis()
    return fig


def retention(e: dict[str, Any], p: bool) -> Figure:
    """Plot observed fractions and their descriptive Wilson intervals."""
    fig, ax = canvas(p, 4.5)
    labels = ["0", "1", "2", "3+"]
    counts = []
    for j, (era, color, marker, name) in enumerate((("pre1990", BLUE, "o", "Before 1990"),
                                                    ("post1990", ORANGE, "s", "1990 onward"))):
        rows = [next(x for x in e["retention"] if x["era"] == era and x["prior_elections"] == k) for k in labels]
        counts.append([x["retention_n"] for x in rows])
        for i, row in enumerate(rows):
            interval(ax, i + (-0.12 if j == 0 else 0.12), row["retention_rate"], row["wilson95_low"],
                     row["wilson95_high"], color, horizontal=False, marker=marker, label=name if i == 0 else None)
    ax.set_xticks(range(4), [f"{k}\n{a} | {b}" for k, a, b in zip(labels, *counts, strict=True)])
    ax.set(xlim=(-0.45, 3.45), ylim=(0, 1.04), ylabel="PM-party retention",
           xlabel="Prior incumbent elections\nObserved n: before | since 1990", title="Unadjusted retention by tenure and era")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower center", ncols=2, frameon=False)
    return fig


def historical(e: dict[str, Any], p: bool) -> Figure:
    """Compare pooled and country-adjusted probability contrasts by era."""
    fig, ax = canvas(p, 4.5)
    labels = []
    for i, (model, title) in enumerate(HISTORICAL.items()):
        rows = [x for x in e["historical"] if x["model"] == model]
        labels.append(f"{title}\n(n={rows[0]['n']})")
        for era, offset, color, marker in (("pre1990", -0.14, BLUE, "o"), ("post1990", 0.14, ORANGE, "s")):
            row = next(x for x in rows if x["contrast"].endswith(era))
            interval(ax, 100*row["estimate"], i+offset, 100*row["ci95_low"], 100*row["ci95_high"],
                     color, marker=marker, label=("Before 1990" if era == "pre1990" else "1990 onward") if i == 0 else None)
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=0.8)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set(xlabel="Probability change per prior election (pp)", title="Tenure association depends on country effects")
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    return fig


def economic(e: dict[str, Any], p: bool) -> Figure:
    """Compare tenure and lagged growth on the same economic sample."""
    fig, ax = canvas(p, 4.5)
    for i, model in enumerate(ECONOMIC):
        rows = [x for x in e["economic"] if x["model"] == model]
        for j, row in enumerate(rows):
            tenure = row["contrast"] == "tenure_increment"
            interval(ax, 100*row["estimate"], i+(-0.15 if tenure else 0.15), 100*row["ci95_low"],
                     100*row["ci95_high"], BLUE if tenure else ORANGE, marker="o" if tenure else "s",
                     label=("+1 prior election" if tenure else "+1 pp GDP growth") if i == 0 else None)
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=0.8)
    ax.set_yticks(range(len(ECONOMIC)), list(ECONOMIC.values()))
    ax.invert_yaxis()
    ax.set(xlabel="PM-party retention probability change (pp)", title="Economic models: 189 matched elections")
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    return fig


def nonlinear(e: dict[str, Any], p: bool) -> Figure:
    """Show unrestricted category contrasts instead of imposing linear tenure."""
    fig, ax = canvas(p, 4.1)
    labels = ["1", "2", "3+"]
    for i, label in enumerate(labels):
        for era, offset, color, marker in ((0, -0.13, BLUE, "o"), (1, 0.13, ORANGE, "s")):
            row = next(x for x in e["nonlinear"] if x["era"] == era and x["contrast"] == label+"_vs_0")
            interval(ax, i+offset, 100*row["estimate"], 100*row["ci95_low"], 100*row["ci95_high"], color,
                     horizontal=False, marker=marker, label=("Before 1990" if era == 0 else "1990 onward") if i == 0 else None)
    ax.axhline(0, color=GRAY, linestyle="--", linewidth=0.8)
    ax.set_xticks(range(3), labels)
    ax.set(xlim=(-0.45, 2.45), xlabel="Prior incumbent elections (reference = 0)",
           ylabel="Retention difference (pp)", title="Nonlinear country-adjusted tenure contrasts")
    fig.legend(loc="outside lower center", ncols=2, frameon=False)
    return fig


def influence(e: dict[str, Any], p: bool) -> Figure:
    """Show the full-data point and the range of country-deletion estimates."""
    fig, ax = canvas(p, 3.1)
    labels = []
    for i, row in enumerate(e["influence"]):
        labels.append(("Historical, since 1990" if row["sample"] == "historical" else "GDP-adjusted")+
                      f"\n{row['omissions']} omissions")
        lo, hi, est = (100*row[k] for k in ("minimum", "maximum", "estimate"))
        ax.hlines(i, lo, hi, color=BLUE, linewidth=2)
        ax.plot(est, i, "o", color=ORANGE)
        ax.annotate(row["min_country"], (lo, i), xytext=(0, -10), textcoords="offset points", ha="center", va="top")
        ax.annotate(row["max_country"], (hi, i), xytext=(0, -10), textcoords="offset points", ha="center", va="top")
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=0.8)
    ax.set_yticks(range(2), labels)
    ax.set(ylim=(1.5, -0.5), xlim=(-16, 1), xlabel="Probability change per prior election (pp)",
           title="Negative slopes after each country deletion")
    return fig


def predictive(e: dict[str, Any], p: bool) -> Figure:
    """Compare held-out Brier losses without conflating the two test cohorts."""
    fig = plt.figure(figsize=(117/25.4 if p else 10.5, 6.5 if p else 6.8), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    for ax, sample in zip(axes, ("historical", "economic_common"), strict=True):
        rows = sorted([x for x in e["metrics"] if x["sample"] == sample], key=lambda x: x["brier"])
        for i, row in enumerate(rows):
            ax.plot(row["brier"], i, "s" if "tenure" in row["model"] else "o",
                    color=ORANGE if "tenure" in row["model"] else BLUE)
        ax.set_yticks(range(len(rows)), [MODELS[x["model"]] for x in rows])
        ax.invert_yaxis()
        ax.set_title(("Historical" if sample == "historical" else "GDP-complete")+f" holdout (n={rows[0]['n']})", loc="left")
        ax.set_xlim(0.242, 0.272)
    axes[-1].set_xlabel("Brier loss (lower is better)")
    return fig


def paired(e: dict[str, Any], p: bool) -> Figure:
    """Plot paired loss differences with cluster-bootstrap intervals."""
    fig, ax = canvas(p, 3.3)
    labels = []
    for i, row in enumerate(e["paired"]):
        labels.append(("Add tenure to country" if row["sample"] == "historical" else "Add tenure to country + GDP")+
                      f"\n(n={row['n']})")
        interval(ax, row["difference"], i, row["ci95_low"], row["ci95_high"], BLUE)
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=0.8)
    ax.set_yticks(range(len(labels)), labels)
    ax.set(ylim=(1.5, -0.5), xlabel="Brier loss difference (negative favors tenure)",
           title="No established predictive benefit from tenure")
    ax.set_xlim(-0.012, 0.012)
    ax.set_xticks([-0.01, -0.005, 0, 0.005, 0.01], ["−.010", "−.005", "0", ".005", ".010"])
    return fig


FIGURES: tuple[tuple[str, Callable[[dict[str, Any], bool], Figure], str], ...] = (
    ("01-coverage", coverage, "Observed denominators in the source-defined 571-election pilot; not a sequential attrition funnel."),
    ("02-retention", retention, "Observed PM-party retention by prior incumbent elections. Wilson intervals are descriptive independent-binomial intervals."),
    ("03-historical-effects", historical, "Probability contrasts by era, with country-clustered 95% intervals. Logistic contrasts average a fitted +1 increment."),
    ("04-economic-effects", economic, "Matched 189-row sample; country-clustered 95% intervals. GDP/person model uses per-capita real GDP growth."),
    ("05-nonlinear-tenure", nonlinear, "Country-adjusted category contrasts versus first incumbent election, with country-clustered 95% intervals."),
    ("06-country-influence", influence, "Ranges of leave-one-country-out estimates, not confidence intervals. Orange dot is full-sample estimate; labels identify extremes."),
    ("07-forward-loss", predictive, "Retrospective held-out Brier losses. Squares identify models including tenure; panels use distinct matched cohorts."),
    ("08-paired-loss", paired, "Paired Brier differences with country-bootstrap 95% intervals conditional on predictions. Negative favors tenure; neither interval excludes zero."),
)


def render(evidence_path: Path, output: Path, media: str, pilot: Path | None = None) -> dict[str, Any]:
    """Generate every figure and a checksum manifest from reviewed evidence."""
    if media not in ("medium", "print", "both"):
        raise ValueError("Unknown figure medium")
    evidence = read_json(evidence_path)
    if evidence.get("schema_version") != 1 or evidence.get("reviewed_run") != 47552091649:
        raise ValueError("Unexpected reviewed evidence identity")
    checked = verify_pilot(evidence, pilot) if pilot is not None else None
    output.mkdir(parents=True, exist_ok=False)
    entries = []
    for layout in (("medium", "print") if media == "both" else (media,)):
        print_media = layout == "print"
        dest = output / layout
        dest.mkdir()
        with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 7 if print_media else 10,
                             "axes.titlesize": 8 if print_media else 13,
                             "axes.labelsize": 7 if print_media else 10,
                             "legend.fontsize": 6.5 if print_media else 9,
                             "axes.spines.top": False, "axes.spines.right": False,
                             "axes.grid": True, "axes.axisbelow": True, "grid.alpha": 0.18,
                             "svg.fonttype": "none", "svg.hashsalt": "electoral-fatigue-v1"}):
            for name, builder, caption in FIGURES:
                fig = builder(evidence, print_media)
                try:
                    for extension in ("png", "svg") if print_media else ("png",):
                        path = dest / f"{name}.{extension}"
                        metadata = {"Date": None} if extension == "svg" else {"Software": "electoral-fatigue-figures"}
                        fig.savefig(path, dpi=300 if print_media else 180, metadata=metadata, facecolor="white")
                        entries.append({"path": path.relative_to(output).as_posix(), "media": layout,
                                        "sha256": digest(path), "caption": caption,
                                        "width_inches": float(fig.get_figwidth()), "height_inches": float(fig.get_figheight())})
                finally:
                    plt.close(fig)
    manifest = {"schema_version": 1, "reviewed_run": evidence["reviewed_run"],
                "evidence_sha256": digest(evidence_path), "provenance": evidence["provenance"],
                "fresh_pipeline_summary_hashes": checked, "renderer_sha256": digest(Path(__file__)),
                "matplotlib_version": matplotlib.__version__, "files": entries}
    (output / "figure-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    return manifest


def main() -> None:
    """Run offline from frozen evidence or validate a fresh pilot first."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--media", choices=("medium", "print", "both"),
                        default="print" if os.environ.get("BOOKFIG_MEDIA") == "print" else "medium")
    args = parser.parse_args()
    manifest = render(args.evidence, args.output, args.media, args.pilot)
    print(f"Rendered {len(manifest['files'])} files from reviewed run {manifest['reviewed_run']}")


if __name__ == "__main__":
    main()
