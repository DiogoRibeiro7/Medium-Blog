"""Import and independently verify the one pinned Phase B evidence bundle.

Only Python's standard library and local Git history are required. No training,
network requests, credential access, or changes to the historical artifact.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import io
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean, stdev
import subprocess
import tempfile
from typing import Any
import zipfile

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "evidence-lock.json").read_text(encoding="utf-8"))
KEY = ("law", "n", "d", "seed", "tier", "family")
CELL = ("law", "n", "d", "tier", "family")
PAIR = ("law", "n", "d", "tier", "focal", "baseline", "metric")
Row = dict[str, Any]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> bytes:
    """Read immutable source objects, never mutable branch references."""
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def key(row: Row, columns: tuple[str, ...] = KEY) -> tuple[str, ...]:
    return tuple(str(row[col]) for col in columns)


def index(rows: list[Row], columns: tuple[str, ...] = KEY) -> dict[tuple[str, ...], Row]:
    result = {key(r, columns): r for r in rows}
    require(len(result) == len(rows), f"Duplicate keys: {columns}")
    return result


def same(actual: Any, expected: float, context: str) -> None:
    x = float(actual)
    require(math.isfinite(x) and math.isclose(x, expected, rel_tol=1e-12, abs_tol=1e-13),
            f"Numerical mismatch: {context}: {x} != {expected}")


def source_design() -> Row:
    """Verify the original Git source at the preserved PR head."""
    head = LOCK["source_head"]
    prefix = "lgt-comparative-assessment/"
    for path, digest in LOCK["source_blobs"].items():
        require(git("rev-parse", f"{head}:{prefix}{path}").decode().strip() == digest,
                f"Source blob mismatch: {path}")
    require(git("rev-parse", f"{head}:.github/workflows/lgt-comparative-benchmark.yml").decode().strip()
            == LOCK["workflow_blob"], "Historical workflow mismatch")
    data = git("show", f"{head}:{prefix}benchmark/design.json")
    require(sha256(data) == LOCK["design_sha256"], "Historical design hash mismatch")
    return json.loads(data)


def expected_hashes() -> dict[str, str]:
    return {**LOCK["files"], "manifest.json": LOCK["manifest_sha256"]}


def load_archive(path: Path) -> dict[str, bytes]:
    """Accept only the byte-identical GitHub artifact, with an exact member list."""
    raw = path.read_bytes()
    require(len(raw) == LOCK["archive_bytes"] and sha256(raw) == LOCK["archive_sha256"],
            "Unexpected archive size or SHA-256")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) and set(names) == set(expected_hashes()),
                "Unexpected or duplicated ZIP members")
        return {name: z.read(name) for name in names}


def load_directory(path: Path) -> dict[str, bytes]:
    """Refuse extra/missing files or symlinks in the frozen evidence tree."""
    require(path.is_dir(), f"Missing evidence directory: {path}")
    paths = list(path.rglob("*"))
    require(not any(p.is_symlink() for p in paths), "Symlinks not allowed")
    names = {p.relative_to(path).as_posix() for p in paths if p.is_file()}
    require(names == set(expected_hashes()), "Frozen directory inventory mismatch")
    return {name: (path / name).read_bytes() for name in names}


def audit(bundle: dict[str, bytes], design: Row) -> None:
    """Independently recompute the recorded summaries from seed-level evidence."""
    hashes = expected_hashes()
    require(set(bundle) == set(hashes), "Evidence inventory mismatch")
    for name, digest in hashes.items():
        require(sha256(bundle[name]) == digest, f"SHA-256 mismatch: {name}")
    manifest = json.loads(bundle["manifest.json"])
    require(manifest["files"] == LOCK["files"], "Internal file manifest mismatch")
    require(manifest["git_commits"] == [LOCK["run_checkout"]]
            and manifest["run_ids"] == [str(LOCK["workflow_run_id"])]
            and manifest["run_attempts"] == [str(LOCK["workflow_run_attempt"])]
            and manifest["design_sha256"] == LOCK["design_sha256"],
            "Artifact provenance mismatch")

    def read(name: str) -> list[Row]:
        rows = list(csv.DictReader(io.StringIO(bundle[name + ".csv"].decode("utf-8"))))
        require(len(rows) == LOCK["counts"][name], f"Wrong row count: {name}")
        require(all(None not in row and None not in row.values() for row in rows),
                f"Malformed CSV rows: {name}")
        return rows

    results, candidates, resources, summaries, paired = (
        read(name) for name in ("results", "candidates", "resources", "summary", "paired"))
    env = json.loads(bundle["environment.json"])
    require(len(env) == LOCK["counts"]["environment"], "Environment row count mismatch")
    failures = json.loads(bundle["failures.json"])
    require(failures == {"candidates": [], "results": []}, "Unexpected failure inventory")
    expected = {tuple(map(str, values)) for values in product(
        design["laws"], design["training_sizes"], design["dimensions"], design["seeds"],
        design["tiers"], design["families"])}
    rm, tm, em = index(results), index(resources), index(env)
    require(set(rm) == set(tm) == set(em) == expected, "Result/resource/environment grid mismatch")
    require(all(row["status"] == "ok" for row in results+candidates), "Unexpected failure")
    candidate_map: dict[tuple[str, ...], list[Row]] = defaultdict(list)
    split_hashes: dict[tuple[str, ...], set[str]] = defaultdict(set)
    cells: dict[tuple[str, ...], list[Row]] = defaultdict(list)
    metrics = design["primary_metrics"]+design["secondary_metrics"]+design["context_metrics"]
    timing_fields = ("fit_wall_s", "fit_cpu_s", "release_wall_s", "release_cpu_s",
                     "large_release_wall_s", "large_release_cpu_s", "peak_rss_bytes")
    for row in candidates:
        candidate_map[key(row)].append(row)
    require(set(candidate_map) == expected, "Candidate grid mismatch")
    for k, row in rm.items():
        cs = sorted(candidate_map[k], key=lambda c: int(c["index"]))
        plan = design["candidates"][row["family"]]
        require([(int(c["index"]), c["candidate"]) for c in cs] == list(enumerate(plan)),
                f"Candidate inventory mismatch: {k}")
        best = min(cs, key=lambda c: (float(c["validation_energy"]), int(c["index"])))
        require(all(math.isfinite(float(c["validation_energy"])) for c in cs),
                f"Invalid validation score: {k}")
        require([c for c in cs if c["selected"] == "True"] == [best]
                and row["selected_index"] == best["index"]
                and row["selected_candidate"] == best["candidate"],
                f"Validation selection mismatch: {k}")
        same(row["validation_energy"], float(best["validation_energy"]), str(k))
        require(int(row["planned_candidates"]) == int(row["valid_candidates"]) == len(plan),
                f"Incorrect candidate count: {k}")
        fingerprint = row["split_sha256"]
        require(len(fingerprint) == 64 and
                all(c["split_sha256"] == fingerprint for c in cs+[tm[k]]),
                f"Split fingerprint mismatch: {k}")
        split_hashes[k[:4]].add(fingerprint)
        require(all(math.isfinite(float(row[m])) for m in metrics), f"Invalid metrics: {k}")
        require(all(math.isfinite(float(tm[k][f])) and float(tm[k][f]) >= 0 for f in timing_fields),
                f"Invalid resource measurement: {k}")
        require(int(tm[k]["release_n"]) == design["release_n"] and
                int(tm[k]["large_release_n"]) == design["timing_release_n"], f"Release size mismatch: {k}")
        er = em[k]
        require(er["git_commit"] == LOCK["run_checkout"]
                and er["run_id"] == str(LOCK["workflow_run_id"])
                and er["run_attempt"] == str(LOCK["workflow_run_attempt"])
                and er["design_sha256"] == LOCK["design_sha256"] and er["threads"] == 1,
                f"Worker provenance mismatch: {k}")
        cells[key(row, CELL)].append(row)

    require(len(split_hashes) == LOCK["counts"]["independent_groups"]
            and all(len(hashes) == 1 for hashes in split_hashes.values()),
            "Paired split invariant failed")
    summary_map = index(summaries, CELL)
    require(set(summary_map) == set(cells), "Summary grid mismatch")
    for k, row in summary_map.items():
        group = cells[k]
        require(len(group) == int(row["planned"]) == int(row["completed"]) == len(design["seeds"]),
                f"Summary completion mismatch: {k}")
        require(int(row["planned_candidates"]) == int(row["valid_candidates"])
                == sum(int(r["valid_candidates"]) for r in group), f"Summary budget mismatch: {k}")
        for m in metrics:
            same(row[m], mean(float(r[m]) for r in group), f"{k}/{m}")
        for field in timing_fields:
            same(row[field+"_complete"], mean(float(tm[key(r)][field]) for r in group),
                 f"{k}/{field}")
        for field in timing_fields[:2]:
            same(row[field+"_all"], float(row[field+"_complete"]), f"{k}/{field}/all")

    expected_pairs = {tuple(map(str, (law, n, d, tier, a, b, metric)))
                      for law, n, d, tier in product(
                          design["laws"], design["training_sizes"], design["dimensions"], design["tiers"])
                      for a, b in design["primary_contrasts"] for metric in design["primary_metrics"]}
    pm = index(paired, PAIR)
    require(set(pm) == expected_pairs, "Paired comparison grid mismatch")
    for k, row in pm.items():
        law, n, d, tier, a, b, metric = k
        x = [float(rm[law, n, d, str(seed), tier, a][metric]) for seed in design["seeds"]]
        y = [float(rm[law, n, d, str(seed), tier, b][metric]) for seed in design["seeds"]]
        delta = [u-v for u, v in zip(x, y)]
        tie = [abs(z) <= 1e-12*max(1., abs(u), abs(v)) for z, u, v in zip(delta, x, y)]
        require(all(int(row[f]) == len(delta) for f in ("paired_n", "focal_completed", "baseline_completed")),
                f"Paired completion mismatch: {k}")
        same(row["delta_mean"], mean(delta), f"{k}/mean")
        same(row["delta_sd"], stdev(delta), f"{k}/sd")
        require([int(row[f]) for f in ("wins", "ties", "losses")] ==
                [sum(z < 0 and not t for z, t in zip(delta, tie)), sum(tie),
                 sum(z > 0 and not t for z, t in zip(delta, tie))], f"Paired count mismatch: {k}")
    print(f"Verified {len(results)} releases, {len(candidates)} candidates, "
          f"{len(summaries)} cell summaries, {len(paired)} paired contrasts, "
          f"and {len(split_hashes)} independent split groups.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Import the exact pinned ZIP")
    parser.add_argument("--evidence-dir", type=Path, default=ROOT/"evidence")
    args = parser.parse_args()
    design = source_design()
    target = args.evidence_dir.resolve()
    if args.archive is not None:
        bundle = load_archive(args.archive)
        audit(bundle, design)
        if target.exists():
            require(load_directory(target) == bundle, "Refusing to overwrite existing evidence")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
                staged = Path(tmp)/"evidence"
                for name, data in bundle.items():
                    path = staged/name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                staged.rename(target)
    audit(load_directory(target), design)


if __name__ == "__main__":
    main()
