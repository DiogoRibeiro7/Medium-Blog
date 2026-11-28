"""Compute every number the article quotes and write them to analysis/output.txt.

Run from the repository root:  python analysis/measure.py
"""

from __future__ import annotations

import re
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent))

import concepts as C
import lockin as L

OUT = Path(__file__).resolve().parent / "output.txt"


def ci_sh_lines() -> int:
    return len(L.config_lines(L.ROOT / "ci.sh"))


def ref_kind(ref: str) -> str:
    if re.search(r"@[0-9a-f]{40}$", ref):
        return "commit SHA"
    if re.search(r"(@|#v|:)\d+\.\d+\.\d+$", ref):
        return "exact version tag"
    if re.search(r"(@v?\d+)$", ref):
        return "major version tag"
    return "set on the controller"


def utc_drift_days(year: int, utc_hour: int, minute: int, zone: str, local_hour: int) -> int:
    """Days in `year` on which a fixed UTC time is not the intended local hour."""
    tz = ZoneInfo(zone)
    d, wrong = date(year, 1, 1), 0
    while d.year == year:
        t = datetime(d.year, d.month, d.day, utc_hour, minute, tzinfo=UTC).astimezone(tz)
        wrong += t.hour != local_hour
        d += timedelta(days=1)
    return wrong


def main() -> None:
    sets = L.load_all()
    out: list[str] = []
    w = out.append

    w("CI YAML LOCK-IN: MEASUREMENTS")
    w("Lines are non-blank, non-comment lines of the CI files in pipelines/<style>/<provider>/.")
    w("")

    w("1. Line composition per provider")
    for style in L.STYLES:
        w(f"  [{style}]  provider: lines = payload + glue + marketplace (files)")
        tot = {"lines": 0, "payload": 0, "glue": 0, "marketplace": 0}
        for p in L.PROVIDERS:
            fs = sets[(style, p)]
            c = fs.counts
            n = len(fs.lines)
            tot["lines"] += n
            for k in ("payload", "glue", "marketplace"):
                tot[k] += c[k]
            w(
                f"    {L.LABELS[p]:20s} {n:4d} = {c['payload']:3d} + {c['glue']:3d} + {c['marketplace']:2d}"
                f"   glue share {c['glue'] / n:.0%}  ({len(fs.files)} file{'s' if len(fs.files) > 1 else ''})"
            )
        w(
            f"    {'all ten':20s} {tot['lines']:4d} = {tot['payload']:3d} + {tot['glue']:3d} + "
            f"{tot['marketplace']:2d}   glue share {tot['glue'] / tot['lines']:.0%}"
            f"   mean lines per provider {tot['lines'] / 10:.1f}"
        )
    nat = sum(len(sets[("native", p)].lines) for p in L.PROVIDERS)
    thin = sum(len(sets[("thin", p)].lines) for p in L.PROVIDERS)
    glue_nat = sum(sets[("native", p)].counts["glue"] for p in L.PROVIDERS)
    glue_thin = sum(sets[("thin", p)].counts["glue"] for p in L.PROVIDERS)
    w(
        f"  thin vs native, all ten providers: lines {thin} vs {nat} ({thin / nat - 1:+.0%}),"
        f" glue lines {glue_thin} vs {glue_nat} ({glue_thin / glue_nat - 1:+.0%})"
    )
    k = ci_sh_lines()
    w(f"  ci.sh (shared by every thin pipeline): {k} lines")
    shares = [k / (k + len(sets[("thin", p)].lines)) for p in L.PROVIDERS]
    w(
        f"  thin: share of the whole pipeline (ci.sh + CI file) that is shared: "
        f"{min(shares):.0%} to {max(shares):.0%}, mean {sum(shares) / 10:.0%}"
    )
    w("")

    w(
        "2. Copying a pipeline from one provider to another (line-identical after trimming indentation)"
    )
    for style in L.STYLES:
        m = L.copy_matrix(sets, style)
        w(
            f"  [{style}] mean share of the target file copyable from the source: "
            f"{L.off_diagonal_mean(m):.1%} over 90 ordered pairs"
        )
        gi, fi = L.PROVIDERS.index("github"), L.PROVIDERS.index("forgejo")
        wi, di = L.PROVIDERS.index("woodpecker"), L.PROVIDERS.index("drone")
        ji = L.PROVIDERS.index("jenkins")
        w(
            f"    GitHub -> Forgejo {m[gi][fi]:.0%}, Forgejo -> GitHub {m[fi][gi]:.0%};"
            f" Woodpecker -> Drone {m[wi][di]:.0%}, Drone -> Woodpecker {m[di][wi]:.0%}"
        )
        skip = {(gi, fi), (fi, gi), (wi, di), (di, wi)}
        w(f"    mean without those two families: {L.off_diagonal_mean(m, skip):.1%}")
        jk = [m[ji][j] for j in range(10) if j != ji] + [m[i][ji] for i in range(10) if i != ji]
        w(f"    Jenkins with anyone, either direction: max {max(jk):.0%}")
        best = max(
            (m[i][j], L.PROVIDERS[i], L.PROVIDERS[j])
            for i in range(10)
            for j in range(10)
            if i != j and (i, j) not in skip
        )
        w(f"    best pair outside the families: {best[1]} -> {best[2]} {best[0]:.0%}")
        rewrite = [
            len(sets[(style, L.PROVIDERS[b])].lines) * (1 - m[a][b])
            for a in range(10)
            for b in range(10)
            if a != b
        ]
        w(f"    lines to write in the target, mean over pairs: {sum(rewrite) / len(rewrite):.1f}")
        loose = L.off_diagonal_mean(L.copy_matrix(sets, style, key=L.loose))
        w(f"    robustness, ignoring list dashes, quotes, spacing and trailing colons: {loose:.1%}")
        w("    matrix (row = source, column = target):")
        w("      " + " ".join(f"{p[:6]:>6s}" for p in L.PROVIDERS))
        for i, a in enumerate(L.PROVIDERS):
            w(f"      {a[:6]:6s}" + " ".join(f"{m[i][j]:6.2f}" for j in range(10)))
    w("")

    w("3. The payload: project commands inside the CI files")
    for style in L.STYLES:
        distinct = {p: set(sets[(style, p)].commands) for p in L.PROVIDERS}
        common = set.intersection(*distinct.values())
        union = set.union(*distinct.values())
        w(
            f"  [{style}] distinct commands across providers: {len(union)}; present in all ten: {len(common)}"
        )
        tainted = [(p, sets[(style, p)].tainted) for p in L.PROVIDERS if sets[(style, p)].tainted]
        w(f"    payload lines that contain provider interpolation syntax: {tainted}")
    native_union = set.union(*(set(sets[("native", p)].commands) for p in L.PROVIDERS))
    variants = sorted(c for c in native_union if "junitxml" in c)
    w(f"  [native] variants of the unit-test command: {variants}")
    w("")

    w("4. Marketplace components named by the native files")
    total = sum(len(L.marketplace_refs(sets[("native", p)])) for p in L.PROVIDERS)
    w(f"    total: {total}")
    for p in L.PROVIDERS:
        refs = L.marketplace_refs(sets[("native", p)])
        if not refs:
            w(f"    {L.LABELS[p]:20s} none")
            continue
        kinds = sorted({ref_kind(r) for r in refs})
        w(f"    {L.LABELS[p]:20s} {len(refs)}: {', '.join(refs)}  [{'; '.join(kinds)}]")
    w("")

    w("5. Where each concept lives (see analysis/concepts.py for notes and sources)")
    counts = C.category_counts(L.PROVIDERS)
    w("    provider             file component outside workaround")
    for p in L.PROVIDERS:
        c = counts[p]
        w(
            f"    {L.LABELS[p]:20s} {c['file']:4d} {c['component']:9d} {c['outside']:7d} {c['workaround']:10d}"
        )
    for cat in C.CATEGORIES:
        n = sum(counts[p][cat] for p in L.PROVIDERS)
        w(f"    all cells in '{cat}': {n} of 80")
    portable = [
        name for name, _ in C.CONCEPTS if len({C.GRID[name][p][0] for p in L.PROVIDERS}) == 1
    ]
    w(f"    concepts expressed the same way (same category) on all ten: {portable or 'none'}")
    sched = {p: C.GRID["schedule"][p][1] for p in L.PROVIDERS}
    utc_only = [p for p, note in sched.items() if "UTC" in note and "time zone" not in note]
    w(f"    schedule providers limited to UTC: {', '.join(L.LABELS[p] for p in utc_only)}")
    w("")

    w("6. Settings outside the file that the thin pipeline needs")
    for p in L.PROVIDERS:
        items = C.OUTSIDE[p]
        kinds = sorted({k for k, _ in items})
        w(f"    {L.LABELS[p]:20s} {len(items)}  ({', '.join(kinds)})")
    n_out = sum(len(C.OUTSIDE[p]) for p in L.PROVIDERS)
    w(f"    total {n_out}, mean {n_out / 10:.1f} per provider")
    w("")

    w("7. A UTC-only cron for a 03:17 Berlin nightly")
    for year in (2027,):
        wrong = utc_drift_days(year, 2, 17, "Europe/Berlin", 3)
        w(
            f"    {year}: '17 2 * * *' in UTC runs at 04:17 Berlin time on {wrong} of 365 days "
            f"({wrong / 365:.0%}); '17 1 * * *' would be wrong on {365 - wrong} days"
        )

    OUT.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
