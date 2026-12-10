"""Mine the git history of Mathlib (Lean 3 and Lean 4) as a software project.

Reads two partial clones (``git clone --filter=blob:none``) checked out at the
pinned commits below and writes ``analysis/output.txt`` and the tables in
``analysis/tables/``. Every number in the article comes from these files.

Usage::

    python analysis/history.py --mathlib3 PATH --mathlib4 PATH

The script checks out older commits in the two clones (``git checkout --force``),
so give it clones made for this purpose, not working copies.
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"

# Pinned commits. mathlib3 is archived: its last commit is final.
MATHLIB3_URL = "https://github.com/leanprover-community/mathlib"
MATHLIB3_COMMIT = "65a1391a0106c9204fe45bc73a039f056558cb83"  # 2023-10-30, archived
MATHLIB4_URL = "https://github.com/leanprover-community/mathlib4"
MATHLIB4_COMMIT = "fc4f59e577feb1a4956671bc04ac18aaaf8cd842"  # tag v4.36.0, 2026-11-16
MATHLIB4_TAG = "v4.36.0"

# Modules imported by lean/MeanSquares/Basic.lean (the worked example).
EXAMPLE_IMPORTS = [
    "Mathlib.Algebra.BigOperators.Fin",
    "Mathlib.Algebra.BigOperators.Ring.Finset",
    "Mathlib.Algebra.Order.BigOperators.Group.Finset",
    "Mathlib.Basic.Real.Basic",
    "Mathlib.Tactic.Linarith",
    "Mathlib.Tactic.NormNum",
    "Mathlib.Tactic.Positivity",
    "Mathlib.Tactic.Ring",
]
# Imported by lean/MeanSquares/Variance.lean (Mathlib's measure-theoretic variance).
VARIANCE_IMPORTS = ["Mathlib.Probability.Moments.Variance"]

# Source-text patterns. They count what people wrote, not what Lean generates:
# `@[to_additive]` turns one written product lemma into two declarations.
MODIFIERS = r"(?:(?:private|protected|noncomputable|nonrec|meta|unsafe|partial)\s+)*"
ATTRS = r"(?:@\[[^\]]*\]\s*)*"
THEOREM_RE = re.compile(rf"^\s*{ATTRS}{MODIFIERS}(?:theorem|lemma)\s+\S", re.MULTILINE)
DEF_RE = re.compile(
    rf"^\s*{ATTRS}{MODIFIERS}"
    r"(?:def|abbrev|abbreviation|instance|structure|class|inductive)\b",
    re.MULTILINE,
)
DEPRECATED_RE = re.compile(
    r"@\[[^\]]*\bdeprecated\b|^\s*attribute\s*\[[^\]]*\bdeprecated\b", re.MULTILINE
)
TO_ADDITIVE_RE = re.compile(r"\bto_additive\b")
IMPORT_RE = re.compile(
    r"^(?:public\s+|meta\s+)*import\s+(Mathlib(?:\.[\w']+)+)", re.MULTILINE
)
AUTHORS_RE = re.compile(r"^Authors?:\s*(.+?)$", re.MULTILINE)

BOT_RE = re.compile(
    r"bot\b|\[bot\]|bors|github-actions|dependabot|mathlib-nolints", re.IGNORECASE
)
# AI systems credited as authors or co-authors: not people, counted on their own. Match the
# system's name or its no-reply address, never a company domain (people work at these firms).
AI_NAME_RE = re.compile(
    r"^\W*(claude|github copilot|copilot|codex|chatgpt|gemini|aristotle)\b",
    re.IGNORECASE,
)
AI_EMAIL_RE = re.compile(r"noreply@anthropic\.com|aristotle-harmonic@", re.IGNORECASE)
# One person, two names in the history.
ALIASES = {"scott morrison": "kim morrison"}


def git(repo: Path, *args: str) -> str:
    """Run git in ``repo`` and return stdout."""
    out = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return out.stdout


def norm_name(name: str) -> str:
    """Lower-case, strip accents and spaces, apply the alias table."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = " ".join(s.lower().split())
    return ALIASES.get(s, s)


def is_bot(name: str, email: str) -> bool:
    return bool(BOT_RE.search(name) or BOT_RE.search(email.split("@")[0]))


def commits(repo: Path, rev: str) -> list[dict]:
    """First-parent commits: one per merged pull request in both repositories."""
    sep, end = "\x1f", "\x1e"
    raw = git(
        repo,
        "log",
        "--first-parent",
        f"--format=%H{sep}%aI{sep}%an{sep}%ae{sep}%b{end}",
        rev,
    )
    rows = []
    for chunk in raw.split(end):
        chunk = chunk.strip("\n")
        if not chunk:
            continue
        sha, when, name, email, body = chunk.split(sep, 4)
        coauthors = re.findall(
            r"^Co-authored-by:\s*(.+?)\s*<([^>]*)>", body, re.MULTILINE | re.IGNORECASE
        )
        rows.append(
            {
                "sha": sha,
                "date": date.fromisoformat(when[:10]),
                "name": name,
                "email": email,
                "coauthors": coauthors,
            }
        )
    rows.reverse()
    return rows


def snapshot_commits(
    rows: list[dict], start: date, stop: date
) -> list[tuple[date, str]]:
    """Last first-parent commit before the start of each quarter in [start, stop]."""
    out = []
    y, m = start.year, start.month
    while date(y, m, 1) <= stop:
        cut = date(y, m, 1)
        before = [r for r in rows if r["date"] < cut]
        if before:
            out.append((cut, before[-1]["sha"]))
        m += 3
        if m > 12:
            y, m = y + 1, m - 12
    return out


def count_tree(root: Path, subdir: str) -> dict:
    base = root / subdir
    if base.is_dir():
        files = sorted(base.rglob("*.lean"))
    else:
        # Before 2019 mathlib kept its sources at the repository root.
        skip = {
            "test",
            "tests",
            "scripts",
            "docs",
            "archive",
            "roadmap",
            "counterexamples",
            ".github",
        }
        files = sorted(
            f for f in root.rglob("*.lean") if f.relative_to(root).parts[0] not in skip
        )
    keys = ("files", "lines", "theorems", "definitions", "deprecated", "to_additive")
    stats = Counter(dict.fromkeys(keys, 0))
    for f in files:
        text = f.read_text(encoding="utf-8", errors="replace")
        stats["files"] += 1
        stats["lines"] += text.count("\n")
        stats["theorems"] += len(THEOREM_RE.findall(text))
        stats["definitions"] += len(DEF_RE.findall(text))
        stats["deprecated"] += len(DEPRECATED_RE.findall(text))
        stats["to_additive"] += len(TO_ADDITIVE_RE.findall(text))
    return {k: stats[k] for k in keys}


def growth(
    repo: Path,
    rows: list[dict],
    subdir: str,
    label: str,
    start: date,
    stop: date,
    final: str,
):
    snaps = snapshot_commits(rows, start, stop)
    snaps.append((rows[-1]["date"], final))
    out = []
    for when, sha in snaps:
        git(repo, "-c", "advice.detachedHead=false", "checkout", "-q", "--force", sha)
        stats = count_tree(repo, subdir)
        out.append({"library": label, "date": when.isoformat(), "commit": sha, **stats})
        print(
            f"  {label} {when} files={stats.get('files', 0)} theorems={stats.get('theorems', 0)}",
            flush=True,
        )
    return out


def module_path(root: Path, module: str) -> Path:
    return root / (module.replace(".", "/") + ".lean")


def import_closure(root: Path, start: list[str]) -> set[str]:
    seen: set[str] = set()
    stack = list(start)
    while stack:
        mod = stack.pop()
        if mod in seen:
            continue
        path = module_path(root, mod)
        if not path.exists():
            raise FileNotFoundError(f"{mod} not found at {path}")
        seen.add(mod)
        text = path.read_text(encoding="utf-8", errors="replace")
        stack.extend(m for m in IMPORT_RE.findall(text) if m not in seen)
    return seen


def header_authors(root: Path, modules: set[str]) -> set[str]:
    names: set[str] = set()
    for mod in modules:
        head = module_path(root, mod).read_text(encoding="utf-8", errors="replace")[
            :2000
        ]
        for line in AUTHORS_RE.findall(head):
            for part in re.split(r",|\band\b", line):
                part = part.strip().rstrip(".")
                if part:
                    names.add(norm_name(part))
    return names


def is_ai(name: str, email: str) -> bool:
    return bool(AI_NAME_RE.search(name) or AI_EMAIL_RE.search(email))


def people(rows: list[dict]) -> dict:
    """Per year: distinct human authors, the same with co-authors added, human/bot commits, AI-credited commits.

    Authors are one name per merged pull request. Co-author trailers mix GitHub handles with full
    names, so the second count double-counts some people and is an upper bound.
    """
    authors: dict[int, set[str]] = defaultdict(set)
    with_co: dict[int, set[str]] = defaultdict(set)
    human, bots, ai = Counter(), Counter(), Counter()
    for r in rows:
        y = r["date"].year
        if is_bot(r["name"], r["email"]):
            bots[y] += 1
        elif is_ai(r["name"], r["email"]):
            ai[y] += 1
        else:
            human[y] += 1
            authors[y].add(norm_name(r["name"]))
            with_co[y].add(norm_name(r["name"]))
        credited_ai = False
        for name, email in r["coauthors"]:
            if is_ai(name, email):
                credited_ai = True
            elif not is_bot(name, email):
                with_co[y].add(norm_name(name))
        if credited_ai:
            ai[y] += 1
    return {
        "authors": authors,
        "with_co": with_co,
        "human": human,
        "bots": bots,
        "ai": ai,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mathlib3", type=Path, required=True)
    ap.add_argument("--mathlib4", type=Path, required=True)
    args = ap.parse_args()
    m3, m4 = args.mathlib3.resolve(), args.mathlib4.resolve()

    rows3 = commits(m3, MATHLIB3_COMMIT)
    rows4 = commits(m4, MATHLIB4_COMMIT)

    # Growth of the written library, quarter by quarter.
    print("Counting declarations at quarterly snapshots", flush=True)
    g3 = growth(
        m3,
        rows3,
        "src",
        "mathlib (Lean 3)",
        date(2017, 10, 1),
        date(2023, 10, 1),
        MATHLIB3_COMMIT,
    )
    g4 = growth(
        m4,
        rows4,
        "Mathlib",
        "Mathlib (Lean 4)",
        date(2022, 10, 1),
        date(2026, 10, 1),
        MATHLIB4_COMMIT,
    )
    write_csv(TABLES / "growth.csv", g3 + g4)

    # People and automation, year by year (both repositories pooled per year).
    p3, p4 = people(rows3), people(rows4)
    years = sorted(set(p3["human"]) | set(p4["human"]))
    yearly = []
    for y in years:
        yearly.append(
            {
                "year": y,
                "human_commits_lean3": p3["human"].get(y, 0),
                "human_commits_lean4": p4["human"].get(y, 0),
                "bot_commits_lean3": p3["bots"].get(y, 0),
                "bot_commits_lean4": p4["bots"].get(y, 0),
                "ai_credited_commits": p3["ai"].get(y, 0) + p4["ai"].get(y, 0),
                "authors": len(
                    p3["authors"].get(y, set()) | p4["authors"].get(y, set())
                ),
                "authors_and_coauthors": len(
                    p3["with_co"].get(y, set()) | p4["with_co"].get(y, set())
                ),
            }
        )
    write_csv(TABLES / "yearly.csv", yearly)
    all_authors = set().union(*p3["authors"].values(), *p4["authors"].values())
    all_with_co = set().union(*p3["with_co"].values(), *p4["with_co"].values())

    # The worked example's dependency closure at the pinned Mathlib commit.
    git(
        m4,
        "-c",
        "advice.detachedHead=false",
        "checkout",
        "-q",
        "--force",
        MATHLIB4_COMMIT,
    )
    example = import_closure(m4, EXAMPLE_IMPORTS)
    variance = import_closure(m4, VARIANCE_IMPORTS)
    all_modules = {
        p.relative_to(m4).with_suffix("").as_posix().replace("/", ".")
        for p in (m4 / "Mathlib").rglob("*.lean")
    }
    ex_files = sorted(module_path(m4, m).relative_to(m4).as_posix() for m in example)
    ex_lines = sum(
        module_path(m4, m).read_text(encoding="utf-8").count("\n") for m in example
    )
    ex_theorems = sum(
        len(THEOREM_RE.findall(module_path(m4, m).read_text(encoding="utf-8")))
        for m in example
    )
    ex_header = header_authors(m4, example)
    ex_log = git(
        m4,
        "log",
        "--first-parent",
        "--format=%an%x1f%ae%x1f%b%x1e",
        MATHLIB4_COMMIT,
        "--",
        *ex_files,
    )
    ex_people: set[str] = set()
    for chunk in ex_log.split("\x1e"):
        chunk = chunk.strip("\n")
        if not chunk:
            continue
        name, email, _body = chunk.split("\x1f", 2)
        if not (is_bot(name, email) or is_ai(name, email)):
            ex_people.add(norm_name(name))
    write_csv(TABLES / "example_closure.csv", [{"module": m} for m in sorted(example)])

    # Software practice from the first week: the first commit and the first CI files.
    first = git(
        m3,
        "log",
        "--reverse",
        "--first-parent",
        "--format=%ad|%an|%s",
        "--date=short",
        MATHLIB3_COMMIT,
    )
    first = first.splitlines()[0]
    ci_log = git(
        m3,
        "log",
        "--reverse",
        "--format=%ad|%h|%s",
        "--date=short",
        MATHLIB3_COMMIT,
        "--",
        ".travis.yml",
    )
    ci_events = ci_log.splitlines()[:2]
    gha = git(
        m3,
        "log",
        "--reverse",
        "--format=%ad|%h|%s",
        "--date=short",
        MATHLIB3_COMMIT,
        "--",
        ".github/workflows",
    )
    gha = gha.splitlines()[0]

    last3, last4 = g3[-1], g4[-1]
    first_port = next(r for r in g4 if r["theorems"] > 0)
    lines = [
        f"Pinned: mathlib (Lean 3) {MATHLIB3_COMMIT} ; Mathlib (Lean 4) {MATHLIB4_COMMIT} ({MATHLIB4_TAG})",
        "",
        "History (first-parent commits, one per merged pull request)",
        f"  mathlib (Lean 3): {len(rows3)} commits, {rows3[0]['date']} to {rows3[-1]['date']}",
        f"  Mathlib (Lean 4): {len(rows4)} commits, {rows4[0]['date']} to {rows4[-1]['date']}",
        f"  bot commits, Lean 4: {sum(p4['bots'].values())} ; Lean 3: {sum(p3['bots'].values())}",
        f"  commits crediting an AI system (author or co-author): {sum(p3['ai'].values()) + sum(p4['ai'].values())}",
        f"  first commit: {first}",
        f"  first CI configuration (.travis.yml): {ci_events[0]}",
        f"  next .travis.yml change: {ci_events[1]}",
        f"  first GitHub Actions workflow: {gha}",
        f"  commits with Co-authored-by trailers, Lean 4: {sum(1 for r in rows4 if r['coauthors'])}",
        f"  distinct human author names, both libraries: {len(all_authors)}",
        f"  same with co-authors added (upper bound, handles and names mixed): {len(all_with_co)}",
        "",
        "Written source at the final snapshot (theorem/lemma statements as written; to_additive copies not counted)",
        (
            f"  Lean 3 {last3['date']}: {last3['files']} files, {last3['lines']} lines, "
            f"{last3['theorems']} theorems, {last3['definitions']} definitions"
        ),
        (
            f"  Lean 4 {last4['date']}: {last4['files']} files, {last4['lines']} lines, "
            f"{last4['theorems']} theorems, {last4['definitions']} definitions"
        ),
        f"  Lean 4 deprecated attributes alive: {last4['deprecated']} ; to_additive mentions: {last4['to_additive']}",
        f"  first Lean 4 snapshot with ported theorems: {first_port['date']} ({first_port['theorems']} theorems)",
        "",
        "Growth by snapshot (date, files, theorems, definitions, deprecated)",
    ]
    for r in g3 + g4:
        lines.append(
            f"  {r['library']:<17} {r['date']} {r['files']:>6} {r['theorems']:>7} "
            f"{r['definitions']:>6} {r.get('deprecated', 0):>5}"
        )
    lines += [
        "",
        "People and automation by year (human commits, bot commits, AI-credited, authors, with co-authors)",
    ]
    for r in yearly:
        lines.append(
            f"  {r['year']}: human L3={r['human_commits_lean3']:>5} L4={r['human_commits_lean4']:>5} "
            f"bots L3={r['bot_commits_lean3']:>4} L4={r['bot_commits_lean4']:>4} AI={r['ai_credited_commits']:>3} "
            f"authors={r['authors']:>4} with co-authors={r['authors_and_coauthors']:>4}"
        )
    lines += [
        "",
        "Worked example (lean/MeanSquares/Basic.lean) at the pinned Lean 4 commit",
        f"  direct Mathlib imports: {len(EXAMPLE_IMPORTS)}",
        f"  Mathlib modules in the import closure: {len(example)} of {len(all_modules)}",
        f"  lines in those files: {ex_lines} ; theorem/lemma statements written in them: {ex_theorems}",
        f"  names in their Authors headers: {len(ex_header)}",
        f"  distinct human authors of merged changes to them in Lean 4: {len(ex_people)}",
        f"  Variance.lean (Mathlib.Probability.Moments.Variance) closure: {len(variance)} modules",
    ]
    (HERE / "output.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
