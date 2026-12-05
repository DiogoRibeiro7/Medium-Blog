"""Tag each companion folder with a version, ``<folder>-vN``, when its files or its data contracts change on main.

A companion folder is a top-level folder with an ``output.txt``: a reproducible analysis whose numbers a manuscript
quotes. Manuscripts pin their figure and code links to these tags, so a new version of a companion means a new tag
and one string changed in the article.

    python scripts/tag_companions.py --before <sha>        # after a push to main: tag the companions it changed
    python scripts/tag_companions.py --folders a b c        # tag these companions at the current commit
    python scripts/tag_companions.py --folders all          # tag every companion that changed since its last tag

A folder gets a new tag only if its tree, or one of the data contracts in ``data_sources/`` that names it in
``folder``, differs from what its latest tag points at. A push that changes this script or its workflow also tags
every companion that has no tag yet, so the first deployment versions the companions merged before it existed.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import PurePosixPath

TAG_RE = re.compile(r"^(?P<folder>.+)-v(?P<n>[1-9][0-9]*)$")
FOLDER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SELF = ("scripts/tag_companions.py", ".github/workflows/tag-companions.yml")
NO_COMMIT = "0" * 40


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def folder_of(path: str, contract_folders: dict[str, str]) -> str | None:
    """The companion folder a changed path belongs to: its top-level folder, or the folder a contract names."""
    parts = PurePosixPath(path).parts
    if len(parts) < 2:
        return None
    if parts[0] == "data_sources":
        return contract_folders.get(path)
    if parts[0].startswith("."):
        return None
    return parts[0]


def latest_version(tags: Iterable[str], folder: str) -> int:
    """The highest N among ``<folder>-vN`` tags, or 0 if there is none."""
    best = 0
    for t in tags:
        m = TAG_RE.match(t)
        if m and m.group("folder") == folder:
            best = max(best, int(m.group("n")))
    return best


def is_valid_folder(name: str) -> bool:
    """Folder names that can be part of a tag without quoting."""
    return (
        bool(FOLDER_RE.match(name))
        and ".." not in name
        and not name.endswith((".", ".lock"))
    )


def contract_folders(commit: str) -> dict[str, str]:
    """Map each data contract path to the companion folder it declares."""
    out = {}
    for path in git("ls-tree", "--name-only", commit, "data_sources/").splitlines():
        if not path.endswith(".json"):
            continue
        try:
            folder = json.loads(git("show", f"{commit}:{path}")).get("folder")
        except (json.JSONDecodeError, subprocess.CalledProcessError):
            continue
        if isinstance(folder, str):
            out[path] = folder
    return out


def companions(commit: str) -> set[str]:
    """Top-level folders with an output.txt at ``commit``."""
    found = set()
    for name in git("ls-tree", "-d", "--name-only", commit).splitlines():
        if is_valid_folder(name) and git(
            "ls-tree", "--name-only", commit, f"{name}/output.txt"
        ):
            found.add(name)
    return found


def fingerprint(ref: str, folder: str, contracts: list[str]) -> tuple[str, ...]:
    """Object ids of the folder's tree and of its contracts at ``ref`` (empty where a path is missing)."""
    ids = []
    for path in (folder, *contracts):
        try:
            ids.append(git("rev-parse", f"{ref}:{path}"))
        except subprocess.CalledProcessError:
            ids.append("")
    return tuple(ids)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--before", default="", help="the commit main pointed at before the push"
    )
    ap.add_argument(
        "--folders", nargs="*", default=None, help="companions to tag, or 'all'"
    )
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    head = git("rev-parse", "HEAD")
    present = companions(head)
    contracts = contract_folders(head)
    tags = git("tag", "--list").splitlines()

    if a.folders:
        wanted = present if a.folders == ["all"] else set(a.folders)
    else:
        wanted = set()
        if a.before and a.before != NO_COMMIT:
            changed = git("diff", "--name-only", a.before, head).splitlines()
            wanted = {f for p in changed if (f := folder_of(p, contracts))}
            if any(p in SELF for p in changed):
                wanted |= {f for f in present if latest_version(tags, f) == 0}

    created = []
    for folder in sorted(wanted):
        if folder not in present:
            print(
                f"skip {folder}: not a companion folder (no output.txt) at {head[:12]}"
            )
            continue
        n = latest_version(tags, folder)
        own = sorted(p for p, f in contracts.items() if f == folder)
        if n and fingerprint(f"{folder}-v{n}", folder, own) == fingerprint(
            head, folder, own
        ):
            print(f"skip {folder}: unchanged since {folder}-v{n}")
            continue
        tag = f"{folder}-v{n + 1}"
        print(f"tag {tag} at {head[:12]}")
        if not a.dry_run:
            git("tag", "-a", tag, "-m", f"{folder}, version {n + 1}", head)
        created.append(tag)

    if created and not a.dry_run:
        git("push", "origin", *created)
    print(f"{len(created)} tag(s) created")
    return 0


if __name__ == "__main__":
    sys.exit(main())
