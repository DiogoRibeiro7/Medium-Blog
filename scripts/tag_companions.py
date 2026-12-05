#!/usr/bin/env python3
"""Tag each article folder that a merge changed, so articles can pin a tag instead of a commit.

A tag is named ``<folder>-v<N>``: the first merge that touches a folder creates ``-v1``, the
next one ``-v2``. Tags are never moved or deleted, so a figure URL such as

    https://raw.githubusercontent.com/DiogoRibeiro7/Medium-Blog/<folder>-v1/<folder>/publication_figures/fig1.png

keeps working after squash merges and branch deletion. A change to ``data_sources/<name>.json``
counts as a change to the folder that contract names.

Only folders listed under ``folders`` in projects.yml are tagged.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "DiogoRibeiro7/Medium-Blog"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def listed_folders(root: Path = ROOT) -> set[str]:
    """Folders registered in projects.yml."""

    data = yaml.safe_load((root / "projects.yml").read_text(encoding="utf-8"))
    folders = data.get("folders") if isinstance(data, dict) else None
    return set(folders) if isinstance(folders, dict) else set()


def contract_folder(root: Path, path: str) -> str | None:
    """Folder named by a data_sources contract, read at the checked-out commit."""

    target = root / path
    if not target.is_file():
        return None
    try:
        folder = json.loads(target.read_text(encoding="utf-8")).get("folder")
    except (ValueError, AttributeError):
        return None
    return folder if isinstance(folder, str) and folder else None


def changed_folders(paths: list[str], listed: set[str], root: Path = ROOT) -> list[str]:
    """Map changed paths to listed top-level folders."""

    folders: set[str] = set()
    for path in paths:
        top = path.split("/", 1)[0]
        if top == "data_sources" and path.endswith(".json"):
            named = contract_folder(root, path)
            if named:
                folders.add(named)
        elif "/" in path:
            folders.add(top)
    return sorted(folders & listed)


def next_tag(folder: str, existing: list[str]) -> str:
    """Return the next ``<folder>-v<N>`` given the tags that already exist."""

    pattern = re.compile(rf"^{re.escape(folder)}-v(\d+)$")
    numbers = [int(m.group(1)) for tag in existing if (m := pattern.match(tag))]
    return f"{folder}-v{max(numbers, default=0) + 1}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--before", help="Commit before the push (push events)")
    parser.add_argument("--after", default="HEAD", help="Commit to tag")
    parser.add_argument("--folder", action="append", default=[], help="Tag this folder (manual runs)")
    parser.add_argument("--push", action="store_true", help="Create and push the tags")
    parser.add_argument("--summary", type=Path, help="Append a Markdown summary to this file")
    args = parser.parse_args(argv)

    listed = listed_folders()
    after = git("rev-parse", args.after).strip()
    if args.folder:
        unknown = sorted(set(args.folder) - listed)
        if unknown:
            print(f"Not listed in projects.yml: {', '.join(unknown)}", file=sys.stderr)
            return 1
        folders = sorted(set(args.folder))
    else:
        if not args.before or set(args.before) == {"0"}:
            print("No previous commit to compare with; nothing to tag.")
            return 0
        paths = git("diff", "--name-only", args.before, after).splitlines()
        folders = changed_folders(paths, listed)

    git("fetch", "--tags", "--force", "--quiet", "origin")
    existing = git("tag", "--list").splitlines()
    created: list[str] = []
    for folder in folders:
        tag = next_tag(folder, existing)
        existing.append(tag)
        created.append(tag)
        if args.push:
            git("tag", "-a", tag, after, "-m", f"{folder} as merged in {after[:7]}")
    if args.push and created:
        git("push", "origin", *[f"refs/tags/{tag}" for tag in created])

    lines = [f"Tagged {after[:7]}: {', '.join(created)}" if created else "No listed folder changed."]
    for tag in created:
        folder = tag.rsplit("-v", 1)[0]
        lines.append(
            f"- `{tag}`: https://raw.githubusercontent.com/{REPOSITORY}/{tag}/{folder}/publication_figures/<figure>.png"
        )
    print("\n".join(lines))
    if args.summary:
        with args.summary.open("a", encoding="utf-8") as stream:
            stream.write("### Companion tags\n\n" + "\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
