#!/usr/bin/env python3
"""Delete remote branches whose work is already on the default branch.

A branch is deleted only when all of these hold:

* it is not the default branch, gh-pages, a protected branch or a name in KEEP_BRANCHES;
* no open pull request uses it as head or as base;
* its tip differs from the default branch tip and its last commit is at least GRACE_DAYS old;
* either its tip is an ancestor of the default branch, so every commit on it is already
  merged, or it is a dependabot/ branch whose pull requests are all closed.

Orphan branches share no history with the default branch, so they are never ancestors and
result branches such as ci-results are kept without being listed. Commits on a deleted
branch stay reachable from the default branch, so pinned links to them keep working.

Environment: GITHUB_REPOSITORY and GITHUB_TOKEN (required), DRY_RUN (default "true"; only
"false" deletes), GRACE_DAYS (default 3), KEEP_BRANCHES (space-separated names).
Run from a clone whose origin is the repository, with full commit history.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

API_URL = os.environ.get("GITHUB_API_URL", "https://api.github.com")
SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class Branch:
    """What the selection rule needs to know about one remote branch."""

    name: str
    tip: str
    age_days: float
    merged: bool
    dependabot_prs_closed: bool = False


def deletion_reason(
    branch: Branch,
    *,
    default_tip: str,
    keep: frozenset[str],
    open_refs: frozenset[str],
    grace_days: float,
) -> str | None:
    """Return why the branch should be deleted, or None to keep it."""
    if branch.name in keep or branch.name in open_refs:
        return None
    if branch.tip == default_tip or branch.age_days < grace_days:
        return None
    if branch.merged:
        return "every commit is already on the default branch"
    if branch.name.startswith("dependabot/") and branch.dependabot_prs_closed:
        return "Dependabot pull request closed"
    return None


def request(method: str, path: str, token: str) -> tuple[int, object]:
    """Call the GitHub REST API and return the status code and decoded body."""
    req = urllib.request.Request(
        f"{API_URL}{path}",
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "prune-merged-branches",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            body = response.read()
            return response.status, json.loads(body) if body else None
    except urllib.error.HTTPError as error:
        return error.code, None


def paginate(path: str, token: str) -> list[dict]:
    """Return every item of a paginated list endpoint."""
    items: list[dict] = []
    separator = "&" if "?" in path else "?"
    page = 1
    while True:
        status, data = request(
            "GET", f"{path}{separator}per_page=100&page={page}", token
        )
        if status != 200 or not isinstance(data, list):
            raise RuntimeError(f"GET {path} failed with HTTP {status}")
        items.extend(data)
        if len(data) < 100:
            return items
        page += 1


def git(*args: str) -> str:
    """Run git and return its standard output, raising on failure."""
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout.strip()


def is_ancestor(commit: str, of: str) -> bool:
    """Tell whether commit is reachable from of."""
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, of], check=False
        ).returncode
        == 0
    )


def write_summary(lines: list[str]) -> None:
    """Append lines to the job summary when running in GitHub Actions."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")


def main() -> int:
    repo = os.environ["GITHUB_REPOSITORY"]
    token = os.environ["GITHUB_TOKEN"]
    dry_run = os.environ.get("DRY_RUN", "true").strip().lower() != "false"
    grace_days = float(os.environ.get("GRACE_DAYS", "3"))
    owner = repo.split("/", 1)[0]

    status, meta = request("GET", f"/repos/{repo}", token)
    if status != 200 or not isinstance(meta, dict):
        raise RuntimeError(f"cannot read {repo}: HTTP {status}")
    default_branch = str(meta["default_branch"])

    git("fetch", "--quiet", "--prune", "origin", "+refs/heads/*:refs/remotes/origin/*")
    default_tip = git("rev-parse", f"refs/remotes/origin/{default_branch}")

    protected = {
        b["name"] for b in paginate(f"/repos/{repo}/branches?protected=true", token)
    }
    open_refs: set[str] = set()
    for pull in paginate(f"/repos/{repo}/pulls?state=open", token):
        open_refs.add(pull["head"]["ref"])
        open_refs.add(pull["base"]["ref"])
    keep = frozenset(
        {
            default_branch,
            "gh-pages",
            *protected,
            *os.environ.get("KEEP_BRANCHES", "").split(),
        }
    )

    names = [
        n
        for n in git(
            "for-each-ref", "--format=%(refname:strip=3)", "refs/remotes/origin/"
        ).splitlines()
        if n and n != "HEAD"
    ]
    now = time.time()
    deleted: list[tuple[str, str]] = []
    failed: list[str] = []
    for name in sorted(names):
        ref = f"refs/remotes/origin/{name}"
        tip = git("rev-parse", ref)
        age_days = (now - int(git("log", "-1", "--format=%ct", ref))) / SECONDS_PER_DAY
        merged = is_ancestor(tip, default_tip)
        closed = False
        if not merged and name.startswith("dependabot/") and name not in open_refs:
            head = urllib.parse.quote(f"{owner}:{name}", safe=":/")
            pulls = paginate(f"/repos/{repo}/pulls?state=all&head={head}", token)
            closed = bool(pulls) and all(p["state"] == "closed" for p in pulls)
        branch = Branch(name, tip, age_days, merged, closed)
        reason = deletion_reason(
            branch,
            default_tip=default_tip,
            keep=keep,
            open_refs=frozenset(open_refs),
            grace_days=grace_days,
        )
        if reason is None:
            continue
        if dry_run:
            print(f"would delete {name}: {reason}")
            deleted.append((name, reason))
            continue
        status, _ = request(
            "DELETE",
            f"/repos/{repo}/git/refs/heads/{urllib.parse.quote(name, safe='/')}",
            token,
        )
        if status == 204:
            print(f"deleted {name}: {reason}")
            deleted.append((name, reason))
        else:
            print(f"::warning::could not delete {name}: HTTP {status}")
            failed.append(name)

    verb = "Would delete" if dry_run else "Deleted"
    print(f"{verb} {len(deleted)} of {len(names)} branches, {len(failed)} failed.")
    write_summary(
        [
            f"### {verb} {len(deleted)} of {len(names)} branches"
            + (" (dry run)" if dry_run else ""),
            "",
        ]
        + [f"- `{name}`: {reason}" for name, reason in deleted]
        + [f"- `{name}`: deletion failed" for name in failed]
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
