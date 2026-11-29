"""Line-level measurements of the CI files in pipelines/.

Every non-blank, non-comment line of every CI file is put in one of three classes:

* payload: a line that runs one of the project's own commands (pip, ruff, pytest, build, twine,
  or `sh ci.sh <step>`), whatever provider keyword wraps it;
* marketplace: a line that references a separately published component (a GitHub or Forgejo
  action, an Azure task, a CircleCI orb, a Bitbucket pipe, a Buildkite plugin, a Jenkins step
  that comes from a named plugin);
* glue: everything else, i.e. the provider's own keywords for triggers, jobs, matrices, caches,
  services, artifacts, conditions and secrets.

The module also measures how much of one provider's file could be copied, line for line, from
another provider's file, which is what a migration actually reuses.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPELINES = ROOT / "pipelines"

PROVIDERS = [
    "github",
    "gitlab",
    "azure",
    "bitbucket",
    "circleci",
    "buildkite",
    "jenkins",
    "forgejo",
    "woodpecker",
    "drone",
]
LABELS = {
    "github": "GitHub Actions",
    "gitlab": "GitLab CI/CD",
    "azure": "Azure Pipelines",
    "bitbucket": "Bitbucket Pipelines",
    "circleci": "CircleCI",
    "buildkite": "Buildkite",
    "jenkins": "Jenkins",
    "forgejo": "Forgejo Actions",
    "woodpecker": "Woodpecker",
    "drone": "Drone",
}
STYLES = ["native", "thin"]

# Commands that belong to the project rather than to any CI system.
PROJECT_COMMAND = re.compile(
    r"^(pip install|ruff (check|format)|pytest|python -m build|twine (check|upload)|sh ci\.sh)\b"
    r"|\ssh ci\.sh\b"
)
# Interpolation syntax that ties a shell line to one provider.
PROVIDER_SYNTAX = re.compile(
    r"\$\{\{|\{\{|<<\s*parameters|\$\(\w+\.\w+\)|\$\(buildkite-agent|\$CI_|\$BITBUCKET_|\$BUILDKITE_"
)
MARKETPLACE = {
    "github": [re.compile(r"^(- )?uses:")],
    "forgejo": [re.compile(r"^(- )?uses:")],
    "azure": [re.compile(r"^(- )?task:")],
    "circleci": [re.compile(r"^\w+: circleci/[\w-]+@"), re.compile(r"^- [\w-]+/[\w-]+:?$")],
    "bitbucket": [re.compile(r"^(- )?pipe:")],
    "buildkite": [re.compile(r"^- [\w-]+#v[\d.]+:")],
    # Jenkins steps that come from named plugins (Docker Pipeline, JUnit, Credentials Binding,
    # Job Cacher); their versions live on the controller, not in the Jenkinsfile.
    "jenkins": [
        re.compile(r"\bdocker \{"),
        re.compile(r"docker\.image\("),
        re.compile(r"\bjunit '"),
        re.compile(r"withCredentials\("),
        re.compile(r"^cache\("),
        re.compile(r"arbitraryFileCache\("),
    ],
    "woodpecker": [re.compile(r"image: (woodpeckerci/plugin-|plugins/)")],
    "drone": [re.compile(r"image: plugins/")],
}


def strip_comment(line: str, marker: str) -> str:
    """Remove a trailing comment that starts outside quotes."""
    quote = None
    for i, ch in enumerate(line):
        if quote:
            if ch == quote:
                quote = None
        elif ch in "'\"":
            quote = ch
        elif line.startswith(marker, i) and (i == 0 or line[i - 1].isspace()):
            return line[:i].rstrip()
    return line.rstrip()


def config_lines(path: Path) -> list[str]:
    """Non-blank, non-comment lines, stripped of indentation and trailing comments."""
    marker = "//" if path.name == "Jenkinsfile" else "#"
    out = []
    for raw in path.read_text().splitlines():
        line = strip_comment(raw, marker).strip()
        if line:
            out.append(line)
    return out


def command_of(line: str) -> str:
    """The shell command inside a provider wrapper (`- run:`, `script:`, `sh '...'`, ...)."""
    s = line.strip()
    s = re.sub(r"^- ", "", s)
    s = re.sub(r"^(run|script|command|commands):\s*", "", s)
    s = re.sub(r"^- ", "", s)
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    # Jenkins: sh '...' at the start of the line or inline, as in `steps { sh '...' }`
    m = re.match(r"""^sh\s+(['"])(.*)\1$""", s) or re.search(r"""\bsh\s+(['"])(.*?)\1""", s)
    if m:
        s = m.group(2)
    if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
        s = s[1:-1]
    s = s.replace('"', "'")
    return re.sub(r"\s+", " ", s).strip()


def classify(line: str, provider: str) -> str:
    if any(p.search(line) for p in MARKETPLACE.get(provider, [])):
        return "marketplace"
    if PROJECT_COMMAND.search(command_of(line)):
        return "payload"
    return "glue"


@dataclass
class FileSet:
    style: str
    provider: str
    files: list[Path] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)

    @property
    def counts(self) -> Counter:
        return Counter(self.classes)

    @property
    def commands(self) -> list[str]:
        return [command_of(l) for l, c in zip(self.lines, self.classes) if c == "payload"]

    @property
    def tainted(self) -> int:
        return sum(
            1
            for l, c in zip(self.lines, self.classes)
            if c == "payload" and PROVIDER_SYNTAX.search(l)
        )


def load(style: str, provider: str) -> FileSet:
    base = PIPELINES / style / provider
    files = sorted(p for p in base.rglob("*") if p.is_file())
    fs = FileSet(style, provider, files)
    for f in files:
        for line in config_lines(f):
            fs.lines.append(line)
            fs.classes.append(classify(line, provider))
    return fs


def load_all() -> dict[tuple[str, str], FileSet]:
    return {(s, p): load(s, p) for s in STYLES for p in PROVIDERS}


def loose(line: str) -> str:
    """A looser comparison key: no list dash, no quotes, single spaces, no trailing colon."""
    s = re.sub(r"^- ", "", line)
    s = s.replace('"', "").replace("'", "")
    return re.sub(r"\s+", " ", s).strip().rstrip(":")


def copy_share(source: list[str], target: list[str]) -> float:
    """Share of the target's lines that appear verbatim in the source (multiset overlap)."""
    if not target:
        return 0.0
    overlap = sum((Counter(source) & Counter(target)).values())
    return overlap / len(target)


def copy_matrix(sets: dict[tuple[str, str], FileSet], style: str, attr: str = "lines", key=None):
    """matrix[i][j] = share of provider j's file copyable from provider i's file."""

    def get(p: str) -> list[str]:
        items = getattr(sets[(style, p)], attr)
        return [key(x) for x in items] if key else items

    return [[copy_share(get(a), get(b)) for b in PROVIDERS] for a in PROVIDERS]


def off_diagonal_mean(m: list[list[float]], skip: set[tuple[int, int]] | None = None) -> float:
    skip = skip or set()
    vals = [m[i][j] for i in range(len(m)) for j in range(len(m)) if i != j and (i, j) not in skip]
    return sum(vals) / len(vals)


JENKINS_PLUGINS = [
    (re.compile(r"\bdocker \{|docker\.image\("), "Docker Pipeline plugin"),
    (re.compile(r"\bjunit '"), "JUnit plugin"),
    (re.compile(r"withCredentials\("), "Credentials Binding plugin"),
    (re.compile(r"^cache\(|arbitraryFileCache\("), "Job Cacher plugin"),
]


def marketplace_refs(fs: FileSet) -> list[str]:
    """The component references themselves, deduplicated, in order of appearance.

    CircleCI orb commands (`- python/install-packages:`) belong to the orb declared under
    `orbs:` and are not listed again; Jenkins plugin steps are listed by plugin name.
    """
    seen: list[str] = []
    for line, cls in zip(fs.lines, fs.classes):
        if cls != "marketplace":
            continue
        if fs.provider == "jenkins":
            ref = next(name for pat, name in JENKINS_PLUGINS if pat.search(line))
        elif fs.provider == "circleci" and re.match(r"^- [\w-]+/[\w-]+:?$", line):
            continue
        else:
            m = (
                re.search(r"uses: (\S+)", line)
                or re.search(r"task: (\S+)", line)
                or re.search(r"pipe: (\S+)", line)
                or re.search(r"^- ([\w-]+#v[\d.]+):", line)
                or re.search(r"(circleci/[\w-]+@[\d.]+)", line)
            )
            ref = m.group(1) if m else line
        if ref not in seen:
            seen.append(ref)
    return seen
