"""Validate every CI file against its provider's published JSON schema, and lint the two
GitHub-syntax families with actionlint. Writes analysis/validation.txt.

Schemas come vendored with check-jsonschema (SchemaStore copies). Jenkinsfiles have no schema
and are skipped. Run from the repository root:  python analysis/validate.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lockin as L

OUT = Path(__file__).resolve().parent / "validation.txt"

SCHEMA = {
    "github": "vendor.github-workflows",
    "forgejo": "vendor.github-workflows",  # Forgejo publishes no schema of its own
    "gitlab": "vendor.gitlab-ci",
    "azure": "vendor.azure-pipelines",
    "bitbucket": "vendor.bitbucket-pipelines",
    "circleci": "vendor.circle-ci",
    "buildkite": "vendor.buildkite",
    "woodpecker": "vendor.woodpecker-ci",
    "drone": "vendor.drone-ci",
}


def run(cmd: list[str]) -> tuple[int, str]:
    r = subprocess.run(cmd, check=False, capture_output=True, text=True)
    return r.returncode, (r.stdout + r.stderr).strip()


def documents(path: Path, provider: str) -> list[Path]:
    """Files to hand to check-jsonschema.

    Drone files hold several YAML documents, which are split. Azure Pipelines reads every
    scalar as a string and its schema types booleans as strings, so Azure files are loaded with
    the base loader (all scalars as strings) before validation.
    """
    if provider not in ("drone", "azure"):
        return [path]
    tmp = Path(tempfile.mkdtemp())
    loader = yaml.BaseLoader if provider == "azure" else yaml.SafeLoader
    docs = [d for d in yaml.load_all(path.read_text(), Loader=loader) if d]
    paths = []
    for i, d in enumerate(docs):
        p = tmp / f"{path.stem}-{i}.json"
        p.write_text(json.dumps(d))
        paths.append(p)
    return paths


def main() -> None:
    lines = ["SCHEMA VALIDATION (check-jsonschema, vendored SchemaStore schemas)"]
    if not shutil.which("check-jsonschema"):
        lines.append("  check-jsonschema is not installed: pip install check-jsonschema")
    else:
        for style in L.STYLES:
            for p in L.PROVIDERS:
                if p == "jenkins":
                    lines.append(f"  {style:6s} {p:10s} skipped (Groovy, no schema)")
                    continue
                for f in sorted((L.PIPELINES / style / p).rglob("*.y*ml")):
                    if f.name == "docker-compose.yml":
                        continue
                    docs = documents(f, p)
                    # The Azure schema's patterns only compile with Python's regex engine.
                    variant = ["--regex-variant", "python"] if p == "azure" else []
                    code, text = run(
                        [
                            "check-jsonschema",
                            *variant,
                            "--builtin-schema",
                            SCHEMA[p],
                            *map(str, docs),
                        ]
                    )
                    status = "ok" if code == 0 else "FAILED: " + text.splitlines()[-1]
                    rel = f.relative_to(L.PIPELINES)
                    extra = f" ({len(docs)} documents)" if len(docs) > 1 else ""
                    lines.append(f"  {style:6s} {p:10s} {rel}{extra}: {status}")
    lines.append("")
    lines.append("ACTIONLINT (GitHub's rules) ON THE GITHUB AND FORGEJO FILES")
    if not shutil.which("actionlint"):
        lines.append("  actionlint is not installed: pip install actionlint-py")
    else:
        for style in L.STYLES:
            for p in ("github", "forgejo"):
                f = next((L.PIPELINES / style / p).rglob("ci.yml"))
                code, text = run(["actionlint", "-shellcheck=", "-oneline", str(f)])
                if code == 0:
                    lines.append(f"  {style:6s} {p:8s} ok")
                    continue
                errs = [t for t in text.splitlines() if t.strip()]
                kinds: dict[str, int] = {}
                for e in errs:
                    k = e.rsplit("[", 1)[-1].rstrip("]")
                    kinds[k] = kinds.get(k, 0) + 1
                summary = ", ".join(f"{v} x {k}" for k, v in sorted(kinds.items()))
                lines.append(f"  {style:6s} {p:8s} {len(errs)} errors: {summary}")
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
