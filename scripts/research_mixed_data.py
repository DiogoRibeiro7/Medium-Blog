"""Resolve canonical inputs and separately verify restricted external references.

External bytes remain in the consumer workspace, never the shared cache or R2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
SHILLER = "shiller-sp-composite-monthly"
# Contract name -> local directory. None preserves the original dataset/raw layout.
EXTERNAL_PROJECTS: dict[str, dict[str, str | None]] = {
    "long-horizon-stock-risk": {SHILLER: None},
    "rent-or-buy-us": {
        "sp-corelogic-case-shiller-datahub": None,
        "freddie-mac-pmms-fred": None,
        "damodaran-historical-returns": None,
    },
    "us-germany-gdp-gap": {SHILLER: "shiller"},
}
# Only the already-reviewed external paths and URLs may be retrieved.
EXTERNAL_URLS: dict[str, dict[str, str]] = {
    SHILLER: {
        "raw/data.csv": (
            "https://raw.githubusercontent.com/datasets/s-and-p-500/"
            "87a2284276f79d75041c71c8f6d9f2aa1c965e84/data/data.csv"
        ),
    },
    "sp-corelogic-case-shiller-datahub": {
        "raw/cities-month-NSA.csv": (
            "https://raw.githubusercontent.com/datasets/house-prices-us/"
            "eec55f4eb350a9bfbf4fc83d2489a42f9cbc66e0/data/cities-month-NSA.csv"
        ),
        "raw/national-month.csv": (
            "https://raw.githubusercontent.com/datasets/house-prices-us/"
            "eec55f4eb350a9bfbf4fc83d2489a42f9cbc66e0/data/national-month.csv"
        ),
    },
    "freddie-mac-pmms-fred": {
        "raw/MORTGAGE30US.csv": (
            "https://fred.stlouisfed.org/graph/fredgraph.csv"
            "?id=MORTGAGE30US&cosd=1971-04-02&coed=2025-12-31"
        ),
    },
    "damodaran-historical-returns": {
        "raw/histretSP.xls": (
            "https://web.archive.org/web/20261111163602id_/"
            "https://pages.stern.nyu.edu/~adamodar/pc/datasets/histretSP.xls"
        ),
    },
}


class ExternalInputError(RuntimeError):
    """A pinned external reference could not be verified."""


@dataclass(frozen=True, slots=True)
class ExternalInput:
    """One exact external reference and its reviewed local destination."""

    destination: Path
    url: str
    size: int
    sha256: str

    def matches(self, body: bytes) -> bool:
        return len(body) == self.size and hashlib.sha256(body).hexdigest() == self.sha256


def select_external(root: Path, project: str) -> tuple[ExternalInput, ...]:
    """Validate external contracts without network access or changes to their pins."""
    if project not in EXTERNAL_PROJECTS:
        raise ExternalInputError("Unknown mixed research project.")
    inputs: list[ExternalInput] = []
    for name, folder in EXTERNAL_PROJECTS[project].items():
        document = json.loads((root / "data_sources" / f"{name}.json").read_bytes())
        if (
            not isinstance(document, dict)
            or type(document.get("schema_version")) is not int
            or document["schema_version"] != 1
            or document.get("layer") != "external"
            or document.get("repository") != "DiogoRibeiro7/data"
            or document.get("dataset") != name
            or document.get("record") != f"external/{name}/metadata.yaml"
        ):
            raise ExternalInputError(f"Unexpected external contract: {name}")
        entries = document.get("files")
        allowed = EXTERNAL_URLS[name]
        if not isinstance(entries, list) or len(entries) != len(allowed):
            raise ExternalInputError(f"Unexpected external file list: {name}")
        seen: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                raise ExternalInputError(f"Invalid external file: {name}")
            path = entry.get("path")
            size = entry.get("bytes")
            digest = entry.get("sha256")
            if (
                not isinstance(path, str)
                or path not in allowed
                or path in seen
                or entry.get("url") != allowed[path]
                or type(size) is not int
                or not 0 < size <= 10 * 1024 * 1024
                or not isinstance(digest, str)
                or re.fullmatch(r"[a-f0-9]{64}", digest) is None
            ):
                raise ExternalInputError(f"Unexpected external reference: {name}")
            seen.add(path)
            destination = root / project / "data"
            destination = destination / name / path if folder is None else destination / folder / Path(path).name
            inputs.append(ExternalInput(destination, allowed[path], size, digest))
    if len({item.destination for item in inputs}) != len(inputs):
        raise ExternalInputError("Conflicting external destinations.")
    return tuple(inputs)


def check_local(root: Path, item: ExternalInput) -> bool:
    """Reuse exact bytes only; refuse symlinks, conflicts and corrupt local files."""
    path = item.destination
    for part in (path, *path.parents):
        if part == root:
            break
        if part.is_symlink():
            raise ExternalInputError(f"Symlink in external destination: {path.name}")
        if part != path and part.exists() and not part.is_dir():
            raise ExternalInputError(f"Non-directory external destination ancestor: {path.name}")
    if not path.exists():
        return False
    if not path.is_file() or path.stat().st_size != item.size or not item.matches(path.read_bytes()):
        raise ExternalInputError(f"Local external file differs from its pin: {path.name}")
    return True


def download(item: ExternalInput) -> bytes:
    """Read only the expected number of bytes plus one; retry transient failures."""
    for attempt in range(4):
        try:
            request = urllib.request.Request(item.url, headers={"User-Agent": "Medium-Blog reproducibility"})
            with urllib.request.urlopen(request, timeout=600) as response:
                if urlsplit(response.geturl()).scheme != "https":
                    raise ExternalInputError("Unexpected external transport.")
                return response.read(item.size + 1)
        except urllib.error.HTTPError as exc:
            code = exc.code
            exc.close()
            if attempt == 3 or (code != 429 and not 500 <= code < 600):
                raise ExternalInputError(f"External source unavailable: {item.destination.name}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 3:
                raise ExternalInputError(f"External source unavailable: {item.destination.name}") from None
        time.sleep(2**attempt)
    raise ExternalInputError("External source unavailable.")


def resolve_external(root: Path, project: str, *, allow_download: bool = False) -> int:
    """Preflight all existing inputs; never publish unverified data or replace a file."""
    missing = [item for item in select_external(root, project) if not check_local(root, item)]
    if missing and not allow_download:
        raise ExternalInputError("External inputs missing: supply verified local files or use --fetch-external.")
    for item in missing:
        body = download(item)
        if not item.matches(body):
            raise ExternalInputError(f"Downloaded external file differs from its pin: {item.destination.name}")
        item.destination.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(dir=item.destination.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(body)
            os.link(temporary, item.destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return len(missing)


def main(argv: list[str] | None = None) -> int:
    """Select the canonical backend and require explicit external retrieval."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("project", choices=sorted(EXTERNAL_PROJECTS))
    parser.add_argument("--backend", choices=("offline", "r2", "registry"), default="offline")
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--fetch-external", action="store_true", help="retrieve missing external pins explicitly")
    args = parser.parse_args(argv)
    python = os.environ.get("DPL_PLATFORM_PYTHON", sys.executable)
    command = [python, str(ROOT / "scripts" / "research_data.py"), args.project, "--backend", args.backend]
    if args.cache_root is not None:
        command.extend(["--cache-root", str(args.cache_root)])
    result = subprocess.run(command, check=False)
    if result.returncode:
        return result.returncode
    try:
        count = resolve_external(ROOT, args.project, allow_download=args.fetch_external)
    except (ExternalInputError, OSError, ValueError) as exc:
        print(f"External input verification failed: {exc}", file=sys.stderr)
        return 1
    print(f"All external inputs verified; downloaded {count}, with no shared-cache writes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
