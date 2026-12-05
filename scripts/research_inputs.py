"""Resolve reviewed research inputs through the pinned Data Platform Lab client.

Normal analysis is offline or uses the private R2 mirror. Public reproduction
CI may explicitly seed its separate cache from our own pinned Git registry.
There is never an implicit fallback to GitHub or the original data provider.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from email.message import Message
from functools import cache
from pathlib import Path, PurePosixPath
from typing import BinaryIO, cast
from urllib.parse import quote

from data_platform_lab.research.raw import (
    RawDataError,
    RawMirror,
    RawPin,
    RawResolver,
    ResolvedRaw,
)
from data_platform_lab.research.raw_contracts import (
    RawContract,
    read_raw_contract,
    resolve_raw_contracts,
)

ROOT = Path(__file__).resolve().parents[1]
PLATFORM_COMMIT = "d7abf65b0cb0a5dd7dfb4aa4e2ee4c7eced96e69"


@dataclass(frozen=True, slots=True)
class Project:
    """Preserve each analysis's existing destination layout."""

    contracts: tuple[str, ...]
    flat: bool = True


PROJECTS: dict[str, Project] = {
    "eu-funds-absorption": Project(
        (
            "ec-cohesion-absorption-2026-12-01.json",
            "eurostat-rrf-government-flows-2026-12-01.json",
            "world-bank-wgi-2026-12-01.json",
            "ec-ameco-autumn-2026-2026-11-27-canonical.json",
        ),
        flat=False,
    ),
    "house-techno-origins": Project(("house-techno-origins-and-earnings-2026-12-01.json",)),
    "detroit-berlin-techno-heritage": Project(
        (
            "detroit-berlin-techno-heritage-2026-12-02.json",
            "house-techno-origins-and-earnings-2026-12-01-detroit-population.json",
        )
    ),
    "new-york-dance-clubs": Project(
        (
            "new-york-dance-clubs-1977-2018-2026-12-03.json",
            "nypd-murders-1939-2017-2026-12-03.json",
            "new-york-dance-clubs-bls-rent.json",
        )
    ),
}


def project_contracts(root: Path, project_id: str) -> tuple[RawContract, ...]:
    """Validate existing contracts and route their original file aliases locally.

    Do not modify the source commit, path, digest, byte count or contract hash.
    Shared contracts may target another project; the analysis layout, rather
    than that unrelated target directory, determines the local destination.
    """
    project = PROJECTS.get(project_id)
    if project is None:
        raise RawDataError("Unknown migrated research project.")
    output = PurePosixPath(project_id) / "data"
    contracts: list[RawContract] = []
    for name in project.contracts:
        contract = read_raw_contract(root / "data_sources" / name)
        files = []
        for item in contract.files:
            if project.flat:
                relative = PurePosixPath(item.destination.name)
            else:
                folder = (
                    "wealth-debt-demand"
                    if name == "ec-ameco-autumn-2026-2026-11-27-canonical.json"
                    else project_id
                )
                target = PurePosixPath(folder) / "data" / contract.dataset
                relative = PurePosixPath(contract.dataset) / item.destination.relative_to(target)
            files.append(replace(item, destination=output / relative))
        contracts.append(replace(contract, files=tuple(files)))
    return tuple(contracts)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Do not follow a registry response to an unrelated service."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: BinaryIO,
        code: int,
        msg: str,
        headers: Message,
        newurl: str,
    ) -> None:
        return None


class PublicRegistrySeed:
    """Explicit, credential-free cache population for pinned public registry files only.

    The platform RawResolver validates exact lengths and hashes and atomically
    stores verified bytes. This adapter cannot resolve any key outside the
    selected canonical contracts, and never calls their upstream publishers.
    """

    def __init__(self, contracts: tuple[RawContract, ...]) -> None:
        self._pins: dict[str, tuple[RawPin, str]] = {}
        for contract in contracts:
            for item in contract.files:
                path = quote(item.source_path.as_posix(), safe="/")
                url = (
                    "https://raw.githubusercontent.com/DiogoRibeiro7/data/"
                    f"{contract.commit}/{path}"
                )
                self._pins.setdefault(item.pin.key, (item.pin, url))
                if self._pins[item.pin.key][0] != item.pin:
                    raise RawDataError("Conflicting canonical byte counts.")
        self._opener = urllib.request.build_opener(_NoRedirect())

    @contextmanager
    def open_reader(self, key: str) -> Iterator[tuple[int, BinaryIO]]:
        """Yield one bounded public object to the existing platform verifier."""
        if key not in self._pins:
            raise RawDataError("Object is not part of the selected public contracts.")
        pin, url = self._pins[key]
        request = urllib.request.Request(
            url,
            headers={"Accept-Encoding": "identity", "User-Agent": "research-cache-bootstrap/1"},
        )
        with self._opener.open(request, timeout=120) as response:
            if response.geturl() != url:
                raise RawDataError("Unexpected registry response location.")
            length = response.headers.get("Content-Length")
            if length is not None and int(length) != pin.size_bytes:
                raise RawDataError("Registry object length differs from its pin.")
            yield pin.size_bytes, cast(BinaryIO, response)


class _PublicSeedResolver(RawResolver):
    """Keep provenance distinct from the private R2 mirror transport."""

    def resolve(self, pin: RawPin) -> ResolvedRaw:
        result = super().resolve(pin)
        if result.transport == "r2":
            return replace(result, transport="registry-bootstrap")
        return result


def materialize(
    root: Path,
    project_id: str,
    cache_root: Path,
    backend: str,
    *,
    mirror_factory: Callable[[], RawMirror] | None = None,
) -> dict[str, object]:
    """Resolve all input files using the platform's preflight and verified cache."""
    contracts = project_contracts(root, project_id)
    factory: Callable[[], RawMirror] | None = None
    if backend == "registry-bootstrap":
        resolver: RawResolver = _PublicSeedResolver(
            cache_root, mirror_factory=lambda: PublicRegistrySeed(contracts)
        )
    else:
        if backend == "r2":

            @cache
            def open_mirror() -> RawMirror:
                import os

                from data_platform_lab.research.raw_cli import open_registry_mirror

                return open_registry_mirror(None, None, os.environ)

            factory = mirror_factory or open_mirror
        elif backend != "offline":
            raise RawDataError("Select an explicit supported research input backend.")
        resolver = RawResolver(cache_root, mirror_factory=factory)
    report = resolve_raw_contracts(resolver, contracts, root)
    # The existing platform report counts R2, cache and workspace transports.
    # An explicit public seed has its own counter, not a misleading R2 count.
    if backend == "registry-bootstrap":
        report["registry_bootstrap_downloads"] = (
            cast(int, report["unique_destinations"])
            - cast(int, report["workspace_reused"])
            - cast(int, report["cache_hits"])
        )
    return {
        "project": project_id,
        "backend": backend,
        "required_platform_commit": PLATFORM_COMMIT,
        **report,
    }


def main(argv: list[str] | None = None) -> int:
    """Default to offline; opt in explicitly to private mirror or public bootstrap."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--project", choices=sorted(PROJECTS), required=True)
    parser.add_argument(
        "--backend", choices=("offline", "r2", "registry-bootstrap"), default="offline"
    )
    parser.add_argument("--cache-root", type=Path)
    args = parser.parse_args(argv)
    default_cache = "public-ci-raw" if args.backend == "registry-bootstrap" else "raw"
    cache_root = args.cache_root or Path.home() / ".cache" / "dpl" / default_cache
    try:
        report = materialize(ROOT, args.project, cache_root, args.backend)
    except Exception:
        # Remote client exceptions can contain credentials. No provider fallback.
        print(
            "Research inputs unavailable; check the pinned platform client, cache and backend.",
            file=sys.stderr,
        )
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
