"""Resolve reviewed research inputs through the shared data-platform cache.

Explicit public reproduction uses the same verifier with immutable registry
URLs. Neither transport contacts the original data providers.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from email.message import Message
from functools import cache
from pathlib import Path, PurePosixPath
from typing import BinaryIO, cast
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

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
AMECO = "ec-ameco-autumn-2026-2026-11-27-canonical.json"
REGISTRY_BASE = "https://raw.githubusercontent.com/DiogoRibeiro7/data"
PROJECTS: dict[str, tuple[str, ...]] = {
    "portugal-low-wage-trap": (
        "eurostat-debt-adjustment-incidence-2026-12-01.json",
        "world-bank-wdi-innovation-convergence-2026-12-07.json",
        "oecd-msti-innovation-convergence-2026-12-07.json",
        "world-bank-wdi-gdp-resilience-2026-11-26.json",
        "eurostat-eu-convergence-education.json",
        "eurostat-services-relative-prices.json",
        AMECO,
    ),
    "golden-rule-fixed-baseline": (
        "eurostat-government-spending-gdp-golden-rule-fixed-baseline.json",
        "eurostat-government-capital-subsectors-2026-12-01.json",
    ),
    "engel-curves-basic-needs": (
        "eurostat-engel-basic-needs-2026-12-06.json",
        AMECO,
        "eurostat-wages-house-prices-2026-12-07.json",
    ),
    "portugal-quality-of-life": ("eurostat-europe-quality-of-life-2026-12-01.json",),
    "football-owner-of-last-resort": ("european-football-club-control-2026-27.json",),
    "franchise-relocation": ("sports-franchise-relocation-1950-2025.json",),
    "auction-entry-boem": ("boem-gulf-of-mexico-lease-sale-bids.json",),
    "portugal-procurement-thresholds": (
        "portal-base-contracts-extract-2026-11-29.json",
        "ine-portugal-municipal-population-2023.json",
        "eurostat-government-ppp-off-balance-2026-12-01.json",
    ),
    "bid-rigging-screens": ("imhof-wallimann-bid-rigging-tenders.json",),
    "europe-pay-ratchet": (
        "ec-ameco-autumn-2026-2026-11-27.json",
        "oecd-trade-union-density-eu12.json",
    ),
    "portugal-gdp-population-revision-precision": (
        "eurostat-portugal-population-revision-2026-12-05.json",
        "oecd-migration-employment-portugal-2026-12-05.json",
        "world-bank-portugal-gdp-history-2026-12-05.json",
        "portugal-gdp-population-revision-anchors-2026-12-05.json",
    ),
    "long-horizon-stock-risk": ("oecd-share-prices-bond-yields-cpi.json",),
    "rent-or-buy-us": (
        "bls-cpi-rent-us-metros.json",
        "census-acs-housing-costs-msa.json",
    ),
    "us-germany-gdp-gap": (
        AMECO,
        "oecd-share-prices-bond-yields-cpi.json",
        "oecd-household-balance-sheets-usa-deu-2026-12-04.json",
    ),
    "food-vat-shares": ("eurostat-food-vat-incidence.json",),
    "services-relative-prices": ("eurostat-services-relative-prices.json",),
    "eu-material-use": ("eurostat-material-use.json",),
    "services-energy-time": ("eurostat-services-energy-time.json",),
    "eu-funds-absorption": (
        "ec-cohesion-absorption-2026-12-01.json",
        "eurostat-rrf-government-flows-2026-12-01.json",
        "world-bank-wgi-2026-12-01.json",
        AMECO,
    ),
    "wealth-debt-demand": (
        "ecb-distributional-wealth-accounts-2026-12-01.json",
        "oecd-household-distribution-sector-debt-2026-12-01.json",
        "eurostat-income-consumption-wealth-2026-12-01.json",
        AMECO,
    ),
    "debt-limit-who-pays": (
        "eurostat-debt-adjustment-incidence-2026-12-01.json",
        AMECO,
    ),
    "san-francisco-dance-floor": (
        "sfdph-aids-cases-deaths-1980-2025-2026-12-04.json",
        "sf-rent-board-ellis-notices-1997-2026-2026-12-04.json",
        "san-francisco-dance-floor-1966-2025-2026-12-04.json",
        "san-francisco-dance-floor-bls-rent.json",
    ),
    "detroit-berlin-techno-heritage": (
        "detroit-berlin-techno-heritage-2026-12-02.json",
        "house-techno-origins-and-earnings-2026-12-01-detroit-population.json",
    ),
    "ibiza-history": (
        "ibiza-tourism-clubs-history-2026-12-02.json",
        "ibiza-tourism-clubs-history-2026-12-02-spain-hicp.json",
    ),
    "portugal-rave-decade": (
        "eurostat-portugal-births-age-groups-2026-12-02.json",
        "portugal-electronic-music-1990s-2026-12-02.json",
    ),
    "house-techno-origins": ("house-techno-origins-and-earnings-2026-12-01.json",),
    "new-york-dance-clubs": (
        "new-york-dance-clubs-1977-2018-2026-12-03.json",
        "nypd-murders-1939-2017-2026-12-03.json",
        "new-york-dance-clubs-bls-rent.json",
    ),
}
FLAT_LAYOUT = frozenset(
    {
        "house-techno-origins",
        "new-york-dance-clubs",
        "san-francisco-dance-floor",
        "detroit-berlin-techno-heritage",
        "ibiza-history",
        "portugal-rave-decade",
        "portugal-quality-of-life",
        "football-owner-of-last-resort",
        "franchise-relocation",
    }
)
# Keep the full registry-relative path (data/raw/...), without a dataset directory.
RELATIVE_LAYOUT = frozenset(
    {
        "food-vat-shares",
        "services-relative-prices",
        "eu-material-use",
        "services-energy-time",
        "bid-rigging-screens",
    }
)


# Only these reviewed consumers omit the leading registry raw directory.
RAW_STRIPPED_LAYOUT = frozenset({"auction-entry-boem"})

# Named, reviewed consumer subdirectories; never derive aliases from untrusted input.
NAMED_FLAT_LAYOUT: dict[str, dict[str, str]] = {
    "us-germany-gdp-gap": {
        AMECO: "ameco",
        "oecd-share-prices-bond-yields-cpi.json": "oecd-share-prices",
        "oecd-household-balance-sheets-usa-deu-2026-12-04.json": "oecd-household",
    },
    "engel-curves-basic-needs": {
        "eurostat-engel-basic-needs-2026-12-06.json": "eurostat",
        AMECO: "ameco",
        "eurostat-wages-house-prices-2026-12-07.json": "wages",
    },
}


# Exact reviewed aliases for legacy consumers whose paths differ from the registry.
EXPLICIT_FILE_LAYOUT: dict[str, dict[str, dict[str, str]]] = {
    "europe-pay-ratchet": {
        "ec-ameco-autumn-2026-2026-11-27.json": {
            "raw/ameco0.zip": "external/ameco0.zip",
        },
        "oecd-trade-union-density-eu12.json": {
            "raw/external/tud_europe12.csv": "external/tud_europe12.csv",
        },
    },
}


def project_contracts(root: Path, project: str) -> tuple[RawContract, ...]:
    """Retain original contract identities while rebasing local destinations."""
    if project not in PROJECTS:
        raise RawDataError("Unknown migrated research project.")
    contracts: list[RawContract] = []
    named_folders = NAMED_FLAT_LAYOUT.get(project)
    explicit_files = EXPLICIT_FILE_LAYOUT.get(project)
    if explicit_files is not None and set(explicit_files) != set(PROJECTS[project]):
        raise RawDataError("An explicit layout must map every selected contract exactly.")
    if named_folders is not None and set(named_folders) != set(PROJECTS[project]):
        raise RawDataError("A named layout must map every selected contract exactly.")
    for name in PROJECTS[project]:
        contract = read_raw_contract(root / "data_sources" / name)
        files = []
        prefix = PurePosixPath("datasets") / contract.dataset
        aliases = explicit_files[name] if explicit_files is not None else None
        if aliases is not None:
            sources = {item.source_path.relative_to(prefix).as_posix() for item in contract.files}
            if sources != set(aliases) or len(contract.files) != len(aliases):
                raise RawDataError("An explicit layout must map every selected file exactly.")
        for item in contract.files:
            relative = item.source_path.relative_to(prefix)
            destination = PurePosixPath(project) / "data"
            if aliases is not None:
                destination /= aliases[relative.as_posix()]
                if item.destination != destination:
                    raise RawDataError("Unexpected destination for an explicit layout.")
                files.append(replace(item, destination=destination))
                continue
            if project in RAW_STRIPPED_LAYOUT:
                # Preserve the reviewed nested layout, without accepting arbitrary aliases.
                if len(relative.parts) < 2 or relative.parts[0] != "raw":
                    raise RawDataError("Expected a raw-prefixed registry path.")
                destination /= relative.relative_to("raw")
                if item.destination != destination:
                    raise RawDataError("Unexpected destination for a raw-stripped layout.")
                files.append(replace(item, destination=destination))
                continue

            # Other aliases need their own reviewed mapping.
            if item.destination.parts[-len(relative.parts) :] != relative.parts:
                raise RawDataError("A local file alias requires an explicit layout mapping.")
            if named_folders is not None:
                destination = destination / named_folders[name] / relative.name
            elif project in FLAT_LAYOUT:
                destination /= relative.name
            elif project in RELATIVE_LAYOUT:
                destination /= relative
            else:
                destination = destination / contract.dataset / relative
            files.append(replace(item, destination=destination))
        contracts.append(replace(contract, files=tuple(files)))
    return tuple(contracts)


@dataclass(frozen=True, slots=True)
class RegistryObject:
    """Immutable public registry location bound to an exact raw pin."""

    url: str
    pin: RawPin


class NoRedirect(HTTPRedirectHandler):
    """Refuse redirects to other sources."""

    def redirect_request(
        self,
        req: Request,
        fp: BinaryIO,
        code: int,
        msg: str,
        headers: Message,
        newurl: str,
    ) -> Request | None:
        return None


class PublicRegistryMirror:
    """Read only the registry objects selected by validated contracts."""

    def __init__(self, contracts: tuple[RawContract, ...]) -> None:
        self.objects: dict[str, RegistryObject] = {}
        for contract in contracts:
            for item in contract.files:
                path = quote(item.source_path.as_posix(), safe="/")
                url = f"{REGISTRY_BASE}/{contract.commit}/{path}"
                source = RegistryObject(url, item.pin)
                previous = self.objects.setdefault(item.pin.key, source)
                if previous.pin != item.pin:
                    raise RawDataError("Conflicting public registry object pins.")
        self.opener = build_opener(NoRedirect())

    @contextmanager
    def open_reader(self, key: str) -> Iterator[tuple[int, BinaryIO]]:
        """Open an immutable object; retry only transient connection failures.

        The shared resolver validates the entire stream before publication.
        """
        source = self.objects.get(key)
        if source is None:
            raise RawDataError("Unselected public registry object.")
        request = Request(
            source.url,
            headers={"User-Agent": "Medium-Blog reproducibility", "Accept-Encoding": "identity"},
        )
        for attempt in range(4):
            try:
                response = self.opener.open(request, timeout=300)
            except HTTPError as exc:
                transient = exc.code == 429 or 500 <= exc.code < 600
                exc.close()
                if not transient or attempt == 3:
                    raise RawDataError("Pinned public registry object is unavailable.") from None
            except (URLError, TimeoutError, ConnectionError):
                if attempt == 3:
                    raise RawDataError("Public registry connection failed.") from None
            else:
                break
            time.sleep(2**attempt)
        else:
            raise RawDataError("Public registry connection failed.")
        with response:
            if response.geturl() != source.url or response.status != 200:
                raise RawDataError("Unexpected public registry response.")
            if response.headers.get("Content-Encoding", "identity") != "identity":
                raise RawDataError("Unexpected public registry transfer encoding.")
            length = response.headers.get("Content-Length")
            size = source.pin.size_bytes if length is None else int(length)
            yield size, cast(BinaryIO, response)


class PublicRegistryResolver(RawResolver):
    """Preserve accurate public-registry transport evidence."""

    def resolve(self, pin: RawPin) -> ResolvedRaw:
        result = super().resolve(pin)
        return replace(result, transport="registry") if result.transport == "r2" else result


def resolve_project(
    root: Path,
    project: str,
    *,
    backend: str,
    cache_root: Path,
) -> dict[str, object]:
    """Resolve all inputs or fail closed; never switch transport after failure."""
    contracts = project_contracts(root, project)
    if backend == "registry":
        resolver: RawResolver = PublicRegistryResolver(
            cache_root, mirror_factory=lambda: PublicRegistryMirror(contracts)
        )
    elif backend == "r2":

        @cache
        def open_mirror() -> RawMirror:
            # Offline and public modes do not import optional cloud clients.
            from data_platform_lab.research.raw_cli import open_registry_mirror

            return open_registry_mirror(None, None, os.environ)

        resolver = RawResolver(cache_root, mirror_factory=open_mirror)
    elif backend == "offline":
        resolver = RawResolver(cache_root)
    else:
        raise RawDataError("Unsupported research data backend.")
    report = resolve_raw_contracts(resolver, contracts, root)
    report["backend"] = backend
    report["project"] = project
    report["registry_downloads"] = (
        cast(int, report["unique_destinations"])
        - cast(int, report["workspace_reused"])
        - cast(int, report["cache_hits"])
        - cast(int, report["r2_downloads"])
    )
    return report


def main(argv: list[str] | None = None) -> int:
    """Resolve one project's inputs, emitting provenance and safe errors."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("project", choices=sorted(PROJECTS))
    parser.add_argument("--backend", choices=("offline", "r2", "registry"), default="offline")
    parser.add_argument("--cache-root", type=Path, default=Path.home() / ".cache/dpl/raw")
    args = parser.parse_args(argv)
    try:
        report = resolve_project(
            ROOT,
            args.project,
            backend=args.backend,
            cache_root=args.cache_root,
        )
    except Exception:
        parser.exit(
            1,
            "Research data resolution failed. Check pinned contracts, local files, "
            "cache and the explicitly selected backend. No fallback was attempted.\n",
        )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
