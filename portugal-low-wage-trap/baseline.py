"""Produce an auditable descriptive baseline from existing verified registry files."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SOURCES = HERE.parent / "data_sources"
WDI = "world-bank-wdi-gdp-resilience-2026-11-26"
EU = "eurostat-eu-convergence-education"
SECTOR = "eurostat-services-relative-prices"
COUNTRIES = {"PT": "PRT", "PL": "POL", "ES": "ESP", "DE": "DEU", "CZ": "CZE"}
WORLD = (*COUNTRIES.values(), "JPN", "USA")
YEARS = range(1995, 2026)
INDUSTRIES = ("TOTAL", "C", "F", "G", "I", "J", "M", "N")
REAL = "NY.GDP.MKTP.KD"
PPP = "NY.GDP.MKTP.PP.CD"
POP = "SP.POP.TOTL"
Number = float | None
Row = dict[str, Any]


def read_pinned(dataset: str, name: str) -> Any:
    """Verify the exact source bytes again before using a local input."""
    contract = json.loads((SOURCES / f"{dataset}.json").read_text(encoding="utf-8"))
    item, = (entry for entry in contract["files"] if entry["path"] == f"raw/{name}")
    raw = (HERE / "data" / dataset / item["path"]).read_bytes()
    if len(raw) != item["bytes"] or hashlib.sha256(raw).hexdigest() != item["sha256"]:
        raise ValueError(f"Unverified input: {dataset}/{name}")
    return json.loads(raw)


def number(value: Any) -> Number:
    """Retain missing observations; reject nonnumeric and nonfinite cells."""
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Invalid observation: {value!r}")
    return float(value)


def divide(a: Number, b: Number) -> Number:
    """Compute a ratio only with a strictly positive denominator."""
    if a is None or b is None or b <= 0:
        return None
    return a / b


def scale(value: Number, multiplier: float) -> Number:
    """Scale an observed value, preserving missingness."""
    return None if value is None else value * multiplier


def cell(cube: dict[str, Any], **coordinates: str) -> tuple[Number, str]:
    """Select one JSON-stat cell by semantic dimensions, not position guesses."""
    dims = cube["id"]
    if set(coordinates) != set(dims) or len(dims) != len(cube["size"]):
        raise ValueError("JSON-stat dimension mismatch")
    index = 0
    for dimension, size in zip(dims, cube["size"], strict=True):
        mapping = cube["dimension"][dimension]["category"]["index"]
        if isinstance(mapping, list):
            mapping = {key: i for i, key in enumerate(mapping)}
        if coordinates[dimension] not in mapping:
            raise ValueError(f"Missing dimension code: {dimension}={coordinates[dimension]}")
        index = index * size + mapping[coordinates[dimension]]

    def lookup(values: Any) -> Any:
        if isinstance(values, dict):
            return values.get(str(index))
        if isinstance(values, list):
            return values[index] if index < len(values) else None
        return None

    value = number(lookup(cube["value"]))
    status = lookup(cube.get("status", {}))
    return value, "" if status is None else str(status)


def wdi_rows() -> list[Row]:
    """Separate real growth from same-year current-PPP comparisons."""
    values: dict[tuple[str, str, int], Number] = {}
    for indicator in (REAL, PPP, POP):
        for page in (1, 2):
            header, rows = read_pinned(WDI, f"{indicator}.page-{page}.json")
            if int(header["page"]) != page or int(header["pages"]) != 2:
                raise ValueError("Unexpected WDI page count")
            if header["lastupdated"] != "2026-11-11":
                raise ValueError("Unexpected WDI source vintage")
            for row in rows:
                key = (indicator, row["countryiso3code"], int(row["date"]))
                if row["indicator"]["id"] != indicator or key in values:
                    raise ValueError(f"Unexpected or duplicate WDI row: {key}")
                values[key] = number(row["value"])

    def per_head(indicator: str, country: str, year: int) -> Number:
        return divide(values[(indicator, country, year)], values[(POP, country, year)])

    return [
        {
            "country": country,
            "year": year,
            "real_gdp_per_capita_2015_usd": per_head(REAL, country, year),
            "real_gdp_per_capita_1995_100": scale(
                divide(per_head(REAL, country, year), per_head(REAL, country, 1995)), 100
            ),
            "current_ppp_gdp_per_capita": per_head(PPP, country, year),
        }
        for country in WORLD
        for year in YEARS
    ]


def eu_rows() -> list[Row]:
    """Extract fixed-membership EU-relative income and productivity."""
    gdp = read_pinned(EU, "nama_10_pc.json")
    productivity = read_pinned(EU, "nama_10_lp_ulc.json")
    result: list[Row] = []
    for geo in (*COUNTRIES, "EU27_2020"):
        for year in YEARS:
            row: Row = {"geo": geo, "year": year}
            for label, cube, unit, item in (
                ("gdp_pps_eu100", gdp, "PC_EU27_2020_HAB_MPPS_CP", "B1GQ"),
                ("aic_pps_eu100", gdp, "PC_EU27_2020_HAB_MPPS_CP", "P41"),
                ("productivity_hour_eu100", productivity, "PC_EU27_2020_MPPS_CP", "NLPR_HW"),
                ("productivity_worker_eu100", productivity, "PC_EU27_2020_MPPS_CP", "NLPR_PER"),
            ):
                row[label], row[f"{label}_status"] = cell(
                    cube, freq="A", unit=unit, na_item=item, geo=geo, time=str(year)
                )
            result.append(row)
    return result


def sector_rows() -> list[Row]:
    """Measure industry compensation, real output per hour and employee share."""
    gva = read_pinned(SECTOR, "nama_10_a64.json")
    hours = read_pinned(SECTOR, "nama_10_a64_e.json")
    hicp = read_pinned(SECTOR, "prc_hicp_aind.json")
    result: list[Row] = []
    for geo in (*COUNTRIES, "EU27_2020"):
        for year in YEARS:
            basic = {"freq": "A", "geo": geo, "time": str(year)}
            # HICP may start later than national accounts; absent years stay missing.
            index = hicp["dimension"]["time"]["category"]["index"]
            inflation, price_flag = (
                cell(hicp, **basic, unit="INX_A_AVG", coicop="CP00")
                if str(year) in index
                else (None, "")
            )
            for industry in INDUSTRIES:
                coords = {**basic, "nace_r2": industry}
                compensation, cflag = cell(gva, **coords, unit="CP_MEUR", na_item="D1")
                nominal, nflag = cell(gva, **coords, unit="CP_MEUR", na_item="B1G")
                real, rflag = cell(gva, **coords, unit="CLV20_MEUR", na_item="B1G")
                workers, wflag = cell(hours, **coords, unit="THS_HW", na_item="EMP_DC")
                employees, eflag = cell(hours, **coords, unit="THS_HW", na_item="SAL_DC")
                # Million euros divided by thousand hours gives thousand euros/hour.
                hourly = scale(divide(compensation, employees), 1000)
                result.append(
                    {
                        "geo": geo,
                        "year": year,
                        "nace": industry,
                        "nominal_compensation_eur_employee_hour": hourly,
                        "real_compensation_2015_eur_employee_hour": scale(
                            divide(hourly, inflation), 100
                        ),
                        "real_gva_2020_eur_all_worker_hour": scale(divide(real, workers), 1000),
                        "unadjusted_employee_share_pct": scale(divide(compensation, nominal), 100),
                        "all_worker_hours_thousands": workers,
                        "employee_hours_thousands": employees,
                        "source_flags": "|".join(
                            (cflag, nflag, rflag, wflag, eflag, price_flag)
                        ),
                    }
                )
    return result


def write_csv(path: Path, rows: list[Row]) -> None:
    """Write deterministic CSV; missing values are empty cells, never zeros."""
    if not rows:
        raise ValueError("Cannot write an empty panel")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Produce pilot tables; no causal conclusions are calculated here."""
    tables = {"world": wdi_rows(), "eu": eu_rows(), "sectors": sector_rows()}
    for name, rows in tables.items():
        write_csv(HERE / "pilot_results" / f"{name}.csv", rows)
        print(f"{name}: {len(rows)} rows; absent cells retained")


if __name__ == "__main__":
    main()
