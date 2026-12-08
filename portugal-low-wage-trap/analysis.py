"""Summarise the verified baseline panels; descriptive estimates only."""

from __future__ import annotations

import csv
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "pilot_results"
EU = ("PT", "PL", "CZ", "ES", "DE", "EU27_2020")
WORLD = ("PRT", "POL", "CZE", "ESP", "DEU", "JPN", "USA")
INDUSTRIES = ("TOTAL", "C", "F", "G", "I", "J", "M", "N")
BENCHMARKS = (1995, 2000, 2007, 2013, 2019, 2024, 2025)
PAY = "real_compensation_2015_eur_employee_hour"
PROD = "real_gva_2020_eur_all_worker_hour"
NOM = "nominal_compensation_eur_employee_hour"
SHARE = "unadjusted_employee_share_pct"
GDP = "gdp_pps_eu100"
HOUR = "productivity_hour_eu100"
AIC = "aic_pps_eu100"
REAL = "real_gdp_per_capita_1995_100"
PPP = "current_ppp_gdp_per_capita"
Row = dict[str, str]
Panel = dict[tuple[str, ...], Row]


def load_panel(name: str, dimensions: tuple[str, ...], directory: Path = DATA) -> Panel:
    """Index a baseline CSV by its natural key and reject duplicate rows."""
    result: Panel = {}
    with (directory / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[dimension] for dimension in dimensions)
            if key in result or not all(key):
                raise ValueError(f"Invalid or duplicate key in {name}: {key}")
            result[key] = row
    if not result:
        raise ValueError(f"Empty panel: {name}")
    return result


def value(row: Row, column: str) -> float | None:
    """Preserve missing values and reject nonfinite observations."""
    raw = row[column]
    if raw == "":
        return None
    result = float(raw)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite {column}: {raw}")
    return result


def ratio(a: float | None, b: float | None) -> float | None:
    """Return a ratio only for a strictly positive denominator."""
    return None if a is None or b is None or b <= 0 else a / b


def growth(a: float | None, b: float | None) -> float | None:
    """Percentage change from a to b; no imputation."""
    r = ratio(b, a)
    return None if r is None else 100 * (r - 1)


def percent(a: float | None, b: float | None) -> float | None:
    """Express a ratio as a percentage."""
    r = ratio(a, b)
    return None if r is None else 100 * r


def fmt(x: float | None) -> str:
    """Deterministic one-decimal reporting, with explicit missingness."""
    return "NA" if x is None else f"{x:.1f}"


def series(
    panel: Panel, entity: str, column: str, years: tuple[int, ...],
    industry: str | None = None,
) -> list[float | None]:
    """Select observations without interpolating or dropping missing cells."""
    return [
        value(panel[(entity, str(y)) if industry is None else (entity, str(y), industry)], column)
        for y in years
    ]


def report(world: Panel, eu: Panel, sectors: Panel) -> str:
    """Report convergence, real growth, and matched-industry comparisons."""
    lines = [
        "PORTUGAL LOW-WAGE TRAP — DESCRIPTIVE EVIDENCE",
        "Source: Eurostat; World Bank WDI. Pinned registry vintages from baseline.",
        "2025 EU observations may be provisional; 2024 is the primary wage endpoint.",
        "", "1. EU-relative GDP per capita (PPS; EU27=100)",
        "geo " + " ".join(map(str, BENCHMARKS)),
    ]
    for geo in EU:
        lines.append(" ".join([geo, *map(fmt, series(eu, geo, GDP, BENCHMARKS))]))
    for title, column in [
        ("2. EU-relative GDP per hour (PPS; EU27=100)", HOUR),
        ("3. EU-relative actual individual consumption (PPS; EU27=100)", AIC),
    ]:
        lines.extend(["", title, "geo " + " ".join(map(str, BENCHMARKS))])
        for geo in EU:
            lines.append(" ".join([geo, *map(fmt, series(eu, geo, column, BENCHMARKS))]))
    lines.extend([
        "", "4. Real GDP per capita (1995=100) and same-year current PPP relative to US (%)",
        "country real_2024 real_2025 ppp_US_1995 ppp_US_2024 ppp_US_2025",
    ])
    for c in WORLD:
        real = series(world, c, REAL, (2024, 2025))
        relative = [
            percent(value(world[(c, str(y))], PPP), value(world[("USA", str(y))], PPP))
            for y in (1995, 2024, 2025)
        ]
        lines.append(" ".join([c, *map(fmt, [*real, *relative])]))
    lines.extend([
        "", "5. Total economy, 2000–2024 (pay and productivity changes in %; compensation level in EUR/hour)",
        "geo real_pay_growth real_gva_hour_growth nominal_pay_2024 employee_share_2000 employee_share_2024",
    ])
    for geo in EU:
        a, b = (sectors[(geo, str(y), "TOTAL")] for y in (2000, 2024))
        metrics = [
            growth(value(a, PAY), value(b, PAY)),
            growth(value(a, PROD), value(b, PROD)),
            value(b, NOM), value(a, SHARE), value(b, SHARE),
        ]
        lines.append(" ".join([geo, *map(fmt, metrics)]))
    lines.extend([
        "", "6. Matched industries, 2000–2024 (changes in %; nominal pay ratio to Germany in 2024)",
        "industry PT_real_pay PT_real_prod PL_real_pay PL_real_prod PT_pay_DE_pct PL_pay_DE_pct",
    ])
    for industry in INDUSTRIES:
        metrics = []
        for geo in ("PT", "PL"):
            a, b = (sectors[(geo, str(y), industry)] for y in (2000, 2024))
            metrics.extend([growth(value(a, PAY), value(b, PAY)), growth(value(a, PROD), value(b, PROD))])
        for geo in ("PT", "PL"):
            metrics.append(percent(value(sectors[(geo, "2024", industry)], NOM),
                                   value(sectors[("DE", "2024", industry)], NOM)))
        lines.append(" ".join([industry, *map(fmt, metrics)]))
    lines.extend([
        "", "7. Coverage and flags",
        f"world rows: {len(world)}; EU rows: {len(eu)}; sector rows: {len(sectors)}",
        f"sector rows with missing real compensation: {sum(value(r, PAY) is None for r in sectors.values())}",
        "EU 2025 GDP/hour status by geography (blank=no source flag):",
    ])
    for geo in EU:
        r = eu[(geo, "2025")]
        lines.append(f"{geo}: GDP={r[GDP + '_status'] or 'blank'}; hour={r[HOUR + '_status'] or 'blank'}")
    lines.extend([
        "", "Interpretation: relative PPS changes are not real growth. Compensation includes employer contributions, not take-home wages.",
        "Nominal EUR wage ratios are not PPP-adjusted; industry growth is within-country and not a causal comparison.",
        "Employee share is unadjusted for self-employment. No chain-linked sector levels are summed.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    """Print every reported number, leaving the baseline input untouched."""
    print(report(
        load_panel("world", ("country", "year")),
        load_panel("eu", ("geo", "year")),
        load_panel("sectors", ("geo", "year", "nace")),
    ), end="")


if __name__ == "__main__":
    main()
