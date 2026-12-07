"""Capital deepening and growth accounting from one immutable AMECO release.

Keep all monetary inputs in the national currency of each series. Never compare
national-currency level values between countries or sum chain-linked assets.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path
from typing import Final

HERE = Path(__file__).resolve().parent
DATASET = "ec-ameco-autumn-2026-2026-11-27"
CONTRACT = HERE.parent / "data_sources" / f"{DATASET}-canonical.json"
ARCHIVE = HERE / "data" / DATASET / "raw" / "ameco0.zip"
RESULTS = HERE / "pilot_results"
COUNTRIES = ("PRT", "POL", "CZE", "ESP", "DEU", "JPN", "USA")
YEARS = tuple(range(1995, 2025))
PERIODS = ((1995, 2007), (2007, 2013), (2013, 2019), (2019, 2024), (2000, 2024))
# Exact AMECO keys: no prefix or suffix matching, no splicing different units.
CODES: Final = {
    "gdp_real": "1.1.0.0.OVGD",
    "gdp_nominal": "1.0.0.0.UVGD",
    "investment_real": "1.1.0.0.OIGT",
    "investment_nominal": "1.0.0.0.UIGT",
    "investment_private_nominal": "1.0.0.0.UIGP",
    "investment_government_nominal": "1.0.0.0.UIGG",
    "machinery_real": "1.1.0.0.OIGMA",
    "capital_real": "1.0.0.0.OKND",
    "capital_consumption_real": "1.1.0.0.OKCT",
    "population": "1.0.0.0.NPTD",
    "working_age": "1.0.0.0.NPAN",
    "employment": "1.0.0.0.NETD",
    "hours": "1.0.0.0.NLHT",
    "pay_real_index": "3.1.0.0.RWCDC",
    "wage_share_pct": "1.0.0.0.ALCD0",
}
Number = float | None
Key = tuple[str, str, int]
Values = dict[Key, Number]
Row = dict[str, str | int | Number]


def verified_archive() -> bytes:
    """Verify the original bytes against the existing canonical contract."""
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    item, = (f for f in contract["files"] if f["path"] == "raw/ameco0.zip")
    raw = ARCHIVE.read_bytes()
    if len(raw) != item["bytes"] or hashlib.sha256(raw).hexdigest() != item["sha256"]:
        raise ValueError("AMECO archive does not match the canonical pin")
    return raw


def parse_number(raw: str) -> Number:
    """Treat AMECO NA/empty as missing; reject unexpected nonfinite numbers."""
    if raw.strip() in ("", "NA"):
        return None
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite AMECO value: {raw!r}")
    return value


def decode_member(
    content: str, values: Values, metadata: dict[tuple[str, str], list[str]]
) -> None:
    """Decode by header year and exact code; preserve blanks and reject duplicates."""
    reader = csv.reader(io.StringIO(content), delimiter=";")
    header = next(reader)
    year_columns = [(i, int(label.strip())) for i, label in enumerate(header)
                    if i >= 5 and label.strip().isdigit()]
    years = [year for _, year in year_columns]
    if not years or len(years) != len(set(years)):
        raise ValueError("AMECO year columns absent or duplicated")
    if not set(YEARS).issubset(years):
        raise ValueError("AMECO member lacks requested year columns")
    reverse = {code: name for name, code in CODES.items()}
    for record in reader:
        if not record:
            continue
        country, _, code = record[0].strip().partition(".")
        if country not in COUNTRIES or code not in reverse:
            continue
        variable = reverse[code]
        series_key = (country, variable)
        if series_key in metadata:
            raise ValueError(f"Duplicate AMECO series: {series_key}")
        if len(record) <= max(i for i, y in year_columns if y in YEARS):
            raise ValueError(f"Truncated AMECO row: {record[0]}")
        metadata[series_key] = record[:5]
        for index, year in year_columns:
            if year in YEARS:
                values[(country, variable, year)] = parse_number(record[index])


def load(raw: bytes) -> tuple[Values, dict[tuple[str, str], list[str]]]:
    """Decode the eighteen files without writing or acquiring external data."""
    values: Values = {}
    metadata: dict[tuple[str, str], list[str]] = {}
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = sorted(name for name in archive.namelist()
                         if name.upper().endswith(".TXT"))
        if len(members) != 18:
            raise ValueError("Unexpected AMECO archive member count")
        for member in members:
            decode_member(archive.read(member).decode("latin-1"), values, metadata)
    # A missing entire core series in Portugal/Poland must not pass as evidence.
    for country in ("PRT", "POL"):
        for var in ("gdp_real", "gdp_nominal", "investment_real", "investment_nominal",
                    "capital_real", "employment", "population"):
            for year in (2000, 2024):
                value = values.get((country, var, year))
                if value is None or value <= 0:
                    raise ValueError(f"Missing positive core observation: {country}/{var}/{year}")
    return values, metadata


def ratio(a: Number, b: Number) -> Number:
    """Divide observed values by a strictly positive denominator."""
    if a is None or b is None or b <= 0:
        return None
    return a / b


def scale(a: Number, factor: float) -> Number:
    """Retain missing observations."""
    return None if a is None else a * factor


def log_change(a: Number, b: Number) -> Number:
    """Return log percentage points, not ordinary percentage growth."""
    r = ratio(b, a)
    return None if r is None or r <= 0 else 100 * math.log(r)


def panel(values: Values) -> list[Row]:
    """Build annual growth-accounting ingredients with explicit unit scaling."""
    rows: list[Row] = []
    for country in COUNTRIES:
        for year in YEARS:
            x = {name: values.get((country, name, year)) for name in CODES}
            # Billions of currency / millions of hours -> thousands currency/hour.
            # Population and employment are thousands, hours are millions.
            y, h, e, w, n = (x[k] for k in (
                "gdp_real", "hours", "employment", "working_age", "population"))
            rows.append({
                "country": country, "year": year, **x,
                "gdp_per_capita_real": scale(ratio(y, n), 1_000_000),
                "gdp_per_hour_real": scale(ratio(y, h), 1000),
                "hours_per_worker": scale(ratio(h, e), 1000),
                "domestic_jobs_per_working_age_resident": ratio(e, w),
                "working_age_population_share": ratio(w, n),
                "capital_per_hour_real": scale(ratio(x["capital_real"], h), 1000),
                "capital_per_worker_real": scale(ratio(x["capital_real"], e), 1_000_000),
                "real_investment_per_hour": scale(ratio(x["investment_real"], h), 1000),
                "real_machinery_per_hour": scale(ratio(x["machinery_real"], h), 1000),
                "investment_gdp_pct": scale(ratio(x["investment_nominal"], x["gdp_nominal"]), 100),
                "private_investment_gdp_pct": scale(
                    ratio(x["investment_private_nominal"], x["gdp_nominal"]), 100),
                "government_investment_gdp_pct": scale(
                    ratio(x["investment_government_nominal"], x["gdp_nominal"]), 100),
            })
    return rows


def numeric(row: Row, name: str) -> Number:
    """Reject accidental use of text columns in numeric calculations."""
    value = row[name]
    if value is None:
        return None
    if not isinstance(value, (int, float)):
        raise TypeError(f"Not numeric: {name}")
    return float(value)


def changes(rows: list[Row]) -> list[Row]:
    """Decompose growth and report capital deepening at fixed capital elasticities.

    Y/N = (Y/H)(H/E)(E/W)(W/N); the identity is exact in log changes.
    The second decomposition assumes a Cobb-Douglas form solely as sensitivity:
    Δln(Y/H) = α Δln(K/H) + residual. It is not estimated TFP or causal attribution.
    """
    lookup = {(row["country"], row["year"]): row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate country-year")
    out: list[Row] = []
    for country in COUNTRIES:
        for start, end in PERIODS:
            a, b = lookup[(country, start)], lookup[(country, end)]
            keys = ("gdp_per_capita_real", "gdp_per_hour_real", "hours_per_worker",
                    "domestic_jobs_per_working_age_resident", "working_age_population_share",
                    "capital_per_hour_real", "capital_per_worker_real",
                    "real_investment_per_hour", "real_machinery_per_hour", "pay_real_index")
            g = {key + "_log_change": log_change(numeric(a, key), numeric(b, key)) for key in keys}
            components = [g[key + "_log_change"] for key in keys[1:5]]
            total = g["gdp_per_capita_real_log_change"]
            if total is not None and all(c is not None for c in components):
                residual = total - math.fsum(c for c in components if c is not None)
                if abs(residual) > 1e-8:
                    raise ValueError(f"Growth identity failed: {country}/{start}/{end}")
            else:
                residual = None
            row: Row = {"country": country, "start": start, "end": end, **g,
                        "identity_residual_log_points": residual}
            k = g["capital_per_hour_real_log_change"]
            y = g["gdp_per_hour_real_log_change"]
            for alpha in (0.25, 0.35, 0.45):
                label = str(int(round(alpha * 100)))
                contribution = scale(k, alpha)
                row[f"capital_contribution_alpha_{label}"] = contribution
                row[f"unexplained_residual_alpha_{label}"] = (
                    None if y is None or contribution is None else y - contribution)
            out.append(row)
    return out


def write_csv(name: str, rows: list[Row]) -> None:
    """Write deterministic CSV outputs with empty cells for missing values."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value: str | int | Number) -> str:
    """Round reported values to one decimal, not missing values to zero."""
    return "NA" if value is None else f"{value:.1f}" if isinstance(value, float) else str(value)


def report(rows: list[Row], growth: list[Row]) -> str:
    """Print headline capital measures and coverage without overinterpreting gaps."""
    out = ["AMECO CAPITAL AND GROWTH ACCOUNTING — AUTUMN 2026 REISSUE",
           "Actual/estimated years 1995–2024; all 2025+ excluded. No cross-country currency levels.",
           "", "Investment (% nominal GDP), 2000, 2007, 2013, 2019, 2024",
           "country 2000 2007 2013 2019 2024"]
    lookup = {(row["country"], row["year"]): row for row in rows}
    for c in COUNTRIES:
        out.append(" ".join([c, *(fmt(lookup[c, y]["investment_gdp_pct"])
                                  for y in (2000, 2007, 2013, 2019, 2024))]))
    out += ["", "2000–2024: log-point changes and capital-accounting sensitivity",
            "country GDP_pc GDP_hour hours_worker jobs_working_age working_age_share K_hour K_worker I_hour machinery_hour real_pay K_contribution_a35 residual_a35"]
    keys = ("gdp_per_capita_real_log_change", "gdp_per_hour_real_log_change",
            "hours_per_worker_log_change", "domestic_jobs_per_working_age_resident_log_change",
            "working_age_population_share_log_change", "capital_per_hour_real_log_change",
            "capital_per_worker_real_log_change", "real_investment_per_hour_log_change",
            "real_machinery_per_hour_log_change", "pay_real_index_log_change",
            "capital_contribution_alpha_35", "unexplained_residual_alpha_35")
    for row in growth:
        if row["start"] == 2000 and row["end"] == 2024:
            out.append(" ".join([str(row["country"]), *(fmt(row[k]) for k in keys)]))
    out += ["", "Coverage: observed annual cells per country (out of 30)",
            "country " + " ".join(CODES)]
    for c in COUNTRIES:
        subset = [row for row in rows if row["country"] == c]
        out.append(" ".join([c, *(str(sum(r[k] is not None for r in subset)) for k in CODES)]))
    out += ["", "Domestic employment / resident working-age population is not a survey employment rate.",
            "Net capital stock is not capital services. Machinery includes non-automation assets.",
            "Fixed elasticities 0.25, 0.35, 0.45 are scenarios, not identified causal effects.",
            "The residual includes labour quality, utilisation, allocation, measurement and model error.",
            "Source: European Commission, DG ECFIN, AMECO; immutable registry snapshot."]
    return "\n".join(out) + "\n"


def main() -> None:
    """Write the full panel, period decompositions, series metadata and report."""
    values, metadata = load(verified_archive())
    rows = panel(values)
    growth = changes(rows)
    write_csv("capital_panel.csv", rows)
    write_csv("capital_growth_accounting.csv", growth)
    (RESULTS / "capital_source_metadata.json").write_text(
        json.dumps({f"{c}/{v}": m for (c, v), m in sorted(metadata.items())},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (RESULTS / "capital_report.txt").write_text(report(rows, growth), encoding="utf-8")
    print(report(rows, growth), end="")


if __name__ == "__main__":
    main()
