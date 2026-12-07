"""Education, occupations and migration: descriptive evidence, not brain-drain identification."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import baseline
import innovation

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "pilot_results"
EDU = "eurostat-eu-convergence-education"
ADJUSTMENT = "eurostat-debt-adjustment-incidence-2026-12-01"
GEO = {"PT": "PRT", "PL": "POL", "CZ": "CZE", "ES": "ESP", "DE": "DEU", "EU27_2020": None}
YEARS = tuple(range(2000, 2025))
TOP = ("OC1", "OC2", "OC3")
Number = float | None
Cell = tuple[Number, str]
Row = dict[str, Any]


def sum_cells(cells: list[Cell]) -> Cell:
    """Sum disjoint counts only when every component is observed; retain flags."""
    flags = "|".join(sorted({flag for _, status in cells for flag in status.split("|") if flag}))
    if not cells or any(value is None for value, _ in cells):
        return None, flags
    return math.fsum(value for value, _ in cells if value is not None), flags


def ratio(a: Cell, b: Cell, factor: float = 100.0) -> Cell:
    """Return a scaled ratio and the union of input flags."""
    flags = "|".join(sorted(set((a[1] + "|" + b[1]).split("|")) - {""}))
    return innovation.ratio(a[0], b[0], factor), flags


def difference(a: Cell, b: Cell) -> Cell:
    """Difference in percentage points; do not treat absent cells as zero."""
    flags = "|".join(sorted(set((a[1] + "|" + b[1]).split("|")) - {""}))
    return (None if a[0] is None or b[0] is None else a[0] - b[0]), flags


def put(row: Row, name: str, cell: Cell) -> None:
    """Keep statistical flags adjacent to each observation or derived metric."""
    row[name], row[name + "_status"] = cell


def panel() -> list[Row]:
    """Reuse the two Eurostat contracts and original WDI population snapshot."""
    edu = baseline.read_pinned(EDU, "edat_lfse_03.json")
    occ = baseline.read_pinned(EDU, "lfsa_egised.json")
    unemp = baseline.read_pinned(ADJUSTMENT, "lfsa_urgaed.json")
    migr = baseline.read_pinned(ADJUSTMENT, "migr_emi1ctz.json")
    for cube, stamp in ((edu, "2026-10-30T23:00:00+0100"),
                        (occ, "2026-10-30T11:00:00+0100"),
                        (unemp, "2026-10-30T23:00:00+0100"),
                        (migr, "2026-11-28T23:00:00+0100")):
        if cube["updated"] != stamp:
            raise ValueError("Unexpected Eurostat release")
    pop = innovation.population()
    rows: list[Row] = []
    for geo, iso in GEO.items():
        for year in YEARS:
            basic = {"freq": "A", "sex": "T", "geo": geo, "time": str(year)}
            row: Row = {"geo": geo, "year": year}
            for age in ("Y25-64", "Y25-34", "Y55-64"):
                for level, label in (("ED5-8", "tertiary"), ("ED0-2", "low")):
                    put(row, f"{label}_{age}", baseline.cell(
                        edu, **basic, age=age, isced11=level, unit="PC"))
            for level, label in (("ED5-8", "tertiary"), ("ED0-2", "low"), ("TOTAL", "all")):
                put(row, f"unemployment_{label}", baseline.cell(
                    unemp, **basic, age="Y25-64", isced11=level, unit="PC"))
            put(row, "unemployment_tertiary_minus_low_pp", difference(
                (row["unemployment_tertiary"], row["unemployment_tertiary_status"]),
                (row["unemployment_low"], row["unemployment_low_status"])))
            # ISCO-08 occupational comparisons start in 2011. Avoid pre-2011
            # classification conversions even if the historical cube has values.
            def occupation(group: str, level: str) -> Cell:
                if year < 2011:
                    return None, ""
                return baseline.cell(occ, **basic, age="Y20-64", isco08=group,
                                     isced11=level, unit="THS_PER")

            total = occupation("TOTAL", "TOTAL")
            tertiary = occupation("TOTAL", "ED5-8")
            top_tertiary = sum_cells([occupation(g, "ED5-8") for g in TOP])
            top_all = sum_cells([occupation(g, "TOTAL") for g in TOP])
            put(row, "employed_tertiary_thousands", tertiary)
            put(row, "employed_tertiary_share", ratio(tertiary, total))
            put(row, "isco1_3_share_all_employed", ratio(top_all, total))
            put(row, "isco1_3_share_tertiary_employed", ratio(top_tertiary, tertiary))
            # The complement is an occupational composition measure, not a
            # validated overqualification indicator or a measure of job quality.
            share = row["isco1_3_share_tertiary_employed"]
            put(row, "outside_isco1_3_share_tertiary_employed",
                (None if share is None else 100. - share,
                 row["isco1_3_share_tertiary_employed_status"]))
            for citizen, label in (("NAT", "national"), ("TOTAL", "all")):
                def emigration(age: str) -> Cell:
                    return baseline.cell(migr, **basic, age=age, citizen=citizen,
                                         agedef="COMPLET", unit="NR")
                count = emigration("TOTAL")
                young = sum_cells([emigration(g) for g in ("Y20-24", "Y25-29", "Y30-34")])
                put(row, f"emigration_{label}_count", count)
                put(row, f"emigration_{label}_age20_34_count", young)
                denominator = (pop[iso, year], "") if iso is not None else (None, "")
                put(row, f"emigration_{label}_per_1000_residents", ratio(count, denominator, 1000))
                # This denominator is total residents, NOT residents of the
                # same citizenship or age group. No age-specific rate claimed.
                put(row, f"emigration_{label}_age20_34_per_1000_residents",
                    ratio(young, denominator, 1000))
            rows.append(row)
    if len(rows) != len(GEO) * len(YEARS):
        raise ValueError("Incomplete country-year grid")
    return rows


def fmt(value: Number) -> str:
    """Use a stable reporting precision and visible missingness."""
    return "NA" if value is None else f"{value:.2f}"


def report(rows: list[Row]) -> str:
    """Report all comparators at fixed benchmark years, with flags."""
    lookup = {(r["geo"], r["year"]): r for r in rows}
    lines = ["HUMAN CAPITAL, OCCUPATIONS AND EMIGRATION — DESCRIPTIVE EVIDENCE",
             "Eurostat LFS and migration; WDI population (2026-11-11).",
             "NA = missing; a pipe-separated suffix in brackets retains source flags.",
             "", "1. Education attainment (% resident age group) and unemployment (% labour force, age 25–64)"]
    groups = [
        ("", ("tertiary_Y25-64", "tertiary_Y25-34", "tertiary_Y55-64", "low_Y25-64",
              "unemployment_tertiary", "unemployment_low", "unemployment_tertiary_minus_low_pp"),
         (2000, 2007, 2011, 2013, 2019, 2024)),
        ("2. Employment ages 20–64: tertiary attainment and ISCO 1–3 occupation shares (%)",
         ("employed_tertiary_share", "isco1_3_share_all_employed",
          "isco1_3_share_tertiary_employed", "outside_isco1_3_share_tertiary_employed"),
         (2011, 2013, 2019, 2024)),
        ("3. Emigration counts and rates per 1,000 total residents",
         ("emigration_national_count", "emigration_all_count",
          "emigration_national_per_1000_residents", "emigration_all_per_1000_residents",
          "emigration_national_age20_34_count", "emigration_national_age20_34_per_1000_residents"),
         (2007, 2011, 2013, 2019, 2024)),
    ]
    for title, columns, years in groups:
        if title:
            lines += ["", title]
        lines.append("geo year " + " ".join(columns))
        for geo in GEO:
            for year in years:
                row = lookup[geo, year]
                values = []
                for key in columns:
                    flag = row[key + "_status"]
                    values.append(fmt(row[key]) + (f"[{flag}]" if flag else ""))
                lines.append(f"{geo} {year} " + " ".join(values))
    lines += ["", "4. Coverage (non-null / 25 years by geography)",
              "geo tertiary_25_64 occupation_tertiary national_emigration national_emigration_20_34"]
    for geo in GEO:
        cells = [r for r in rows if r["geo"] == geo]
        counts = [sum(r[key] is not None for r in cells) for key in (
            "tertiary_Y25-64", "isco1_3_share_tertiary_employed",
            "emigration_national_count", "emigration_national_age20_34_count")]
        lines.append(geo + " " + " ".join(str(n) for n in counts))
    lines += ["", "Education and employment surveys have statistical breaks.",
              "The occupational complement is not a measure of overqualification.",
              "Emigration identifies citizenship and age, not education, skills or destination.",
              "A missing age component invalidates the combined age 20–34 count.",
              "No age-specific emigration propensity, causal effect, or skilled-worker loss estimated.",
              "Sources: Eurostat edat_lfse_03, lfsa_egised, lfsa_urgaed, migr_emi1ctz;",
              "World Bank WDI population."]
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = panel()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "human_capital_panel.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = report(rows)
    (RESULTS / "human_capital_report.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
