"""Exact shift-share accounting of hourly GVA growth, including chain-link residual.

The decomposition is an accounting identity, not a causal model. Sector shares
are shares of reported total hours, not shares of people or actual worker flows.
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import baseline

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "pilot_results"
SECTORS: Final = tuple("ABCDEFGHIJKLMNOPQRST")
GEOS: Final = ("PT", "PL", "CZ", "ES", "DE", "EU27_2020")
YEARS: Final = tuple(range(1995, 2025))
PERIODS: Final = ((1995, 2024), (2000, 2024), (1995, 2007), (2007, 2013),
                  (2013, 2019), (2019, 2024))
NAMES: Final = dict(zip(SECTORS, (
    "Agriculture", "Mining", "Manufacturing", "Electricity", "Water and waste",
    "Construction", "Trade", "Transport", "Accommodation and food",
    "Information and communication", "Finance", "Real estate",
    "Professional and scientific", "Administrative support",
    "Public administration", "Education", "Health and social work",
    "Arts and recreation", "Other services", "Households",
), strict=True))


@dataclass(frozen=True)
class Sector:
    """Real GVA in million 2020 EUR, nominal GVA in million EUR, hours in thousands."""
    real: float
    nominal: float
    hours: float
    flags: str = ""

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) for x in (self.real, self.nominal, self.hours)):
            raise ValueError("Nonfinite sector input")
        if self.hours <= 0:
            raise ValueError("Hours must be positive")

    @property
    def productivity(self) -> float:
        """Chain-linked GVA per hour in 2020 euros."""
        return 1000. * self.real / self.hours


Snapshot = dict[str, Sector]
Panel = dict[tuple[str, int], Snapshot]


def load() -> Panel:
    """Read the exact existing Eurostat files, selecting nonoverlapping A–T sections."""
    gva = baseline.read_pinned(baseline.SECTOR, "nama_10_a64.json")
    hours = baseline.read_pinned(baseline.SECTOR, "nama_10_a64_e.json")
    if any(c["updated"] != "2026-11-20T11:00:00+0100" for c in (gva, hours)):
        raise ValueError("Unexpected Eurostat release")
    panel: Panel = {}
    for geo in GEOS:
        for year in YEARS:
            rows: Snapshot = {}
            for nace in ("TOTAL", *SECTORS):
                basic = {"freq": "A", "geo": geo, "time": str(year), "nace_r2": nace}
                v, vf = baseline.cell(gva, **basic, unit="CLV20_MEUR", na_item="B1G")
                n, nf = baseline.cell(gva, **basic, unit="CP_MEUR", na_item="B1G")
                h, hf = baseline.cell(hours, **basic, unit="THS_HW", na_item="EMP_DC")
                if v is None or n is None or h is None:
                    raise ValueError(f"Incomplete sector coverage: {geo}/{year}/{nace}")
                rows[nace] = Sector(v, n, h, "|".join(sorted({vf, nf, hf} - {""})))
            validate_snapshot(rows)
            panel[geo, year] = rows
    return panel


def validate_snapshot(rows: Snapshot) -> None:
    """Check all sectors and diagnostic closure of hours and current-price GVA."""
    if set(rows) != {"TOTAL", *SECTORS}:
        raise ValueError("Expected TOTAL plus 20 disjoint NACE sections")
    total = rows["TOTAL"]
    if total.real <= 0 or total.nominal <= 0:
        raise ValueError("Aggregate GVA must be positive")
    # Small differences from statistical rounding are tolerated, never normalised.
    for attr in ("hours", "nominal"):
        error = math.fsum(getattr(rows[s], attr) for s in SECTORS) / getattr(total, attr) - 1.
        if abs(error) > 0.001:
            raise ValueError(f"Non-additive {attr} coverage: {error:+.6f}")


def residual(rows: Snapshot) -> float:
    """Reported total hourly GVA minus sector-sum hourly GVA, both with total hours."""
    total = rows["TOTAL"]
    return 1000. * (total.real - math.fsum(rows[s].real for s in SECTORS)) / total.hours


def components(a: Snapshot, b: Snapshot) -> tuple[dict[str, tuple[float, float]], float, float]:
    """Symmetric midpoint identity in absolute 2020 EUR per hour.

    For each sector p=GVA_i/h_i and s=h_i/H, delta(sp)=mean(s)*delta(p)
    +mean(p)*delta(s). Total hours H are reported independently. The difference
    between total chain-linked GVA and summed sector volumes remains explicit.
    """
    validate_snapshot(a)
    validate_snapshot(b)
    rows = {}
    for name in SECTORS:
        x, y = a[name], b[name]
        s0, s1 = x.hours / a["TOTAL"].hours, y.hours / b["TOTAL"].hours
        p0, p1 = x.productivity, y.productivity
        rows[name] = ((s0+s1)/2.*(p1-p0), (p0+p1)/2.*(s1-s0))
    correction = residual(b) - residual(a)
    actual = b["TOTAL"].productivity - a["TOTAL"].productivity
    fitted = math.fsum(w+r for w, r in rows.values()) + correction
    if not math.isclose(fitted, actual, rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError("Shift-share identity does not close")
    return rows, correction, actual


def decompose(panel: Panel, geo: str, start: int, end: int, annual: bool) -> tuple[dict[str, tuple[float, float]], float, float]:
    """Direct endpoints or sum annual absolute contributions before normalisation."""
    if start >= end:
        raise ValueError("Expected increasing endpoints")
    intervals = [(t, t+1) for t in range(start, end)] if annual else [(start, end)]
    steps = [components(panel[geo, a], panel[geo, b]) for a, b in intervals]
    contributions = {s: tuple(math.fsum(step[0][s][k] for step in steps)
                              for k in (0, 1)) for s in SECTORS}
    correction = math.fsum(step[1] for step in steps)
    actual = panel[geo, end]["TOTAL"].productivity - panel[geo, start]["TOTAL"].productivity
    if not math.isclose(math.fsum(w+r for w, r in contributions.values()) + correction,
                        actual, rel_tol=1e-10, abs_tol=1e-9):
        raise ValueError("Period identity does not close")
    base = panel[geo, start]["TOTAL"].productivity
    # Return percentage points of total period growth, not shares of growth.
    return ({s: (100*w/base, 100*r/base) for s, (w, r) in contributions.items()},
            100*correction/base, 100*actual/base)


def results(panel: Panel) -> tuple[list[dict], list[dict], list[dict]]:
    """Build period summaries, sector contributions and coverage/closure diagnostics."""
    summary, details, diagnostics = [], [], []
    for geo in GEOS:
        for year in YEARS:
            snap = panel[geo, year]
            total = snap["TOTAL"]
            diagnostics.append({
                "geo": geo, "year": year,
                "hours_closure_pct": 100*math.fsum(snap[s].hours for s in SECTORS)/total.hours,
                "nominal_gva_closure_pct": 100*math.fsum(snap[s].nominal for s in SECTORS)/total.nominal,
                "chain_volume_closure_pct": 100*math.fsum(snap[s].real for s in SECTORS)/total.real,
                "flags": "|".join(sorted({f for v in snap.values() for f in v.flags.split("|") if f})),
            })
        for start, end in PERIODS:
            for method in ("endpoint", "annual"):
                contrib, correction, actual = decompose(panel, geo, start, end, method == "annual")
                within = math.fsum(x[0] for x in contrib.values())
                between = math.fsum(x[1] for x in contrib.values())
                common = {"geo": geo, "start": start, "end": end, "method": method}
                summary.append({**common, "total_growth_pct": actual, "within_pp": within,
                                "reallocation_pp": between, "residual_pp": correction})
                for s in SECTORS:
                    w, r = contrib[s]
                    details.append({**common, "sector": s, "name": NAMES[s], "within_pp": w,
                                    "reallocation_pp": r, "total_pp": w+r})
    return summary, details, diagnostics


def report(summary: list[dict], details: list[dict], diagnostics: list[dict]) -> str:
    """Report all benchmark periods, both methods and complete sector contributions."""
    lines = ["HOURLY GVA GROWTH — WITHIN-SECTOR AND REALLOCATION ACCOUNTING",
             "Eurostat A–T sections; chain-linked volumes (2020); all-worker hours.",
             "Contributions are percentage points of reported total hourly GVA growth.",
             "Residual explicitly reconciles non-additive chain-linked sector volumes.",
             "", "geo start end method total_growth within reallocation residual"]
    for row in summary:
        lines.append(" ".join([row["geo"], str(row["start"]), str(row["end"]), row["method"],
                              *(f"{row[k]:.2f}" for k in ("total_growth_pct", "within_pp",
                                                         "reallocation_pp", "residual_pp"))]))
    lines += ["", "Sector contributions, 2000–2024, annual method",
              "geo sector within reallocation combined"]
    for row in details:
        if (row["start"], row["end"], row["method"]) == (2000, 2024, "annual"):
            lines.append(" ".join([row["geo"], row["sector"],
                                  *(f"{row[k]:.2f}" for k in ("within_pp", "reallocation_pp", "total_pp"))]))
    lines += ["", "Coverage and closure, 1995–2024",
              "geo complete_years max_abs_hours_error_pp max_abs_nominal_error_pp min_real_closure_pct max_real_closure_pct"]
    for geo in GEOS:
        rows = [r for r in diagnostics if r["geo"] == geo]
        vals = [max(abs(r[k]-100) for r in rows) for k in ("hours_closure_pct", "nominal_gva_closure_pct")]
        real = [r["chain_volume_closure_pct"] for r in rows]
        lines.append(f"{geo} {len(rows)} {vals[0]:.4f} {vals[1]:.4f} {min(real):.2f} {max(real):.2f}")
    lines += ["", "Reallocation measures changes in industry shares of hours, not worker transitions.",
              "The symmetric midpoint is an identity; annual and endpoint allocations can differ.",
              "Real estate includes imputed rents; the contributions are not pure worker efficiency.",
              "Relative-price weights and the chain-link reference year influence sector allocations.",
              "No causal effect of wages or industry mix is identified.",
              "Source: Eurostat nama_10_a64 and nama_10_a64_e, pinned 2026-11-20 release."]
    return "\n".join(lines)+"\n"


def main() -> None:
    """Emit inspectable, deterministic evidence for CI and publication."""
    summary, details, diagnostics = results(load())
    RESULTS.mkdir(parents=True, exist_ok=True)
    for name, rows in (("sector_decomposition.csv", summary),
                       ("sector_contributions.csv", details),
                       ("sector_closure.csv", diagnostics)):
        with (RESULTS / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    text = report(summary, details, diagnostics)
    (RESULTS / "sector_decomposition_report.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
