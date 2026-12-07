"""Join pinned WDI and OECD innovation data to the existing AMECO panel.

All country-year comparisons use observed values, never an interpolated or
spliced series. Patent filings are activity indicators, not innovation quality.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import baseline
import dynamics

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "pilot_results"
WDI = "world-bank-wdi-innovation-convergence-2026-12-07"
OECD = "oecd-msti-innovation-convergence-2026-12-07"
COUNTRIES = dynamics.COUNTRIES
YEARS = tuple(range(1995, 2025))
GRID = {(c, y) for c in COUNTRIES for y in YEARS}
INDICATORS = {
    "GB.XPD.RSDV.GD.ZS": "wdi_gerd",
    "SP.POP.SCIE.RD.P6": "researchers_per_million",
    "IP.PAT.RESD": "resident_applications",
    "IP.PAT.NRES": "nonresident_applications",
}
Number = float | None
Key = tuple[str, int]
Row = dict[str, Any]
Panel = dict[Key, Row]


def read_bytes(dataset: str, filename: str) -> bytes:
    """Verify local source bytes against the exact registry contract."""
    contract = json.loads((HERE.parent / "data_sources" / f"{dataset}.json").read_text(
        encoding="utf-8"))
    item, = (f for f in contract["files"] if f["path"] == f"raw/{filename}")
    raw = (HERE / "data" / dataset / item["path"]).read_bytes()
    if len(raw) != item["bytes"] or hashlib.sha256(raw).hexdigest() != item["sha256"]:
        raise ValueError(f"Unverified input: {dataset}/{filename}")
    return raw


def nonnegative(value: Any) -> Number:
    """Preserve nulls and legitimate zeros; reject negative or malformed inputs."""
    if value is None:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid innovation observation: {value!r}")
    return float(value)


def parse_wdi(raw: bytes, code: str, expected: set[Key] = GRID) -> dict[Key, tuple[Number, str]]:
    """Validate WDI source, release, exact natural keys and observation values."""
    header, rows = json.loads(raw)
    if (str(header["sourceid"]) != "2" or header["lastupdated"] != "2026-11-11"
            or int(header["page"]) != 1 or int(header["pages"]) != 1
            or int(header["total"]) != len(rows)):
        raise ValueError("Unexpected WDI vintage or pagination")
    result: dict[Key, tuple[Number, str]] = {}
    for row in rows:
        key = (row["countryiso3code"], int(row["date"]))
        if row["indicator"]["id"] != code or key not in expected or key in result:
            raise ValueError(f"Unexpected or duplicate WDI row: {code}/{key}")
        val = nonnegative(row["value"])
        if code.startswith("IP.PAT.") and val is not None and not val.is_integer():
            raise ValueError("Patent count is not an integer")
        result[key] = (val, row.get("obs_status") or "")
    if set(result) != expected:
        raise ValueError(f"Missing WDI natural keys: {code}")
    return result


def parse_oecd(raw: bytes, expected: set[Key] = GRID) -> dict[tuple[str, int, str], tuple[float, str]]:
    """Validate the exact percent-GDP slice and retain all three status codes."""
    result: dict[tuple[str, int, str], tuple[float, str]] = {}
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    for row in reader:
        c, t, measure = row["REF_AREA"], int(row["TIME_PERIOD"]), row["MEASURE"]
        key = (c, t, measure)
        if ((c, t) not in expected or measure not in ("G", "B") or key in result
                or row["STRUCTURE_ID"] != "OECD.STI.STP:DSD_MSTI@DF_MSTI(1.3)"
                or row["FREQ"] != "A" or row["UNIT_MEASURE"] != "PT_B1GQ"
                or row["PRICE_BASE"] != "_Z" or row["TRANSFORMATION"] != "_Z"
                or row["UNIT_MULT"] != "0"):
            raise ValueError(f"Unexpected or duplicate MSTI row: {key}")
        val = nonnegative(float(row["OBS_VALUE"]))
        if val is None:
            raise ValueError("MSTI observed value is missing")
        flags = "|".join(row[f] for f in ("OBS_STATUS", "OBS_STATUS_2", "OBS_STATUS_3")
                         if row.get(f))
        result[key] = (val, flags)
    if set(result) != {(c, t, m) for c, t in expected for m in ("G", "B")}:
        raise ValueError("Incomplete MSTI grid")
    return result


def population() -> dict[Key, float]:
    """Reuse the existing WDI population vintage; no new provider acquisition."""
    out: dict[Key, float] = {}
    for page in (1, 2):
        header, rows = baseline.read_pinned(baseline.WDI, f"SP.POP.TOTL.page-{page}.json")
        if (str(header["sourceid"]) != "2" or header["lastupdated"] != "2026-11-11"
                or int(header["page"]) != page or int(header["pages"]) != 2):
            raise ValueError("Unexpected population vintage")
        for row in rows:
            key = (row["countryiso3code"], int(row["date"]))
            if key not in GRID:
                continue
            if row["indicator"]["id"] != "SP.POP.TOTL" or key in out:
                raise ValueError(f"Invalid population observation: {key}")
            value = nonnegative(row["value"])
            if value is None or value <= 0:
                raise ValueError(f"Missing positive population: {key}")
            out[key] = value
    if set(out) != GRID:
        raise ValueError("Incomplete population grid")
    return out


def ratio(a: Number, b: Number, factor: float = 1.0) -> Number:
    """Compute a ratio only where the denominator is observed and positive."""
    return None if a is None or b is None or b <= 0 else factor * a / b


def load() -> Panel:
    """Join verified provider data at its natural grain, keeping both GERD series."""
    wdi = {}
    for code, label in INDICATORS.items():
        wdi[label] = parse_wdi(read_bytes(WDI, f"{code}.json"), code)
    oecd = parse_oecd(read_bytes(OECD, "msti_gerd_berd_pct_gdp.csv"))
    pop = population()
    result: Panel = {}
    for c, t in sorted(GRID):
        key = (c, t)
        row: Row = {"country": c, "year": t, "population": pop[key]}
        for label, series in wdi.items():
            row[label], row[label + "_status"] = series[key]
        for measure, label in (("G", "oecd_gerd"), ("B", "oecd_berd")):
            row[label], row[label + "_status"] = oecd[c, t, measure]
        row["business_performed_share_pct"] = ratio(row["oecd_berd"], row["oecd_gerd"], 100)
        row["resident_patents_per_million"] = ratio(row["resident_applications"], pop[key], 1e6)
        row["nonresident_patents_per_million"] = ratio(row["nonresident_applications"], pop[key], 1e6)
        # Compare same-year provider measurements rather than splicing them.
        row["gerd_provider_difference_pp"] = (None if row["wdi_gerd"] is None
                                               else row["oecd_gerd"] - row["wdi_gerd"])
        result[key] = row
    return result


def fmt(value: Number, digits: int = 2) -> str:
    """Human-readable report with explicit missingness."""
    return "NA" if value is None else f"{value:.{digits}f}"


def report(panel: Panel) -> str:
    """Publish benchmark-year evidence and provider agreement diagnostics."""
    lines = ["INNOVATION INPUTS AND PATENT ACTIVITY — DESCRIPTIVE EVIDENCE",
             "WDI source 2 (2026-11-11), OECD MSTI v1.3 (retrieved 2026-12-07).",
             "Patent counts normalized by existing WDI population; no new acquisition.",
             "", "1. OECD R&D intensity (% GDP), business-performed share (%) and flags",
             "country year GERD BERD BERD_share GERD_flags BERD_flags"]
    for c in COUNTRIES:
        for t in (2000, 2007, 2013, 2019, 2023, 2024):
            r = panel[c, t]
            lines.append(" ".join([c, str(t), *(fmt(r[k]) for k in (
                "oecd_gerd", "oecd_berd", "business_performed_share_pct")),
                r["oecd_gerd_status"] or "-", r["oecd_berd_status"] or "-"]))
    lines += ["", "2. WDI researchers and resident applications per million (common years)",
              "country year researchers resident_applications resident_per_million nonresident_per_million"]
    for c in COUNTRIES:
        for t in (2000, 2019, 2022, 2023, 2024):
            r = panel[c, t]
            lines.append(" ".join([c, str(t), *(fmt(r[k], 1) for k in (
                "researchers_per_million", "resident_applications", "resident_patents_per_million",
                "nonresident_patents_per_million"))]))
    lines += ["", "3. OECD minus WDI GERD, matching observed country-years (percentage points)",
              "country n mean_signed mean_absolute max_absolute"]
    for c in COUNTRIES:
        d = [r["gerd_provider_difference_pp"] for (k, _), r in panel.items()
             if k == c and r["gerd_provider_difference_pp"] is not None]
        lines.append(f"{c} {len(d)} {fmt(math.fsum(d)/len(d), 4)} "
                     f"{fmt(math.fsum(abs(v) for v in d)/len(d), 4)} {fmt(max(map(abs,d)), 4)}")
    lines += ["", "4. Coverage (non-null / 210 country-years)"]
    for k in (*INDICATORS.values(), "oecd_gerd", "oecd_berd"):
        lines.append(f"{k}: {sum(r[k] is not None for r in panel.values())}/210")
    lines += ["", "GERD and BERD include provisional, estimated, break and definition flags.",
              "BERD is business-performed, not business-financed R&D.",
              "Patents reflect filing systems and residence; counts are not quality, output value,",
              "unique inventions, or evidence of research commercialisation efficiency.",
              "Source: OECD MSTI (joint OECD/Eurostat collection); World Bank WDI (UIS and WIPO)."]
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class ModelRow:
    """Current growth and pre-origin innovation intensity for one country-year."""
    country: str
    year: int
    x: float
    own: float
    y: float
    rd: float


def model_rows(panel: Panel, levels: dynamics.Levels, predictor: str,
               outcome: str, h: int, rd_column: str,
               countries: tuple[str, ...] = COUNTRIES, exclude_flags: bool = False,
               exclude_pandemic: bool = False) -> list[ModelRow]:
    """Use only t-1 R&D intensity; outcomes never enter the predictors.

    Excluding B/D tests sensitivity to break/definition flags, not a correction
    of the statistical series. Current growth is measured from t-1 to t.
    """
    if h not in (1, 3) or {predictor, outcome} != {"pay", "productivity"}:
        raise ValueError("Unexpected model specification")
    if rd_column not in ("oecd_gerd", "oecd_berd"):
        raise ValueError("Use one coherent OECD measure per model")
    out = []
    for c in countries:
        for t in range(1996, 2025 - h):
            if exclude_pandemic and {2020, 2021}.intersection(range(t-1, t+h+1)):
                continue
            old, now, future = (levels.get((c, year), {}) for year in (t-1, t, t+h))
            prior = panel.get((c, t-1), {})
            rd = prior.get(rd_column)
            if rd is None or not all(k in old and k in now for k in (predictor, outcome)):
                continue
            if outcome not in future:
                continue
            if exclude_flags and {"B", "D"}.intersection(prior[rd_column + "_status"].split("|")):
                continue
            out.append(ModelRow(c, t, 100*(now[predictor]-old[predictor]),
                                100*(now[outcome]-old[outcome]),
                                100*(future[outcome]-now[outcome])/h, rd))
    return out


def fit(rows: list[ModelRow], interaction: bool) -> np.ndarray:
    """OLS with country/year FE, own growth and optional lagged-R&D interaction.

    Return the slopes on current predictor growth, prior R&D intensity and the
    interaction. The baseline uses exactly the same observations.
    """
    countries = sorted({r.country for r in rows})
    years = sorted({r.year for r in rows})
    if len(countries) < 2 or len(years) < 2:
        raise ValueError("Insufficient country-year variation")
    # Centre at 1% of GDP, a prespecified interpretable reference for either measure.
    design = np.array([[1., r.x, r.own,
                        *([r.rd-1., r.x*(r.rd-1.)] if interaction else []),
                        *(float(r.country == c) for c in countries[1:]),
                        *(float(r.year == t) for t in years[1:])] for r in rows])
    coefficients, _, rank, _ = np.linalg.lstsq(design, np.array([r.y for r in rows]), rcond=None)
    if rank != design.shape[1] or len(rows) <= rank:
        raise ValueError("Rank-deficient or saturated model")
    return coefficients[[1, 3, 4]] if interaction else coefficients[[1]]


def model_report(panel: Panel, levels: dynamics.Levels) -> str:
    """Report every prespecified model; no cluster-asymptotic p-values."""
    lines = ["R&D MODERATION OF WAGE–PRODUCTIVITY ASSOCIATIONS",
             "Origin-year growth; subsequent annualised 1/3-year growth; lagged OECD R&D.",
             "R&D centred at 1% GDP. Baseline and interaction use identical samples.",
             "Country/year fixed effects and current outcome growth in both models.",
             "", "predictor outcome h R&D sample n countries baseline_beta beta_at_1pct rd_beta interaction_beta"]
    for predictor, outcome in (("pay", "productivity"), ("productivity", "pay")):
        for h in (1, 3):
            for rd in ("oecd_berd", "oecd_gerd"):
                for name, countries, flags, pandemic in (
                    ("all", COUNTRIES, False, False),
                    ("EU5", dynamics.EU, False, False),
                    ("no_B_D", COUNTRIES, True, False),
                    ("no_2020_21", COUNTRIES, False, True),
                    *((f"drop_{c}", tuple(k for k in COUNTRIES if k != c), False, False)
                      for c in COUNTRIES),
                ):
                    rows = model_rows(panel, levels, predictor, outcome, h, rd, countries, flags, pandemic)
                    prefix = f"{predictor} {outcome} {h} {rd} {name} {len(rows)} {len({r.country for r in rows})}"
                    try:
                        base = fit(rows, False)[0]
                        slopes = fit(rows, True)
                    except ValueError:
                        if name == "all":
                            raise
                        lines.append(prefix + " NA NA NA NA")
                        continue
                    lines.append(prefix + f" {base:+.4f} " + " ".join(f"{v:+.4f}" for v in slopes))
    lines += ["", "Interaction = slope change per additional percentage point of prior R&D/GDP.",
              "These are conditional associations; R&D intensity may itself be endogenous.",
              "Country exclusions and flag exclusions are sensitivity checks, not confidence intervals.",
              "Seven country clusters and overlapping outcomes preclude reliable ordinary",
              "cluster-asymptotic inference. No causal, efficiency or forecast-validity claim."]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Generate an inspectable panel and reports from verified inputs."""
    panel = load()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "innovation_panel.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(panel.values()))))
        writer.writeheader()
        writer.writerows(panel.values())
    (RESULTS / "innovation_report.txt").write_text(report(panel), encoding="utf-8")
    (RESULTS / "innovation_models.txt").write_text(model_report(panel, dynamics.load()), encoding="utf-8")
    print(report(panel), end="")


if __name__ == "__main__":
    main()
