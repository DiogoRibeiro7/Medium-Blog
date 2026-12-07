"""Descriptive lagged associations, not causal estimates, in the AMECO panel."""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PANEL = HERE / "pilot_results" / "capital_panel.csv"
COUNTRIES = ("PRT", "POL", "CZE", "ESP", "DEU", "JPN", "USA")
EU = COUNTRIES[:5]
VARIABLES = ("pay", "productivity", "investment", "capital")
PAIRS = (("pay", "productivity"), ("productivity", "pay"),
         ("pay", "investment"), ("investment", "pay"),
         ("pay", "capital"), ("capital", "pay"))
HORIZONS = (1, 3)
Levels = dict[tuple[str, int], dict[str, float]]


@dataclass(frozen=True)
class Observation:
    """Origin-year annual growth predictors and future annualised outcome."""
    country: str
    year: int
    x: float
    own: float
    productivity: float | None
    y: float


def load(path: Path = PANEL) -> Levels:
    """Use a consistent per-worker denominator; exclude unavailable cells."""
    result: Levels = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            c, t = row["country"], int(row["year"])
            if c not in COUNTRIES or not 1995 <= t <= 2024 or (c, t) in result:
                raise ValueError(f"Unexpected country-year: {c}/{t}")
            def positive(name: str) -> float | None:
                raw = row[name]
                if not raw:
                    return None
                v = float(raw)
                if not math.isfinite(v) or v <= 0:
                    raise ValueError(f"Invalid positive series: {c}/{t}/{name}")
                return v
            workers = positive("employment")
            pay = positive("pay_real_index")
            values = {} if pay is None else {"pay": math.log(pay)}
            for variable, column in (("productivity", "gdp_real"),
                                     ("investment", "investment_real"),
                                     ("capital", "capital_real")):
                level = positive(column)
                if workers is not None and level is not None:
                    values[variable] = math.log(level / workers)
            result[c, t] = values
    return result


def sample(levels: Levels, x: str, y: str, h: int, countries: tuple[str, ...],
           exclude_pandemic: bool = False) -> list[Observation]:
    """No lookahead in predictors, no nonconsecutive differencing or imputation."""
    if x == y or x not in VARIABLES or y not in VARIABLES or h not in HORIZONS:
        raise ValueError("Invalid model")
    rows = []
    extra = "productivity" not in (x, y)
    for c in countries:
        for t in range(1996, 2025 - h):
            if exclude_pandemic and any(k in (2020, 2021) for k in range(t - 1, t + h + 1)):
                continue
            a, b, d = (levels.get((c, year), {}) for year in (t - 1, t, t + h))
            required = (x, y, "productivity") if extra else (x, y)
            if not all(k in a and k in b for k in required) or y not in d:
                continue
            rows.append(Observation(c, t, 100 * (b[x] - a[x]), 100 * (b[y] - a[y]),
                                    100 * (b["productivity"] - a["productivity"]) if extra else None,
                                    100 * (d[y] - b[y]) / h))
    return rows


def fit(rows: list[Observation]) -> tuple[float, int]:
    """OLS with intercept, country and origin-year fixed effects; fail on rank deficiency."""
    countries = sorted({r.country for r in rows})
    years = sorted({r.year for r in rows})
    if not rows or len(countries) < 2 or len(years) < 2:
        raise ValueError("Insufficient panel")
    extra = rows[0].productivity is not None
    if any((r.productivity is not None) != extra for r in rows):
        raise ValueError("Inconsistent controls")
    design = np.array([[1.0, r.x, r.own,
                        *([r.productivity] if extra else []),
                        *(float(r.country == c) for c in countries[1:]),
                        *(float(r.year == t) for t in years[1:])] for r in rows], dtype=float)
    target = np.array([r.y for r in rows], dtype=float)
    coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank != design.shape[1] or len(rows) <= rank:
        raise ValueError("Rank-deficient or saturated model")
    return float(coefficients[1]), len(rows)


def report(levels: Levels) -> str:
    """Return all specifications, including country and pandemic sensitivity."""
    lines = ["AMECO WAGE, INVESTMENT AND PRODUCTIVITY — LAGGED ASSOCIATIONS",
             "1995–2024 levels; origin years 1996–2023 (h=1) or 1996–2021 (h=3).",
             "Predictors: annual log growth, outcome: subsequent annualised log growth.",
             "Country and origin-year fixed effects; control current outcome growth and",
             "current productivity growth for pay/investment and pay/capital pairs.",
             "No p-values: seven country clusters and overlapping horizons.", "",
             "predictor outcome h n beta EU5_n EU5_beta no2020_21_n no2020_21_beta leave_one_out_min leave_one_out_max"]
    for x, y in PAIRS:
        for h in HORIZONS:
            beta, n = fit(sample(levels, x, y, h, COUNTRIES))
            eu, n_eu = fit(sample(levels, x, y, h, EU))
            clean, n_clean = fit(sample(levels, x, y, h, COUNTRIES, True))
            loo = [fit(sample(levels, x, y, h, tuple(k for k in COUNTRIES if k != c)))[0]
                   for c in COUNTRIES]
            lines.append(f"{x} {y} {h} {n} {beta:+.3f} {n_eu} {eu:+.3f} "
                         f"{n_clean} {clean:+.3f} {min(loo):+.3f} {max(loo):+.3f}")
    lines += ["", "Coefficients are log points of subsequent annual growth per current log point.",
              "Pay is real compensation per employee (consumption deflator); output, gross",
              "investment and net capital are constant-price quantities per domestic worker.",
              "Year effects remove common origin-year shocks ex post; not a forecast test.",
              "Country exclusion ranges are sensitivity checks, not confidence intervals.",
              "Common denominator changes, anticipation, omitted variables and reverse",
              "causality remain possible. No identification of wage-policy shocks.",
              "Source: European Commission, DG ECFIN, AMECO; pinned autumn 2026 reissue."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(report(load()), end="")
