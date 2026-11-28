"""Check the real-data output against independently reproduced headline values."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from source_snapshot import MANIFEST_SHA


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read the generated UTF-8 table."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition: bool, label: str) -> None:
    """Raise a meaningful error even under Python optimization."""
    if not condition:
        raise ValueError(f"Reviewed output mismatch: {label}")


def close(observed: float, expected: float, label: str) -> None:
    """Require agreement with the independently reproduced result."""
    require(math.isclose(observed, expected, rel_tol=0, abs_tol=1e-8), label)


def validate(output: Path) -> None:
    """Validate the coverage, headline figures, associations and generated figures."""
    metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    require(metadata["manifest_sha256"] == MANIFEST_SHA, "manifest identity")
    require(metadata["comparison_year"] == 2025, "comparison year")
    require(metadata["panel_rows"] == 837, "panel rows")
    coverage = read_rows(output / "coverage.csv")
    require(len(coverage) == 13, "series count")
    for field, expected in (("non_null", 10849), ("missing", 32), ("flagged", 87)):
        require(sum(int(row[field]) for row in coverage) == expected, field)
    comparison = read_rows(output / "comparison.csv")
    require(len(comparison) == 27 and len({row["geo"] for row in comparison}) == 27, "EU27 cross section")
    gaps = [float(row["spending_minus_s13_gva_pp"]) for row in comparison]
    require(all(gap > 0 for gap in gaps), "all positive gaps")
    close(statistics.median(gaps), 32.5, "median gap")
    fr = next(row for row in comparison if row["geo"] == "FR")
    for key, expected in {"TE": 57.3, "B1G": 16.6, "P3": 24.1, "D62PAY": 19.4,
                          "D632PAY": 6.4, "spending_minus_s13_gva_pp": 40.7}.items():
        close(float(fr[key]), expected, key)
    close(float(fr["spending_minus_s13_gva_pp"]), max(gaps), "largest gap")
    correlations = read_rows(output / "growth_associations.csv")
    expected = {
        (0, False): (809, -.3943820628705151, -.3965112117613949),
        (0, True): (787, -.3903985256979984, -.3950141293806585),
        (1, False): (805, -.21433495874911257, -.03162338037516922),
        (1, True): (782, -.20990355546446923, -.028960485730734044),
    }
    require(len(correlations) == 8, "eight correlation estimates")
    for row in correlations:
        n, pooled, within = expected[int(row["growth_horizon_years"]), row["exclude_flagged"] == "True"]
        require(int(row["n"]) == n and int(row["countries"]) == 27, "correlation sample")
        close(float(row["pearson_r"]), pooled if row["method"] == "pooled" else within, "correlation")
    decomposition = read_rows(output / "denominator.csv")
    require(len(decomposition) == 810, "adjacent-year decomposition rows")
    fr2020 = next(row for row in decomposition if row["geo"] == "FR" and row["year"] == "2020")
    close(float(fr2020["ratio_change_pp"]), 6.4, "France 2020 ratio change")
    close(float(fr2020["nominal_spending_contribution_pp"]), 3.596063148543216, "France 2020 spending term")
    close(float(fr2020["nominal_gdp_contribution_pp"]), 2.8039368514567915, "France 2020 GDP term")
    for name in ("comparison", "france", "denominator", "associations"):
        require((output / "figures" / (name + ".png")).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), f"{name} PNG")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    validate(parser.parse_args().output)
