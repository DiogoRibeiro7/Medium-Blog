"""Country-adjusted and pooled electoral-fatigue associations.

Fit only the reviewed, frozen ParlGov pilot. The 1990 interaction is a
prespecified comparison, not a searched breakpoint or causal estimate.
All reported fits are in-sample; forward validation is separate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit
from scipy.stats import t
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

from describe_pilot import file_hash, run as validate_pilot, write_csv

PANEL_SHA256 = "1c9a94065b429d7e1ba82d3b881c0716c6617dd67fe85b75866235e5f71367a8"
NORMALIZED_SHA256 = "d0a6a42c32047fbc874f62b2522ac1f5679e02d93be914e14f8368c4e96430eb"
EXPECTED_COUNTS = {"total_elections": 571, "known_tenure_and_retention": 481,
                   "complete_gdp_model": 189}
Family = Literal["lpm", "logit", "vote"]


@dataclass(frozen=True)
class Specification:
    """One named fit and the sample on which it is evaluated."""

    name: str
    sample: str
    family: Family
    formula: str


SPECS = (
    Specification("historical_pooled_lpm", "historical", "lpm", "retained ~ tenure * era"),
    Specification("historical_country_lpm", "historical", "lpm",
                  "retained ~ tenure * era + C(country)"),
    Specification("historical_both_eras_lpm", "both_eras", "lpm",
                  "retained ~ tenure * era + C(country)"),
    # Decade effects absorb the post-1990 intercept. Do not include an
    # aliased era main effect in the same design matrix.
    Specification("historical_decade_lpm", "historical", "lpm",
                  "retained ~ tenure + tenure:era + C(country) + C(decade)"),
    Specification("historical_pooled_logit", "historical", "logit",
                  "retained ~ tenure * era"),
    Specification("historical_country_logit", "historical", "logit",
                  "retained ~ tenure * era + C(country)"),
    Specification("economic_pooled_lpm", "economic_common", "lpm",
                  "retained ~ tenure + gdp"),
    Specification("economic_tenure_country_lpm", "economic_common", "lpm",
                  "retained ~ tenure + C(country)"),
    Specification("economic_gdp_country_lpm", "economic_common", "lpm",
                  "retained ~ tenure + gdp + C(country)"),
    Specification("economic_per_capita_country_lpm", "economic_common", "lpm",
                  "retained ~ tenure + gdp_pc + C(country)"),
    Specification("economic_decade_lpm", "economic_common", "lpm",
                  "retained ~ tenure + gdp + C(country) + C(decade)"),
    Specification("economic_pooled_logit", "economic_common", "logit",
                  "retained ~ tenure + gdp"),
    # Country dummies in an unpenalized logistic fit are separated when a
    # country has only one outcome class. Compare three fits on the same
    # explicitly restricted sample, rather than silently dropping countries.
    Specification("economic_overlap_pooled_logit", "economic_overlap", "logit",
                  "retained ~ tenure + gdp"),
    Specification("economic_overlap_country_logit", "economic_overlap", "logit",
                  "retained ~ tenure + gdp + C(country)"),
    Specification("economic_overlap_country_lpm", "economic_overlap", "lpm",
                  "retained ~ tenure + gdp + C(country)"),
    Specification("vote_change_country_ols", "vote_change", "vote",
                  "vote_change ~ tenure * era + prior_vote + C(country)"),
)


def read_frozen_panel(directory: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Revalidate original evidence and refuse an unreviewed panel change."""
    if file_hash(directory / "panel.csv") != PANEL_SHA256:
        raise ValueError("Panel differs from reviewed pilot")
    if file_hash(directory / "normalized.json") != NORMALIZED_SHA256:
        raise ValueError("Normalized data differ from reviewed pilot")
    with tempfile.TemporaryDirectory() as work:
        report = validate_pilot(directory, Path(work) / "descriptive")
    for key, value in EXPECTED_COUNTS.items():
        if report["coverage"][key] != value:
            raise ValueError(f"Reviewed coverage changed: {key}")
    frame = pd.read_csv(directory / "panel.csv", dtype={
        "country_iso3": str, "election_id": str, "election_date": str,
    }).rename(columns={
        "country_iso3": "country", "prior_incumbent_elections": "tenure",
        "retained_pm_party": "retained", "era_post_1990": "era",
        "real_gdp_growth_pct": "gdp", "real_gdp_per_capita_growth_pct": "gdp_pc",
        "vote_share_change_pp": "vote_change", "prior_vote_share": "prior_vote",
    })
    frame["decade"] = frame["election_date"].str[:4].astype(int) // 10 * 10
    if frame.duplicated(["country", "election_id"]).any():
        raise ValueError("Duplicate election key")
    if file_hash(directory / "panel.csv") != PANEL_SHA256:
        raise ValueError("Panel changed while reading")
    return frame, report


def select_samples(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Freeze model comparisons on explicit common complete-case samples."""
    historical = frame.dropna(subset=["tenure", "retained"]).copy()
    eras = historical.groupby("country")["era"].nunique()
    both_eras = historical[historical["country"].isin(eras[eras == 2].index)].copy()
    economic = historical.dropna(subset=["gdp", "gdp_pc"]).copy()
    if economic.empty or not economic["era"].eq(1).all():
        raise ValueError("Expected GDP coverage only in the post-1990 pilot")
    classes = economic.groupby("country")["retained"].nunique()
    overlap = economic[economic["country"].isin(classes[classes == 2].index)].copy()
    vote = frame.dropna(subset=["tenure", "vote_change", "prior_vote"]).copy()
    return {
        "historical": historical, "both_eras": both_eras,
        "economic_common": economic, "economic_overlap": overlap,
        "vote_change": vote,
    }


def interval(estimate: float, gradient: np.ndarray, covariance: np.ndarray,
             df: int) -> dict[str, float | None]:
    """Country-clustered t interval for a linear or delta-method contrast."""
    variance = float(gradient @ covariance @ gradient)
    if not math.isfinite(variance) or variance < -1e-10:
        raise ValueError("Invalid contrast variance")
    se = math.sqrt(max(0.0, variance))
    critical = float(t.ppf(0.975, df))
    return {
        "estimate": estimate, "std_error": se,
        "ci95_low": estimate - critical * se, "ci95_high": estimate + critical * se,
        "p_value": float(2 * t.sf(abs(estimate / se), df)) if se > 0 else None,
    }


def linear_contrast(result: Any, terms: dict[str, float], df: int) -> dict[str, Any]:
    """Compute a named linear combination using the full covariance matrix."""
    names = list(result.params.index)
    unknown = set(terms) - set(names)
    if unknown:
        raise ValueError(f"Unknown contrast terms: {sorted(unknown)}")
    vector = np.array([terms.get(name, 0.0) for name in names])
    return interval(float(vector @ result.params.to_numpy()), vector,
                    np.asarray(result.cov_params()), df)


def discrete_change(result: Any, data: pd.DataFrame, variable: str,
                    df: int) -> dict[str, Any]:
    """Standardize the fitted logistic probability change for a +1 increment.

    Average over the observed covariate distribution of the supplied rows.
    This is a model-based finite contrast, not an intervention; +1 may
    extrapolate beyond a country's observed tenure range.
    """
    shifted = data.copy()
    shifted[variable] = shifted[variable] + 1
    design = result.model.data.design_info
    x0 = np.asarray(patsy.build_design_matrices([design], data)[0])
    x1 = np.asarray(patsy.build_design_matrices([design], shifted)[0])
    beta = result.params.to_numpy()
    p0, p1 = expit(x0 @ beta), expit(x1 @ beta)
    gradient = np.mean(
        (p1 * (1 - p1))[:, None] * x1 - (p0 * (1 - p0))[:, None] * x0,
        axis=0,
    )
    return interval(float(np.mean(p1 - p0)), gradient,
                    np.asarray(result.cov_params()), df)


def fit(spec: Specification, data: pd.DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fit one full-rank model and retain clustered estimates and fitted rows."""
    clusters = int(data["country"].nunique())
    if clusters < 3 or len(data) <= clusters:
        raise ValueError(f"Insufficient clusters or observations: {spec.name}")
    if spec.family == "logit" and data["retained"].nunique() != 2:
        raise ValueError(f"No outcome variation: {spec.name}")
    if spec.family == "logit" and "C(country)" in spec.formula:
        if data.groupby("country")["retained"].nunique().lt(2).any():
            raise ValueError(f"Country with separated outcome: {spec.name}")
    model = (smf.glm(spec.formula, data=data, family=sm.families.Binomial(), missing="raise")
             if spec.family == "logit" else
             smf.ols(spec.formula, data=data, missing="raise"))
    n, k = model.exog.shape
    if n != len(data) or n <= k or np.linalg.matrix_rank(model.exog) != k:
        raise ValueError(f"Rank-deficient design or unexpected row loss: {spec.name}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.fit(cov_type="cluster", cov_kwds={
            "groups": data["country"], "use_correction": True, "df_correction": True,
        }, use_t=True)
    if any(issubclass(w.category, PerfectSeparationWarning) for w in caught):
        raise ValueError(f"Perfect separation: {spec.name}")
    if spec.family == "logit" and not result.converged:
        raise ValueError(f"Logistic nonconvergence: {spec.name}")
    if not (np.isfinite(result.params).all() and np.isfinite(result.cov_params()).all().all()):
        raise ValueError(f"Nonfinite fit: {spec.name}")
    if getattr(result, "df_resid_inference", None) != clusters - 1:
        raise ValueError(f"Unexpected cluster inference degrees of freedom: {spec.name}")
    df = clusters - 1
    outcome = np.asarray(model.endog)
    fitted = np.asarray(result.fittedvalues)
    if not np.isfinite(fitted).all():
        raise ValueError(f"Nonfinite fitted values: {spec.name}")
    if spec.family == "logit" and ((fitted <= 1e-10) | (fitted >= 1 - 1e-10)).any():
        raise ValueError(f"Boundary fitted probabilities; inspect separation: {spec.name}")
    coefficients = []
    for term in result.params.index:
        coefficients.append({"term": term, **linear_contrast(result, {term: 1.0}, df)})
    contrasts = []
    names = set(result.params.index)
    unit = "log_odds" if spec.family == "logit" else (
        "vote_share_percentage_points" if spec.family == "vote" else "probability"
    )
    if "tenure:era" in names:
        for label, terms in (
            ("tenure_pre1990", {"tenure": 1.0}),
            ("tenure_post1990", {"tenure": 1.0, "tenure:era": 1.0}),
            ("tenure_post_minus_pre1990", {"tenure:era": 1.0}),
        ):
            contrasts.append({"contrast": label, "unit": unit,
                              **linear_contrast(result, terms, df)})
    else:
        contrasts.append({"contrast": "tenure_increment", "unit": unit,
                          **linear_contrast(result, {"tenure": 1.0}, df)})
    for variable in ("gdp", "gdp_pc"):
        if variable in names:
            contrasts.append({"contrast": variable + "_increment", "unit": unit,
                              **linear_contrast(result, {variable: 1.0}, df)})
    if spec.family == "logit":
        subsets = (("pre1990", data[data["era"].eq(0)]),
                   ("post1990", data[data["era"].eq(1)])) if "tenure:era" in names else (
                   ("all", data),)
        for label, subset in subsets:
            contrasts.append({"contrast": "probability_tenure_plus_one_" + label,
                              "unit": "probability",
                              **discrete_change(result, subset, "tenure", df)})
        for variable in ("gdp", "gdp_pc"):
            if variable in names:
                contrasts.append({"contrast": "probability_" + variable + "_plus_one",
                                  "unit": "probability",
                                  **discrete_change(result, data, variable, df)})
    rows = [{"model": spec.name, "country": str(row.country),
             "election_id": str(row.election_id), "election_date": str(row.election_date),
             "observed": float(y), "fitted": float(p)}
            for row, y, p in zip(data.itertuples(index=False), outcome, fitted, strict=True)]
    return {
        "model": spec.name, "sample": spec.sample, "family": spec.family,
        "formula": spec.formula, "n": int(n), "parameters": int(k),
        "country_clusters": clusters, "cluster_df": df,
        "covariance": "country cluster sandwich with finite-sample and df corrections",
        "warnings": [str(w.message) for w in caught],
        "coefficients": coefficients, "contrasts": contrasts,
        "in_sample_rmse": float(np.sqrt(np.mean((outcome - fitted) ** 2))),
        "fitted_outside_unit_interval": int(((fitted < 0) | (fitted > 1)).sum())
        if spec.family == "lpm" else None,
    }, rows


def sample_summary(data: pd.DataFrame) -> dict[str, Any]:
    """Record actual coverage and membership hash, without outcome imputation."""
    identities = sorted(zip(data["country"], data["election_id"], strict=True))
    digest = hashlib.sha256(json.dumps(identities, separators=(",", ":")).encode()).hexdigest()
    return {
        "n": len(data), "countries": sorted(data["country"].unique()),
        "first_election": str(data["election_date"].min()),
        "last_election": str(data["election_date"].max()),
        "membership_sha256": digest,
    }


def analyze(directory: Path, output: Path) -> dict[str, Any]:
    """Fit declared models and preserve sample membership and row-level fits."""
    frame, pilot_report = read_frozen_panel(directory)
    samples = select_samples(frame)
    results, predictions = [], []
    for spec in SPECS:
        result, rows = fit(spec, samples[spec.sample])
        results.append(result)
        predictions.extend(rows)
    overlap_excluded = sorted(set(samples["economic_common"]["country"]) -
                              set(samples["economic_overlap"]["country"]))
    report = {
        "schema_version": 1,
        "interpretation": "In-sample associations in the source-defined ParlGov pilot; not causal or predictive validation.",
        "historical_note": "1990 is a prespecified interaction, not an estimated break date. No pre-1990 GDP coverage.",
        "logit_note": "Probability contrasts average a fitted +1 increment over observed covariates; delta-method uncertainty. Country dummy logit may have incidental-parameter bias.",
        "uncertainty_note": "Country-clustered t intervals with G-1 degrees of freedom; small-cluster and common-shock sensitivity remain necessary. No multiplicity adjustment.",
        "economic_overlap_excluded_countries": overlap_excluded,
        "samples": {key: sample_summary(data) for key, data in samples.items()},
        "provenance": pilot_report["provenance"],
        "models": results,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "model-summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(output / "coefficients.csv", [
        {"model": m["model"], "sample": m["sample"], "family": m["family"], **c}
        for m in results for c in m["coefficients"]])
    write_csv(output / "contrasts.csv", [
        {"model": m["model"], "sample": m["sample"], "family": m["family"], **c}
        for m in results for c in m["contrasts"]])
    write_csv(output / "in_sample_fits.csv", predictions)
    return report


def main(argv: list[str] | None = None) -> int:
    """Execute the baseline models on the verified empirical panel."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = analyze(args.pilot, args.output)
    for model in report["models"]:
        print(f"{model['model']}: n={model['n']}, G={model['country_clusters']}")
        for contrast in model["contrasts"]:
            print(f"  {contrast['contrast']} [{contrast['unit']}]: "
                  f"{contrast['estimate']:.6f} "
                  f"[{contrast['ci95_low']:.6f}, {contrast['ci95_high']:.6f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
