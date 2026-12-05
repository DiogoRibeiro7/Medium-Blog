"""Robustness checks and strictly forward, retrospective prediction.

All models consume the same frozen ParlGov pilot. Association estimates are
not causal; revised WDI observations prevent a real-time forecasting claim.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from fit_baseline import linear_contrast, read_frozen_panel, select_samples
from describe_pilot import write_csv

SEED = 20261205
BOOTSTRAP_DRAWS = 1999
FOLD_STARTS = tuple(range(1990, 2025, 5))
HISTORICAL_FORMULA = "retained ~ tenure * era + C(country)"
ECONOMIC_FORMULA = "retained ~ tenure + gdp + C(country)"


def clustered_ols(data: pd.DataFrame, formula: str) -> Any:
    """Fit full-rank OLS with finite-sample corrected country clustering."""
    model = smf.ols(formula, data=data, missing="raise")
    n, k = model.exog.shape
    if n != len(data) or n <= k or np.linalg.matrix_rank(model.exog) != k:
        raise ValueError(f"Invalid sensitivity design: {formula}")
    return model.fit(cov_type="cluster", cov_kwds={
        "groups": data["country"], "use_correction": True, "df_correction": True,
    }, use_t=True)


def post_terms() -> dict[str, float]:
    """The post-1990 slope is a full-covariance linear contrast."""
    return {"tenure": 1.0, "tenure:era": 1.0}


def leave_country_out(samples: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Remove each country in turn and report all focal estimates."""
    rows = []
    for sample, formula, contrasts in (
        ("historical", HISTORICAL_FORMULA, {
            "post1990_tenure": post_terms(), "era_interaction": {"tenure:era": 1.0},
        }),
        ("economic_common", ECONOMIC_FORMULA, {
            "tenure": {"tenure": 1.0}, "gdp": {"gdp": 1.0},
        }),
    ):
        data = samples[sample]
        for omitted in ["NONE", *sorted(data.country.unique())]:
            subset = data if omitted == "NONE" else data[data.country.ne(omitted)]
            result = clustered_ols(subset, formula)
            for name, terms in contrasts.items():
                rows.append({
                    "sample": sample, "omitted_country": omitted, "contrast": name,
                    "n": len(subset), "clusters": int(subset.country.nunique()),
                    **linear_contrast(result, terms, int(subset.country.nunique()) - 1),
                })
    return rows


def nonlinear_checks(samples: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    """Estimate categorical tenure and an alternative duration exposure.

    The tenure bins avoid imposing a constant marginal penalty. Duration
    contrasts are per calendar year, not per additional election.
    """
    rows = []
    for name in ("historical", "economic_common"):
        data = samples[name].copy()
        data["tenure_bin"] = pd.Categorical(
            data.tenure.clip(upper=3).astype(int).astype(str), categories=["0", "1", "2", "3"]
        )
        formula = ("retained ~ C(tenure_bin) * era + C(country)" if name == "historical"
                   else "retained ~ C(tenure_bin) + gdp + C(country)")
        result = clustered_ols(data, formula)
        design = result.model.data.design_info
        for era in ([0, 1] if name == "historical" else [1]):
            base = data[data.era.eq(era)].copy()
            base["tenure_bin"] = "0"
            x0 = np.asarray(patsy.build_design_matrices([design], base)[0])
            for category in ("1", "2", "3"):
                shifted = base.copy()
                shifted["tenure_bin"] = category
                x1 = np.asarray(patsy.build_design_matrices([design], shifted)[0])
                gradient = np.mean(x1 - x0, axis=0)
                terms = dict(zip(result.params.index, gradient, strict=True))
                rows.append({"sample": name, "era": era, "exposure": "tenure_category",
                             "contrast": f"{category}{'+' if category == '3' else ''}_vs_0",
                             "n": len(data), "clusters": int(data.country.nunique()),
                             **linear_contrast(result, terms, int(data.country.nunique()) - 1)})
        duration = data.dropna(subset=["tenure_years"]).copy()
        formula = ("retained ~ tenure_years * era + C(country)" if name == "historical"
                   else "retained ~ tenure_years + gdp + C(country)")
        result = clustered_ols(duration, formula)
        for era in ([0, 1] if name == "historical" else [1]):
            terms = {"tenure_years": 1.0}
            if name == "historical" and era == 1:
                terms["tenure_years:era"] = 1.0
            rows.append({"sample": name, "era": era, "exposure": "duration_years",
                         "contrast": "one_additional_year", "n": len(duration),
                         "clusters": int(duration.country.nunique()),
                         **linear_contrast(result, terms, int(duration.country.nunique()) - 1)})
    return rows


def wild_cluster_test(data: pd.DataFrame, formula: str, terms: dict[str, float],
                      *, draws: int = BOOTSTRAP_DRAWS, seed: int = SEED) -> dict[str, Any]:
    """Restricted-null Rademacher wild cluster bootstrap-t for one OLS contrast.

    Impose c'beta=0, apply one sign per country to restricted residuals,
    refit unrestricted OLS, and studentize each contrast using CR1.
    Invalid studentizations fail closed rather than being silently counted.
    """
    model = smf.ols(formula, data=data, missing="raise")
    x, y = np.asarray(model.exog), np.asarray(model.endog)
    n, k = x.shape
    if n != len(data) or n <= k or np.linalg.matrix_rank(x) != k or draws < 1:
        raise ValueError("Invalid bootstrap design")
    countries, group = np.unique(data.country.to_numpy(), return_inverse=True)
    g = len(countries)
    if g < 3 or set(terms) - set(model.exog_names):
        raise ValueError("Invalid bootstrap contrast or clusters")
    c = np.array([terms.get(name, 0.0) for name in model.exog_names])
    inverse = np.linalg.inv(x.T @ x)
    projection = inverse @ x.T
    beta = projection @ y
    variance_direction = inverse @ c
    denominator = float(c @ variance_direction)
    if denominator <= 0:
        raise ValueError("Degenerate bootstrap contrast")
    beta0 = beta - variance_direction * float(c @ beta) / denominator
    restricted = y - x @ beta0
    loading = x @ variance_direction
    correction = g / (g - 1) * (n - 1) / (n - k)

    def studentize(residuals: np.ndarray, contrasts: np.ndarray) -> np.ndarray:
        scores = np.stack([
            loading[group == i] @ residuals[group == i] for i in range(g)
        ])
        se = np.sqrt(correction * np.sum(scores**2, axis=0))
        if np.any(~np.isfinite(se)) or np.any(se <= 0):
            raise ValueError("Degenerate bootstrap studentization")
        return contrasts / se

    observed_t = float(studentize((y - x @ beta)[:, None], np.array([c @ beta]))[0])
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(g, draws))
    perturbed = restricted[:, None] * signs[group]
    delta = projection @ perturbed
    residuals = perturbed - x @ delta
    simulated = studentize(residuals, c @ delta)
    exceed = int(np.sum(np.abs(simulated) >= abs(observed_t)))
    return {"n": n, "clusters": g, "draws": draws, "seed": seed,
            "observed_t": observed_t, "bootstrap_p": (exceed + 1) / (draws + 1)}


def outcome_dates(frame: pd.DataFrame, normalized: Path) -> pd.DataFrame:
    """Attach observed post-election formation dates for training-label embargo.

    These dates are used only to exclude labels unavailable by a fold cutoff.
    They never enter a predictive feature vector.
    """
    histories = json.loads(normalized.read_bytes())["histories"]
    lookup = {}
    for history in histories:
        for cabinet in history["cabinets"]:
            key = (history["country_iso3"], str(cabinet["cabinet_id"]))
            if key in lookup:
                raise ValueError("Duplicate cabinet identity")
            lookup[key] = cabinet["start"]
    result = frame.copy()
    result["formation_date"] = [
        lookup.get((country, str(int(cabinet)))) if pd.notna(cabinet) else None
        for country, cabinet in zip(result.country, result.post_cabinet_id, strict=True)
    ]
    known = result.retained.notna()
    if result.loc[known, "formation_date"].isna().any():
        raise ValueError("Known retention lacks formation date")
    if (result.loc[known, "formation_date"] < result.loc[known, "election_date"]).any():
        raise ValueError("Outcome predates election")
    return result


def make_folds(data: pd.DataFrame, start_years: tuple[int, ...] = FOLD_STARTS
               ) -> list[tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]]:
    """Use nonoverlapping five-year test blocks and expanding training windows."""
    folds = []
    for year in start_years:
        start, end = f"{year}-01-01", f"{year + 5}-01-01"
        earlier = data[data.election_date.lt(start)]
        train = earlier[earlier.formation_date.lt(start)].copy()
        test = data[data.election_date.ge(start) & data.election_date.lt(end)].copy()
        first = int(train.election_date.min()[:4]) if len(train) else year
        reasons = []
        if year - first < 15:
            reasons.append("less_than_15_calendar_years_training")
        if len(train) < 30 or train.retained.nunique() != 2:
            reasons.append("insufficient_training_outcomes")
        if len(test) < 5:
            reasons.append("insufficient_test_rows")
        info = {
            "start": start, "end_exclusive": end,
            "n_train": len(train), "n_test": len(test),
            "embargoed_labels": len(earlier) - len(train),
            "status": "skipped" if reasons else "evaluated", "reasons": reasons,
            "unseen_test_countries": sorted(set(test.country) - set(train.country)),
        }
        folds.append((info, train, test))
    return folds


def ridge_predict(train: pd.DataFrame, test: pd.DataFrame, features: tuple[str, ...],
                  country_effects: bool) -> np.ndarray:
    """Train-only scaling and ridge-logit; unseen country intercept is zero.

    Fixed penalties 1 for standardized features and 4 for country offsets
    are sensitivity choices, not optimized on held-out outcomes. The common
    intercept is unpenalized; country indicators are symmetrically shrunk.
    """
    countries = sorted(train.country.unique())
    means = train[list(features)].mean()
    scales = train[list(features)].std(ddof=0).replace(0, 1)
    def design(data: pd.DataFrame) -> np.ndarray:
        columns = [np.ones(len(data))]
        columns.extend(((data[key] - means[key]) / scales[key]).to_numpy()
                       for key in features)
        if country_effects:
            columns.extend(data.country.eq(country).to_numpy(dtype=float)
                           for country in countries)
        return np.column_stack(columns)
    x, xt = design(train), design(test)
    y = train.retained.to_numpy(dtype=float)
    penalty = np.array([0.0] + [1.0] * len(features)
                       + ([4.0] * len(countries) if country_effects else []))
    def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = x @ beta
        loss = np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * np.sum(penalty * beta**2)
        return float(loss), x.T @ (expit(eta) - y) + penalty * beta
    result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 1000, "gtol": 1e-8, "ftol": 1e-13})
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Penalized logistic optimization failed")
    return expit(xt @ result.x)


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float | None]:
    """Compute proper losses and tie-aware AUC, null for a single outcome class."""
    if len(y) == 0 or len(y) != len(p) or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid scoring rows")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probabilities")
    p_safe = np.clip(p, 1e-12, 1 - 1e-12)
    positive = y == 1
    n1, n0 = int(positive.sum()), int((~positive).sum())
    auc = (float((rankdata(p)[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
           if n1 and n0 else None)
    return {"brier": float(np.mean((y - p)**2)),
            "log_loss": float(-np.mean(y * np.log(p_safe) + (1 - y) * np.log1p(-p_safe))),
            "auc": auc}


def forward_validation(samples: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Evaluate every model on identical rows within each retrospective sample."""
    predictions, folds, metrics, calibration = [], [], [], []
    for sample in ("historical", "economic_common"):
        specifications = [("historical_rate", (), False), ("country_only", (), True),
                          ("tenure_only", ("tenure",), False),
                          ("country_tenure", ("tenure",), True)]
        if sample == "economic_common":
            specifications += [
                ("gdp_only", ("gdp",), False),
                ("tenure_gdp", ("tenure", "gdp"), False),
                ("country_gdp", ("gdp",), True),
                ("country_tenure_gdp", ("tenure", "gdp"), True),
            ]
        for info, train, test in make_folds(samples[sample]):
            folds.append({"sample": sample, **info})
            if info["status"] != "evaluated":
                continue
            for name, features, country_effects in specifications:
                p = (np.full(len(test), (train.retained.sum() + 1) / (len(train) + 2))
                     if name == "historical_rate" else
                     ridge_predict(train, test, features, country_effects))
                for row, prob in zip(test.itertuples(index=False), p, strict=True):
                    predictions.append({
                        "sample": sample, "fold_start": info["start"], "model": name,
                        "country": row.country, "election_id": row.election_id,
                        "election_date": row.election_date, "observed": int(row.retained),
                        "probability": float(prob),
                    })
                metrics.append({"sample": sample, "model": name, "fold": info["start"],
                                "n": len(test), **score(test.retained.to_numpy(), p)})
    if not predictions:
        raise ValueError("No evaluable forward folds")
    predicted = pd.DataFrame(predictions)
    for (sample, model), data in predicted.groupby(["sample", "model"], sort=True):
        if data.duplicated(["country", "election_id"]).any():
            raise ValueError("Overlapping forward test folds")
        metrics.append({"sample": sample, "model": model, "fold": "all",
                        "n": len(data), **score(data.observed.to_numpy(), data.probability.to_numpy())})
        for i in range(5):
            subset = data[(np.minimum(4, (data.probability * 5).astype(int))) == i]
            calibration.append({"sample": sample, "model": model, "bin": i, "n": len(subset),
                                "mean_probability": float(subset.probability.mean()) if len(subset) else None,
                                "observed_rate": float(subset.observed.mean()) if len(subset) else None})
    paired = []
    for sample, candidate, reference in (
        ("historical", "country_tenure", "country_only"),
        ("economic_common", "country_tenure_gdp", "country_gdp"),
        ("economic_common", "country_tenure_gdp", "country_tenure"),
        ("economic_common", "tenure_gdp", "historical_rate"),
    ):
        data = predicted[predicted["sample"].eq(sample)]
        a = data[data.model.eq(candidate)]
        b = data[data.model.eq(reference)]
        keys = ["country", "election_id", "fold_start"]
        matched = a.merge(b, on=keys, suffixes=("_a", "_b"), validate="one_to_one")
        if len(matched) != len(a) or len(a) != len(b) or len(a) == 0:
            raise ValueError("Prediction comparisons must share exact test rows")
        if not matched.observed_a.eq(matched.observed_b).all():
            raise ValueError("Inconsistent prediction outcomes")
        y = matched.observed_a.to_numpy()
        pa = matched.probability_a.to_numpy()
        pb = matched.probability_b.to_numpy()
        for metric, delta in (
            ("brier", (y - pa)**2 - (y - pb)**2),
            ("log_loss", -y * np.log(np.clip(pa, 1e-12, 1)) -
             (1-y) * np.log(np.clip(1-pa, 1e-12, 1)) +
             y * np.log(np.clip(pb, 1e-12, 1)) +
             (1-y) * np.log(np.clip(1-pb, 1e-12, 1))),
        ):
            groups = matched.assign(delta=delta).groupby("country").delta.agg(["sum", "count"])
            rng = np.random.default_rng(SEED)
            indices = rng.integers(len(groups), size=(BOOTSTRAP_DRAWS, len(groups)))
            estimates = groups["sum"].to_numpy()[indices].sum(axis=1) / groups["count"].to_numpy()[indices].sum(axis=1)
            lo, hi = np.quantile(estimates, [0.025, 0.975])
            paired.append({"sample": sample, "candidate": candidate, "reference": reference,
                           "metric": metric, "n": len(matched), "countries": len(groups),
                           "difference": float(np.mean(delta)), "ci95_low": float(lo),
                           "ci95_high": float(hi)})
    return {"folds": folds, "predictions": predictions, "metrics": metrics,
            "calibration": calibration, "paired_differences": paired}


def analyze(pilot: Path, output: Path) -> dict[str, Any]:
    """Run all sensitivity and prediction checks on verified inputs."""
    frame, description = read_frozen_panel(pilot)
    samples = select_samples(outcome_dates(frame, pilot / "normalized.json"))
    influence = leave_country_out(samples)
    nonlinear = nonlinear_checks(samples)
    wild = []
    for sample, formula, contrast, terms in (
        ("historical", HISTORICAL_FORMULA, "post1990_tenure", post_terms()),
        ("historical", HISTORICAL_FORMULA, "era_interaction", {"tenure:era": 1.0}),
        ("economic_common", ECONOMIC_FORMULA, "tenure", {"tenure": 1.0}),
        ("economic_common", ECONOMIC_FORMULA, "gdp", {"gdp": 1.0}),
    ):
        wild.append({"sample": sample, "contrast": contrast,
                     **wild_cluster_test(samples[sample], formula, terms)})
    validation = forward_validation(samples)
    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in (
        ("country_influence", influence), ("nonlinear", nonlinear),
        ("wild_cluster", wild), ("forward_predictions", validation["predictions"]),
        ("forward_metrics", validation["metrics"]), ("calibration", validation["calibration"]),
        ("paired_differences", validation["paired_differences"]),
    ):
        write_csv(output / (filename + ".csv"), rows)
    report = {
        "schema_version": 1, "provenance": description["provenance"],
        "influence": influence, "nonlinear": nonlinear, "wild_cluster": wild,
        "folds": validation["folds"], "metrics": validation["metrics"],
        "calibration": validation["calibration"], "paired_differences": validation["paired_differences"],
        "limitations": [
            "Association checks condition on observed surviving incumbent spells; not causal.",
            "Restricted wild cluster bootstrap uses 1999 Rademacher draws and CR1 studentization.",
            "Forward validation uses revised macro data and known eligible observations; not a real-time prospective forecast.",
            "Training labels embargoed until cabinet formation; test selection and fixed model choices are retrospective.",
            "Country bootstrap intervals condition on fitted forward predictions; they do not capture all time-shock or refitting uncertainty.",
            "Final 2020-2024 block is truncated at June 2023 by source availability.",
        ],
    }
    (output / "robustness-summary.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    """Execute reproducible robustness and forward validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.pilot, args.output)
    for row in report["wild_cluster"]:
        print("wild_cluster", json.dumps(row, sort_keys=True))
    for row in report["metrics"]:
        if row["fold"] == "all":
            print("forward", json.dumps(row, sort_keys=True))
    for row in report["paired_differences"]:
        print("paired", json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
