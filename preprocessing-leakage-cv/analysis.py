"""Preprocessing fitted before the split: how much each step inflates a cross-validated AUC.

Companion to the Medium article on preprocessing leakage. For five public datasets, every preprocessing step that
practitioners commonly fit on the whole dataset before cross-validation is run twice, once fitted on all the
development data before the folds are cut ("leaky") and once fitted inside each training fold ("honest"), with the
rest of the pipeline identical. A held-out test set that never takes part in either estimate gives the performance
the cross-validation is meant to predict, and a run with permuted labels, where the true AUC is 0.5, isolates the
part of the estimate that is pure leakage.

Steps compared:

* unsupervised: median and k-nearest-neighbour imputation, standardisation, PCA;
* supervised: univariate feature selection (top k by the ANOVA F statistic);
* resampling: random oversampling and SMOTE of the minority class;
* target encoding of high-cardinality codes (plain category means against scikit-learn's cross-fitted encoder);
* grouping: rows of the same patient split across folds.

Usage:
    python analysis.py                 # full study: results/ and the report on stdout
    python analysis.py --quick         # few repetitions, results/quick/
    python analysis.py --from-results  # reprint the report from results/
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import time
import urllib.request
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (
    GroupShuffleSplit,
    StratifiedGroupKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
CONTRACT = HERE.parent / "data_sources" / "preprocessing-leakage-cv.json"

SEED = 20261208
N_FOLDS = 5
TEST_SHARE = 0.25
REPEATS = {"sonar": 200, "ionosphere": 200, "spambase": 100, "secom": 100, "diabetes": 10}
NULL_REPEATS = {"sonar": 200, "ionosphere": 200, "spambase": 100, "secom": 50, "diabetes": 5}


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    """Hexadecimal SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def fetch(name: str, cache: Path = CACHE, contract: Path = CONTRACT) -> bytes:
    """One pinned file, from the cache or from its URL or mirror, checked against size and SHA-256."""
    spec = next(f for f in json.loads(contract.read_text())["files"] if Path(f["path"]).name == name)
    path = cache / name
    if path.exists():
        body = path.read_bytes()
        if len(body) == spec["bytes"] and sha256_bytes(body) == spec["sha256"]:
            return body
    errors = []
    for url in [spec["url"], *spec.get("mirrors", [])]:
        try:
            body = urllib.request.urlopen(url, timeout=300).read()
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            continue
        if len(body) == spec["bytes"] and sha256_bytes(body) == spec["sha256"]:
            cache.mkdir(parents=True, exist_ok=True)
            path.write_bytes(body)
            return body
        errors.append(f"{url}: {len(body)} bytes, sha256 {sha256_bytes(body)}")
    raise RuntimeError(f"{name}: no source matched the contract: {errors}")


@dataclass
class Dataset:
    """A binary classification task. ``x`` is a float matrix, or a DataFrame for the hospital data."""

    name: str
    x: np.ndarray | pd.DataFrame
    y: np.ndarray
    groups: np.ndarray | None = None
    info: dict | None = None


def load_pmlb(name: str, file: str) -> Dataset:
    """A PMLB tab-separated table: numeric features and a 0/1 column named target."""
    frame = pd.read_csv(io.BytesIO(gzip.decompress(fetch(file))), sep="\t")
    y = frame.pop("target").to_numpy()
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError(f"{name}: {len(classes)} classes")
    target = (y == classes[1]).astype(int)
    info = {"rows": len(y), "features": frame.shape[1], "positives": int(target.sum())}
    return Dataset(name, frame.to_numpy(dtype=float), target, info=info)


def load_secom() -> Dataset:
    """SECOM: 590 sensor readings per run, failures (label 1) as the positive class.

    Columns that are constant or entirely missing in the whole table are dropped before anything else, a
    label-free cleaning rule that every analysis of these data applies.
    """
    x = np.loadtxt(io.BytesIO(fetch("secom.data")))
    labels = np.loadtxt(io.BytesIO(fetch("secom_labels.data")), usecols=0)
    with np.errstate(all="ignore"):
        spread = np.nanmax(x, axis=0) - np.nanmin(x, axis=0)
    keep = np.isfinite(spread) & (spread > 0)
    info = {
        "rows": x.shape[0],
        "positives": int((labels == 1).sum()),
        "columns": x.shape[1],
        "kept": int(keep.sum()),
        "missing_share": float(np.isnan(x).mean()),
        "missing_share_kept": float(np.isnan(x[:, keep]).mean()),
    }
    return Dataset("secom", x[:, keep], (labels == 1).astype(int), info=info)


EXPIRED_OR_HOSPICE = {11, 13, 14, 19, 20, 21}
HIGH_CARD = ["diag_1", "diag_2", "diag_3", "medical_specialty"]
NUMERIC = [
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses",
]
MEDICATIONS = [
    "metformin",
    "repaglinide",
    "nateglinide",
    "chlorpropamide",
    "glimepiride",
    "acetohexamide",
    "glipizide",
    "glyburide",
    "tolbutamide",
    "pioglitazone",
    "rosiglitazone",
    "acarbose",
    "miglitol",
    "troglitazone",
    "tolazamide",
    "examide",
    "citoglipton",
    "insulin",
    "glyburide-metformin",
    "glipizide-metformin",
    "glimepiride-pioglitazone",
    "metformin-rosiglitazone",
    "metformin-pioglitazone",
]
LOW_CARD = [
    "race",
    "gender",
    "age",
    "admission_type_id",
    "discharge_disposition_id",
    "admission_source_id",
    "payer_code",
    "max_glu_serum",
    "A1Cresult",
    "change",
    "diabetesMed",
    *MEDICATIONS,
]


def load_diabetes() -> Dataset:
    """Diabetes 130-US hospitals, 1999 to 2008: readmission within 30 days as the positive class.

    Encounters that ended in death or hospice care are removed, because those patients cannot be readmitted.
    Missing codes ('?') become their own category; 'None' in the laboratory columns means not measured and is a
    category too. Weight (97% missing) and the identifiers are not used as features; the patient number is kept
    as the grouping variable.
    """
    frame = pd.read_csv(io.BytesIO(fetch("diabetic_data.csv")), dtype=str, keep_default_na=False, na_values=[])
    rows = len(frame)
    patients = frame["patient_nbr"].nunique()
    frame = frame[~frame["discharge_disposition_id"].astype(int).isin(EXPIRED_OR_HOSPICE)].reset_index(drop=True)
    y = (frame["readmitted"] == "<30").to_numpy().astype(int)
    x = frame[LOW_CARD + HIGH_CARD + NUMERIC].copy()
    for c in LOW_CARD + HIGH_CARD:
        x[c] = x[c].replace("?", "missing")
    for c in NUMERIC:
        x[c] = x[c].astype(float)
    info = {
        "rows": rows,
        "patients": int(patients),
        "kept": len(frame),
        "kept_patients": int(frame["patient_nbr"].nunique()),
        "positives": int(y.sum()),
        "positive_share": float(y.mean()),
        "levels": {c: int(x[c].nunique()) for c in HIGH_CARD},
        "singletons": {c: int((x[c].value_counts() == 1).sum()) for c in HIGH_CARD},
        "rare_rows": int(
            np.column_stack([x[c].map(x[c].value_counts()).to_numpy() < 10 for c in HIGH_CARD]).any(axis=1).sum()
        ),
        "patients_with_repeats": int((frame["patient_nbr"].value_counts() > 1).sum()),
        "rows_of_repeaters": int(frame["patient_nbr"].map(frame["patient_nbr"].value_counts()).gt(1).sum()),
    }
    return Dataset("diabetes", x, y, frame["patient_nbr"].to_numpy(), info)


def load_all() -> dict[str, Dataset]:
    return {
        "sonar": load_pmlb("sonar", "sonar.tsv.gz"),
        "ionosphere": load_pmlb("ionosphere", "ionosphere.tsv.gz"),
        "spambase": load_pmlb("spambase", "spambase.tsv.gz"),
        "secom": load_secom(),
        "diabetes": load_diabetes(),
    }


# --------------------------------------------------------------------------------------------
# Resampling
# --------------------------------------------------------------------------------------------


def random_oversample(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Duplicate randomly chosen minority rows until both classes have the same count."""
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    minority, majority = (pos, neg) if len(pos) < len(neg) else (neg, pos)
    extra = rng.choice(minority, len(majority) - len(minority), replace=True)
    idx = np.r_[np.arange(len(y)), extra]
    return x[idx], y[idx]


def smote(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """SMOTE (Chawla et al. 2002): new minority points on segments to one of the k nearest minority neighbours."""
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    minority, majority = (pos, neg) if len(pos) < len(neg) else (neg, pos)
    label = y[minority[0]]
    need = len(majority) - len(minority)
    xm = x[minority]
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(minority))).fit(xm)
    neighbours = nn.kneighbors(xm, return_distance=False)[:, 1:]
    base = rng.integers(0, len(minority), need)
    pick = neighbours[base, rng.integers(0, neighbours.shape[1], need)]
    gap = rng.random((need, 1))
    synthetic = xm[base] + gap * (xm[pick] - xm[base])
    return np.vstack([x, synthetic]), np.r_[y, np.full(need, label)]


class Resampled(BaseEstimator, ClassifierMixin):
    """Fit ``prep`` on the training rows, resample the prepared rows, fit ``model`` on the resampled set."""

    def __init__(self, prep, model, kind: str = "random", seed: int = 0):
        self.prep = prep
        self.model = model
        self.kind = kind
        self.seed = seed

    def fit(self, x, y):
        self.prep_ = clone(self.prep).fit(x, y)
        xp = self.prep_.transform(x)
        rng = np.random.default_rng(self.seed)
        xr, yr = (random_oversample if self.kind == "random" else smote)(np.asarray(xp), np.asarray(y), rng)
        self.model_ = clone(self.model).fit(xr, yr)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, x):
        return self.model_.predict_proba(self.prep_.transform(x))


# --------------------------------------------------------------------------------------------
# Target encoding
# --------------------------------------------------------------------------------------------


class MeanEncoder(BaseEstimator, TransformerMixin):
    """Plain target encoding: each category is replaced by the mean of the target over its rows.

    Unseen categories get the overall mean. Without smoothing or cross-fitting, a category seen once is
    encoded by that row's own label.
    """

    def fit(self, x, y):
        frame = pd.DataFrame(x).reset_index(drop=True)
        target = pd.Series(np.asarray(y, dtype=float))
        self.prior_ = float(target.mean())
        self.maps_ = [target.groupby(frame[c].to_numpy()).mean() for c in frame.columns]
        return self

    def transform(self, x):
        frame = pd.DataFrame(x).reset_index(drop=True)
        out = np.column_stack(
            [
                frame[c].map(m).astype(float).fillna(self.prior_).to_numpy()
                for c, m in zip(frame.columns, self.maps_, strict=True)
            ]
        )
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else [], dtype=object)


def diabetes_prep(encoder: str, seed: int = 0) -> ColumnTransformer:
    """One-hot low-cardinality columns, scale counts, and encode the four high-cardinality columns."""
    if encoder == "naive":
        enc = MeanEncoder()
    elif encoder == "crossfit":
        enc = TargetEncoder(target_type="binary", cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    elif encoder == "onehot":
        enc = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)
    else:
        raise ValueError(encoder)
    return ColumnTransformer(
        [
            ("low", OneHotEncoder(handle_unknown="ignore", sparse_output=False), LOW_CARD),
            ("high", enc, HIGH_CARD),
            ("num", StandardScaler(), NUMERIC),
        ]
    )


# --------------------------------------------------------------------------------------------
# Cross-validation
# --------------------------------------------------------------------------------------------


def logistic() -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=5000)


def boosting(seed: int = 0) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, early_stopping=False, random_state=seed)


def take(x, idx):
    return x.iloc[idx] if isinstance(x, pd.DataFrame) else x[idx]


def fold_aucs(make: Callable[[], object], x, y, splits) -> float:
    """Mean AUC over the validation folds, the number cross_val_score reports."""
    scores = []
    for tr, te in splits:
        model = make().fit(take(x, tr), y[tr])
        scores.append(roc_auc_score(y[te], model.predict_proba(take(x, te))[:, 1]))
    return float(np.mean(scores))


def test_auc(make: Callable[[], object], xd, yd, xt, yt) -> float:
    return float(roc_auc_score(yt, make().fit(xd, yd).predict_proba(xt)[:, 1]))


def kfold(y, seed: int, groups=None) -> list:
    if groups is None:
        return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    return list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))


def pipeline_steps(name: str) -> list[tuple[str, object]]:
    """The preprocessing chain of each numeric dataset, before the classifier."""
    if name == "secom":
        return [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    return [("scale", StandardScaler())]


def numeric_cases(name: str) -> list[dict]:
    """The steps tested on a numeric dataset. Each case names the step and where it sits in the chain."""
    k = {"sonar": 10, "ionosphere": 5, "spambase": 10, "secom": 20}[name]
    n_pc = {"sonar": 10, "ionosphere": 5, "spambase": 10, "secom": 20}[name]
    cases = []
    if name == "secom":
        cases.append({"step": "median imputation", "chain": pipeline_steps(name), "leak_upto": 0})
        knn = [("impute", KNNImputer(n_neighbors=5)), ("scale", StandardScaler())]
        cases.append({"step": "kNN imputation", "chain": knn, "leak_upto": 0})
    base = pipeline_steps(name)
    cases.append({"step": "standardisation", "chain": base, "leak_upto": len(base) - 1})
    cases.append(
        {
            "step": f"PCA ({n_pc} components)",
            # an exact SVD: the default solver switches to an unseeded randomised SVD on the larger tables
            "chain": [*base, ("pca", PCA(n_components=n_pc, svd_solver="full"))],
            "leak_upto": len(base),
        }
    )
    cases.append(
        {
            "step": f"feature selection (top {k})",
            "chain": [*base, ("select", SelectKBest(f_classif, k=k))],
            "leak_upto": len(base),
            "supervised": True,
        }
    )
    if name == "secom":
        cases.append({"step": "random oversampling", "resample": "random", "supervised": True})
        cases.append({"step": "SMOTE", "resample": "smote", "supervised": True})
    return cases


def run_numeric_case(ds: Dataset, case: dict, rep: int, null: bool) -> dict:
    """One repetition of one step on one numeric dataset: leaky CV, honest CV and test AUC."""
    rng = np.random.default_rng(SEED + 1000 * rep + (500 if null else 0))
    y = rng.permutation(ds.y) if null else ds.y
    split = StratifiedShuffleSplit(1, test_size=TEST_SHARE, random_state=SEED + rep)
    dev, test = next(split.split(ds.x, y))
    xd, yd, xt, yt = ds.x[dev], y[dev], ds.x[test], y[test]
    folds = kfold(yd, SEED + 7 * rep)
    if "resample" in case:
        prep = Pipeline(pipeline_steps(ds.name))

        def honest():
            return Resampled(prep, logistic(), case["resample"], seed=rep)

        honest_cv = fold_aucs(honest, xd, yd, folds)
        xp = clone(prep).fit_transform(xd, yd)
        resampler = random_oversample if case["resample"] == "random" else smote
        xr, yr = resampler(xp, yd, np.random.default_rng(rep))
        leaky_cv = fold_aucs(logistic, xr, yr, kfold(yr, SEED + 7 * rep))
        return {"leaky": leaky_cv, "honest": honest_cv, "test": test_auc(honest, xd, yd, xt, yt)}
    chain, j = case["chain"], case["leak_upto"]

    def honest():
        return Pipeline([(n, clone(s)) for n, s in chain] + [("model", logistic())])

    honest_cv = fold_aucs(honest, xd, yd, folds)
    prefix = Pipeline([(n, clone(s)) for n, s in chain[: j + 1]])
    xl = prefix.fit_transform(xd, yd)
    suffix = chain[j + 1 :]

    def rest():
        return Pipeline([(n, clone(s)) for n, s in suffix] + [("model", logistic())])

    leaky_cv = fold_aucs(rest, xl, yd, folds)
    return {"leaky": leaky_cv, "honest": honest_cv, "test": test_auc(honest, xd, yd, xt, yt)}


def diabetes_split(ds: Dataset, y: np.ndarray, rep: int) -> tuple[np.ndarray, np.ndarray]:
    """Development and test patients: a patient's encounters are all on one side."""
    split = GroupShuffleSplit(1, test_size=TEST_SHARE, random_state=SEED + rep)
    return next(split.split(ds.x, y, ds.groups))


DIABETES_CASES = [
    {"step": "target encoding, plain means", "kind": "te-naive"},
    {"step": "target encoding, plain means (boosting)", "kind": "te-naive", "model": "boosting"},
    {"step": "patient grouping", "kind": "group"},
    {"step": "patient grouping (boosting)", "kind": "group", "model": "boosting"},
    {"step": "random oversampling", "kind": "oversample"},
]


def run_diabetes_case(ds: Dataset, case: dict, rep: int, null: bool) -> dict:
    """One repetition of one step on the hospital data. All test sets hold patients unseen in development."""
    rng = np.random.default_rng(SEED + 1000 * rep + (500 if null else 0))
    # under the null the labels are permuted across encounters, which also removes any patient effect
    y = rng.permutation(ds.y) if null else ds.y
    dev, test = diabetes_split(ds, y, rep)
    xd, yd, gd = ds.x.iloc[dev], y[dev], ds.groups[dev]
    xt, yt = ds.x.iloc[test], y[test]
    grouped = kfold(yd, SEED + 7 * rep, gd)
    rowwise = kfold(yd, SEED + 7 * rep)
    model = (lambda: boosting(rep)) if case.get("model") == "boosting" else logistic
    kind = case["kind"]
    if kind == "te-naive":

        def naive():
            return Pipeline([("prep", diabetes_prep("naive")), ("model", model())])

        def crossfit():
            return Pipeline([("prep", diabetes_prep("crossfit", rep)), ("model", model())])

        xl = diabetes_prep("naive").fit_transform(xd, yd)
        return {
            "leaky": fold_aucs(model, xl, yd, grouped),
            "honest": fold_aucs(naive, xd, yd, grouped),
            "test": test_auc(naive, xd, yd, xt, yt),
            "crossfit_cv": fold_aucs(crossfit, xd, yd, grouped),
            "crossfit_test": test_auc(crossfit, xd, yd, xt, yt),
        }

    def crossfit():
        return Pipeline([("prep", diabetes_prep("crossfit", rep)), ("model", model())])

    if kind == "group":
        return {
            "leaky": fold_aucs(crossfit, xd, yd, rowwise),
            "honest": fold_aucs(crossfit, xd, yd, grouped),
            "test": test_auc(crossfit, xd, yd, xt, yt),
        }
    if kind == "oversample":

        def honest():
            return Resampled(diabetes_prep("crossfit", rep), model(), "random", seed=rep)

        pos = np.flatnonzero(yd == 1)
        extra = np.random.default_rng(rep).choice(pos, int((yd == 0).sum() - len(pos)), replace=True)
        idx = np.r_[np.arange(len(yd)), extra]
        xr, yr, gr = xd.iloc[idx].reset_index(drop=True), yd[idx], gd[idx]
        return {
            "leaky": fold_aucs(crossfit, xr, yr, kfold(yr, SEED + 7 * rep, gr)),
            "leaky_rows": fold_aucs(crossfit, xr, yr, kfold(yr, SEED + 7 * rep)),
            "honest": fold_aucs(honest, xd, yd, grouped),
            "test": test_auc(honest, xd, yd, xt, yt),
        }
    raise ValueError(kind)


# --------------------------------------------------------------------------------------------
# Feature-selection leakage on pure noise
# --------------------------------------------------------------------------------------------

SIM_N = (100, 300, 1000, 3000)
SIM_P = (50, 500, 5000)
SIM_K = 10
SIM_REPEATS = 20


def simulate_selection(n: int, p: int, rep: int) -> float:
    """Leaky cross-validated AUC of top-k selection plus logistic regression on Gaussian noise and coin-flip labels."""
    rng = np.random.default_rng(SEED + 31 * rep + n + 7 * p)
    x = rng.standard_normal((n, p))
    y = rng.integers(0, 2, n)
    xl = SelectKBest(f_classif, k=SIM_K).fit_transform(x, y)
    return fold_aucs(logistic, xl, y, kfold(y, SEED + rep))


# --------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------

_DATA: dict[str, Dataset] = {}


def _init() -> None:
    global _DATA
    _DATA = load_all()


def run_task(task: tuple) -> dict:
    kind = task[0]
    if kind == "sim":
        _, n, p, rep = task
        return {"kind": "sim", "n": n, "p": p, "rep": rep, "auc": simulate_selection(n, p, rep)}
    _, name, ci, rep, null = task
    ds = _DATA[name]
    case = DIABETES_CASES[ci] if name == "diabetes" else numeric_cases(name)[ci]
    t0 = time.time()
    res = (run_diabetes_case if name == "diabetes" else run_numeric_case)(ds, case, rep, null)
    return {
        "kind": "case",
        "dataset": name,
        "step": case["step"],
        "rep": rep,
        "null": null,
        "secs": time.time() - t0,
        **res,
    }


def tasks(quick: bool) -> list[tuple]:
    out = []
    for name in ("sonar", "ionosphere", "spambase", "secom", "diabetes"):
        cases = DIABETES_CASES if name == "diabetes" else numeric_cases(name)
        reps = (1 if name == "diabetes" else 2) if quick else REPEATS[name]
        nreps = (1 if name == "diabetes" else 2) if quick else NULL_REPEATS[name]
        for ci, case in enumerate(cases):
            if quick and case.get("model"):
                continue
            for rep in range(reps):
                out.append(("case", name, ci, rep, False))
            if not case.get("model"):
                for rep in range(nreps):
                    out.append(("case", name, ci, rep, True))
    for n in SIM_N:
        for p in SIM_P:
            for rep in range(2 if quick else SIM_REPEATS):
                out.append(("sim", n, p, rep))
    # long tasks first so that the pool stays busy
    out.sort(key=lambda t: 0 if t[0] == "case" and t[1] == "diabetes" else 1)
    return out


BASELINE = "standardisation"


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Mean of a paired difference and its 95% interval over repetitions."""
    d = np.asarray(a, float) - np.asarray(b, float)
    se = d.std(ddof=1) / np.sqrt(len(d))
    return {"mean": float(d.mean()), "lo": float(d.mean() - 1.96 * se), "hi": float(d.mean() + 1.96 * se)}


def decisions(frame: pd.DataFrame) -> dict:
    """What each workflow says a step is worth, against what the test set says, on the same splits.

    For a numeric dataset the comparison is the pipeline with the step against the same pipeline without it (the
    standardisation case: median imputation where needed, scaling, logistic regression), so on SECOM the kNN line is
    kNN against median imputation. The leaky workflow compares two leaky
    estimates, the honest one two honest estimates, and the test column two test AUCs. For the hospital data it is the
    plain encoder against the cross-fitted one, the plain encoder's estimate taken from each workflow.
    """
    out = {}
    for name in ("sonar", "ionosphere", "spambase", "secom"):
        base = frame[(frame.dataset == name) & (frame.step == BASELINE)].set_index("rep")
        for case in numeric_cases(name):
            if case["step"] in (BASELINE, "median imputation"):
                continue
            g = frame[(frame.dataset == name) & (frame.step == case["step"])].set_index("rep").loc[base.index]
            out[f"{name}|{case['step']}"] = {
                "leaky": paired(g["leaky"], base["leaky"]),
                "honest": paired(g["honest"], base["honest"]),
                "test": paired(g["test"], base["test"]),
            }
    for step in ("target encoding, plain means", "target encoding, plain means (boosting)"):
        g = frame[(frame.dataset == "diabetes") & (frame.step == step)]
        out[f"diabetes|{step}"] = {
            "leaky": paired(g["leaky"], g["crossfit_cv"]),
            "honest": paired(g["honest"], g["crossfit_cv"]),
            "test": paired(g["test"], g["crossfit_test"]),
        }
    return out


def summarise(rows: list[dict]) -> dict:
    """Mean and a 95% interval (normal approximation over repetitions) for every dataset, step and null flag."""
    out: dict = {"cases": {}, "sim": {}}
    frame = pd.DataFrame([r for r in rows if r["kind"] == "case"])
    order = [
        (name, case["step"])
        for name in ("sonar", "ionosphere", "spambase", "secom", "diabetes")
        for case in (DIABETES_CASES if name == "diabetes" else numeric_cases(name))
    ]
    rank = {key: i for i, key in enumerate(order)}
    frame["order"] = [rank[(d, s)] for d, s in zip(frame["dataset"], frame["step"], strict=True)]
    frame = frame.sort_values(["null", "order", "rep"], kind="stable")
    for (name, step, null), g in frame.groupby(["dataset", "step", "null"], sort=False):
        entry = {"n": len(g)}
        for col in ("leaky", "honest", "test", "crossfit_cv", "crossfit_test", "leaky_rows"):
            if col in g and g[col].notna().any():
                entry[col] = float(g[col].mean())
        diff = (g["leaky"] - g["honest"]).to_numpy()
        entry["gap"] = float(diff.mean())
        entry["gap_se"] = float(diff.std(ddof=1) / np.sqrt(len(diff))) if len(diff) > 1 else float("nan")
        entry["leaky_minus_test"] = float((g["leaky"] - g["test"]).mean())
        entry["honest_minus_test"] = float((g["honest"] - g["test"]).mean())
        entry["honest_minus_test_se"] = (
            float((g["honest"] - g["test"]).std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else float("nan")
        )
        entry["sd_honest_minus_test"] = float((g["honest"] - g["test"]).std(ddof=1)) if len(g) > 1 else float("nan")
        entry["corr_honest_test"] = float(np.corrcoef(g["honest"], g["test"])[0, 1]) if len(g) > 2 else float("nan")
        entry["test_min"], entry["test_max"] = float(g["test"].min()), float(g["test"].max())
        entry["leaky_min"], entry["leaky_max"] = float(g["leaky"].min()), float(g["leaky"].max())
        entry["secs"] = float(g["secs"].mean())
        out["cases"][f"{name}|{step}|{'null' if null else 'real'}"] = entry
    out["decisions"] = decisions(frame[~frame["null"]])
    sim = pd.DataFrame([r for r in rows if r["kind"] == "sim"])
    for (n, p), g in sim.groupby(["n", "p"]):
        out["sim"][f"{n}|{p}"] = {"mean": float(g["auc"].mean()), "sd": float(g["auc"].std(ddof=1))}
    return out


def print_report(res: dict) -> None:
    """Every number the article uses, recomputed from the per-repetition rows."""
    info = res["info"]
    summary = summarise(res["rows"])
    print("Datasets")
    for name, i in info.items():
        print(f"  {name}: " + ", ".join(f"{k} {round(v, 4) if isinstance(v, float) else v}" for k, v in i.items()))
    print(
        f"\nDesign: {int(100 * (1 - TEST_SHARE))}/{int(100 * TEST_SHARE)} development/test split per repetition, "
        f"{N_FOLDS}-fold cross-validation on development, logistic regression (C = 1) unless stated"
    )
    print("  repetitions with real labels: " + ", ".join(f"{k} {v}" for k, v in REPEATS.items()))
    print("  repetitions with permuted labels: " + ", ".join(f"{k} {v}" for k, v in NULL_REPEATS.items()))
    print("\nCross-validated AUC fitted before the split (leaky) and inside the folds (honest), and test AUC")
    print("  gap = leaky minus honest, mean [95% interval over repetitions]")
    for key, e in summary["cases"].items():
        name, step, kind = key.split("|")
        lo, hi = e["gap"] - 1.96 * e["gap_se"], e["gap"] + 1.96 * e["gap_se"]
        line = (
            f"  {name:10s} {kind:4s} {step:42s} leaky {e['leaky']:.3f}  honest {e['honest']:.3f}  "
            f"test {e['test']:.3f}  gap {e['gap']:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
            f"honest-test {e['honest_minus_test']:+.3f}"
        )
        print(line)
        if "crossfit_cv" in e:
            pad = " " * 18
            print(f"{pad}{'  cross-fitted encoder':42s} cv {e['crossfit_cv']:.3f}  test {e['crossfit_test']:.3f}")
        if "leaky_rows" in e:
            print(f"{' ' * 18}{'  oversampled then row-wise folds':42s} cv {e['leaky_rows']:.3f}")
    print("\nRepetition by repetition, real labels: honest estimate against test AUC")
    print("  sd of (honest - test), correlation of honest with test, range of test and of leaky across repetitions")
    for key, e in summary["cases"].items():
        name, step, kind = key.split("|")
        if kind == "real" and name != "diabetes":
            print(
                f"  {name:10s} {step:42s} sd {e['sd_honest_minus_test']:.3f}  "
                f"correlation {e['corr_honest_test']:+.2f}  "
                f"test {e['test_min']:.3f} to {e['test_max']:.3f}  leaky {e['leaky_min']:.3f} to {e['leaky_max']:.3f}"
            )
    print("\nWhat the step is worth: AUC with the step minus AUC without it, on the same splits")
    print("  hospital rows: plain encoder minus cross-fitted encoder; mean [95% interval over repetitions]")
    for key, e in summary["decisions"].items():
        name, step = key.split("|")
        cells = "  ".join(
            f"{w} {e[w]['mean']:+.3f} [{e[w]['lo']:+.3f}, {e[w]['hi']:+.3f}]" for w in ("leaky", "honest", "test")
        )
        print(f"  {name:10s} {step:42s} {cells}")
    print(f"\nFeature selection on pure noise: top {SIM_K} of p Gaussian features, coin-flip labels, leaky 5-fold AUC")
    print(f"  mean (sd) over {SIM_REPEATS} data sets; the honest value is 0.5 by construction")
    for key, e in summary["sim"].items():
        n, p = key.split("|")
        print(f"  n {n:>4}, p {p:>4}: {e['mean']:.3f} ({e['sd']:.3f})")


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.floating | np.integer):
        return obj.item()
    return obj


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--from-results", action="store_true")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args(argv)
    out_dir = HERE / "results" / ("quick" if args.quick else "")
    if args.from_results:
        print_report(json.loads((out_dir / "results.json").read_text()))
        return 0
    t0 = time.time()
    _init()
    info = {k: v.info for k, v in _DATA.items()}
    todo = tasks(args.quick)
    if args.workers > 1:
        with Pool(args.workers, initializer=_init) as pool:
            rows = list(pool.imap_unordered(run_task, todo, chunksize=1))
    else:
        rows = [run_task(t) for t in todo]
    print(f"{len(rows)} tasks in {time.time() - t0:.0f} s", file=sys.stderr)
    rows.sort(
        key=lambda r: (
            r["kind"],
            r.get("dataset", ""),
            r.get("step", ""),
            r.get("null", False),
            r.get("rep", 0),
            r.get("n", 0),
            r.get("p", 0),
        )
    )
    res = to_jsonable({"info": info, "rows": rows})
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(res))
    print_report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
