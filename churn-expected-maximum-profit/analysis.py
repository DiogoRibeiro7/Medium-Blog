"""Churn models chosen by AUC or by expected maximum profit, on the IBM Telco Customer Churn sample.

Companion to the Medium article on what changes when churn models are judged by the profit of the retention
campaign they drive instead of by the area under the ROC curve. Seven classifiers are fitted with ten repetitions
of stratified five-fold cross-validation on the 7,043 customers of the IBM sample, and their out-of-fold scores
are judged by:

* AUC, Brier score and top-decile lift;
* the expected maximum profit measure for customer churn, EMPC (Verbraken, Verbeke and Baesens 2013), with the
  parameters of the original paper (CLV 200, incentive 10, contact cost 1, acceptance rate Beta(6, 14)), and the
  maximum profit at the mean acceptance rate, MPC;
* the profit of five campaign rules that a team could actually run, because EMPC and MPC choose the threshold
  with the test labels in hand: probability above 0.5, the top 10 per cent, probability above the break-even
  threshold of the profit model (raw and after isotonic calibration on inner cross-validation), and the share
  that was best on inner cross-validation.

It then measures how the ranking of the models changes with the costs of the campaign, what happens when the
value of a customer is proportional to the monthly bill instead of equal for everyone, and whether tuning
hyperparameters on EMPC instead of AUC changes the result.

Usage:
    python analysis.py                 # full study, writes results/ and prints every number in the article
    python analysis.py --quick         # two repetitions and small grids, writes results/quick/
    python analysis.py --from-results  # reprint the report from results/ without recomputing
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import time
import urllib.request
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import special, stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
CONTRACT = HERE.parent / "data_sources" / "ibm-telco-customer-churn.json"

SEED = 20261208
N_REPEATS = 10
N_FOLDS = 5
N_INNER = 5
N_BOOT_PER_REPEAT = 200
TUNE_REPEATS = 3


@dataclass(frozen=True)
class Economics:
    """Parameters of the retention campaign in Verbraken, Verbeke and Baesens (2013).

    A contacted would-be churner accepts the offer with probability gamma and is retained, which is worth
    ``clv - incentive``; a contacted churner who declines costs ``contact``; a contacted customer who was not going
    to leave takes the incentive anyway. gamma follows Beta(alpha, beta).
    """

    clv: float = 200.0
    incentive: float = 10.0
    contact: float = 1.0
    alpha: float = 6.0
    beta: float = 14.0

    @property
    def gamma(self) -> float:
        """Mean acceptance rate."""
        return self.alpha / (self.alpha + self.beta)

    def gain(self, gamma: float | None = None) -> float:
        """Expected profit of contacting one would-be churner."""
        g = self.gamma if gamma is None else gamma
        return g * (self.clv - self.incentive) - self.contact

    @property
    def cost(self) -> float:
        """Cost of contacting one customer who was not going to leave."""
        return self.incentive + self.contact

    @property
    def threshold(self) -> float:
        """Churn probability above which contacting a customer pays, at the mean acceptance rate."""
        return self.cost / (self.gain() + self.cost)


BASE = Economics()

CATEGORICAL = (
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
)
NUMERIC = ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges")


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    """Hexadecimal SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def fetch(cache: Path = CACHE, contract: Path = CONTRACT) -> bytes:
    """The pinned CSV, downloaded once into ``cache`` and checked against the contract's size and SHA-256."""
    spec = json.loads(contract.read_text())["files"][0]
    path = cache / Path(spec["path"]).name
    body = path.read_bytes() if path.exists() else b""
    if len(body) != spec["bytes"] or sha256_bytes(body) != spec["sha256"]:
        try:
            body = urllib.request.urlopen(spec["url"], timeout=120).read()
        except Exception as exc:
            raise RuntimeError(f"download of {spec['url']} failed: {exc}") from exc
        if len(body) != spec["bytes"] or sha256_bytes(body) != spec["sha256"]:
            raise RuntimeError(f"{spec['url']}: got {len(body)} bytes, sha256 {sha256_bytes(body)}")
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    return body


@dataclass
class Customers:
    """The sample as model inputs: a structured array of features, the churn label and the monthly bill."""

    x: np.ndarray  # structured array, one field per column
    y: np.ndarray  # 1 = churned in the last month
    monthly: np.ndarray
    blank_total: int  # TotalCharges left blank (all customers with tenure 0), set to 0

    @property
    def n(self) -> int:
        return len(self.y)


def parse(body: bytes) -> Customers:
    """Parse the IBM CSV. Blank TotalCharges, which occur only at tenure 0, are set to 0 and counted."""
    rows = list(csv.DictReader(io.StringIO(body.decode("utf-8"))))
    blank = 0
    for r in rows:
        if r["TotalCharges"].strip() == "":
            if r["tenure"] != "0":
                raise ValueError(f"blank TotalCharges with tenure {r['tenure']}")
            r["TotalCharges"] = "0"
            blank += 1
    dtype = [(c, object) for c in CATEGORICAL] + [(c, float) for c in NUMERIC]
    x = np.array([tuple(r[c] for c in CATEGORICAL) + tuple(float(r[c]) for c in NUMERIC) for r in rows], dtype=dtype)
    y = np.array([{"Yes": 1, "No": 0}[r["Churn"]] for r in rows], dtype=np.int8)
    return Customers(x, y, x["MonthlyCharges"].astype(float), blank)


def to_matrix(x: np.ndarray) -> np.ndarray:
    """Object matrix with the categorical columns first, then the numeric ones."""
    return np.column_stack([x[c] for c in CATEGORICAL] + [x[c].astype(float) for c in NUMERIC]).astype(object)


# --------------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------------


def preprocessor() -> ColumnTransformer:
    """One-hot encoding of the 15 categorical columns and standardisation of the 4 numeric ones."""
    k = len(CATEGORICAL)
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(range(k))),
            ("num", StandardScaler(), list(range(k, k + len(NUMERIC)))),
        ]
    )


def model_zoo(seed: int = SEED) -> dict[str, Pipeline]:
    """The seven classifiers, each behind the same preprocessing."""
    learners = {
        "logistic": LogisticRegression(C=1.0, max_iter=5000),
        "boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15, early_stopping=False, random_state=seed
        ),
        "boosting-default": HistGradientBoostingClassifier(early_stopping=False, random_state=seed),
        "forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1),
        "tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=seed),
        "knn": KNeighborsClassifier(n_neighbors=50),
        "naive-bayes": GaussianNB(),
    }
    return {k: Pipeline([("prep", preprocessor()), ("model", m)]) for k, m in learners.items()}


MODELS = tuple(model_zoo())
LABELS = {
    "logistic": "Logistic regression",
    "boosting": "Gradient boosting, tuned",
    "boosting-default": "Gradient boosting, defaults",
    "forest": "Random forest",
    "tree": "Decision tree",
    "knn": "k nearest neighbours",
    "naive-bayes": "Naive Bayes",
}


# --------------------------------------------------------------------------------------------
# Profit measures
# --------------------------------------------------------------------------------------------


def roc_points(score: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """True and false positive rates of contacting everyone above each distinct score, from nobody to everybody.

    Tied scores move together, so the curve has one point per distinct score plus the origin.
    """
    order = np.argsort(-score, kind="mergesort")
    s, t = score[order], y[order].astype(float)
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp = np.r_[0.0, np.cumsum(t)[last]]
    fp = np.r_[0.0, (last + 1) - np.cumsum(t)[last]]
    return tp / t.sum(), fp / (len(t) - t.sum())


def profit_lines(tpr: np.ndarray, fpr: np.ndarray, prior: float, econ: Economics) -> tuple[np.ndarray, np.ndarray]:
    """Slope and intercept in gamma of the profit per customer at each ROC point.

    P_k(gamma) = prior TPR_k (gamma (CLV - d) - f) - (1 - prior) FPR_k (d + f).
    """
    slope = prior * tpr * (econ.clv - econ.incentive)
    intercept = -prior * tpr * econ.contact - (1 - prior) * fpr * econ.cost
    return slope, intercept


def upper_envelope(slope: np.ndarray, intercept: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the lines on the upper envelope over gamma in [0, 1], and the gamma where each starts.

    The envelope of lines is convex. Lines are swept by increasing slope (ties keep the higher intercept),
    keeping a stack of lines that are maximal somewhere; the result is clipped to [0, 1].
    """
    order = np.lexsort((-intercept, slope))
    keep: list[int] = []
    for i in order:
        if keep and slope[keep[-1]] == slope[i]:
            continue  # same slope, lower or equal intercept
        while len(keep) >= 2:
            a, b = keep[-2], keep[-1]
            # b is useless if line i overtakes a no later than b does
            x_ab = (intercept[a] - intercept[b]) / (slope[b] - slope[a])
            x_ai = (intercept[a] - intercept[i]) / (slope[i] - slope[a])
            if x_ai <= x_ab:
                keep.pop()
            else:
                break
        keep.append(int(i))
    lines = np.array(keep)
    starts = np.r_[
        -np.inf, [(intercept[a] - intercept[b]) / (slope[b] - slope[a]) for a, b in zip(lines, lines[1:], strict=False)]
    ]
    inside = np.r_[starts[1:], np.inf] > 0.0  # line still maximal somewhere after gamma = 0
    inside &= starts < 1.0
    lines, starts = lines[inside], np.clip(starts[inside], 0.0, 1.0)
    starts[0] = 0.0
    return lines, starts


def beta_moments(lo: np.ndarray, hi: np.ndarray, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Probability and first partial moment of Beta(a, b) on each interval [lo, hi]."""
    m0 = special.betainc(a, b, hi) - special.betainc(a, b, lo)
    m1 = a / (a + b) * (special.betainc(a + 1, b, hi) - special.betainc(a + 1, b, lo))
    return m0, m1


@dataclass
class ProfitSummary:
    """EMPC and MPC of one set of scores."""

    empc: float  # expected maximum profit per customer
    empc_share: float  # expected share of customers contacted at the profit-maximising threshold
    mpc: float  # maximum profit per customer at the mean acceptance rate
    mpc_share: float


def profit_measures(score: np.ndarray, y: np.ndarray, econ: Economics = BASE) -> ProfitSummary:
    """EMPC by exact integration of the upper envelope against the Beta density, and MPC at the mean gamma."""
    prior = float(y.mean())
    tpr, fpr = roc_points(score, y)
    slope, intercept = profit_lines(tpr, fpr, prior, econ)
    lines, starts = upper_envelope(slope, intercept)
    ends = np.r_[starts[1:], 1.0]
    m0, m1 = beta_moments(starts, ends, econ.alpha, econ.beta)
    empc = float(np.sum(slope[lines] * m1 + intercept[lines] * m0))
    share = prior * tpr + (1 - prior) * fpr
    empc_share = float(np.sum(share[lines] * m0))
    values = slope * econ.gamma + intercept
    k = int(np.argmax(values))
    return ProfitSummary(empc, empc_share, float(values[k]), float(share[k]))


def empc_quadrature(score: np.ndarray, y: np.ndarray, econ: Economics = BASE, nodes: int = 4000) -> float:
    """EMPC by brute force: best ROC point at each of many gamma values, Gauss-Legendre weights. For tests."""
    prior = float(y.mean())
    tpr, fpr = roc_points(score, y)
    slope, intercept = profit_lines(tpr, fpr, prior, econ)
    g, w = np.polynomial.legendre.leggauss(nodes)
    g, w = (g + 1) / 2, w / 2
    best = np.max(np.outer(g, slope) + intercept, axis=1)
    return float(np.sum(w * best * stats.beta.pdf(g, econ.alpha, econ.beta)))


def campaign_profit(contact: np.ndarray, y: np.ndarray, econ: Economics = BASE, gain=None) -> float:
    """Profit per customer of contacting the flagged customers, at the mean acceptance rate.

    ``gain`` may give a customer-specific value of retaining a churner; the default is the economics' gain.
    """
    g = econ.gain() if gain is None else gain
    per = np.where(y == 1, g, -econ.cost)
    return float(np.sum(per * contact) / len(y))


def top_share(score: np.ndarray, share: float) -> np.ndarray:
    """Flag the ``share`` of customers with the highest scores (ties broken by position)."""
    k = int(round(share * len(score)))
    flag = np.zeros(len(score), dtype=bool)
    flag[np.argsort(-score, kind="mergesort")[:k]] = True
    return flag


def best_share(score: np.ndarray, y: np.ndarray, econ: Economics = BASE) -> float:
    """Share of customers that maximises profit at the mean acceptance rate, contacted from the top score down."""
    order = np.argsort(-score, kind="mergesort")
    per = np.where(y[order] == 1, econ.gain(), -econ.cost)
    cum = np.r_[0.0, np.cumsum(per)]
    return float(np.argmax(cum) / len(y))


SHARES = np.round(np.arange(0.05, 1.0001, 0.05), 2)


def profit_at_shares(score: np.ndarray, y: np.ndarray, shares: np.ndarray, econ: Economics = BASE) -> np.ndarray:
    """Profit per customer, at the mean acceptance rate, of contacting each share from the top score down."""
    order = np.argsort(-score, kind="mergesort")
    per = np.where(y[order] == 1, econ.gain(), -econ.cost)
    cum = np.r_[0.0, np.cumsum(per)] / len(y)
    return cum[np.round(shares * len(y)).astype(int)]


def brier(p: np.ndarray, y: np.ndarray) -> float:
    """Mean squared error of the probabilities."""
    return float(np.mean((p - y) ** 2))


def top_lift(score: np.ndarray, y: np.ndarray, share: float = 0.1) -> float:
    """Churn rate among the top ``share`` of scores divided by the overall churn rate."""
    return float(y[top_share(score, share)].mean() / y.mean())


# --------------------------------------------------------------------------------------------
# Cross-validation
# --------------------------------------------------------------------------------------------


def inner_scores(model: Pipeline, x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Out-of-fold probabilities on the training part of an outer fold."""
    out = np.empty(len(y))
    for tr, te in StratifiedKFold(N_INNER, shuffle=True, random_state=seed).split(x, y):
        out[te] = clone(model).fit(x[tr], y[tr]).predict_proba(x[te])[:, 1]
    return out


def run_fold(task: tuple) -> dict:
    """Fit every model on one outer training fold and return its test-fold scores and campaign inputs."""
    repeat, fold, train, test, x, y = task
    out = {"repeat": repeat, "fold": fold, "test": test, "models": {}}
    for name, model in model_zoo().items():
        fitted = clone(model).fit(x[train], y[train])
        p = fitted.predict_proba(x[test])[:, 1]
        inner = inner_scores(model, x[train], y[train], seed=SEED + 1000 * repeat + fold)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(inner, y[train])
        out["models"][name] = {
            "p": p,
            "p_cal": iso.predict(p),
            "share": best_share(inner, y[train]),
        }
    return out


@dataclass
class Repeat:
    """Out-of-fold results of one cross-validation repetition for one model."""

    p: np.ndarray
    p_cal: np.ndarray
    flags: dict[str, np.ndarray]  # campaign rule -> contacted customers


RULES = ("half", "top10", "breakeven", "breakeven-cal", "inner-share")
RULE_LABELS = {
    "half": "probability above 0.5",
    "top10": "top 10 per cent",
    "breakeven": f"probability above the break-even {BASE.threshold:.3f}",
    "breakeven-cal": "calibrated probability above the break-even",
    "inner-share": "share that was best on inner cross-validation",
}


def assemble(folds: list[dict], n: int) -> dict[str, list[Repeat]]:
    """Out-of-fold scores and campaign flags for every repetition and model."""
    repeats = sorted({f["repeat"] for f in folds})
    out: dict[str, list[Repeat]] = {m: [] for m in MODELS}
    for r in repeats:
        for m in MODELS:
            p, pc = np.empty(n), np.empty(n)
            flags = {k: np.zeros(n, dtype=bool) for k in RULES}
            for f in (f for f in folds if f["repeat"] == r):
                d, te = f["models"][m], f["test"]
                p[te], pc[te] = d["p"], d["p_cal"]
                flags["top10"][te] = top_share(d["p"], 0.10)
                flags["inner-share"][te] = top_share(d["p"], d["share"])
            flags["half"] = p > 0.5
            flags["breakeven"] = p > BASE.threshold
            flags["breakeven-cal"] = pc > BASE.threshold
            out[m].append(Repeat(p, pc, flags))
    return out


def cross_validate(x: np.ndarray, y: np.ndarray, repeats: int, workers: int) -> dict[str, list[Repeat]]:
    """Repeated stratified K-fold over all models."""
    tasks = []
    for r in range(repeats):
        for k, (tr, te) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED + r).split(x, y)):
            tasks.append((r, k, tr, te, x, y))
    if workers > 1:
        with Pool(workers) as pool:
            folds = pool.map(run_fold, tasks)
    else:
        folds = [run_fold(t) for t in tasks]
    return assemble(folds, len(y))


# --------------------------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------------------------


def summarise(cv: dict[str, list[Repeat]], y: np.ndarray) -> dict:
    """Per-model metrics, averaged over repetitions, with their range across repetitions."""
    out = {}
    for m, reps in cv.items():
        rows = []
        for rep in reps:
            pm = profit_measures(rep.p, y)
            row = {
                "auc": roc_auc_score(y, rep.p),
                "brier": brier(rep.p, y),
                "brier_cal": brier(rep.p_cal, y),
                "lift10": top_lift(rep.p, y),
                "empc": pm.empc,
                "empc_share": pm.empc_share,
                "mpc": pm.mpc,
                "mpc_share": pm.mpc_share,
                "mean_p": float(rep.p.mean()),
                "curve": profit_at_shares(rep.p, y, SHARES).tolist(),
            }
            for k, flag in rep.flags.items():
                row[f"profit_{k}"] = campaign_profit(flag, y)
                row[f"share_{k}"] = float(flag.mean())
            rows.append(row)
        out[m] = {k: [r[k] for r in rows] for k in rows[0]}
    return out


def paired_bootstrap(
    cv: dict[str, list[Repeat]], y: np.ndarray, pairs: list[tuple[str, str]], seed: int, per_repeat: int
) -> dict:
    """Bootstrap of customers, ``per_repeat`` resamples within each repetition, for paired differences.

    For each pair (a, b) the differences a - b in AUC, EMPC and the profit of the calibrated break-even rule.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    out = {f"{a}|{b}": {"auc": [], "empc": [], "profit": []} for a, b in pairs}
    reps = len(next(iter(cv.values())))
    for r in range(reps):
        for _ in range(per_repeat):
            idx = rng.integers(0, n, n)
            yb = y[idx]
            cache = {}
            for m in {m for pair in pairs for m in pair}:
                rep = cv[m][r]
                pb = rep.p[idx]
                cache[m] = (
                    roc_auc_score(yb, pb),
                    profit_measures(pb, yb).empc,
                    campaign_profit(rep.flags["breakeven-cal"][idx], yb),
                )
            for a, b in pairs:
                d = out[f"{a}|{b}"]
                d["auc"].append(cache[a][0] - cache[b][0])
                d["empc"].append(cache[a][1] - cache[b][1])
                d["profit"].append(cache[a][2] - cache[b][2])
    return out


def sensitivity(cv: dict[str, list[Repeat]], y: np.ndarray, incentives, gammas) -> dict:
    """EMPC of every model and the share contacted, over a grid of incentives and mean acceptance rates."""
    out = {}
    for d in incentives:
        for g in gammas:
            econ = Economics(incentive=d, alpha=20 * g, beta=20 * (1 - g))
            cell = {}
            for m, reps in cv.items():
                res = [profit_measures(rep.p, y, econ) for rep in reps]
                cell[m] = {
                    "empc": float(np.mean([r.empc for r in res])),
                    "share": float(np.mean([r.empc_share for r in res])),
                }
            out[f"{d}|{g}"] = cell
    return out


def rules_across_economics(cv: dict[str, list[Repeat]], y: np.ndarray, model: str, incentives, gammas) -> dict:
    """Profit of the fixed rules and of the break-even rule in every cell of the economics grid, for one model.

    The 0.5 and top-10% rules do not depend on the economics; the break-even rule uses each cell's threshold on
    calibrated probabilities. MPC (the best share, chosen with the labels) is the reference.
    """
    out = {}
    for d in incentives:
        for g in gammas:
            econ = Economics(incentive=d, alpha=20 * g, beta=20 * (1 - g))
            rows = []
            for rep in cv[model]:
                be = rep.p_cal > econ.threshold
                rows.append(
                    {
                        "mpc": profit_measures(rep.p, y, econ).mpc,
                        "half": campaign_profit(rep.flags["half"], y, econ),
                        "top10": campaign_profit(rep.flags["top10"], y, econ),
                        "breakeven": campaign_profit(be, y, econ),
                        "breakeven_share": float(be.mean()),
                        "everyone": campaign_profit(np.ones(len(y), dtype=bool), y, econ),
                    }
                )
            out[f"{d}|{g}"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            out[f"{d}|{g}"]["threshold"] = econ.threshold
    return out


def acceptance_misspecified(cv: dict[str, list[Repeat]], y: np.ndarray, model: str, gammas) -> dict:
    """Profit when the campaign is planned with one acceptance rate and the true rate is another.

    The share contacted comes from the break-even threshold of the planned rate, applied to calibrated
    probabilities; profit is evaluated at the true rate. Incentive 10, contact cost 1, CLV 200.
    """
    out = {}
    for planned in gammas:
        econ_p = Economics(alpha=20 * planned, beta=20 * (1 - planned))
        for true in gammas:
            econ_t = Economics(alpha=20 * true, beta=20 * (1 - true))
            vals, best, share = [], [], []
            for rep in cv[model]:
                flag = rep.p_cal > econ_p.threshold
                vals.append(campaign_profit(flag, y, econ_t))
                best.append(campaign_profit(rep.p_cal > econ_t.threshold, y, econ_t))
                share.append(float(flag.mean()))
            out[f"{planned}|{true}"] = {
                "profit": float(np.mean(vals)),
                "right": float(np.mean(best)),
                "share": float(np.mean(share)),
            }
    return out


def value_weighted(cv: dict[str, list[Repeat]], y: np.ndarray, monthly: np.ndarray, model: str) -> dict:
    """Targeting by churn probability or by expected profit when a customer's value follows the monthly bill.

    The value of a retained churner is CLV_i = 200 x bill_i / mean bill, so the average value equals the
    paper's 200; incentive and contact cost stay fixed. Rules: break-even probability with the average value,
    positive expected profit with the customer's own value, and the best share of customers contacted in each
    ranking (the oracle, chosen with the labels).
    """
    econ = BASE
    clv = econ.clv * monthly / monthly.mean()
    gain_i = econ.gamma * (clv - econ.incentive) - econ.contact
    rows = []
    for rep in cv[model]:
        p = rep.p_cal
        ev = p * gain_i - (1 - p) * econ.cost
        uniform = p > econ.threshold
        own = ev > 0
        res = {
            "uniform": campaign_profit(uniform, y, gain=gain_i),
            "uniform_share": float(uniform.mean()),
            "own": campaign_profit(own, y, gain=gain_i),
            "own_share": float(own.mean()),
            "overlap": float((uniform & own).sum() / max(1, (uniform | own).sum())),
        }
        for key, score in (("oracle_p", rep.p), ("oracle_ev", ev)):
            order = np.argsort(-score, kind="mergesort")
            per = np.where(y[order] == 1, gain_i[order], -econ.cost)
            cum = np.r_[0.0, np.cumsum(per)]
            res[key] = float(cum.max() / len(y))
            res[key + "_share"] = float(np.argmax(cum) / len(y))
        rows.append(res)
    churners = y == 1
    return {
        "rows": {k: [r[k] for r in rows] for k in rows[0]},
        "bill_quartiles": [float(q) for q in np.quantile(monthly, [0.25, 0.5, 0.75])],
        "bill_churn_corr": float(stats.pointbiserialr(y, monthly).statistic),
        "bill_mean_churners": float(monthly[churners].mean()),
        "bill_mean_stayers": float(monthly[~churners].mean()),
        "value_share_top_quarter": float(
            np.sort(clv[churners])[::-1][: churners.sum() // 4].sum() / clv[churners].sum()
        ),
    }


# --------------------------------------------------------------------------------------------
# Tuning on AUC or on EMPC
# --------------------------------------------------------------------------------------------


def tuning_grids(seed: int = SEED) -> dict[str, list[tuple[str, Pipeline]]]:
    """Hyperparameter grids for the logistic regression (C) and the boosting model (rate and leaves)."""
    logit = [
        (f"C={c:g}", Pipeline([("prep", preprocessor()), ("model", LogisticRegression(C=c, max_iter=5000))]))
        for c in np.logspace(-3, 2, 11)
    ]
    boost = [
        (
            f"rate={lr:g},leaves={leaves}",
            Pipeline(
                [
                    ("prep", preprocessor()),
                    (
                        "model",
                        HistGradientBoostingClassifier(
                            learning_rate=lr,
                            max_iter=200,
                            max_leaf_nodes=leaves,
                            early_stopping=False,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
        )
        for lr in (0.03, 0.1, 0.3)
        for leaves in (4, 8, 16, 31)
    ]
    return {"logistic": logit, "boosting": boost}


def run_tuning_fold(task: tuple) -> dict:
    """Choose each grid's configuration on inner cross-validation by AUC and by EMPC, then score both."""
    repeat, fold, train, test, x, y, grid_name = task
    grid = tuning_grids()[grid_name]
    inner_auc, inner_empc, test_p = [], [], []
    for _, model in grid:
        inner = inner_scores(model, x[train], y[train], seed=SEED + 7000 + 1000 * repeat + fold)
        inner_auc.append(roc_auc_score(y[train], inner))
        inner_empc.append(profit_measures(inner, y[train]).empc)
        test_p.append(clone(model).fit(x[train], y[train]).predict_proba(x[test])[:, 1])
    a, e = int(np.argmax(inner_auc)), int(np.argmax(inner_empc))
    return {
        "repeat": repeat,
        "test": test,
        "grid": grid_name,
        "by_auc": a,
        "by_empc": e,
        "p_auc": test_p[a],
        "p_empc": test_p[e],
    }


def tune(x: np.ndarray, y: np.ndarray, repeats: int, workers: int) -> dict:
    """Nested cross-validation: outer folds score the configuration chosen by each criterion."""
    tasks = []
    for g in ("logistic", "boosting"):
        for r in range(repeats):
            split = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED + 500 + r)
            for k, (tr, te) in enumerate(split.split(x, y)):
                tasks.append((r, k, tr, te, x, y, g))
    if workers > 1:
        with Pool(workers) as pool:
            folds = pool.map(run_tuning_fold, tasks)
    else:
        folds = [run_tuning_fold(t) for t in tasks]
    names = {g: [n for n, _ in grid] for g, grid in tuning_grids().items()}
    out = {}
    for g in ("logistic", "boosting"):
        rows, picks = [], {"auc": [], "empc": []}
        for r in range(repeats):
            pa, pe = np.empty(len(y)), np.empty(len(y))
            for f in (f for f in folds if f["grid"] == g and f["repeat"] == r):
                pa[f["test"]], pe[f["test"]] = f["p_auc"], f["p_empc"]
                picks["auc"].append(names[g][f["by_auc"]])
                picks["empc"].append(names[g][f["by_empc"]])
            rows.append(
                {
                    "auc_by_auc": roc_auc_score(y, pa),
                    "auc_by_empc": roc_auc_score(y, pe),
                    "empc_by_auc": profit_measures(pa, y).empc,
                    "empc_by_empc": profit_measures(pe, y).empc,
                }
            )
        out[g] = {
            "rows": {k: [r[k] for r in rows] for k in rows[0]},
            "picks": picks,
            "same": float(np.mean([a == b for a, b in zip(picks["auc"], picks["empc"], strict=True)])),
        }
    return out


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def mean_range(v) -> str:
    v = np.asarray(v, dtype=float)
    return f"{v.mean():.3f} ({v.min():.3f} to {v.max():.3f})"


def ci(v) -> str:
    v = np.asarray(v, dtype=float)
    lo, hi = np.quantile(v, [0.025, 0.975])
    return f"{v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"


def print_report(res: dict) -> None:
    """Every number used in the article."""
    data, s, boot, sens, vw, tn = (
        res["data"],
        res["summary"],
        res["bootstrap"],
        res["sensitivity"],
        res["value"],
        res["tuning"],
    )
    print("IBM Telco Customer Churn sample")
    print(f"  customers {data['n']}, churned {data['churned']} ({data['churn_rate']:.4f})")
    print(f"  blank TotalCharges set to 0: {data['blank_total']} (all tenure 0)")
    print(f"  cross-validation: {data['repeats']} repetitions of stratified {N_FOLDS}-fold, inner {N_INNER}-fold")
    e = BASE
    print("\nCampaign economics (Verbraken, Verbeke and Baesens 2013)")
    print(
        f"  CLV {e.clv:g}, incentive {e.incentive:g}, contact cost {e.contact:g}, gamma ~ Beta({e.alpha:g}, {e.beta:g})"
    )
    print(
        f"  mean gamma {e.gamma:.2f}, gain per contacted churner {e.gain():.2f}, cost per contacted stayer {e.cost:.2f}"
    )
    print(f"  break-even churn probability {e.threshold:.4f}")
    print(f"  profit of contacting everybody {data['all_profit']:.3f}, perfect targeting {data['perfect_profit']:.3f}")
    print(f"  perfect-targeting EMPC {data['perfect_empc']:.3f}")
    s0 = res["summary"]
    for m in MODELS:
        e_m = np.mean(s0[m]["empc"])
        cap = (e_m - data["all_profit"]) / (data["perfect_empc"] - data["all_profit"])
        print(
            f"  {m}: EMPC above contacting everybody {e_m - data['all_profit']:.3f}, share of the perfect gap {cap:.3f}"
        )

    print("\nModels: mean (range over repetitions)")
    for m in MODELS:
        r = s[m]
        print(f"  {LABELS[m]}")
        print(f"    AUC {mean_range(r['auc'])}")
        print(f"    Brier {mean_range(r['brier'])}, after isotonic calibration {mean_range(r['brier_cal'])}")
        print(f"    mean predicted probability {np.mean(r['mean_p']):.3f}, top-decile lift {mean_range(r['lift10'])}")
        print(f"    EMPC {mean_range(r['empc'])}, expected share contacted {mean_range(r['empc_share'])}")
        print(f"    MPC at gamma 0.3 {mean_range(r['mpc'])}, share {mean_range(r['mpc_share'])}")
        for k in RULES:
            print(f"    rule {k:14s} profit {mean_range(r['profit_' + k])}, share {mean_range(r['share_' + k])}")

    print("\nProfit per customer against the share contacted from the top score down, mean over repetitions")
    print("  shares: " + " ".join(f"{v:.2f}" for v in SHARES))
    for m in MODELS:
        curve = np.mean(np.array(s[m]["curve"]), axis=0)
        print(f"  {m:16s} " + " ".join(f"{v:.2f}" for v in curve))
    curve = np.mean(np.array(s["logistic"]["curve"]), axis=0)
    near = SHARES[curve >= curve.max() - 0.25]
    print(f"  logistic: within 0.25 of its best grid value for shares {near.min():.2f} to {near.max():.2f}")

    auc_m = np.array([np.mean(s[m]["auc"]) for m in MODELS])
    empc_m = np.array([np.mean(s[m]["empc"]) for m in MODELS])
    tau = stats.kendalltau(auc_m, empc_m).statistic

    def ranks(key: str) -> dict[str, int]:
        ordered = sorted(MODELS, key=lambda m: -np.mean(s[m][key]))
        return {m: ordered.index(m) + 1 for m in MODELS}

    keys = ["auc", "empc"] + ["profit_" + k for k in RULES]
    table = {k: ranks(k) for k in keys}
    print("\nRanks of the models (1 = best) by AUC, EMPC and the profit of each rule: " + ", ".join(keys))
    for m in MODELS:
        print(f"  {m:16s} " + " ".join(f"{table[k][m]}" for k in keys))
    print(f"  Kendall tau between mean AUC and mean EMPC over the seven models {tau:.3f}")
    reps = len(s[MODELS[0]]["auc"])
    best_auc = [max(MODELS, key=lambda m, i=i: s[m]["auc"][i]) for i in range(reps)]
    best_empc = [max(MODELS, key=lambda m, i=i: s[m]["empc"][i]) for i in range(reps)]
    for m in MODELS:
        print(f"  {m:16s} best by AUC in {best_auc.count(m)} and by EMPC in {best_empc.count(m)} of {reps} repetitions")
    same = sum(a == b for a, b in zip(best_auc, best_empc, strict=True))
    print(f"  repetitions where the same model wins both: {same} of {reps}")
    spread_model = max(empc_m) - min(empc_m)
    print(f"  EMPC spread between best and worst model {spread_model:.3f}")
    rule_profits = {k: np.array([np.mean(s[m]["profit_" + k]) for m in MODELS]) for k in RULES}
    for m in MODELS:
        vals = [np.mean(s[m]["profit_" + k]) for k in RULES] + [np.mean(s[m]["mpc"])]
        print(f"  {m}: spread between campaign rules (incl. MPC) {max(vals) - min(vals):.3f}")
    print(
        f"  spread between models for each rule: {', '.join(f'{k} {np.ptp(v):.3f}' for k, v in rule_profits.items())}"
    )

    print("\nPaired bootstrap differences, mean [95% interval], 2,000 resamples pooled over repetitions")
    for pair, d in boot.items():
        a, b = pair.split("|")
        print(
            f"  {a} minus {b}: AUC {ci(d['auc'])}, EMPC {ci(d['empc'])}, calibrated break-even profit {ci(d['profit'])}"
        )

    print("\nSensitivity: EMPC of each model, CLV 200, contact 1, gamma ~ Beta(20g, 20(1-g))")
    print("  models in order: " + ", ".join(MODELS))
    agree = 0
    for key, cell in sens.items():
        d, g = key.split("|")
        best = max(cell, key=lambda m: cell[m]["empc"])
        rank = sorted(cell, key=lambda m: -cell[m]["empc"]).index("logistic") + 1
        gap = cell[best]["empc"] - cell["logistic"]["empc"]
        agree += best == "logistic"
        print(
            f"  incentive {d:>2}, mean gamma {g}: EMPC "
            + " ".join(f"{cell[m]['empc']:.3f}" for m in MODELS)
            + f"; best share {cell[best]['share']:.3f}; logistic rank {rank}, gap {gap:.3f}"
        )
    print(f"  cells where logistic regression is also EMPC-best: {agree} of {len(sens)}")

    print("\nCampaign rules across the economics grid (logistic regression; profit per customer)")
    for key, c in res["rules_grid"].items():
        d, g = key.split("|")
        print(
            f"  incentive {d:>2}, mean gamma {g}: threshold {c['threshold']:.3f}, MPC {c['mpc']:6.3f}, "
            f"break-even {c['breakeven']:6.3f} (share {c['breakeven_share']:.3f}), top 10% {c['top10']:6.3f}, "
            f"p>0.5 {c['half']:6.3f}, everyone {c['everyone']:7.3f}"
        )
    print("\nAcceptance rate planned against true (logistic, calibrated, incentive 10): profit, regret, share")
    for key, c in res["misspecified"].items():
        planned, true = key.split("|")
        print(
            f"  planned {planned}, true {true}: profit {c['profit']:6.3f}, regret {c['right'] - c['profit']:6.3f}, "
            f"share {c['share']:.3f}"
        )
    print(f"\nValue proportional to the monthly bill ({vw['model']}, calibrated probabilities, mean gamma 0.3)")
    print(f"  monthly bill quartiles {', '.join(f'{q:.2f}' for q in vw['bill_quartiles'])}")
    print(f"  mean bill churners {vw['bill_mean_churners']:.2f}, stayers {vw['bill_mean_stayers']:.2f}")
    print(f"  point-biserial correlation of churn and bill {vw['bill_churn_corr']:.3f}")
    print(f"  share of churners' value held by the top quarter of churners {vw['value_share_top_quarter']:.3f}")
    rows = vw["rows"]
    for k in ("uniform", "own", "oracle_p", "oracle_ev"):
        print(f"  {k:9s} profit {mean_range(rows[k])}, share {mean_range(rows[k + '_share'])}")
    print(f"  overlap (Jaccard) of the uniform and own-value contact lists {mean_range(rows['overlap'])}")

    print(f"\nTuning on AUC or on EMPC, nested cross-validation, {TUNE_REPEATS} repetitions")
    for g, t in tn.items():
        r = t["rows"]
        print(f"  {g}")
        print(f"    AUC: chosen by AUC {mean_range(r['auc_by_auc'])}, by EMPC {mean_range(r['auc_by_empc'])}")
        print(f"    EMPC: chosen by AUC {mean_range(r['empc_by_auc'])}, by EMPC {mean_range(r['empc_by_empc'])}")
        print(f"    same configuration chosen in {t['same']:.2f} of outer folds")
        names = [n for n, _ in tuning_grids()[g]]
        for crit in ("auc", "empc"):
            picks = ", ".join(f"{n} {t['picks'][crit].count(n)}" for n in names)
            print(f"    configurations chosen by {crit}: {picks}")


# --------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------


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
    cust = parse(fetch())
    x, y = to_matrix(cust.x), cust.y
    repeats = 2 if args.quick else N_REPEATS
    cv = cross_validate(x, y, repeats, args.workers)
    print(f"cross-validation done in {time.time() - t0:.0f} s", file=sys.stderr)

    summary = summarise(cv, y)
    auc_best = max(MODELS, key=lambda m: np.mean(summary[m]["auc"]))
    pairs = [(m, auc_best) for m in MODELS if m != auc_best]
    boot = paired_bootstrap(cv, y, pairs, seed=SEED + 1, per_repeat=20 if args.quick else N_BOOT_PER_REPEAT)
    print(f"bootstrap done in {time.time() - t0:.0f} s", file=sys.stderr)

    incentives = (2, 5, 10, 20, 40)
    gammas = (0.1, 0.2, 0.3, 0.4, 0.5)
    sens = sensitivity(cv, y, incentives, gammas)
    empc_best = max(MODELS, key=lambda m: np.mean(summary[m]["empc"]))
    rules_grid = rules_across_economics(cv, y, empc_best, incentives, gammas)
    misspecified = acceptance_misspecified(cv, y, empc_best, gammas)
    vw = value_weighted(cv, y, cust.monthly, empc_best)
    vw["model"] = empc_best
    tuning = tune(x, y, 1 if args.quick else TUNE_REPEATS, args.workers)
    print(f"tuning done in {time.time() - t0:.0f} s", file=sys.stderr)

    churn = cust.y == 1
    perfect = profit_measures(churn.astype(float), cust.y)
    res = {
        "data": {
            "n": cust.n,
            "churned": int(churn.sum()),
            "churn_rate": float(churn.mean()),
            "blank_total": cust.blank_total,
            "repeats": repeats,
            "all_profit": campaign_profit(np.ones(cust.n, dtype=bool), cust.y),
            "perfect_profit": campaign_profit(churn, cust.y),
            "perfect_empc": perfect.empc,
        },
        "summary": summary,
        "bootstrap": boot,
        "sensitivity": sens,
        "value": vw,
        "rules_grid": rules_grid,
        "misspecified": misspecified,
        "tuning": tuning,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(to_jsonable(res)))
    np.savez_compressed(
        out_dir / "scores.npz",
        y=cust.y,
        monthly=cust.monthly,
        **{f"{m}__p": np.array([r.p for r in cv[m]]) for m in MODELS},
        **{f"{m}__pcal": np.array([r.p_cal for r in cv[m]]) for m in MODELS},
    )
    print_report(to_jsonable(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
