"""Measuring preferential attachment in growing citation networks, with and without fitness and aging.

Companion to the Medium article on the Barabasi-Albert model and the measurement of its attachment rule.

The Barabasi-Albert model says that a new link goes to an existing node with probability proportional to
the node's degree. This script measures the attachment rule in two arXiv citation networks (HEP-PH and
HEP-TH, January 1992 to April 2003) and in simulated networks whose rule is known, with one family of
models fitted by maximum likelihood. Every citation made in month *t* is a draw among the papers that exist
at the start of month *t*, with probability proportional to

    A(k) * R(a) * eta

where k is the number of citations the paper has received before month t, a is its age in months and eta
is its fitness. A (by degree bins), R (by age bins) and eta (one per paper, with a Gamma(s, s) prior) are
estimated nonparametrically by a minorize-maximize algorithm. Switching factors off gives the textbook
measurement (A alone), A with aging, fitness with aging, and the full model. Each is scored on citations
made in the last twelve months, which no fit sees.

Usage:
    python analysis.py            # full study, writes results/ and prints every number in the article
    python analysis.py --quick    # small simulations and a short real-data run, writes results/quick/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import urllib.request
from dataclasses import dataclass, field
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"

SEED = 20261206
START_YEAR = 1992  # month index 0 is January 1992
HOLDOUT_MONTHS = 12
S_GRID = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)
MAX_ITER = 2000
TOL = 1e-9
MIN_EVENTS_FOR_SLOPE = 100

DEGREE_EDGES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40, 50, 70, 100, 150, 200, 300, 500, 10**9)
AGE_EDGES = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 19, 25, 31, 37, 49, 61, 73, 85, 97, 121, 10**9)

SOURCES: dict[str, dict[str, object]] = {
    # SNAP cit-HepPh (Leskovec, Kleinberg and Faloutsos 2005; KDD Cup 2003 data), copied on GitHub.
    "cit-HepPh.txt": {
        "mirrors": [
            {
                "url": "https://raw.githubusercontent.com/centrality/ucpay-data/"
                "bea6341e126e1ec5baa21e3df871165f90c2e41e/Cit-HepPh.txt",
                "sha256": "f031d7e711bdbd7afc2895025cd58ff37e59c953a5f38bc8312157bc4fc0f7c7",
            }
        ]
    },
    # The SNAP dates file of HEP-PH (paper id, submission date). The second copy is the same file, filed in
    # that repository under the HEP-TH name; its ids match HEP-PH, not HEP-TH (see check_dates()).
    "cit-HepPh-dates.txt": {
        "mirrors": [
            {
                "url": "https://raw.githubusercontent.com/centrality/ucpay-data/"
                "bea6341e126e1ec5baa21e3df871165f90c2e41e/cit-HepPh-dates.txt",
                "sha256": "07d313535bb9b714e8194e31525988fe60b0d018594e39da43615aefea14b4fc",
            },
            {
                "url": "https://raw.githubusercontent.com/Azzaare/multiplex-carbonara/"
                "c911bd08aa4120a3ebf099b03eb1fa1670a3a255/Cit-HepTh-dates.txt",
                "sha256": "07d313535bb9b714e8194e31525988fe60b0d018594e39da43615aefea14b4fc",
            },
        ]
    },
    # SNAP cit-HepTh edges. The two copies differ in their comment header only; both carry 352,807 edges.
    "cit-HepTh.txt": {
        "mirrors": [
            {
                "url": "https://raw.githubusercontent.com/MridulS/euroscipy-networkx/"
                "094ff65bfdf1f51637755f57934114cd0f17d3be/cit-HepTh.txt",
                "sha256": "202f2e347722bb39882e1f9ad575440eadb7b7aefc4f6e35f948a428d7bb11ff",
            },
            {
                "url": "https://raw.githubusercontent.com/Azzaare/multiplex-carbonara/"
                "c911bd08aa4120a3ebf099b03eb1fa1670a3a255/Cit-HepTh.txt",
                "sha256": "556bd671a7a0e15bd6921d22d9599a17b53b41c6a46b766fbaf768f1d39643b2",
            },
        ]
    },
}

REAL = {"hep-ph": "cit-HepPh.txt", "hep-th": "cit-HepTh.txt"}

# Simulated networks: growth like arXiv's (more papers every month), about ten references per paper.
SIM_MONTHS = 120
SIM_FIRST, SIM_LAST = 60, 120  # new papers in the first and the last month, linear in between
SIM_REFS = 10.0
SIM_AGING = 30.0  # aging time scale in months, the same in every scenario
SCENARIOS = {
    # name: (alpha of A(k) = (k + 1)^alpha, fitness distribution, its parameter)
    "rich-get-richer": (1.0, "none", 0.0),
    "fit-get-richer, gamma": (0.0, "gamma", 1.0),
    "fit-get-richer, lognormal": (0.0, "lognormal", 1.0),
    "both": (0.5, "gamma", 2.0),
}


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    """Return the hexadecimal SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def fetch(name: str, cache: Path = CACHE) -> bytes:
    """Return the bytes of a pinned source file, downloading it once into ``cache``.

    Each mirror carries its own digest; a download is accepted only if it matches. Raises
    ``RuntimeError`` if no mirror returns the expected bytes.
    """
    mirrors = SOURCES[name]["mirrors"]  # type: ignore[index]
    path = cache / name
    if path.exists():
        body = path.read_bytes()
        if any(sha256_bytes(body) == m["sha256"] for m in mirrors):  # type: ignore[union-attr]
            return body
    cache.mkdir(parents=True, exist_ok=True)
    for m in mirrors:  # type: ignore[union-attr]
        try:
            body = urllib.request.urlopen(str(m["url"]), timeout=120).read()
        except Exception as exc:  # network errors are reported, then the next mirror is tried
            print(f"# download failed from {m['url']}: {exc}", file=sys.stderr)
            continue
        if sha256_bytes(body) == m["sha256"]:
            path.write_bytes(body)
            return body
        print(f"# hash mismatch for {m['url']}", file=sys.stderr)
    raise RuntimeError(f"no pinned copy of {name} could be verified")


def month_from_id(paper_id: int) -> int:
    """Month index (0 = January 1992) of an old-style arXiv identifier YYMMNNN.

    SNAP stores the identifiers as integers, so leading zeros are lost: 1001 is 0001001, January 2000.
    """
    s = str(int(paper_id)).zfill(7)
    yy, mm = int(s[:2]), int(s[2:4])
    if not 1 <= mm <= 12:
        raise ValueError(f"not an arXiv identifier: {paper_id}")
    year = 1900 + yy if yy >= 90 else 2000 + yy
    return (year - START_YEAR) * 12 + (mm - 1)


def read_edges(name: str) -> np.ndarray:
    """Citation pairs (citing id, cited id) from a SNAP edge list, comment lines skipped."""
    rows = [line.split() for line in fetch(name).decode().splitlines() if line and not line.startswith("#")]
    return np.array(rows, dtype=np.int64)


def check_dates() -> dict:
    """Compare the month encoded in each identifier with the SNAP submission date in the dates file.

    The file covers HEP-PH. For HEP-TH only identifiers that happen to share a number with a HEP-PH paper
    appear in it, which is how the report shows that the file is not a HEP-TH dates file.
    """
    dates: dict[int, str] = {}
    for line in fetch("cit-HepPh-dates.txt").decode().splitlines():
        if line and not line.startswith("#"):
            pid, d = line.split()
            dates.setdefault(int(pid), d)
    out = {}
    for net, name in REAL.items():
        ids = np.unique(read_edges(name))
        dated = [i for i in ids if int(i) in dates]
        diffs = []
        for i in dated:
            y, m = int(dates[int(i)][:4]), int(dates[int(i)][5:7])
            diffs.append((y - START_YEAR) * 12 + (m - 1) - month_from_id(int(i)))
        d = np.array(diffs)
        out[net] = {
            "papers": int(len(ids)),
            "dated": int(len(dated)),
            "same_month": float(np.mean(d == 0)) if len(d) else float("nan"),
            "within_one": float(np.mean(np.abs(d) <= 1)) if len(d) else float("nan"),
        }
    return out


# --------------------------------------------------------------------------------------------
# Network history in long format
# --------------------------------------------------------------------------------------------


@dataclass
class History:
    """Every (paper, month) in which a paper could be cited, with what the models need.

    A paper is at risk in every month after the month it appeared. For each such pair the arrays hold the
    paper index, the month, the citations it had received before the month (k), its age in months (a) and
    the citations it received during the month (m).
    """

    paper: np.ndarray
    month: np.ndarray
    k: np.ndarray
    age: np.ndarray
    m: np.ndarray
    birth: np.ndarray
    n_months: int
    info: dict = field(default_factory=dict)

    @property
    def citations_per_month(self) -> np.ndarray:
        return np.bincount(self.month, weights=self.m, minlength=self.n_months)

    @property
    def at_risk_per_month(self) -> np.ndarray:
        return np.bincount(self.month, minlength=self.n_months)


def build_history(birth: np.ndarray, cited: np.ndarray, when: np.ndarray, n_months: int) -> History:
    """Long-format history from paper birth months and citation events (cited paper index, month).

    Only citations to papers that appeared before the citing month are allowed; the caller filters them.
    """
    n = len(birth)
    counts = np.zeros((n, n_months), dtype=np.int32)
    np.add.at(counts, (cited, when), 1)
    received_before = np.cumsum(counts, axis=1) - counts
    months = np.arange(n_months)
    at_risk = months[None, :] > birth[:, None]
    paper, month = np.nonzero(at_risk)
    return History(
        paper=paper.astype(np.int64),
        month=month.astype(np.int64),
        k=received_before[paper, month].astype(np.int64),
        age=(month - birth[paper]).astype(np.int64),
        m=counts[paper, month].astype(np.float64),
        birth=birth.astype(np.int64),
        n_months=n_months,
    )


def real_history(net: str) -> History:
    """Citation history of one arXiv network, months from the paper identifiers."""
    edges = read_edges(REAL[net])
    ids, inverse = np.unique(edges, return_inverse=True)
    birth_all = np.array([month_from_id(int(i)) for i in ids], dtype=np.int64)
    citing, cited = inverse.reshape(edges.shape).T
    t_citing, t_cited = birth_all[citing], birth_all[cited]
    keep = t_citing > t_cited
    n_months = int(birth_all.max()) + 1
    h = build_history(birth_all, cited[keep], t_citing[keep], n_months)
    first = int(birth_all.min())
    h.info = {
        "papers": int(len(ids)),
        "edges": int(len(edges)),
        "kept": int(keep.sum()),
        "same_month": int((t_citing == t_cited).sum()),
        "to_later": int((t_citing < t_cited).sum()),
        "first_month": _month_label(first),
        "last_month": _month_label(n_months - 1),
        "max_in_degree": int(np.bincount(cited[keep], minlength=len(ids)).max()),
        "uncited_share": float(np.mean(np.bincount(cited[keep], minlength=len(ids)) == 0)),
        "final_in_degree": np.bincount(cited[keep], minlength=len(ids)).tolist(),
    }
    return h


def power_law_tail(values: np.ndarray, min_tail: int = 50) -> dict:
    """Power-law tail of positive integer data by the Clauset, Shalizi and Newman (2009) recipe.

    For each candidate lower bound x_min, the exponent is the continuous approximation to the discrete
    maximum-likelihood estimate, gamma = 1 + n / sum(log(x / (x_min - 1/2))), and x_min is the bound that
    minimises the Kolmogorov-Smirnov distance between the empirical and fitted tails. Bounds that leave
    fewer than ``min_tail`` observations are not considered.
    """
    x = np.sort(np.asarray(values)[np.asarray(values) > 0]).astype(float)
    best = None
    for xmin in np.unique(x):
        tail = x[x >= xmin]
        n = len(tail)
        if n < min_tail:
            break
        gamma = 1.0 + n / float(np.sum(np.log(tail / (xmin - 0.5))))
        ks_x = np.unique(tail)
        emp = 1.0 - np.searchsorted(tail, ks_x, side="left") / n
        fit = ((ks_x - 0.5) / (xmin - 0.5)) ** (1.0 - gamma)
        ks = float(np.max(np.abs(emp - fit)))
        if best is None or ks < best["ks"]:
            best = {
                "gamma": float(gamma),
                "x_min": int(xmin),
                "n_tail": int(n),
                "ks": ks,
                "share_in_tail": float(n / len(x)),
            }
    assert best is not None
    return best


def _month_label(index: int) -> str:
    return f"{START_YEAR + index // 12}-{index % 12 + 1:02d}"


# --------------------------------------------------------------------------------------------
# Simulation with a known attachment rule
# --------------------------------------------------------------------------------------------


def draw_fitness(kind: str, param: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Fitness with mean 1: none, Gamma(shape = param, rate = param) or lognormal with log-sd ``param``."""
    if kind == "none":
        return np.ones(n)
    if kind == "gamma":
        return rng.gamma(param, 1.0 / param, size=n)
    if kind == "lognormal":
        return np.exp(param * rng.standard_normal(n) - param**2 / 2)
    raise ValueError(kind)


def simulate(
    alpha: float,
    kind: str,
    param: float,
    rng: np.random.Generator,
    tau: float | None = SIM_AGING,
    months: int = SIM_MONTHS,
    first: int = SIM_FIRST,
    last: int = SIM_LAST,
    refs: float = SIM_REFS,
) -> tuple[History, np.ndarray]:
    """Grow a citation network month by month and return its history and the true fitness.

    Each new paper makes Poisson(``refs``) citations, each to an existing paper drawn with probability
    proportional to (k + 1)^alpha * eta * exp(-a / tau), with k and a frozen at the start of the month.
    """
    per_month = np.round(np.linspace(first, last, months)).astype(int)
    birth = np.repeat(np.arange(months), per_month)
    n = len(birth)
    eta = draw_fitness(kind, param, n, rng)
    k = np.zeros(n)
    cited_all, when_all = [], []
    for t in range(1, months):
        alive = np.flatnonzero(birth < t)
        weight = (k[alive] + 1.0) ** alpha * eta[alive]
        if tau is not None:
            weight = weight * np.exp(-(t - birth[alive]) / tau)
        p = weight / weight.sum()
        draws = int(rng.poisson(refs, size=per_month[t]).sum())
        targets = alive[rng.choice(len(alive), size=draws, p=p)]
        cited_all.append(targets)
        when_all.append(np.full(draws, t))
        k += np.bincount(targets, minlength=n)
    cited = np.concatenate(cited_all)
    when = np.concatenate(when_all)
    h = build_history(birth, cited, when, months)
    h.info = {"papers": int(n), "kept": int(len(cited))}
    return h, eta


# --------------------------------------------------------------------------------------------
# The attachment model and its fit
# --------------------------------------------------------------------------------------------


def bin_index(values: np.ndarray, edges: tuple[int, ...]) -> np.ndarray:
    """Index of the half-open bin [edges[i], edges[i + 1]) containing each value."""
    return np.searchsorted(np.asarray(edges), values, side="right") - 1


@dataclass
class Fit:
    """Estimated factors of one model and how the fit went."""

    name: str
    A: np.ndarray
    R: np.ndarray
    eta: np.ndarray
    s: float | None
    loglik: float
    iterations: int
    trace: list[float]


def _loglik(w: np.ndarray, h: History, m_t: np.ndarray, eta: np.ndarray, s: float | None) -> float:
    Z = np.bincount(h.month, weights=w, minlength=h.n_months)
    used = m_t > 0
    ll = float(np.sum(h.m * np.log(w)) - np.sum(m_t[used] * np.log(Z[used])))
    if s is not None:
        ll += float(np.sum((s - 1.0) * np.log(eta) - s * eta))
    return ll


def fit_model(
    h: History,
    use_degree: bool,
    use_age: bool,
    s: float | None,
    name: str = "",
    max_iter: int = MAX_ITER,
    tol: float = TOL,
) -> Fit:
    """Fit A(k) R(a) eta by minorize-maximize; ``s`` None means no fitness (all eta equal to 1).

    Each block update maximises the standard minorizer of the multinomial log-likelihood with the other
    blocks fixed, so the (penalised) log-likelihood never decreases. A is scaled so that A = 1 in the bin of
    k = 1 and R so that R = 1 at age one month; the likelihood does not depend on those scales. The fitness
    prior Gamma(s, s), mean 1, fixes the scale of eta; its update is the posterior mode, so ``s`` >= 1.
    """
    if s is not None and s < 1:
        raise ValueError("the fitness prior shape must be at least 1")
    kb = bin_index(h.k, DEGREE_EDGES)
    ab = bin_index(h.age, AGE_EDGES)
    nA, nR, n = len(DEGREE_EDGES) - 1, len(AGE_EDGES) - 1, len(h.birth)
    A, R, eta = np.ones(nA), np.ones(nR), np.ones(n)
    m_t = np.bincount(h.month, weights=h.m, minlength=h.n_months)
    events_A = np.bincount(kb, weights=h.m, minlength=nA)
    events_R = np.bincount(ab, weights=h.m, minlength=nR)
    events_eta = np.bincount(h.paper, weights=h.m, minlength=n)
    seen_A = np.bincount(kb, minlength=nA) > 0
    seen_R = np.bincount(ab, minlength=nR) > 0
    ref_A = int(bin_index(np.array([1]), DEGREE_EDGES)[0])

    def ratio(w: np.ndarray) -> np.ndarray:
        Z = np.bincount(h.month, weights=w, minlength=h.n_months)
        q = np.zeros_like(Z)
        q[Z > 0] = m_t[Z > 0] / Z[Z > 0]
        return q[h.month]

    trace: list[float] = []
    prev = -np.inf
    for _ in range(max_iter):
        if use_degree:
            base = R[ab] * eta[h.paper]
            q = ratio(A[kb] * base)
            denom = np.bincount(kb, weights=q * base, minlength=nA)
            A = np.where(seen_A & (denom > 0), events_A / np.where(denom > 0, denom, 1.0), A)
            A = np.maximum(A, 1e-12)
            if A[ref_A] > 0:
                A = A / A[ref_A]
        if use_age:
            base = A[kb] * eta[h.paper]
            q = ratio(R[ab] * base)
            denom = np.bincount(ab, weights=q * base, minlength=nR)
            R = np.where(seen_R & (denom > 0), events_R / np.where(denom > 0, denom, 1.0), R)
            R = np.maximum(R, 1e-12)
            R = R / R[0]
        if s is not None:
            base = A[kb] * R[ab]
            q = ratio(eta[h.paper] * base)
            exposure = np.bincount(h.paper, weights=q * base, minlength=n)
            eta = np.maximum((events_eta + s - 1.0) / (exposure + s), 1e-12)
        ll = _loglik(A[kb] * R[ab] * eta[h.paper], h, m_t, eta, s)
        trace.append(ll)
        if abs(ll - prev) <= tol * max(1.0, abs(ll)):
            break
        prev = ll
    return Fit(name, A, R, eta, s, trace[-1], len(trace), trace)


def predict_loglik(
    fit: Fit, h: History, months: np.ndarray, train_events: np.ndarray, train_exposure: np.ndarray
) -> tuple[float, int, np.ndarray]:
    """Log-likelihood of the citations made in ``months`` under a fitted model.

    Degrees and ages come from the actual history at the start of each month. Fitness enters as its
    posterior mean (events + s) / (exposure + s) from the training months, which is 1 for papers the
    training months never saw. Returns the total, the number of citations and the per-month log of the
    effective number of candidates exp(-mean log-likelihood).
    """
    sel = np.isin(h.month, months)
    kb = bin_index(h.k[sel], DEGREE_EDGES)
    ab = bin_index(h.age[sel], AGE_EDGES)
    if fit.s is None:
        eta = np.ones(len(h.birth))
    else:
        eta = (train_events + fit.s) / (train_exposure + fit.s)
    w = fit.A[kb] * fit.R[ab] * eta[h.paper[sel]]
    month = h.month[sel]
    m = h.m[sel]
    Z = np.bincount(month, weights=w, minlength=h.n_months)
    m_t = np.bincount(month, weights=m, minlength=h.n_months)
    used = m_t > 0
    total = float(np.sum(m * np.log(w)) - np.sum(m_t[used] * np.log(Z[used])))
    return total, int(m.sum()), m_t


def training_exposure(fit: Fit, h: History, months: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Events and expected-event exposure of each paper over the training months, for the fitness mean."""
    sel = np.isin(h.month, months)
    kb = bin_index(h.k[sel], DEGREE_EDGES)
    ab = bin_index(h.age[sel], AGE_EDGES)
    base = fit.A[kb] * fit.R[ab]
    w = base * fit.eta[h.paper[sel]]
    month = h.month[sel]
    Z = np.bincount(month, weights=w, minlength=h.n_months)
    m_t = np.bincount(month, weights=h.m[sel], minlength=h.n_months)
    q = np.zeros_like(Z)
    q[Z > 0] = m_t[Z > 0] / Z[Z > 0]
    exposure = np.bincount(h.paper[sel], weights=q[month] * base, minlength=len(h.birth))
    events = np.bincount(h.paper[sel], weights=h.m[sel], minlength=len(h.birth))
    return events, exposure


def subset(h: History, months: np.ndarray) -> History:
    """The part of a history in the given months (papers keep their indices)."""
    sel = np.isin(h.month, months)
    return History(h.paper[sel], h.month[sel], h.k[sel], h.age[sel], h.m[sel], h.birth, h.n_months, h.info)


def degree_slope(fit: Fit, h: History) -> dict:
    """Exponent alpha of A(k) ~ (k + 1)^alpha: weighted least squares of log A on log(k + 1), bins with k >= 1.

    Each bin is placed at the mean degree of the (paper, month) pairs in it and weighted by the citations
    it received; bins with fewer than ``MIN_EVENTS_FOR_SLOPE`` citations are left out.
    """
    kb = bin_index(h.k, DEGREE_EDGES)
    nA = len(DEGREE_EDGES) - 1
    events = np.bincount(kb, weights=h.m, minlength=nA)
    pairs = np.bincount(kb, minlength=nA)
    mean_k = np.bincount(kb, weights=h.k, minlength=nA) / np.maximum(pairs, 1)
    use = (np.asarray(DEGREE_EDGES[:-1]) >= 1) & (events >= MIN_EVENTS_FOR_SLOPE)
    x, y, wts = np.log1p(mean_k[use]), np.log(fit.A[use]), events[use]
    X = np.column_stack([np.ones_like(x), x])
    W = np.sqrt(wts)
    beta, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
    k_top = float(mean_k[use].max()) if use.any() else float("nan")
    return {
        "alpha": float(beta[1]),
        "bins": int(use.sum()),
        "k_max": k_top,
        "A0": float(fit.A[0]),
        "A_by_bin": {str(lo): float(a) for lo, a, n in zip(DEGREE_EDGES[:-1], fit.A, pairs, strict=True) if n > 0},
        "curve": {
            "k": mean_k[pairs > 0].tolist(),
            "A": fit.A[pairs > 0].tolist(),
            "events": events[pairs > 0].tolist(),
        },
    }


# --------------------------------------------------------------------------------------------
# One network: the model comparison
# --------------------------------------------------------------------------------------------

MODELS = {
    # name: (degree, age, fitness)
    "uniform": (False, False, False),
    "degree": (True, False, False),
    "degree+age": (True, True, False),
    "fitness+age": (False, True, True),
    "degree+fitness+age": (True, True, True),
}


def study(h: History, s_grid: tuple[float, ...] = S_GRID, max_iter: int = MAX_ITER) -> dict:
    """Fit every model on all but the last ``HOLDOUT_MONTHS`` months, score them on those months, then refit.

    The fitness prior s of each fitness model is the value in ``s_grid`` with the best held-out score.
    """
    months = np.arange(h.n_months)
    test = months[-HOLDOUT_MONTHS:]
    train = months[:-HOLDOUT_MONTHS]
    htrain = subset(h, train)
    out: dict = {"info": {k: v for k, v in h.info.items() if k != "final_in_degree"}, "models": {}}
    n_test = int(subset(h, test).m.sum())
    at_risk = h.at_risk_per_month[test]
    m_t = h.citations_per_month[test]
    out["test"] = {
        "citations": n_test,
        "months": [_month_label(int(t)) for t in (test[0], test[-1])],
        "mean_candidates": float(np.sum(m_t * at_risk) / max(m_t.sum(), 1)),
    }
    for name, (deg, age, fitness) in MODELS.items():
        grid = s_grid if fitness else (None,)
        scores = {}
        alpha_by_s = {}
        best = None
        for s in grid:
            f = fit_model(htrain, deg, age, s, name, max_iter=max_iter)
            ev, ex = training_exposure(f, h, train)
            ll, n_cit, _ = predict_loglik(f, h, test, ev, ex)
            scores[s] = ll / n_cit
            if deg and fitness:
                alpha_by_s[s] = degree_slope(f, htrain)["alpha"]
            if best is None or scores[s] > scores[best]:
                best = s
        full = fit_model(h, deg, age, best, name, max_iter=max_iter)
        rec = {
            "s": best,
            "heldout_per_citation": scores[best],
            "effective_candidates": math.exp(-scores[best]),
            "s_scores": {str(k): v for k, v in scores.items()},
            "alpha_by_s": {str(k): v for k, v in alpha_by_s.items()},
            "iterations": full.iterations,
            "monotone": bool(np.all(np.diff(full.trace) >= -1e-6 * np.abs(np.array(full.trace[1:])))),
        }
        if deg:
            rec["slope"] = degree_slope(full, h)
        if age:
            rec["R"] = full.R.tolist()
            rec["R_peak_age"] = int(AGE_EDGES[int(np.argmax(full.R))])
        if fitness:
            le = np.log(full.eta)
            rec["log_eta_sd"] = float(np.std(le))
            final = np.bincount(h.paper, weights=h.m, minlength=len(h.birth))
            rec["eta_corr_final_citations"] = float(np.corrcoef(le, np.log1p(final))[0, 1])
            rec["log_eta"] = le.tolist()
        out["models"][name] = rec
    base = out["models"]["uniform"]["heldout_per_citation"]
    for rec in out["models"].values():
        rec["gain_vs_uniform"] = rec["heldout_per_citation"] - base
    return out


def run_simulation(task: tuple[str, int, dict]) -> dict:
    """Simulate one network for one scenario and study it."""
    scenario, rep, cfg = task
    alpha, kind, param = SCENARIOS[scenario]
    rng = np.random.default_rng(np.random.SeedSequence([SEED, list(SCENARIOS).index(scenario), rep]))
    h, eta = simulate(alpha, kind, param, rng, months=cfg["sim_months"], first=cfg["sim_first"], last=cfg["sim_last"])
    res = study(h, cfg["s_grid"], cfg["max_iter"])
    res["scenario"], res["rep"] = scenario, rep
    res["truth"] = {"alpha": alpha, "fitness": kind, "parameter": param, "aging": SIM_AGING}
    fe = res["models"]["degree+fitness+age"]
    if kind != "none":
        res["fitness_recovery"] = float(np.corrcoef(np.log(eta), np.array(fe["log_eta"]))[0, 1])
    for rec in res["models"].values():
        rec.pop("log_eta", None)
    return res


def run_real(task: tuple[str, dict]) -> dict:
    """Study one arXiv network."""
    net, cfg = task
    h = real_history(net)
    if cfg.get("months_limit"):
        keep = h.month < cfg["months_limit"]
        h = History(
            h.paper[keep], h.month[keep], h.k[keep], h.age[keep], h.m[keep], h.birth, cfg["months_limit"], h.info
        )
    res = study(h, cfg["s_grid"], cfg["max_iter"])
    res["network"] = net
    res["final_in_degree"] = h.info["final_in_degree"]
    res["tail"] = power_law_tail(np.asarray(h.info["final_in_degree"]))
    # A cross-check on time: the degree+fitness+age model fitted separately on the two halves of the months.
    months = np.arange(h.n_months)
    first_cited = int(h.month.min())
    mid = first_cited + (h.n_months - first_cited) // 2
    s_best = res["models"]["degree+fitness+age"]["s"]
    halves = {}
    for label, sel in (("first", months[months < mid]), ("second", months[months >= mid])):
        hh = subset(h, sel)
        f = fit_model(hh, True, True, s_best, max_iter=cfg["max_iter"])
        g = fit_model(hh, True, False, None, max_iter=cfg["max_iter"])
        halves[label] = {
            "months": [_month_label(int(sel[0])), _month_label(int(sel[-1]))],
            "alpha_full": degree_slope(f, hh)["alpha"],
            "alpha_degree": degree_slope(g, hh)["alpha"],
        }
    res["halves"] = halves
    return res


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def mean_sd(values: list[float]) -> str:
    a = np.asarray(values, dtype=float)
    return f"{a.mean():.3f} (sd {a.std(ddof=1) if len(a) > 1 else 0.0:.3f})"


def print_report(sims: list[dict], reals: list[dict], dates: dict, cfg: dict) -> None:
    """Print every number quoted in the article."""
    print(f"seed {SEED}; held-out months {HOLDOUT_MONTHS}; fitness prior grid {list(cfg['s_grid'])}")
    print(f"degree bins {list(DEGREE_EDGES[:-1])}; age bins (months) {list(AGE_EDGES[:-1])}")
    print()
    print("== Months from identifiers against the SNAP dates file")
    d = dates["hep-ph"]
    print(
        f"hep-ph: {d['papers']} papers, {d['dated']} with a date in the file; month from identifier equals "
        f"the dated month for {d['same_month']:.4f}, within one month for {d['within_one']:.4f}"
    )
    d = dates["hep-th"]
    print(
        f"hep-th: the file's identifiers cover {d['dated']} of {d['papers']} papers (numbers shared with HEP-PH "
        "papers), so it is not a HEP-TH dates file; HEP-TH months come from identifiers only"
    )
    print()
    print(
        f"== Simulations: {cfg['sim_reps']} networks per scenario, {cfg['sim_months']} months, "
        f"{cfg['sim_first']} to {cfg['sim_last']} new papers a month, Poisson({SIM_REFS:g}) references"
    )
    print(f"aging exp(-age / {SIM_AGING:g}) in every scenario")
    for scenario, (alpha, kind, param) in SCENARIOS.items():
        rs = [r for r in sims if r["scenario"] == scenario]
        if not rs:
            continue
        print(f"-- {scenario}: true alpha {alpha}, fitness {kind} ({param:g})")
        print(f"   papers {rs[0]['info']['papers']}, citations per network {mean_sd([r['info']['kept'] for r in rs])}")
        for name in MODELS:
            recs = [r["models"][name] for r in rs]
            line = f"   {name:20} held-out gain per citation {mean_sd([x['gain_vs_uniform'] for x in recs])}"
            if "slope" in recs[0]:
                line += f", alpha {mean_sd([x['slope']['alpha'] for x in recs])}"
            if recs[0]["s"] is not None:
                ss = [x["s"] for x in recs]
                line += f", chosen s median {np.median(ss):g} (range {min(ss):g} to {max(ss):g})"
            print(line)
            if recs[0].get("alpha_by_s"):
                keys = list(recs[0]["alpha_by_s"])
                a_by = {k: np.mean([x["alpha_by_s"][k] for x in recs]) for k in keys}
                sc_by = {
                    k: np.mean(
                        [x["s_scores"][k] - x["s_scores"][max(x["s_scores"], key=x["s_scores"].get)] for x in recs]
                    )
                    for k in keys
                }
                print(
                    "   "
                    + " " * 20
                    + " alpha by s (training fits): "
                    + ", ".join(f"s {float(k):g}: {a_by[k]:.2f} ({sc_by[k]:+.4f})" for k in keys)
                )
        wins = [max(r["models"], key=lambda n: r["models"][n]["heldout_per_citation"]) for r in rs]
        print("   best held-out model: " + ", ".join(f"{n} {wins.count(n)}" for n in MODELS if wins.count(n)))
        if "fitness_recovery" in rs[0]:
            print(f"   correlation of estimated and true log fitness {mean_sd([r['fitness_recovery'] for r in rs])}")
    for r in reals:
        info = r["info"]
        print()
        print(
            f"== {r['network']}: {info['papers']} papers, {info['edges']} citations in the file, {info['kept']} to "
            f"an earlier month kept, {info['same_month']} within the same month and {info['to_later']} to a later "
            f"month dropped; months {info['first_month']} to {info['last_month']}"
        )
        print(
            f"   largest in-degree {info['max_in_degree']}; share of papers never cited (kept citations) "
            f"{info['uncited_share']:.4f}"
        )
        tl = r["tail"]
        print(
            f"   power-law tail of citations received: gamma {tl['gamma']:.3f} above k_min {tl['x_min']} "
            f"({tl['n_tail']} papers, {tl['share_in_tail']:.4f} of cited papers), KS distance {tl['ks']:.4f}"
        )
        t = r["test"]
        print(
            f"   held-out months {t['months'][0]} to {t['months'][1]}: {t['citations']} citations, "
            f"{t['mean_candidates']:.0f} candidate papers per citation on average"
        )
        for name, rec in r["models"].items():
            line = (
                f"   {name:20} held-out log-likelihood per citation {rec['heldout_per_citation']:.4f}, gain "
                f"{rec['gain_vs_uniform']:+.4f}, effective candidates {rec['effective_candidates']:.0f}"
            )
            if rec["s"] is not None:
                line += f", s {rec['s']:g}"
            print(line)
            if rec.get("alpha_by_s"):
                best_score = rec["heldout_per_citation"]
                print(
                    f"   {'':20} alpha by s (training fits, held-out score minus the best): "
                    + ", ".join(
                        f"s {float(k):g}: {v:.2f} ({rec['s_scores'][k] - best_score:+.4f})"
                        for k, v in rec["alpha_by_s"].items()
                    )
                )
            if "slope" in rec:
                sl = rec["slope"]
                print(
                    f"   {'':20} alpha {sl['alpha']:.3f} over {sl['bins']} degree bins up to k = {sl['k_max']:.0f}; "
                    f"A(0)/A(1) {sl['A0']:.3f}"
                )
                shown = [k for k in ("2", "5", "10", "20", "50", "100", "200") if k in sl["A_by_bin"]]
                print(
                    f"   {'':20} A relative to k = 1, by the lower edge of the degree bin: "
                    + ", ".join(f"{k}: {sl['A_by_bin'][k]:.2f}" for k in shown)
                )
            if "R" in rec:
                print(f"   {'':20} aging kernel highest in the age bin starting at {rec['R_peak_age']} month(s)")
            if "log_eta_sd" in rec:
                print(
                    f"   {'':20} sd of log fitness {rec['log_eta_sd']:.3f}; correlation of log fitness with "
                    f"log(1 + citations) {rec['eta_corr_final_citations']:.3f}"
                )
            print(f"   {'':20} converged in {rec['iterations']} iterations, likelihood monotone: {rec['monotone']}")
        for label, hv in r["halves"].items():
            print(
                f"   {label} half of the months ({hv['months'][0]} to {hv['months'][1]}): alpha degree only "
                f"{hv['alpha_degree']:.3f}, degree+fitness+age {hv['alpha_full']:.3f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="small simulations and a short real-data run")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.quick:
        cfg = {
            "sim_reps": 2,
            "sim_months": 48,
            "sim_first": 30,
            "sim_last": 60,
            "s_grid": (2.0, 8.0, 64.0),
            "max_iter": 300,
            "months_limit": 72,
        }
        outdir = HERE / "results" / "quick"
    else:
        cfg = {
            "sim_reps": 10,
            "sim_months": SIM_MONTHS,
            "sim_first": SIM_FIRST,
            "sim_last": SIM_LAST,
            "s_grid": S_GRID,
            "max_iter": MAX_ITER,
            "months_limit": None,
        }
        outdir = HERE / "results"
    for name in SOURCES:  # download once, before the workers start
        fetch(name)
    dates = check_dates()
    sim_tasks = [(sc, rep, cfg) for sc in SCENARIOS for rep in range(cfg["sim_reps"])]
    with Pool(args.workers) as pool:
        reals = pool.map(run_real, [(net, cfg) for net in REAL], chunksize=1)
        sims = pool.map(run_simulation, sim_tasks, chunksize=1)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "simulations.json").write_text(json.dumps(sims))
    (outdir / "real.json").write_text(json.dumps(reals))
    (outdir / "dates.json").write_text(json.dumps(dates))
    print_report(sims, reals, dates, cfg)


if __name__ == "__main__":
    main()
