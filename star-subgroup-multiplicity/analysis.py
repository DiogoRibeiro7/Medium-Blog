"""Subgroup analysis and multiple comparisons in the Tennessee STAR class-size experiment.

Companion to the Medium article on subgroup fishing: what happens when a randomised experiment is searched for
the subgroups in which it worked best, and which tools keep the search honest.

Students entering kindergarten in 79 Tennessee schools in 1985 were randomly assigned within their school to a
small class or a regular class (with or without an aide). This script estimates the effect of a small class on
eight test scores (reading and mathematics, kindergarten to third grade) in every subgroup defined by one or two
of nine baseline characteristics, then asks how many of the apparent differences between subgroups survive:

* a permutation null in which the effect is the same for every student, built by re-randomising within school;
* Holm and Benjamini-Hochberg corrections over the whole search;
* empirical Bayes (DerSimonian-Laird) shrinkage of subgroup effects;
* replication of the subgroups found in a random half of the schools on the other half;
* the two subgroups that Krueger (1999) reported, Black students and students on free lunch, as pre-specified
  tests, and a planted effect of known size to measure what the corrections cost in power.

Usage:
    python analysis.py                 # full study, writes results/ and prints every number in the article
    python analysis.py --quick         # few permutations and splits, writes results/quick/
    python analysis.py --from-results  # reprint the report from results/ without recomputing
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import time
import urllib.request
from dataclasses import dataclass, field
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import sparse, stats

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
CONTRACT = HERE.parent / "data_sources" / "tennessee-project-star.json"

SEED = 20261205
OUTCOMES = ("readk", "mathk", "read1", "math1", "read2", "math2", "read3", "math3")
OUTCOME_NAMES = {
    "readk": "reading, kindergarten",
    "mathk": "math, kindergarten",
    "read1": "reading, grade 1",
    "math1": "math, grade 1",
    "read2": "reading, grade 2",
    "math2": "math, grade 2",
    "read3": "reading, grade 3",
    "math3": "math, grade 3",
}
MIN_CELL = 150  # students with a kindergarten class type in a subgroup
MIN_ARM = 40  # of them in small classes, and in regular classes
MIN_ARM_OUTCOME = 25  # per arm, among those with the outcome (and, for interactions, in the rest too)
MIN_SCHOOLS = 10  # schools in which the subgroup has students in both arms (5 in a half of the schools)
MIN_SCHOOLS_HALF = 5
N_PERM = 1000
N_SPLIT = 500
N_CHILD = 200  # null draws that relabel children one by one, for comparison with the classroom relabelling
N_POWER = 100
PLANTED = (0.10, 0.20)
TOP_PICKS = 5
Q_LEVEL = 0.05


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def sha256_bytes(data: bytes) -> str:
    """Hexadecimal SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def fetch(cache: Path = CACHE, contract: Path = CONTRACT) -> bytes:
    """Bytes of the STAR file pinned in the data contract, downloaded once into ``cache`` and checked.

    The contract gives the registry commit, URL, size and SHA-256. Any difference raises ``RuntimeError``.
    """
    spec = json.loads(contract.read_text())["files"][0]
    path = cache / Path(spec["path"]).name
    if path.exists():
        body = path.read_bytes()
        if len(body) == spec["bytes"] and sha256_bytes(body) == spec["sha256"]:
            return body
    cache.mkdir(parents=True, exist_ok=True)
    try:
        body = urllib.request.urlopen(spec["url"], timeout=120).read()
    except Exception as exc:  # reported with the URL, then raised as a verification failure
        raise RuntimeError(f"download of {spec['url']} failed: {exc}") from exc
    if len(body) != spec["bytes"] or sha256_bytes(body) != spec["sha256"]:
        raise RuntimeError(f"{spec['url']}: got {len(body)} bytes, sha256 {sha256_bytes(body)}")
    path.write_bytes(body)
    return body


def _experience(row: dict) -> str | None:
    v = row["experiencek"]
    if not v:
        return None
    x = float(v)
    return "teacher 0-5 years" if x <= 5 else ("teacher 6-12 years" if x <= 12 else "teacher 13+ years")


def _age(row: dict) -> str | None:
    b = row["birth"]
    if not b:
        return None
    year, q = int(b[:4]), int(b[-1])
    key = year * 4 + q - 1
    if key <= 1979 * 4 + 3:
        return "born 1979 Q4 or earlier"
    if key >= 1980 * 4 + 2:
        return "born 1980 Q3 or later"
    return "born 1980 Q1" if q == 1 else "born 1980 Q2"


# name, levels (the first level of a two-level family is the one tested against the rest), row -> level
FAMILIES: list[tuple[str, tuple[str, ...], object]] = [
    ("gender", ("girls", "boys"), lambda r: {"female": "girls", "male": "boys"}.get(r["gender"])),
    ("ethnicity", ("Black", "white"), lambda r: {"afam": "Black", "cauc": "white"}.get(r["ethnicity"])),
    (
        "lunch",
        ("free lunch", "no free lunch"),
        lambda r: {"free": "free lunch", "non-free": "no free lunch"}.get(r["lunchk"]),
    ),
    (
        "school",
        ("inner-city", "suburban", "rural", "urban"),
        lambda r: r["schoolk"] if r["schoolk"] in ("inner-city", "suburban", "rural", "urban") else None,
    ),
    (
        "age",
        ("born 1979 Q4 or earlier", "born 1980 Q1", "born 1980 Q2", "born 1980 Q3 or later"),
        _age,
    ),
    ("experience", ("teacher 0-5 years", "teacher 6-12 years", "teacher 13+ years"), _experience),
    (
        "degree",
        ("teacher with a master's or more", "teacher with a bachelor's"),
        lambda r: (
            None
            if not r["degreek"]
            else ("teacher with a bachelor's" if r["degreek"] == "bachelor" else "teacher with a master's or more")
        ),
    ),
    (
        "teacher race",
        ("Black teacher", "white teacher"),
        lambda r: {"afam": "Black teacher", "cauc": "white teacher"}.get(r["tethnicityk"]),
    ),
    (
        "ladder",
        ("teacher not on level 1", "teacher on level 1"),
        lambda r: (
            None
            if not r["ladderk"]
            else ("teacher on level 1" if r["ladderk"] == "level1" else "teacher not on level 1")
        ),
    ),
]


@dataclass(frozen=True)
class Cell:
    """A subgroup: one level of one family, or one level of each of two families."""

    families: tuple[int, ...]
    levels: tuple[int, ...]
    label: str
    tested: bool  # whether its interaction with treatment is tested (one of each mirror pair is skipped)


@dataclass
class Study:
    """Kindergarten entrants of STAR: school, assignment, standardised outcomes and subgroup codes."""

    school: np.ndarray  # int codes 0..G-1
    klass: np.ndarray  # int codes of the kindergarten classrooms, reconstructed (see ``classrooms``)
    treat: np.ndarray  # 1.0 for a small class
    y: np.ndarray  # (n, 8) standardised scores, nan when missing
    codes: np.ndarray  # (n, families) level index, -1 when missing
    cells: list[Cell]
    raw_mean_sd: list[tuple[float, float]] = field(default_factory=list)

    @property
    def n(self) -> int:
        return self.treat.size

    @property
    def n_schools(self) -> int:
        return int(self.school.max()) + 1


def parse(body: bytes) -> list[dict]:
    """Rows of the STAR CSV as dictionaries."""
    return list(csv.DictReader(io.StringIO(body.decode())))


CLASS_KEY = ("schoolidk", "stark", "experiencek", "degreek", "ladderk", "tethnicityk")


def classrooms(rows: list[dict]) -> np.ndarray:
    """Kindergarten classroom codes: school, class type and the teacher's recorded characteristics.

    The public file has no classroom identifier, but each classroom has one teacher, and the teacher's years of
    experience, degree, career-ladder step and race are recorded for every student. Students who share a school, a
    class type and all four teacher fields are taken to share a classroom. A student with a teacher field missing
    joins the classroom of the same school and type that matches every field recorded, when exactly one does.
    """
    keys = [tuple(r[k] for k in CLASS_KEY) for r in rows]
    complete = sorted({k for k in keys if all(k)})
    merged = []
    for k in keys:
        if not all(k):
            # a student with a teacher field missing joins the one classroom that matches every recorded field
            match = [c for c in complete if all(a == b for a, b in zip(k, c, strict=True) if a)]
            k = match[0] if len(match) == 1 else k
        merged.append(k)
    index = {k: i for i, k in enumerate(sorted(set(merged)))}
    return np.array([index[k] for k in merged])


def build_study(rows: list[dict]) -> Study:
    """Students with a kindergarten class type, scores standardised on the regular-class students."""
    rows = [r for r in rows if r["stark"]]
    schools = sorted({r["schoolidk"] for r in rows}, key=int)
    index = {s: i for i, s in enumerate(schools)}
    school = np.array([index[r["schoolidk"]] for r in rows])
    klass = classrooms(rows)
    treat = np.array([r["stark"] == "small" for r in rows], dtype=float)
    y = np.full((len(rows), len(OUTCOMES)), np.nan)
    raw_mean_sd = []
    for j, o in enumerate(OUTCOMES):
        v = np.array([float(r[o]) if r[o] else np.nan for r in rows])
        ctrl = v[(treat == 0) & ~np.isnan(v)]
        m, s = float(ctrl.mean()), float(ctrl.std(ddof=1))
        y[:, j] = (v - m) / s
        raw_mean_sd.append((m, s))
    codes = np.full((len(rows), len(FAMILIES)), -1)
    for f, (_, levels, fn) in enumerate(FAMILIES):
        for i, r in enumerate(rows):
            lab = fn(r)
            if lab is not None:
                codes[i, f] = levels.index(lab)
    study = Study(school, klass, treat, y, codes, [], raw_mean_sd)
    study.cells = make_cells(study)
    return study


def membership(study: Study, cell: Cell) -> np.ndarray:
    """Boolean vector: students in the cell."""
    m = np.ones(study.n, dtype=bool)
    for f, lev in zip(cell.families, cell.levels, strict=True):
        m &= study.codes[:, f] == lev
    return m


def known(study: Study, families: tuple[int, ...]) -> np.ndarray:
    """Students whose level is known in every one of ``families``."""
    m = np.ones(study.n, dtype=bool)
    for f in families:
        m &= study.codes[:, f] >= 0
    return m


def schools_with_both_arms(study: Study, m: np.ndarray, treat: np.ndarray | None = None) -> int:
    """Number of schools in which the students selected by ``m`` include both small and regular classes."""
    t = study.treat if treat is None else treat
    small = np.bincount(study.school[m & (t == 1)], minlength=study.n_schools)
    regular = np.bincount(study.school[m & (t == 0)], minlength=study.n_schools)
    return int(((small > 0) & (regular > 0)).sum())


def make_cells(study: Study) -> list[Cell]:
    """Every one- and two-way subgroup with at least MIN_CELL students, MIN_ARM per arm and MIN_SCHOOLS schools."""
    out = []

    def ok(m: np.ndarray) -> bool:
        t = study.treat[m]
        return (
            m.sum() >= MIN_CELL
            and t.sum() >= MIN_ARM
            and (1 - t).sum() >= MIN_ARM
            and schools_with_both_arms(study, m) >= MIN_SCHOOLS
        )

    for f, (_, levels, _) in enumerate(FAMILIES):
        for lev in range(len(levels)):
            cell = Cell((f,), (lev,), levels[lev], tested=not (len(levels) == 2 and lev == 1))
            if ok(membership(study, cell)):
                out.append(cell)
    for f, g in combinations(range(len(FAMILIES)), 2):
        for a in range(len(FAMILIES[f][1])):
            for b in range(len(FAMILIES[g][1])):
                cell = Cell((f, g), (a, b), f"{FAMILIES[f][1][a]} & {FAMILIES[g][1][b]}", tested=True)
                if ok(membership(study, cell)):
                    out.append(cell)
    return out


# --------------------------------------------------------------------------------------------
# Estimation (vectorised over subgroups)
# --------------------------------------------------------------------------------------------


def school_matrix(school: np.ndarray, n_schools: int) -> sparse.csr_matrix:
    """Sparse (schools x rows) indicator matrix, for school sums."""
    n = school.size
    return sparse.csr_matrix((np.ones(n), (school, np.arange(n))), shape=(n_schools, n))


def subgroup_effects(
    study: Study,
    treat: np.ndarray,
    y: np.ndarray,
    rows: np.ndarray | None = None,
    min_schools: int = MIN_SCHOOLS,
) -> dict[str, np.ndarray]:
    """Effect of a small class in every cell and outcome, with school fixed effects estimated within the cell.

    Returns arrays of shape (cells, outcomes): ``beta``, ``se`` (cluster-robust by school, CR1), ``df`` (schools
    that compare the two arms, minus one), ``n``. A cell is nan for an outcome when fewer than MIN_ARM_OUTCOME
    students with that outcome are in either arm, or fewer than ``min_schools`` schools have both arms. ``rows``
    restricts the estimation to a subset of students (a half of the schools).
    """
    k, n_out = len(study.cells), y.shape[1]
    beta = np.full((k, n_out), np.nan)
    se, df, nn = beta.copy(), beta.copy(), np.zeros((k, n_out))
    base = np.ones(study.n, dtype=bool) if rows is None else rows
    members = np.column_stack([membership(study, c) for c in study.cells]).astype(float)
    for j in range(n_out):
        r = base & ~np.isnan(y[:, j])
        sch, t, yy, S = study.school[r], treat[r], y[r, j], members[r]
        G = school_matrix(sch, study.n_schools)
        cnt = G @ S
        with np.errstate(invalid="ignore", divide="ignore"):
            tbar = np.where(cnt > 0, (G @ (S * t[:, None])) / cnt, 0.0)
            ybar = np.where(cnt > 0, (G @ (S * yy[:, None])) / cnt, 0.0)
        td = (t[:, None] - tbar[sch]) * S
        yd = (yy[:, None] - ybar[sch]) * S
        sxx = (td * td).sum(axis=0)
        n_t, n_c = (S * t[:, None]).sum(axis=0), (S * (1 - t)[:, None]).sum(axis=0)
        both = ((G @ (S * t[:, None])) > 0) & ((G @ (S * (1 - t)[:, None])) > 0)
        good = (n_t >= MIN_ARM_OUTCOME) & (n_c >= MIN_ARM_OUTCOME) & (both.sum(axis=0) >= min_schools)
        b = np.where(good, (td * yd).sum(axis=0) / np.where(sxx > 0, sxx, 1.0), np.nan)
        e = yd - np.nan_to_num(b) * td
        score = G @ (td * e)
        g_used = both.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            var = g_used / (g_used - 1) * (score**2).sum(axis=0) / sxx**2
        beta[:, j] = b
        se[:, j] = np.where(good, np.sqrt(var), np.nan)
        df[:, j] = np.where(good, g_used - 1, np.nan)
        nn[:, j] = S.sum(axis=0)
    return {"beta": beta, "se": se, "df": df, "n": nn}


def overall_effects(study: Study, treat: np.ndarray, y: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """(outcomes, 2) array: the effect of a small class on all students, with its cluster-robust SE."""
    out = np.zeros((y.shape[1], 2))
    base = np.ones(study.n, dtype=bool) if rows is None else rows
    for j in range(y.shape[1]):
        r = base & ~np.isnan(y[:, j])
        sch, t, yy = study.school[r], treat[r], y[r, j]
        G = school_matrix(sch, study.n_schools)
        cnt = np.asarray(G.sum(axis=1)).ravel()
        with np.errstate(invalid="ignore", divide="ignore"):
            td = t - np.where(cnt > 0, (G @ t) / cnt, 0.0)[sch]
            yd = yy - np.where(cnt > 0, (G @ yy) / cnt, 0.0)[sch]
        b = (td @ yd) / (td @ td)
        score = G @ (td * (yd - b * td))
        g = int(((G @ (td * td)) > 0).sum())
        out[j] = (b, math.sqrt(g / (g - 1) * (score**2).sum() / (td @ td) ** 2))
    return out


def _demean(G: sparse.csr_matrix, cnt: np.ndarray, sch: np.ndarray, X: np.ndarray) -> np.ndarray:
    return X - (G @ X / cnt[:, None])[sch] if X.ndim == 2 else X - (G @ X / cnt)[sch]


def interactions(
    study: Study,
    treat: np.ndarray,
    y: np.ndarray,
    rows: np.ndarray | None = None,
    min_schools: int = MIN_SCHOOLS,
) -> dict[str, np.ndarray]:
    """Difference between the effect in each tested cell and in the rest, by outcome.

    For each cell, the regression y = school + b T + c S + d T S on the students whose levels are known for the
    cell's families (and with the outcome), within-school demeaned. ``d`` is the interaction, with a
    cluster-robust (CR1) standard error by school. The t reference has as many degrees of freedom as there are
    schools comparing the two arms within the cell (or within the rest, if fewer), minus one, since those schools
    carry the information about ``d``. Returns arrays (cells, outcomes) ``d``, ``se``, ``t``, ``p``; untested
    cells, and cells with fewer than MIN_ARM_OUTCOME students in any of the four arms or fewer than
    ``min_schools`` comparing schools, are nan.
    """
    k, n_out = len(study.cells), y.shape[1]
    d = np.full((k, n_out), np.nan)
    se, pv, tt = d.copy(), d.copy(), d.copy()
    base = np.ones(study.n, dtype=bool) if rows is None else rows
    groups: dict[tuple[int, ...], list[int]] = {}
    for i, c in enumerate(study.cells):
        if c.tested:
            groups.setdefault(c.families, []).append(i)
    for fams, idx in groups.items():
        kn = base & known(study, fams)
        S_all = np.column_stack([membership(study, study.cells[i]) for i in idx]).astype(float)
        for j in range(n_out):
            r = kn & ~np.isnan(y[:, j])
            sch, t, yy, S = study.school[r], treat[r], y[r, j], S_all[r]
            G = school_matrix(sch, study.n_schools)
            cnt = np.asarray(G.sum(axis=1)).ravel()
            cnt_safe = np.where(cnt > 0, cnt, 1.0)
            TS = S * t[:, None]
            arm = np.column_stack(
                [TS.sum(0), (S - TS).sum(0), (t[:, None] - TS).sum(0), ((1 - t)[:, None] - S + TS).sum(0)]
            )
            good = (arm >= MIN_ARM_OUTCOME).all(axis=1)
            in_cell = ((G @ TS) > 0) & ((G @ (S - TS)) > 0)
            in_rest = ((G @ (t[:, None] - TS)) > 0) & ((G @ ((1 - t)[:, None] - S + TS)) > 0)
            g_eff = np.minimum(in_cell.sum(axis=0), in_rest.sum(axis=0))
            good &= g_eff >= min_schools
            yd, td = _demean(G, cnt_safe, sch, yy), _demean(G, cnt_safe, sch, t)
            Sd, TSd = _demean(G, cnt_safe, sch, S), _demean(G, cnt_safe, sch, TS)
            nk = len(idx)
            xtx = np.zeros((nk, 3, 3))
            xtx[:, 0, 0] = td @ td
            xtx[:, 0, 1] = xtx[:, 1, 0] = td @ Sd
            xtx[:, 0, 2] = xtx[:, 2, 0] = td @ TSd
            xtx[:, 1, 1] = (Sd * Sd).sum(0)
            xtx[:, 1, 2] = xtx[:, 2, 1] = (Sd * TSd).sum(0)
            xtx[:, 2, 2] = (TSd * TSd).sum(0)
            xty = np.column_stack([np.full(nk, td @ yd), Sd.T @ yd, TSd.T @ yd])
            # a subgroup constant within schools (school type) is absorbed by the fixed effects: drop its column
            absorbed = xtx[:, 1, 1] < 1e-9 * max(1.0, float(xtx[:, 0, 0].max()))
            xtx[absorbed, 1, :] = 0.0
            xtx[absorbed, :, 1] = 0.0
            xtx[absorbed, 1, 1] = 1.0
            xty[absorbed, 1] = 0.0
            singular = np.abs(np.linalg.det(xtx)) < 1e-12
            good &= ~singular
            xtx[~good] = np.eye(3)
            bread = np.linalg.inv(xtx)
            coef = np.einsum("kij,kj->ki", bread, xty)
            e = yd[:, None] - coef[:, 0] * td[:, None] - coef[:, 1] * Sd - coef[:, 2] * TSd
            sc = np.stack([G @ (td[:, None] * e), G @ (Sd * e), G @ (TSd * e)], axis=2)  # (G, k, 3)
            meat = np.einsum("gki,gkj->kij", sc, sc)
            g = int((cnt > 0).sum())
            n_r = r.sum()
            c = g / (g - 1) * (n_r - 1) / (n_r - 3)
            V = c * np.einsum("kij,kjl,klm->kim", bread, meat, bread)
            s = np.sqrt(np.maximum(V[:, 2, 2], 0.0))
            tval = coef[:, 2] / np.where(s > 0, s, np.nan)
            sel = np.array(idx)[good]
            d[sel, j] = coef[good, 2]
            se[sel, j] = s[good]
            tt[sel, j] = tval[good]
            pv[sel, j] = 2 * stats.t.sf(np.abs(tval[good]), g_eff[good] - 1)
    return {"d": d, "se": se, "t": tt, "p": pv}


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values (flat array, nan ignored)."""
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    order = np.argsort(q)
    m = q.size
    adj = np.maximum.accumulate((m - np.arange(m)) * q[order])
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values), nan ignored."""
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    m = q.size
    order = np.argsort(q)
    adj = q[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out[ok] = res
    return out


def dersimonian_laird(beta: np.ndarray, se: np.ndarray) -> dict[str, float | np.ndarray]:
    """Random-effects summary of subgroup effects: mean, between-subgroup SD tau, and shrunk effects."""
    ok = ~np.isnan(beta) & ~np.isnan(se) & (se > 0)
    b, s = beta[ok], se[ok]
    w = 1 / s**2
    mu = float((w * b).sum() / w.sum())
    q = float((w * (b - mu) ** 2).sum())
    tau2 = max(0.0, (q - (b.size - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    mu_re = float(((b / (s**2 + tau2)).sum()) / (1 / (s**2 + tau2)).sum())
    shrunk = np.full(beta.shape, np.nan)
    shrunk[ok] = mu_re + tau2 / (tau2 + s**2) * (b - mu_re)
    return {"mu": mu_re, "tau": math.sqrt(tau2), "q": q, "k": int(b.size), "shrunk": shrunk}


# --------------------------------------------------------------------------------------------
# Worker tasks (data loaded once per process)
# --------------------------------------------------------------------------------------------

_STUDY: Study | None = None


def _study() -> Study:
    global _STUDY
    if _STUDY is None:
        _STUDY = build_study(parse(fetch()))
    return _STUDY


def permute_classrooms(rng: np.random.Generator, study: Study) -> np.ndarray:
    """Relabel which classrooms in each school were the small ones, keeping every child in their classroom.

    Each classroom keeps its children, its teacher and whatever it shared (the classroom's own shock), and the
    school keeps its number of small classrooms. Only the label moves.
    """
    out = np.empty(study.n)
    for s in range(study.n_schools):
        rows = np.flatnonzero(study.school == s)
        rooms, first = np.unique(study.klass[rows], return_index=True)
        labels = study.treat[rows[first]]
        new = dict(zip(rooms, rng.permutation(labels), strict=True))
        out[rows] = [new[k] for k in study.klass[rows]]
    return out


def null_outcomes(study: Study, tau: np.ndarray, new_treat: np.ndarray, planted: float = 0.0) -> np.ndarray:
    """Outcomes under a constant effect tau (by outcome), with new assignments, plus a planted free-lunch effect."""
    y0 = study.y - study.treat[:, None] * tau[None, :]
    free = (study.codes[:, 2] == 0).astype(float)
    return y0 + new_treat[:, None] * (tau[None, :] + planted * free[:, None])


def run_permutation(task: tuple[int, tuple[float, ...]]) -> dict:
    """One draw of the constant-effect world: re-randomise, recompute every subgroup effect and interaction."""
    rep, tau = task
    study = _study()
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 1, rep]))
    t = permute_classrooms(rng, study)
    y = null_outcomes(study, np.array(tau), t)
    inter = interactions(study, t, y)
    eff = subgroup_effects(study, t, y)
    p = inter["p"].ravel()
    return {
        "naive": int(np.nansum(p < 0.05)),
        "holm": int(np.nansum(holm(p) < Q_LEVEL)),
        "bh": int(np.nansum(bh(p) < Q_LEVEL)),
        "max_abs_t": float(np.nanmax(np.abs(inter["t"]))),
        "p_hist": np.histogram(p[~np.isnan(p)], bins=20, range=(0, 1))[0].tolist(),
        "tau_dl": [dersimonian_laird(eff["beta"][:, j], eff["se"][:, j])["tau"] for j in range(len(OUTCOMES))],
        "krueger_d": inter["d"][krueger_cells(study)].tolist(),
        "sig_effects": int(np.nansum(eff["beta"] / eff["se"] > stats.t.ppf(0.975, eff["df"]))),
        "max_consistent": int(consistent_outcomes(inter["d"], inter["p"]).max()),
        "free_lunch": planted_summary(study, inter, 0.0),
    }


def consistent_outcomes(d: np.ndarray, p: np.ndarray) -> np.ndarray:
    """For each cell, the number of outcomes with p < 0.05, counted in the more common direction."""
    hit = np.nan_to_num(p, nan=1.0) < 0.05
    return np.maximum((hit & (d > 0)).sum(axis=1), (hit & (d < 0)).sum(axis=1))


def permute_children(rng: np.random.Generator, study: Study) -> np.ndarray:
    """Relabel the children within each school one by one, ignoring their classrooms (the wrong null)."""
    out = study.treat.copy()
    for s in range(study.n_schools):
        rows = np.flatnonzero(study.school == s)
        out[rows] = study.treat[rng.permutation(rows)]
    return out


def run_child_permutation(task: tuple[int, tuple[float, ...]]) -> dict:
    """The constant-effect world built by relabelling children instead of classrooms."""
    rep, tau = task
    study = _study()
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 4, rep]))
    t = permute_children(rng, study)
    inter = interactions(study, t, null_outcomes(study, np.array(tau), t))
    return {
        "naive": int(np.nansum(inter["p"] < 0.05)),
        "max_abs_t": float(np.nanmax(np.abs(inter["t"]))),
        "krueger_d": inter["d"][krueger_cells(study)].tolist(),
    }


def krueger_cells(study: Study) -> list[int]:
    """Indices of the one-way cells for Black students and students on free lunch, in that order."""
    out = []
    for fam, lev in (("ethnicity", "Black"), ("lunch", "free lunch")):
        f = [x[0] for x in FAMILIES].index(fam)
        out.append(
            next(
                i for i, c in enumerate(study.cells) if c.families == (f,) and c.levels == (FAMILIES[f][1].index(lev),)
            )
        )
    return out


def run_split(rep: int) -> dict:
    """Find subgroups in a random half of the schools and measure them in the other half."""
    study = _study()
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 2, rep]))
    perm = rng.permutation(study.n_schools)
    half_a = np.isin(study.school, perm[: study.n_schools // 2])
    half_b = ~half_a
    ea = subgroup_effects(study, study.treat, study.y, rows=half_a, min_schools=MIN_SCHOOLS_HALF)
    eb = subgroup_effects(study, study.treat, study.y, rows=half_b, min_schools=MIN_SCHOOLS_HALF)
    oa = overall_effects(study, study.treat, study.y, rows=half_a)
    ob = overall_effects(study, study.treat, study.y, rows=half_b)
    picks = []
    dev_a, dev_b, err_raw, err_shrunk, err_overall = [], [], [], [], []
    for j in range(len(OUTCOMES)):
        both = ~np.isnan(ea["beta"][:, j]) & ~np.isnan(eb["beta"][:, j])
        dl = dersimonian_laird(np.where(both, ea["beta"][:, j], np.nan), np.where(both, ea["se"][:, j], np.nan))
        order = np.argsort(-np.where(both, ea["beta"][:, j], -np.inf))[:TOP_PICKS]
        for i in order:
            picks.append(
                {
                    "outcome": j,
                    "cell": int(i),
                    "a": float(ea["beta"][i, j]),
                    "a_shrunk": float(dl["shrunk"][i]),
                    "b": float(eb["beta"][i, j]),
                    "overall_a": float(oa[j, 0]),
                    "overall_b": float(ob[j, 0]),
                }
            )
        a_j, b_j = ea["beta"][both, j], eb["beta"][both, j]
        dev_a.append(a_j - oa[j, 0])
        dev_b.append(b_j - ob[j, 0])
        err_raw.append(b_j - a_j)
        err_shrunk.append(b_j - dl["shrunk"][both])
        err_overall.append(b_j - oa[j, 0])
    da, db = np.concatenate(dev_a), np.concatenate(dev_b)
    ia = interactions(study, study.treat, study.y, rows=half_a, min_schools=MIN_SCHOOLS_HALF)
    ib = interactions(study, study.treat, study.y, rows=half_b, min_schools=MIN_SCHOOLS_HALF)
    qa = bh(ia["p"].ravel()).reshape(ia["p"].shape)
    found = np.argwhere(qa < 0.10)
    replicated = [bool(ib["p"][i, j] < 0.05 and np.sign(ib["d"][i, j]) == np.sign(ia["d"][i, j])) for i, j in found]
    return {
        "picks": picks,
        "slope": float(np.polyfit(da, db, 1)[0]),
        "mse_raw": float(np.mean(np.concatenate(err_raw) ** 2)),
        "mse_shrunk": float(np.mean(np.concatenate(err_shrunk) ** 2)),
        "mse_overall": float(np.mean(np.concatenate(err_overall) ** 2)),
        "naive_a": int(np.nansum(ia["p"] < 0.05)),
        "bh_a": int(found.shape[0]),
        "bh_replicated": int(sum(replicated)),
    }


def run_power(task: tuple[int, float, tuple[float, ...]]) -> dict:
    """A constant-effect world plus a planted extra effect for students on free lunch."""
    rep, planted, tau = task
    study = _study()
    rng = np.random.default_rng(np.random.SeedSequence([SEED, 3, rep, int(round(planted * 1000))]))
    t = permute_classrooms(rng, study)
    y = null_outcomes(study, np.array(tau), t, planted)
    return planted_summary(study, interactions(study, t, y), planted)


def planted_summary(study: Study, inter: dict[str, np.ndarray], planted: float) -> dict:
    """What a search, the 16 pre-specified tests and the pre-specified average say about students on free lunch."""
    kc = krueger_cells(study)
    cell = kc[1]
    p_all = inter["p"].ravel()
    q_bh, q_holm = bh(p_all).reshape(inter["p"].shape), holm(p_all).reshape(inter["p"].shape)
    q_holm16 = holm(inter["p"][kc].ravel()).reshape(2, -1)[1]
    order = np.argsort(np.nan_to_num(p_all, nan=2.0))
    rank = np.empty(p_all.size, dtype=int)
    rank[order] = np.arange(1, p_all.size + 1)
    rank = rank.reshape(inter["p"].shape)
    lunch = np.array([2 in c.families for c in study.cells])
    found = q_bh < Q_LEVEL
    top = int(np.unravel_index(order[0], inter["p"].shape)[0])
    return {
        "planted": planted,
        "p": inter["p"][cell].tolist(),
        "q_bh": q_bh[cell].tolist(),
        "q_holm": q_holm[cell].tolist(),
        "q_holm16": q_holm16.tolist(),
        "rank": rank[cell].tolist(),
        "d_mean": float(np.mean(inter["d"][cell])),
        "bh_lunch": int(found[lunch].sum()),
        "bh_other": int(found[~lunch].sum()),
        "top_lunch": bool(lunch[top]),
    }


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def summarise_real(study: Study) -> dict:
    """Everything computed on the real assignment."""
    overall = overall_effects(study, study.treat, study.y)
    eff = subgroup_effects(study, study.treat, study.y)
    inter = interactions(study, study.treat, study.y)
    p = inter["p"]
    dl = [dersimonian_laird(eff["beta"][:, j], eff["se"][:, j]) for j in range(len(OUTCOMES))]
    one_way = [i for i, c in enumerate(study.cells) if len(c.families) == 1]
    return {
        "n": study.n,
        "schools": study.n_schools,
        "classrooms": int(study.klass.max()) + 1,
        "small_rooms": int(np.unique(study.klass[study.treat == 1]).size),
        "treated": int(study.treat.sum()),
        "outcome_n": [int((~np.isnan(study.y[:, j])).sum()) for j in range(len(OUTCOMES))],
        "raw_mean_sd": study.raw_mean_sd,
        "overall": overall.tolist(),
        "cells": [
            {"label": c.label, "families": list(c.families), "levels": list(c.levels), "tested": c.tested}
            for c in study.cells
        ],
        "one_way": one_way,
        "students": [int(membership(study, c).sum()) for c in study.cells],
        "cell_schools": [schools_with_both_arms(study, membership(study, c)) for c in study.cells],
        "beta": eff["beta"].tolist(),
        "se": eff["se"].tolist(),
        "df": eff["df"].tolist(),
        "n_cell": eff["n"].tolist(),
        "d": inter["d"].tolist(),
        "d_se": inter["se"].tolist(),
        "t": inter["t"].tolist(),
        "p": p.tolist(),
        "holm": holm(p.ravel()).reshape(p.shape).tolist(),
        "bh": bh(p.ravel()).reshape(p.shape).tolist(),
        "dl": [{"mu": x["mu"], "tau": x["tau"], "q": x["q"], "k": x["k"]} for x in dl],
        "shrunk": [x["shrunk"].tolist() for x in dl],
        "krueger": krueger_cells(study),
        "family_names": [f[0] for f in FAMILIES],
    }


def _section_search(real: dict) -> None:
    beta, se, df, p = (np.array(real[k], dtype=float) for k in ("beta", "se", "df", "p"))
    cells = real["cells"]
    one = [i for i, c in enumerate(cells) if len(c["families"]) == 1]
    two = [i for i, c in enumerate(cells) if len(c["families"]) == 2]
    est = ~np.isnan(beta)
    print()
    print(
        f"== The search: {len(one)} one-way and {len(two)} two-way subgroups (at least {MIN_CELL} students, "
        f"{MIN_ARM} per arm, {MIN_SCHOOLS} schools with both arms)"
    )
    print(f"   {int(est.sum())} subgroup-outcome effects, {int((~np.isnan(p)).sum())} interaction tests")
    crit = stats.t.ppf(0.975, df)
    z = beta / se
    print(
        f"   subgroup effects significantly positive {int(np.nansum(z > crit))}, not significant "
        f"{int(np.nansum(np.abs(z) <= crit))}, significantly negative {int(np.nansum(z < -crit))}"
    )
    print(
        f"   subgroup effects: smallest {np.nanmin(beta):+.3f}, largest {np.nanmax(beta):+.3f}; subgroup size median "
        f"{np.median(real['students']):.0f} students, {np.median(real['cell_schools']):.0f} schools"
    )
    # pairs from two-level families: one level significant, the other not, the difference between them not
    gs, total = 0, 0
    for i in one:
        mates = [m for m in one if cells[m]["families"] == cells[i]["families"] and m != i]
        if not cells[i]["tested"] or len(mates) != 1:
            continue
        m = mates[0]
        for j in range(len(OUTCOMES)):
            if np.isnan(z[i, j]) or np.isnan(z[m, j]) or np.isnan(p[i, j]):
                continue
            total += 1
            gs += int((abs(z[i, j]) > crit[i, j]) != (abs(z[m, j]) > crit[m, j]) and p[i, j] >= 0.05)
    print(
        f"   two-level families: in {gs} of {total} family-outcome pairs one level is significant and the other is "
        "not, while the difference between them is not"
    )


def _section_interactions(real: dict) -> None:
    d, d_se, p = (np.array(real[k], dtype=float) for k in ("d", "d_se", "p"))
    holm_q, bh_q = np.array(real["holm"], dtype=float), np.array(real["bh"], dtype=float)
    cells = real["cells"]
    pp = p[~np.isnan(p)]
    within = sum(int(np.nansum(bh(p[:, j]) < Q_LEVEL)) for j in range(len(OUTCOMES)))
    print()
    print(f"== Interaction tests on the real assignment ({pp.size}), effect in the subgroup minus the rest:")
    print(
        f"   p < 0.05: {int((pp < 0.05).sum())} ({100 * (pp < 0.05).mean():.1f}%), p < 0.01: {int((pp < 0.01).sum())}, "
        f"Bonferroni threshold {0.05 / pp.size:.1e}"
    )
    print(
        f"   Holm < {Q_LEVEL}: {int(np.nansum(holm_q < Q_LEVEL))}, BH q < {Q_LEVEL}: {int(np.nansum(bh_q < Q_LEVEL))}, "
        f"BH q < 0.10: {int(np.nansum(bh_q < 0.10))}, BH q < {Q_LEVEL} within each outcome: {within}"
    )
    flat = np.argsort(np.nan_to_num(p, nan=2.0), axis=None)[:10]
    print("   ten smallest p-values:")
    for f in flat:
        i, j = np.unravel_index(f, p.shape)
        print(
            f"   {cells[i]['label']:52} {OUTCOME_NAMES[OUTCOMES[j]]:22} d {d[i, j]:+.3f} (SE {d_se[i, j]:.3f}) "
            f"p {p[i, j]:.4f} Holm {holm_q[i, j]:.3f} BH {bh_q[i, j]:.3f}"
        )
    print("   the three smallest, on every outcome:")
    shown: list[int] = []
    for f in flat:
        i = int(np.unravel_index(f, p.shape)[0])
        if i in shown:
            continue
        shown.append(i)
        print(f"   {cells[i]['label']} ({real['students'][i]} students, {real['cell_schools'][i]} schools):")
        for j, o in enumerate(OUTCOMES):
            if np.isnan(d[i, j]):
                print(f"   {'':4}{OUTCOME_NAMES[o]:22} too few students or schools")
            else:
                print(f"   {'':4}{OUTCOME_NAMES[o]:22} d {d[i, j]:+.3f} (SE {d_se[i, j]:.3f}) p {p[i, j]:.4f}")
        if len(shown) == 3:
            break
    cons = consistent_outcomes(d, p)
    best = int(np.argmax(cons))
    print(
        f"   most outcomes at p < 0.05 in one direction for a single subgroup: {cons.max()} ({cells[best]['label']}); "
        f"subgroups with at least 3: {int((cons >= 3).sum())}"
    )


def _section_null(real: dict, perms: list[dict]) -> None:
    p = np.array(real["p"], dtype=float)
    pp = p[~np.isnan(p)]
    naive = np.array([x["naive"] for x in perms])
    hb = np.array([x["holm"] for x in perms])
    bb = np.array([x["bh"] for x in perms])
    mt = np.array([x["max_abs_t"] for x in perms])
    obs_naive = int((pp < 0.05).sum())
    tall = np.abs(np.array(real["t"], dtype=float))
    obs_mt = float(np.nanmax(tall))
    print()
    print(f"== Constant-effect world: {len(perms)} relabellings of the small classrooms within each school")
    print(
        f"   interaction p < 0.05: mean {naive.mean():.1f}, median {np.median(naive):.0f}, 5th to 95th percentile "
        f"{np.percentile(naive, 5):.0f} to {np.percentile(naive, 95):.0f}, maximum {naive.max()}"
    )
    print(f"   observed {obs_naive}, share of draws with at least as many {np.mean(naive >= obs_naive):.3f}")
    print(
        f"   draws with at least one Holm discovery {np.mean(hb > 0):.3f}, with at least one BH discovery "
        f"{np.mean(bb > 0):.3f}; mean BH discoveries {bb.mean():.2f}"
    )
    print(
        f"   largest |t| in the search: null median {np.median(mt):.2f}, 95th percentile {np.percentile(mt, 95):.2f}; "
        f"observed {obs_mt:.2f}, share of draws at least as large {np.mean(mt >= obs_mt):.3f}"
    )
    beyond = int(np.sum(tall > np.percentile(mt, 95)))
    print(f"   interactions beyond the null 95th percentile of the largest |t|: {beyond}")
    hist = np.array([x["p_hist"] for x in perms])
    obs_hist = np.histogram(pp, bins=20, range=(0, 1))[0]
    print(
        f"   p-values below 0.05: observed {obs_hist[0]}, null 5th-95th {np.percentile(hist[:, 0], 5):.0f}-"
        f"{np.percentile(hist[:, 0], 95):.0f}; above 0.95: observed {obs_hist[-1]}, null 5th-95th "
        f"{np.percentile(hist[:, -1], 5):.0f}-{np.percentile(hist[:, -1], 95):.0f}"
    )
    mc = np.array([x["max_consistent"] for x in perms])
    obs_mc = int(consistent_outcomes(np.array(real["d"], dtype=float), p).max())
    print(
        f"   most outcomes at p < 0.05 in one direction for a single subgroup: null median {np.median(mc):.0f}, "
        f"share of draws with at least {obs_mc}: {np.mean(mc >= obs_mc):.3f}"
    )
    sig = np.array([x["sig_effects"] for x in perms])
    print(
        f"   significantly positive subgroup effects: null mean {sig.mean():.0f}, 5th-95th "
        f"{np.percentile(sig, 5):.0f}-{np.percentile(sig, 95):.0f}"
    )


def _section_children(real: dict, perms: list[dict], children: list[dict]) -> None:
    d_se, d = np.array(real["d_se"], dtype=float), np.array(real["d"], dtype=float)
    kc = real["krueger"]
    rooms = np.array([x["krueger_d"] for x in perms])
    kids = np.array([x["krueger_d"] for x in children])
    print()
    print(f"== Children relabelled one by one within each school instead of classrooms ({len(children)} draws)")
    for r, i in enumerate(kc):
        avg = abs(float(np.mean(d[i])))
        print(
            f"   {real['cells'][i]['label']}: SD of the difference, mean over the eight scores: children "
            f"{kids[:, r, :].std(axis=0).mean():.3f}, classrooms {rooms[:, r, :].std(axis=0).mean():.3f}, "
            f"reported SE {np.mean(d_se[i]):.3f}"
        )
        print(
            f"   {'':4}average over the eight scores {d[i].mean():+.3f}: permutation p children "
            f"{np.mean(np.abs(kids[:, r, :].mean(axis=1)) >= avg):.3f}, classrooms "
            f"{np.mean(np.abs(rooms[:, r, :].mean(axis=1)) >= avg):.3f}"
        )
    naive = np.array([x["naive"] for x in children])
    mt = np.array([x["max_abs_t"] for x in children])
    print(
        f"   interaction tests at p < 0.05 per search: children median {np.median(naive):.0f}, 5th-95th "
        f"{np.percentile(naive, 5):.0f}-{np.percentile(naive, 95):.0f}; largest |t| 95th percentile "
        f"{np.percentile(mt, 95):.2f}"
    )


def _section_shrinkage(real: dict, perms: list[dict]) -> None:
    beta = np.array(real["beta"], dtype=float)
    taus = np.array([x["tau_dl"] for x in perms]) if perms else None
    print()
    print("== Empirical Bayes (DerSimonian-Laird) across all subgroups, by outcome:")
    for j, o in enumerate(OUTCOMES):
        x = real["dl"][j]
        sh = np.array(real["shrunk"][j], dtype=float)
        print(
            f"   {OUTCOME_NAMES[o]:22} {x['k']} subgroups, mean {x['mu']:+.3f}, tau {x['tau']:.3f}; raw "
            f"{np.nanmin(beta[:, j]):+.3f} to {np.nanmax(beta[:, j]):+.3f}, shrunk {np.nanmin(sh):+.3f} to "
            f"{np.nanmax(sh):+.3f}"
        )
        if taus is not None:
            print(
                f"   {'':4}null tau: zero in {np.mean(taus[:, j] == 0):.3f} of draws, 95th percentile "
                f"{np.percentile(taus[:, j], 95):.3f}, at least the observed {np.mean(taus[:, j] >= x['tau']):.3f}"
            )


def _section_splits(splits: list[dict]) -> None:
    picks = [pk for s in splits for pk in s["picks"]]
    a, ash, b = (np.array([pk[k] for pk in picks]) for k in ("a", "a_shrunk", "b"))
    oa, ob = (np.array([pk[k] for pk in picks]) for k in ("overall_a", "overall_b"))
    print()
    print(
        f"== Split-sample replication: {len(splits)} random halves of the schools; in half A the {TOP_PICKS} "
        "subgroups with the largest effect on each outcome"
    )
    print(
        f"   picked: effect in half A {a.mean():+.3f}, shrunk prediction {ash.mean():+.3f}, effect in half B "
        f"{b.mean():+.3f}; all students: half A {oa.mean():+.3f}, half B {ob.mean():+.3f}"
    )
    print(
        f"   excess over all students: half A {np.mean(a - oa):+.3f}, half B {np.mean(b - ob):+.3f}, retained "
        f"{np.mean(b - ob) / np.mean(a - oa):.2f}; below the all-student effect in half B {np.mean(b < ob):.3f}"
    )
    sl = np.array([s["slope"] for s in splits])
    print(
        f"   all subgroups, slope of the half-B excess on the half-A excess: mean {sl.mean():.2f}, 5th-95th "
        f"{np.percentile(sl, 5):.2f} to {np.percentile(sl, 95):.2f}"
    )
    mr, ms, mo = (np.array([s[k] for s in splits]) for k in ("mse_raw", "mse_shrunk", "mse_overall"))
    print(
        f"   mean squared error predicting half-B subgroup effects: half-A estimate {mr.mean():.4f}, shrunk "
        f"{ms.mean():.4f}, half-A effect for all students {mo.mean():.4f}"
    )
    na, ba, br = (np.array([s[k] for s in splits]) for k in ("naive_a", "bh_a", "bh_replicated"))
    print(
        f"   interactions in half A: p < 0.05 mean {na.mean():.1f}; BH q < 0.10 in {np.mean(ba > 0):.3f} of splits, "
        f"{int(ba.sum())} discoveries in all, {int(br.sum())} replicate in half B (same sign, p < 0.05)"
    )


def _section_krueger(real: dict, perms: list[dict]) -> np.ndarray | None:
    d, d_se, p = (np.array(real[k], dtype=float) for k in ("d", "d_se", "p"))
    bh_q = np.array(real["bh"], dtype=float)
    kc = real["krueger"]
    kd = np.array([x["krueger_d"] for x in perms]) if perms else None  # (perms, 2, outcomes)
    h16 = holm(p[kc].ravel()).reshape(2, len(OUTCOMES))
    print()
    print("== Krueger's two subgroups as pre-specified tests (effect in the subgroup minus the rest)")
    for r, i in enumerate(kc):
        print(f"   {real['cells'][i]['label']} ({real['students'][i]} students, {real['cell_schools'][i]} schools):")
        for j, o in enumerate(OUTCOMES):
            perm = "" if kd is None else f", permutation p {np.mean(np.abs(kd[:, r, j]) >= abs(d[i, j])):.3f}"
            print(
                f"   {'':4}{OUTCOME_NAMES[o]:22} d {d[i, j]:+.3f} (SE {d_se[i, j]:.3f}) p {p[i, j]:.4f}, "
                f"Holm over 16 {h16[r, j]:.3f}, BH over the search {bh_q[i, j]:.3f}{perm}"
            )
        avg = float(np.mean(d[i]))
        line = f"   {'':4}average over the eight outcomes {avg:+.3f}, positive in {int((d[i] > 0).sum())} of 8"
        if kd is not None:
            null_avg = np.abs(kd[:, r, :].mean(axis=1))
            line += (
                f", permutation p {np.mean(null_avg >= abs(avg)):.3f} (null 95th percentile "
                f"{np.percentile(null_avg, 95):.3f})"
            )
        print(line)
    return kd


POWER_RULES = (
    "any of 8 outcomes at p < 0.05,\nno correction",
    "BH over the whole search",
    "Holm over the whole search",
    "Holm over 16 pre-specified\ntests",
    "one pre-specified test:\naverage over the 8 outcomes",
)


def power_table(perms: list[dict], power: list[dict]) -> tuple[list[str], list[float], np.ndarray]:
    """Share of runs in which each procedure reports that students on free lunch gain more, by planted size.

    Size 0 is the constant-effect world itself. The pre-specified average is compared with the 95th percentile of
    its absolute value in that world, so its share at size 0 is 5% by construction.
    """
    kd = np.array([x["krueger_d"] for x in perms])
    crit = float(np.percentile(np.abs(kd[:, 1, :].mean(axis=1)), 95))
    runs = [x["free_lunch"] for x in perms] + power
    deltas = sorted({x["planted"] for x in runs})
    rules = (
        lambda x: min(x["p"]) < 0.05,
        lambda x: min(x["q_bh"]) < Q_LEVEL,
        lambda x: min(x["q_holm"]) < Q_LEVEL,
        lambda x: min(x["q_holm16"]) < 0.05,
        lambda x: abs(x["d_mean"]) >= crit,
    )
    table = np.array([[np.mean([rule(x) for x in runs if x["planted"] == dl]) for dl in deltas] for rule in rules])
    return list(POWER_RULES), deltas, table


def _section_power(power: list[dict], perms: list[dict], kd: np.ndarray | None) -> None:
    crit = None if kd is None else float(np.percentile(np.abs(kd[:, 1, :].mean(axis=1)), 95))
    power = [x["free_lunch"] for x in perms] + power
    print()
    print("== Planted extra effect for students on free lunch (constant-effect world otherwise; delta 0 is the null)")
    for delta in sorted({x["planted"] for x in power}):
        rs = [x for x in power if x["planted"] == delta]
        pm, qb, qh, q16, rk = (np.array([x[k] for x in rs]) for k in ("p", "q_bh", "q_holm", "q_holm16", "rank"))
        mean_d = np.mean([x["d_mean"] for x in rs])
        print(f"   delta {delta:.2f} SD, {len(rs)} runs; mean estimated interaction {mean_d:+.3f}")
        print(
            f"   {'':4}per outcome found: p < 0.05 {np.mean(pm < 0.05):.3f}, Holm over the 16 pre-specified "
            f"{np.mean(q16 < 0.05):.3f}, BH over the search {np.mean(qb < Q_LEVEL):.3f}, Holm over the search "
            f"{np.mean(qh < Q_LEVEL):.3f}"
        )
        print(
            f"   {'':4}runs with at least one outcome found: p < 0.05 {np.mean((pm < 0.05).any(axis=1)):.3f}, Holm "
            f"over the 16 {np.mean((q16 < 0.05).any(axis=1)):.3f}, BH over the search "
            f"{np.mean((qb < Q_LEVEL).any(axis=1)):.3f}"
        )
        if crit is not None:
            hits = np.mean([abs(x["d_mean"]) >= crit for x in rs])
            print(f"   {'':4}pre-specified average over the eight outcomes beyond {crit:.3f} in {hits:.3f} of runs")
        print(
            f"   {'':4}rank of its best outcome in the search: median {np.median(rk.min(axis=1)):.0f}; top hit of the "
            f"search involves the lunch family in {np.mean([x['top_lunch'] for x in rs]):.3f} of runs"
        )
        print(
            f"   {'':4}BH discoveries per run: cells involving the lunch family "
            f"{np.mean([x['bh_lunch'] for x in rs]):.2f}, other cells {np.mean([x['bh_other'] for x in rs]):.2f}"
        )


def _section_power_table(perms: list[dict], power: list[dict]) -> None:
    labels, deltas, table = power_table(perms, power)
    print(
        "   share of runs that flag students on free lunch, by planted size "
        + ", ".join(f"{dl:.2f}" for dl in deltas)
        + ":"
    )
    for label, row in zip(labels, table, strict=True):
        print(f"   {'':4}{label.replace(chr(10), ' '):52} " + "  ".join(f"{v:.3f}" for v in row))


def print_report(
    real: dict, perms: list[dict], children: list[dict], splits: list[dict], power: list[dict], cfg: dict
) -> None:
    """Every number in the article, in the order the article uses them."""
    print("Subgroup analysis and multiple comparisons in the Tennessee STAR class-size experiment")
    print(
        f"seed {SEED}; {cfg['n_perm']} classroom relabellings, {cfg['n_child']} child relabellings, "
        f"{cfg['n_split']} splits, {cfg['n_power']} planted-effect runs per size"
    )
    print()
    print(
        f"== Data: {real['n']} kindergarten entrants in {real['schools']} schools, {real['treated']} in small "
        f"classes; {real['classrooms']} classrooms reconstructed, {real['small_rooms']} of them small"
    )
    print("   effect of a small class (school fixed effects, SE clustered by school), in control-group SDs:")
    for j, o in enumerate(OUTCOMES):
        m, sd = real["raw_mean_sd"][j]
        b, e = real["overall"][j]
        print(
            f"   {OUTCOME_NAMES[o]:22} n {real['outcome_n'][j]:5}  {b:+.3f} (SE {e:.3f})  "
            f"[control mean {m:.1f}, SD {sd:.1f}]"
        )
    _section_search(real)
    _section_interactions(real)
    if perms:
        _section_null(real, perms)
    if perms and children:
        _section_children(real, perms, children)
    _section_shrinkage(real, perms)
    if splits:
        _section_splits(splits)
    kd = _section_krueger(real, perms)
    if power and perms:
        _section_power(power, perms, kd)
        _section_power_table(perms, power)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--from-results", action="store_true")
    args = parser.parse_args()
    cfg = {"n_perm": N_PERM, "n_child": N_CHILD, "n_split": N_SPLIT, "n_power": N_POWER}
    outdir = HERE / "results"
    if args.quick:
        cfg = {"n_perm": 8, "n_child": 8, "n_split": 6, "n_power": 4}
        outdir = outdir / "quick"
    if args.from_results:
        res = json.loads((outdir / "results.json").read_text())
        print_report(res["real"], res["perms"], res["children"], res["splits"], res["power"], res["cfg"])
        return
    t0 = time.perf_counter()
    study = _study()
    real = summarise_real(study)
    tau = tuple(float(x[0]) for x in real["overall"])
    print(f"# real data {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    with Pool(args.workers) as pool:
        perms = pool.map(run_permutation, [(r, tau) for r in range(cfg["n_perm"])], chunksize=1)
        print(f"# permutations {time.perf_counter() - t0:.1f} s", file=sys.stderr)
        children = pool.map(run_child_permutation, [(r, tau) for r in range(cfg["n_child"])], chunksize=1)
        print(f"# child relabellings {time.perf_counter() - t0:.1f} s", file=sys.stderr)
        splits = pool.map(run_split, range(cfg["n_split"]), chunksize=1)
        print(f"# splits {time.perf_counter() - t0:.1f} s", file=sys.stderr)
        power = pool.map(run_power, [(r, dl, tau) for dl in PLANTED for r in range(cfg["n_power"])], chunksize=1)
        print(f"# power {time.perf_counter() - t0:.1f} s", file=sys.stderr)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "results.json").write_text(
        json.dumps({"real": real, "perms": perms, "children": children, "splits": splits, "power": power, "cfg": cfg})
    )
    print_report(real, perms, children, splits, power, cfg)


if __name__ == "__main__":
    main()
