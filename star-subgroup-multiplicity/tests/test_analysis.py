"""Tests on synthetic students: estimators against a dummy-variable regression, corrections, the relabelling."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import analysis as a  # noqa: E402
import check_output  # noqa: E402

OUT = ("readk", "mathk", "read1", "math1", "read2", "math2", "read3", "math3")


def synthetic_rows(seed: int = 0, n_schools: int = 16) -> list[dict]:
    """Students in the STAR file's format: per school one or two small classrooms and two regular ones."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(1, n_schools + 1):
        school_type = ("inner-city", "suburban", "rural", "urban")[s % 4]
        n_small = 1 + s % 2
        rooms = [("small", 15)] * n_small + [("regular", 22), ("regular+aide", 22)]
        for kind, size in rooms:
            teacher = {
                "experiencek": str(int(rng.integers(0, 25))),
                "degreek": ("bachelor", "master")[int(rng.integers(0, 2))],
                "ladderk": ("level1", "apprentice")[int(rng.integers(0, 2))],
                "tethnicityk": ("cauc", "afam")[int(rng.random() < 0.2)],
            }
            room_shock = rng.normal(0, 0.3)
            for _ in range(size):
                row = {
                    "stark": kind,
                    "schoolidk": str(s),
                    "schoolk": school_type,
                    "gender": ("female", "male")[int(rng.integers(0, 2))],
                    "ethnicity": ("cauc", "afam")[int(rng.random() < 0.35)],
                    "lunchk": ("free", "non-free")[int(rng.integers(0, 2))],
                    "birth": f"{1979 + int(rng.integers(0, 2))} Q{int(rng.integers(1, 5))}",
                    **teacher,
                }
                small = kind == "small"
                for o in OUT:
                    y = 500 + 10 * s + 40 * (room_shock + rng.normal()) + 8 * small
                    row[o] = "" if rng.random() < 0.1 else f"{y:.0f}"
                rows.append(row)
    return rows


def dummy_regression(y: np.ndarray, X: np.ndarray, school: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS with school dummies and the CR1 sandwich by school (the reference for the vectorised code)."""
    schools = np.unique(school)
    D = (school[:, None] == schools[None, :]).astype(float)
    Z = np.column_stack([X, D])
    bread = np.linalg.pinv(Z.T @ Z)
    b = bread @ Z.T @ y
    e = y - Z @ b
    scores = np.array([Z[school == g].T @ e[school == g] for g in schools])
    return b[: X.shape[1]], bread, scores


class TestEstimators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = a.build_study(synthetic_rows())

    def test_classrooms_follow_teachers(self):
        s = self.study
        for k in np.unique(s.klass):
            members = s.klass == k
            self.assertEqual(np.unique(s.school[members]).size, 1)
            self.assertEqual(np.unique(s.treat[members]).size, 1)

    def test_subgroup_effects_match_dummy_regression(self):
        s = self.study
        eff = a.subgroup_effects(s, s.treat, s.y)
        checked = 0
        for i, cell in enumerate(s.cells[:6]):
            for j in (0, 3):
                if np.isnan(eff["beta"][i, j]):
                    continue
                m = a.membership(s, cell) & ~np.isnan(s.y[:, j])
                b, bread, scores = dummy_regression(s.y[m, j], s.treat[m][:, None], s.school[m])
                g = eff["df"][i, j] + 1
                v = g / (g - 1) * (bread @ scores.T @ scores @ bread)[0, 0]
                self.assertAlmostEqual(eff["beta"][i, j], b[0], places=10)
                self.assertAlmostEqual(eff["se"][i, j], np.sqrt(v), places=10)
                checked += 1
        self.assertGreater(checked, 4)

    def test_interactions_match_dummy_regression(self):
        s = self.study
        inter = a.interactions(s, s.treat, s.y)
        checked = 0
        for i, cell in enumerate(s.cells):
            if not cell.tested or np.isnan(inter["d"][i, 1]):
                continue
            r = a.known(s, cell.families) & ~np.isnan(s.y[:, 1])
            sub = a.membership(s, cell)[r].astype(float)
            t = s.treat[r]
            X = np.column_stack([t, sub, t * sub])
            b, bread, scores = dummy_regression(s.y[r, 1], X, s.school[r])
            g, n = np.unique(s.school[r]).size, r.sum()
            v = g / (g - 1) * (n - 1) / (n - 3) * (bread @ scores.T @ scores @ bread)[2, 2]
            self.assertAlmostEqual(inter["d"][i, 1], b[2], places=8)
            self.assertAlmostEqual(inter["se"][i, 1], np.sqrt(v), places=8)
            checked += 1
            if checked == 6:
                break
        self.assertEqual(checked, 6)

    def test_relabelling_keeps_classrooms_and_counts(self):
        s = self.study
        t = a.permute_classrooms(np.random.default_rng(3), s)
        for k in np.unique(s.klass):
            self.assertEqual(np.unique(t[s.klass == k]).size, 1)
        for g in range(s.n_schools):
            rooms = s.school == g
            self.assertEqual(np.unique(s.klass[rooms & (t == 1)]).size, np.unique(s.klass[rooms & (s.treat == 1)]).size)

    def test_constant_effect_world_has_the_given_effect(self):
        s = self.study
        tau = a.overall_effects(s, s.treat, s.y)[:, 0]
        y = a.null_outcomes(s, tau, s.treat)
        np.testing.assert_allclose(np.nan_to_num(y), np.nan_to_num(s.y), atol=1e-12)


class TestCorrections(unittest.TestCase):
    def test_holm_and_bh(self):
        p = np.array([0.01, 0.04, 0.03, 0.005, np.nan])
        np.testing.assert_allclose(a.holm(p)[:4], [0.03, 0.06, 0.06, 0.02])
        np.testing.assert_allclose(a.bh(p)[:4], [0.02, 0.04, 0.04, 0.02])
        self.assertTrue(np.isnan(a.holm(p)[4]) and np.isnan(a.bh(p)[4]))

    def test_dersimonian_laird(self):
        same = a.dersimonian_laird(np.full(10, 0.2), np.full(10, 0.1))
        self.assertEqual(same["tau"], 0.0)
        np.testing.assert_allclose(same["shrunk"], 0.2)
        rng = np.random.default_rng(0)
        true = rng.normal(0.2, 0.3, 4000)
        est = a.dersimonian_laird(true + rng.normal(0, 0.1, 4000), np.full(4000, 0.1))
        self.assertAlmostEqual(est["tau"], 0.3, delta=0.02)
        self.assertAlmostEqual(est["mu"], 0.2, delta=0.02)


class TestData(unittest.TestCase):
    def test_fetch_verifies_size_and_digest(self):
        body = b"stark,schoolidk\nsmall,1\n"
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "STAR.csv"
            src.write_bytes(body)
            spec = {"path": "raw/STAR.csv", "url": src.as_uri(), "bytes": len(body)}
            contract = Path(tmp) / "contract.json"
            contract.write_text(json.dumps({"files": [dict(spec, sha256=hashlib.sha256(body).hexdigest())]}))
            self.assertEqual(a.fetch(Path(tmp) / "cache", contract), body)
            contract.write_text(json.dumps({"files": [dict(spec, sha256="0" * 64)]}))
            with self.assertRaises(RuntimeError):
                a.fetch(Path(tmp) / "cache2", contract)


class TestCheckOutput(unittest.TestCase):
    def test_tolerances(self):
        self.assertEqual(check_output.compare(["p 0.0420, n 67"], ["p 0.0470, n 69"]), [])
        self.assertTrue(check_output.compare(["p 0.0420"], ["p 0.0720"]))
        self.assertTrue(check_output.compare(["n 67"], ["n 71"]))
        self.assertTrue(check_output.compare(["girls 1"], ["boys 1"]))


if __name__ == "__main__":
    unittest.main()
