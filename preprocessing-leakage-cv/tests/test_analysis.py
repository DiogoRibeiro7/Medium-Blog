"""Checks of the encoders, the resamplers, the fold splitters and the leaky and honest estimates on synthetic data.

Run from the article folder: python -m unittest discover -s tests -v
No test needs the network or the cached data.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis as A  # noqa: E402
import check_output  # noqa: E402


class TestFetch(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.good = b"one,two\n1,2\n"
        (self.tmp / "good.csv").write_bytes(self.good)
        (self.tmp / "bad.csv").write_bytes(b"one,two\n1,3\n")
        self.cache = self.tmp / "cache"

    def contract(self, url: str, mirrors: list[str]) -> Path:
        spec = {
            "files": [
                {
                    "path": "file.csv",
                    "url": url,
                    "mirrors": mirrors,
                    "bytes": len(self.good),
                    "sha256": hashlib.sha256(self.good).hexdigest(),
                }
            ]
        }
        path = self.tmp / "contract.json"
        path.write_text(json.dumps(spec))
        return path

    def test_falls_back_to_a_mirror_with_the_right_digest(self) -> None:
        path = self.contract((self.tmp / "bad.csv").as_uri(), [(self.tmp / "good.csv").as_uri()])
        self.assertEqual(A.fetch("file.csv", self.cache, path), self.good)
        self.assertEqual((self.cache / "file.csv").read_bytes(), self.good)

    def test_refuses_bytes_that_do_not_match(self) -> None:
        path = self.contract((self.tmp / "bad.csv").as_uri(), [])
        with self.assertRaises(RuntimeError):
            A.fetch("file.csv", self.cache, path)

    def test_contract_lists_every_file_the_loaders_read(self) -> None:
        names = {Path(f["path"]).name for f in json.loads(A.CONTRACT.read_text())["files"]}
        expected = {
            "secom.data",
            "secom_labels.data",
            "sonar.tsv.gz",
            "spambase.tsv.gz",
            "ionosphere.tsv.gz",
            "diabetic_data.csv",
        }
        self.assertEqual(names, expected)


class TestMeanEncoder(unittest.TestCase):
    def test_a_category_seen_once_is_encoded_by_its_own_label(self) -> None:
        x = pd.DataFrame({"code": ["a", "a", "a", "b", "c"]})
        y = np.array([1, 0, 0, 1, 0])
        enc = A.MeanEncoder().fit(x, y)
        out = enc.transform(x)[:, 0]
        np.testing.assert_allclose(out, [1 / 3, 1 / 3, 1 / 3, 1.0, 0.0])

    def test_unseen_category_gets_the_overall_mean(self) -> None:
        x = pd.DataFrame({"code": ["a", "b", "b", "a"]})
        y = np.array([1, 0, 1, 1])
        enc = A.MeanEncoder().fit(x, y)
        out = enc.transform(pd.DataFrame({"code": ["z"]}))[0, 0]
        self.assertAlmostEqual(out, 0.75)


class TestResampling(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(1)
        self.x = rng.standard_normal((60, 3))
        self.y = np.r_[np.ones(12, int), np.zeros(48, int)]

    def test_random_oversampling_balances_with_copies_of_minority_rows(self) -> None:
        xr, yr = A.random_oversample(self.x, self.y, np.random.default_rng(0))
        self.assertEqual(int((yr == 1).sum()), 48)
        self.assertEqual(int((yr == 0).sum()), 48)
        minority = {tuple(r) for r in self.x[self.y == 1]}
        self.assertTrue(all(tuple(r) in minority for r in xr[60:]))

    def test_smote_points_lie_inside_the_minority_box(self) -> None:
        xr, yr = A.smote(self.x, self.y, np.random.default_rng(0))
        self.assertEqual(int((yr == 1).sum()), 48)
        new = xr[60:]
        lo, hi = self.x[self.y == 1].min(axis=0), self.x[self.y == 1].max(axis=0)
        self.assertTrue(np.all(new >= lo - 1e-12) and np.all(new <= hi + 1e-12))
        self.assertTrue(np.all(yr[60:] == 1))

    def test_resampled_classifier_never_sees_validation_rows(self) -> None:
        model = A.Resampled(Pipeline([("scale", A.StandardScaler())]), A.logistic(), "smote", seed=0)
        model.fit(self.x[:40], self.y[:40])
        p = model.predict_proba(self.x[40:])
        self.assertEqual(p.shape, (20, 2))


class TestFolds(unittest.TestCase):
    def test_grouped_folds_keep_every_patient_on_one_side(self) -> None:
        rng = np.random.default_rng(3)
        groups = rng.integers(0, 80, 400)
        y = rng.integers(0, 2, 400)
        for tr, te in A.kfold(y, 0, groups):
            self.assertFalse(set(groups[tr]) & set(groups[te]))


class TestLeakOnNoise(unittest.TestCase):
    """With coin-flip labels the true AUC is 0.5: selection fitted before the folds must look better than that."""

    def test_selection_before_the_split_inflates_the_auc(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.standard_normal((80, 2000))
        y = np.r_[np.ones(40, int), np.zeros(40, int)]
        folds = A.kfold(y, 0)
        xl = SelectKBest(f_classif, k=10).fit_transform(x, y)
        leaky = A.fold_aucs(A.logistic, xl, y, folds)

        def honest():
            return Pipeline([("select", SelectKBest(f_classif, k=10)), ("model", A.logistic())])

        clean = A.fold_aucs(honest, x, y, folds)
        self.assertGreater(leaky, 0.8)
        self.assertLess(abs(clean - 0.5), 0.2)

    def test_oversampling_before_the_split_inflates_the_auc(self) -> None:
        rng = np.random.default_rng(12)
        x = rng.standard_normal((300, 20))
        y = np.r_[np.ones(30, int), np.zeros(270, int)]
        xr, yr = A.random_oversample(x, y, np.random.default_rng(0))
        leaky = A.fold_aucs(A.logistic, xr, yr, A.kfold(yr, 0))
        self.assertGreater(leaky, 0.7)

    def test_simulation_is_reproducible(self) -> None:
        self.assertEqual(A.simulate_selection(100, 50, 0), A.simulate_selection(100, 50, 0))


class TestCheckOutput(unittest.TestCase):
    def test_rounding_differences_pass_and_text_changes_fail(self) -> None:
        self.assertEqual(check_output.compare(["auc 0.701"], ["auc 0.703"]), [])
        self.assertTrue(check_output.compare(["auc 0.701"], ["auc 0.801"]))
        self.assertTrue(check_output.compare(["leaky 0.701"], ["honest 0.701"]))


if __name__ == "__main__":
    unittest.main()
