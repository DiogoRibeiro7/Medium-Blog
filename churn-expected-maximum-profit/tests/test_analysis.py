"""Tests of the profit measures, the campaign rules and the data handling, on small synthetic inputs."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import integrate, stats
from sklearn.metrics import roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analysis as a  # noqa: E402

HEADER = (
    "customerID,gender,SeniorCitizen,Partner,Dependents,tenure,PhoneService,MultipleLines,InternetService,"
    "OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,StreamingMovies,Contract,"
    "PaperlessBilling,PaymentMethod,MonthlyCharges,TotalCharges,Churn\n"
)
ROW = (
    "{id},Female,0,Yes,No,{tenure},No,No phone service,DSL,No,Yes,No,No,No,No,Month-to-month,Yes,"
    "Electronic check,29.85,{total},{churn}\n"
)


def scores_with_ties(seed: int, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.27).astype(np.int8)
    s = np.round(rng.normal(y * 1.2, 1.0) * 4) / 4  # coarse rounding creates many ties
    return s, y


class ProfitMeasures(unittest.TestCase):
    def test_roc_points_match_sklearn(self):
        s, y = scores_with_ties(1)
        tpr, fpr = a.roc_points(s, y)
        fpr_ref, tpr_ref, _ = roc_curve(y, s, drop_intermediate=False)
        np.testing.assert_allclose(tpr, tpr_ref, atol=1e-12)
        np.testing.assert_allclose(fpr, fpr_ref, atol=1e-12)

    def test_empc_exact_matches_quadrature(self):
        for seed in range(5):
            s, y = scores_with_ties(seed)
            for econ in (
                a.BASE,
                a.Economics(incentive=40, alpha=2, beta=18),
                a.Economics(incentive=2, alpha=10, beta=10),
            ):
                exact = a.profit_measures(s, y, econ).empc
                self.assertAlmostEqual(exact, a.empc_quadrature(s, y, econ), places=4)

    def test_empc_of_perfect_scores(self):
        y = np.r_[np.ones(30), np.zeros(70)].astype(np.int8)
        e = a.BASE
        f = lambda g: max(0.0, g * (e.clv - e.incentive) - e.contact) * stats.beta.pdf(g, e.alpha, e.beta)  # noqa: E731
        expected = 0.3 * integrate.quad(f, 0, 1, points=[e.contact / (e.clv - e.incentive)])[0]
        self.assertAlmostEqual(a.profit_measures(y.astype(float), y).empc, expected, places=8)

    def test_mpc_is_the_best_threshold(self):
        s, y = scores_with_ties(7)
        best = max(a.campaign_profit(s >= t, y) for t in np.r_[np.unique(s), np.inf])
        self.assertAlmostEqual(a.profit_measures(s, y).mpc, best, places=10)

    def test_empc_at_least_mpc_shape(self):
        # EMPC averages the best profit over gamma, which is convex in gamma, so it is at least the best
        # profit at the mean gamma (Jensen's inequality).
        for seed in range(3):
            s, y = scores_with_ties(seed)
            pm = a.profit_measures(s, y)
            self.assertGreaterEqual(pm.empc + 1e-12, pm.mpc)

    def test_breakeven_threshold(self):
        e = a.BASE
        self.assertAlmostEqual(e.gain(), 0.3 * 190 - 1)
        self.assertAlmostEqual(e.threshold, 11 / 67)
        p = e.threshold
        self.assertAlmostEqual(p * e.gain() - (1 - p) * e.cost, 0.0)

    def test_campaign_profit_and_shares(self):
        y = np.array([1, 0, 1, 0, 0], dtype=np.int8)
        contact = np.array([True, True, False, False, False])
        self.assertAlmostEqual(a.campaign_profit(contact, y), (56 - 11) / 5)
        s = np.array([0.9, 0.8, 0.1, 0.2, 0.3])
        self.assertEqual(a.top_share(s, 0.4).tolist(), [True, True, False, False, False])
        # best share by brute force
        best = max(range(6), key=lambda k: a.campaign_profit(a.top_share(s, k / 5), y))
        self.assertAlmostEqual(a.best_share(s, y), best / 5)

    def test_profit_at_shares_matches_top_share(self):
        s, y = scores_with_ties(3, n=200)
        shares = np.array([0.1, 0.25, 0.5, 1.0])
        expected = [a.campaign_profit(a.top_share(s, q), y) for q in shares]
        np.testing.assert_allclose(a.profit_at_shares(s, y, shares), expected, atol=1e-12)

    def test_lift_and_brier(self):
        y = np.array([1] * 10 + [0] * 90, dtype=np.int8)
        s = np.linspace(1, 0, 100)
        self.assertAlmostEqual(a.top_lift(s, y), 10.0)
        self.assertAlmostEqual(a.brier(np.full(100, 0.1), y), 0.09)


class Data(unittest.TestCase):
    def csv(self, rows: list[tuple[str, str, str]]) -> bytes:
        body = HEADER + "".join(ROW.format(id=i, tenure=t, total=tot, churn=c) for i, (t, tot, c) in enumerate(rows))
        return body.encode()

    def test_parse_blank_total_charges(self):
        cust = a.parse(self.csv([("1", "29.85", "No"), ("0", " ", "No"), ("5", "150", "Yes")]))
        self.assertEqual(cust.n, 3)
        self.assertEqual(cust.blank_total, 1)
        self.assertEqual(cust.y.tolist(), [0, 0, 1])
        self.assertEqual(cust.x["TotalCharges"].tolist(), [29.85, 0.0, 150.0])

    def test_parse_rejects_blank_total_with_tenure(self):
        with self.assertRaises(ValueError):
            a.parse(self.csv([("3", " ", "No")]))

    def test_models_fit_and_predict(self):
        rows = [(str(t), str(30 * t), "Yes" if t < 6 else "No") for t in range(1, 41)]
        cust = a.parse(self.csv(rows))
        x = a.to_matrix(cust.x)
        for name, model in a.model_zoo().items():
            if name == "knn":
                model.set_params(model__n_neighbors=5)
            p = model.fit(x, cust.y).predict_proba(x)[:, 1]
            self.assertEqual(p.shape, (40,), name)

    def test_fetch_checks_hash(self):
        body = self.csv([("1", "29.85", "No")])
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src.csv"
            src.write_bytes(body)
            spec = {"path": "data/x.csv", "url": src.as_uri(), "bytes": len(body)}
            good = Path(tmp) / "good.json"
            good.write_text(json.dumps({"files": [dict(spec, sha256=hashlib.sha256(body).hexdigest())]}))
            self.assertEqual(a.fetch(Path(tmp) / "cache", good), body)
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps({"files": [dict(spec, sha256="0" * 64)]}))
            with self.assertRaises(RuntimeError):
                a.fetch(Path(tmp) / "cache2", bad)


class CheckOutput(unittest.TestCase):
    def test_tolerances(self):
        import check_output as c

        self.assertEqual(c.compare(["AUC 0.845 (0.843 to 0.846)"], ["AUC 0.846 (0.843 to 0.847)"]), [])
        self.assertNotEqual(c.compare(["AUC 0.845"], ["AUC 0.900"]), [])
        self.assertNotEqual(c.compare(["best logistic"], ["best forest"]), [])


if __name__ == "__main__":
    unittest.main()
