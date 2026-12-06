"""The methods on cases with a known answer. Run from the folder: python -m unittest discover -s tests -v"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import analyse as A  # noqa: E402


class McNemar(unittest.TestCase):
    def test_exact_values(self):
        self.assertAlmostEqual(A.mcnemar_exact(5, 0), 0.0625)
        self.assertAlmostEqual(A.mcnemar_exact(0, 6), 0.03125)
        self.assertAlmostEqual(A.mcnemar_exact(8, 1), 0.0390625)
        self.assertAlmostEqual(A.mcnemar_exact(10, 18), 0.18494, places=4)
        self.assertEqual(A.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(A.mcnemar_exact(4, 4), 1.0)

    def test_exact_matches_binomial_test(self):
        for b, c in ((3, 9), (12, 5), (1, 7)):
            self.assertAlmostEqual(A.mcnemar_exact(b, c), stats.binomtest(b, b + c, 0.5).pvalue)

    def test_mid_p(self):
        # exact p minus the point probability of the observed split, doubled (Fagerland et al. 2013)
        self.assertAlmostEqual(A.mcnemar_midp(5, 0), 1 / 32)
        self.assertAlmostEqual(A.mcnemar_midp(8, 1), 11 / 512)
        self.assertLess(A.mcnemar_midp(6, 1), A.mcnemar_exact(6, 1))


class AgrestiMin(unittest.TestCase):
    def reference(self, b, c, n, level):
        """Agresti's own R code: add 0.5 to each cell, then Wald (c and b swapped to give agent minus base)."""
        z = stats.norm.ppf(1 - (1 - level) / 2)
        diff = (b - c) / (n + 2)
        sd = math.sqrt((b + c + 1) - (b - c) ** 2 / (n + 2)) / (n + 2)
        return diff - z * sd, diff + z * sd

    def test_matches_reference(self):
        for b, c, n in ((8, 1, 30), (0, 0, 10), (2, 7, 34), (32, 32, 500)):
            _, lo, hi = A.agresti_min(b, c, n)
            rlo, rhi = self.reference(b, c, n, 0.95)
            self.assertAlmostEqual(lo, rlo)
            self.assertAlmostEqual(hi, rhi)

    def test_symmetric_when_no_discordance(self):
        d, lo, hi = A.agresti_min(0, 0, 10, 0.90)
        self.assertEqual(d, 0.0)
        self.assertAlmostEqual(lo, -hi)


class Clusters(unittest.TestCase):
    def items(self, diffs_per_cluster):
        out = []
        for k, diffs in enumerate(diffs_per_cluster):
            for j, d in enumerate(diffs):
                base, agent = (0, 1) if d > 0 else (1, 0) if d < 0 else (1, 1)
                out.append({"id": f"{k}:{j}", "cluster": str(k), "base": base, "agent": agent})
        return out

    def test_smallest_p_is_two_over_two_to_the_k(self):
        for k in (1, 2, 3, 5, 6):
            r = A.cluster_robust(self.items([[1, 1, 0]] * k))
            self.assertEqual(r["clusters_with_a_difference"], k)
            self.assertAlmostEqual(r["smallest_possible_p"], 2 / 2**k)
            self.assertAlmostEqual(r["p_perm"], min(1.0, 2 / 2**k))

    def test_clusters_that_agree_add_nothing(self):
        a = A.cluster_robust(self.items([[1], [1], [1]]))
        b = A.cluster_robust(self.items([[1], [1], [1], [0, 0], [0]]))
        self.assertAlmostEqual(a["p_perm"], b["p_perm"])

    def test_ratio_estimate(self):
        r = A.cluster_robust(self.items([[1, 1, 0, 0], [-1, 0]]))
        self.assertAlmostEqual(r["d"], 1 / 6)


class Power(unittest.TestCase):
    def simulate(self, n, psi, delta, reps=40_000, seed=1):
        rng = np.random.default_rng(seed)
        cells = rng.multinomial(n, [(psi + delta) / 2, (psi - delta) / 2, 1 - psi], size=reps)
        return cells[:, 0], cells[:, 1]

    def test_rule_of_thumb_matches_simulation(self):
        for n, psi, delta in ((10, 0.3, 0.1), (30, 0.2, 0.0), (25, 0.2, 0.2)):
            b, c = self.simulate(n, psi, delta)
            self.assertAlmostEqual(A.rule_ahead_prob(n, psi, delta), float(((b - c) >= 3).mean()), delta=0.01)

    def test_mcnemar_power_matches_simulation(self):
        for n, psi, delta in ((30, 0.2, 0.2), (60, 0.2, 0.1)):
            b, c = self.simulate(n, psi, delta, reps=20_000)
            p = np.array([A.mcnemar_exact(int(x), int(y)) for x, y in zip(b, c, strict=True)])
            self.assertAlmostEqual(A.mcnemar_power(n, psi, delta), float((p < 0.05).mean()), delta=0.015)

    def test_mcnemar_power_is_its_size_under_the_null(self):
        self.assertLess(A.mcnemar_power(40, 0.2, 0.0), 0.05)

    def test_tost_power_grows_with_n_and_margin(self):
        self.assertLess(A.tost_power(30, 0.2, 0.10), A.tost_power(200, 0.2, 0.10))
        self.assertLess(A.tost_power(100, 0.2, 0.05), A.tost_power(100, 0.2, 0.15))
        self.assertGreater(A.tost_power(100, 0.2, 0.9), 0.999)


class ZeroEvents(unittest.TestCase):
    def test_clopper_pearson_upper_bound(self):
        for n in (10, 59, 299):
            self.assertAlmostEqual(1 - 0.05 ** (1 / n), stats.beta.ppf(0.95, 1, n))

    def test_rule_of_three_is_close_for_large_n(self):
        self.assertAlmostEqual(1 - 0.05 ** (1 / 1000), 3 / 1000, delta=0.0002)


class ReadingRule(unittest.TestCase):
    def test_gap_of_one_or_two_is_a_tie(self):
        self.assertEqual(A.reading_rule(20, 22), "same")
        self.assertEqual(A.reading_rule(20, 23), "ahead")
        self.assertEqual(A.reading_rule(23, 20), "behind")


if __name__ == "__main__":
    unittest.main()
