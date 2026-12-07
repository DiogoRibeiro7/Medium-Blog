"""Known-answer tests for shift-share arithmetic and coverage."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sector_decomposition as d  # noqa: E402


def snapshot(p: dict[str, float] | None = None,
             hours: dict[str, float] | None = None, correction: float = 0.) -> d.Snapshot:
    """Construct an additive 20-sector economy except for a specified volume residual."""
    p, hours = p or {}, hours or {}
    s = {k: d.Sector(p.get(k, 10.) * hours.get(k, 100.) / 1000.,
                     hours.get(k, 100.) / 10., hours.get(k, 100.)) for k in d.SECTORS}
    h = sum(v.hours for v in s.values())
    s["TOTAL"] = d.Sector(sum(v.real for v in s.values()) + correction*h/1000.,
                          sum(v.nominal for v in s.values()), h)
    return s


class DecompositionTests(unittest.TestCase):
    def test_pure_within(self) -> None:
        a, b = snapshot(), snapshot({s: 20. for s in d.SECTORS})
        contributions, correction, actual = d.components(a, b)
        self.assertAlmostEqual(sum(w for w, _ in contributions.values()), 10.)
        self.assertAlmostEqual(sum(r for _, r in contributions.values()), 0.)
        self.assertAlmostEqual(correction, 0.)
        self.assertAlmostEqual(actual, 10.)

    def test_pure_reallocation(self) -> None:
        p = {"A": 5., "B": 15.}
        a, b = snapshot(p), snapshot(p, {"A": 50., "B": 150.})
        contributions, correction, actual = d.components(a, b)
        self.assertAlmostEqual(sum(w for w, _ in contributions.values()), 0.)
        self.assertAlmostEqual(sum(r for _, r in contributions.values()), 0.25)
        self.assertAlmostEqual(actual, 0.25)
        self.assertAlmostEqual(correction, 0.)

    def test_nonadditive_residual(self) -> None:
        a, b = snapshot(correction=1.), snapshot(correction=-2.)
        contributions, correction, actual = d.components(a, b)
        self.assertAlmostEqual(sum(w+r for w, r in contributions.values()), 0.)
        self.assertAlmostEqual(correction, -3.)
        self.assertAlmostEqual(actual, -3.)

    def test_annual_and_endpoint_close(self) -> None:
        panel = {("PT", 2000): snapshot(), ("PT", 2001): snapshot({"A": 25.}),
                 ("PT", 2002): snapshot({"A": 25.}, {"A": 150., "B": 50.}, 0.2)}
        for annual in (True, False):
            rows, residual, actual = d.decompose(panel, "PT", 2000, 2002, annual)
            self.assertAlmostEqual(sum(w+r for w, r in rows.values())+residual, actual)
        self.assertNotEqual(d.decompose(panel, "PT", 2000, 2002, True)[0],
                            d.decompose(panel, "PT", 2000, 2002, False)[0])

    def test_incomplete_or_inconsistent(self) -> None:
        a = snapshot()
        del a["T"]
        with self.assertRaises(ValueError):
            d.validate_snapshot(a)
        a = snapshot()
        a["TOTAL"] = d.Sector(20., 200., 1000.)
        with self.assertRaises(ValueError):
            d.validate_snapshot(a)
        with self.assertRaises(ValueError):
            d.Sector(1., 1., 0.)


if __name__ == "__main__":
    unittest.main()
