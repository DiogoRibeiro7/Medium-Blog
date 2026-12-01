"""Four fiscal-rule designs written as the deficit each one allows, in percent of GDP.

    deficit_rule        the Stability and Growth Pact ceiling: the deficit may reach ``ceiling`` (3)
    golden_gross        borrow only to invest, gross: the deficit may reach gross investment
    golden_net          borrow only to invest, net: the deficit may reach net investment
    fixed_baseline      the ceiling, moved one for one by net investment above or below a fixed baseline

The deficit includes interest and capital transfers; only investment (P51G, or P51G - P51C) is exempt.
``slack`` is allowed minus actual: positive means compliance, negative a breach.

``investment_credit`` is how much one euro of investment cut improves the slack of each rule: one for the
deficit rule, zero for the three golden-rule designs. That number is the whole incentive argument.
"""

from __future__ import annotations

import numpy as np

CEILING = 3.0


def allowed(design: str, gross: float, net: float, baseline_net: float = 0.0, ceiling: float = CEILING) -> float:
    if design == "deficit_rule":
        return ceiling
    if design == "golden_gross":
        return gross
    if design == "golden_net":
        return net
    if design == "fixed_baseline":
        return ceiling + (net - baseline_net)
    raise ValueError(design)


DESIGNS = ["deficit_rule", "golden_gross", "golden_net", "fixed_baseline"]
LABELS = {
    "deficit_rule": "3% deficit ceiling",
    "golden_gross": "Golden rule, gross investment",
    "golden_net": "Golden rule, net investment",
    "fixed_baseline": "Fixed-baseline rule",
}


def slack(design: str, deficit: float, gross: float, net: float, baseline_net: float = 0.0) -> float:
    return allowed(design, gross, net, baseline_net) - deficit


def investment_credit(design: str, cut: float = 1.0, gross: float = 3.5, net: float = 1.0) -> float:
    """Change in slack when gross and net investment both fall by ``cut`` and the deficit falls by the same amount."""
    before = slack(design, 4.0, gross, net, baseline_net=net)
    after = slack(design, 4.0 - cut, gross - cut, net - cut, baseline_net=net)
    return after - before


def steady_state_debt(deficit: float, nominal_growth_pct: float) -> float:
    """Debt ratio a constant deficit converges to, in percent of GDP: d (1 + g) / g with g a fraction."""
    g = nominal_growth_pct / 100
    return deficit * (1 + g) / g


def debt_path(b0: float, deficits: np.ndarray, nominal_growth_pct: float) -> np.ndarray:
    """b(t) = b(t-1) / (1 + g) + d(t), all in percent of GDP."""
    g = nominal_growth_pct / 100
    out = np.empty(len(deficits) + 1)
    out[0] = b0
    for t, d in enumerate(deficits, start=1):
        out[t] = out[t - 1] / (1 + g) + d
    return out
