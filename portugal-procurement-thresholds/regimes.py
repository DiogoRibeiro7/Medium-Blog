"""Value thresholds of the Portuguese Public Contracts Code (CCP), by regime and contract family.

Three regimes matter for 2013-2026:

* ``2008`` (Decreto-Lei 18/2008 as amended, procedures started before 1 January 2018): direct award
  (ajuste direto) by value below EUR 75,000 for goods and services and EUR 150,000 for works.
* ``2018`` (Decreto-Lei 111-B/2017, in force 1 January 2018): direct award below EUR 20,000 (goods and
  services) and EUR 30,000 (works); prior consultation of at least three firms (consulta previa) below
  EUR 75,000 and EUR 150,000.
* ``2026`` (Decreto-Lei 177/2026, in force 1 October 2026): direct award below EUR 75,000 and EUR 150,000;
  prior consultation below EUR 130,000 and EUR 1,000,000.

The simplified direct award of article 128 (below EUR 5,000 for goods and services) is the same in all three.
All values exclude VAT. Each regime applies to procedures *started* after its entry into force, so the months
right after a change mix contracts from both; the analysis uses the regime that Portal BASE records for each
contract rather than its signing date.
"""

from __future__ import annotations

GOODS = "goods_services"
WORKS = "works"
FAMILIES = (GOODS, WORKS)

# regime -> family -> {procedure: upper limit, exclusive}
THRESHOLDS: dict[str, dict[str, dict[str, float]]] = {
    "2008": {
        GOODS: {"simplified": 5_000.0, "direct": 75_000.0},
        WORKS: {"simplified": 5_000.0, "direct": 150_000.0},
    },
    "2018": {
        GOODS: {"simplified": 5_000.0, "direct": 20_000.0, "consultation": 75_000.0},
        WORKS: {"simplified": 5_000.0, "direct": 30_000.0, "consultation": 150_000.0},
    },
    "2026": {
        GOODS: {"simplified": 5_000.0, "direct": 75_000.0, "consultation": 130_000.0},
        WORKS: {"simplified": 5_000.0, "direct": 150_000.0, "consultation": 1_000_000.0},
    },
}


def direct_award_limit(family: str, regime: str) -> float:
    """Upper limit (exclusive) for a direct award chosen by value."""
    return THRESHOLDS[regime][family]["direct"]


def cumulative_cap(family: str, regime: str, procedure: str = "direct") -> float:
    """Cap of article 113(2) after DL 111-B/2017: a firm cannot be invited to a value-based direct award
    (or prior consultation) if, in the current and the two previous years, the same buyer already gave it
    contracts of the same type by those procedures whose prices add up to the limit of that procedure.
    """
    if regime == "2008":
        raise ValueError("the article 113(2) cap is only modelled for the 2018 regime")
    return THRESHOLDS[regime][family][procedure]


def thresholds_in(family: str, regime: str) -> list[float]:
    """Every value threshold of a regime and family, ascending."""
    return sorted(THRESHOLDS[regime][family].values())
