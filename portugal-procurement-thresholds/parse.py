"""Turn Portal BASE contract records into the columns the analysis uses.

Portal BASE (IMPIC) publishes one file per year of contracts. Text fields hold a tax number and a name,
"504595067 - Município de X"; fields with several entries (winners, bidders, contract types, CPV codes,
places) put one entry per line, or arrive as lists in the JSON files. Prices exclude VAT.

Suppliers enter the analysis only as codes. A Portuguese tax number that starts with 1, 2 or 3 belongs to a
person; those contracts are kept, with the supplier coded like any other, and no name leaves this module.
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

ENTITY = re.compile(r"^\s*(\d{6,11})(?:\s*[-–]\s*\d+)?\s*[-–]\s*(.+?)\s*$", re.S)


def _lines(raw) -> list[str]:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    return [x.strip() for x in re.split(r"\r?\n|\|", str(raw)) if x.strip()]


def fold(text: str) -> str:
    """Lower case without accents, for keyword matching."""
    t = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", t.lower()).strip()


def entity(raw) -> tuple[str | None, str | None]:
    """First "NIF - name" entry of a field."""
    for line in _lines(raw):
        m = ENTITY.match(line)
        if m:
            return m.group(1), m.group(2)
    return None, None


def tax_ids(raw) -> list[str]:
    """Every tax number in a multi-entry field, in order."""
    out = []
    for line in _lines(raw):
        m = ENTITY.match(line)
        if m:
            out.append(m.group(1))
    return out


def bidder_count(raw) -> int | None:
    n = len(_lines(raw))
    return n or None


def cpv(raw) -> str | None:
    """First CPV code as 8 digits: "31720000-9 - Equipamento" -> "31720000"."""
    for line in _lines(raw):
        m = re.match(r"\s*(\d{8})", line)
        if m:
            return m.group(1)
    return None


def procedure(raw) -> str:
    """Procedure family from the free-text procedure type."""
    t = fold(" ".join(_lines(raw)))
    if not t:
        return "unknown"
    if "acordo" in t and "quadro" in t:
        return "framework"
    if "ajuste" in t and "simplificad" in t:
        return "direct_simplified"
    if "ajuste" in t:
        return "direct"
    if "consulta" in t:
        return "consultation"
    if "concurso publico" in t:
        return "open"
    if "limitado" in t:
        return "restricted"
    if "negocia" in t:
        return "negotiated"
    return "other"


def family(raw) -> str:
    """Contract family from the contract-type field: works, goods and services, mixed or other."""
    kinds = set()
    for line in _lines(raw):
        t = fold(line)
        if "empreitada" in t:
            kinds.add("works")
        elif "aquisicao de bens" in t or "locacao de bens" in t or "aquisicao de servicos" in t:
            kinds.add("goods_services")
        else:
            kinds.add("other")
    if not kinds:
        return "unknown"
    if len(kinds) == 1:
        return kinds.pop()
    if kinds == {"works", "goods_services"}:
        return "mixed"
    return "other"


def value_based_direct(fundamentacao, regime: str | None, fam: str) -> bool | None:
    """Was the direct award chosen by value? Article 20(1)(d) or 19(d) after 2018; 20(1)(a) or 19(a) before.

    Returns None when the legal basis is missing, so the caller can tell unknown from no.
    """
    t = fold(" ".join(_lines(fundamentacao)))
    if not t or regime is None:
        return None
    art = "20" if fam == "goods_services" else "19" if fam == "works" else None
    if art is None:
        return False
    letter = "d" if regime in ("2018", "2026") else "a"
    pattern = rf"\b{art}\s*\.?\s*o?\b.*?\bal\w*\s*{letter}\s*\)"
    return bool(re.search(pattern, t))


def district(raw) -> str | None:
    """District from "Portugal, Braga, Barcelos"; None for contracts placed abroad or with no place."""
    for line in _lines(raw):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and fold(parts[0]) == "portugal" and parts[1]:
            return parts[1]
    return None


def municipality(raw) -> str | None:
    for line in _lines(raw):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and fold(parts[0]) == "portugal" and parts[2]:
            return parts[2]
    return None


def supplier_kind(nif: str | None) -> str:
    """Kind of tax number: person (1, 2, 3), company (5), public body (6), other."""
    if not nif:
        return "unknown"
    return {"1": "person", "2": "person", "3": "person", "5": "company", "6": "public"}.get(nif[0], "other")


def is_municipality(buyer_name: str | None) -> bool:
    t = fold(buyer_name or "")
    return t.startswith("municipio d") or t.startswith("camara municipal d")


def codes(values: pd.Series) -> pd.Series:
    """Replace identifiers by integers in order of first appearance."""
    return pd.Series(pd.factorize(values)[0], index=values.index)
