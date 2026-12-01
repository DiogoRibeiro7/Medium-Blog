"""Read the pinned inputs into analysis-ready tables.

* Contracts: the pseudonymised Portal BASE extract (one gzipped CSV per signing year, 2012-2026) from the
  registry dataset ``portal-base-contracts-extract-2026-11-29``. Suppliers are integer codes.
* Municipal population: INE resident population estimates for 2023 by municipality.
* Off-balance PPPs: Eurostat gov_cl_ppp, adjusted capital value of PPPs recorded off the government balance
  sheet, EU27, 2010-2024.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import parse

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CONTRACTS = DATA / "portal-base-contracts-extract-2026-11-29" / "derived"
POPULATION = DATA / "ine-portugal-municipal-population-2023" / "raw" / "population_2023.json"
PPP = DATA / "eurostat-government-ppp-off-balance-2026-12-01" / "raw" / "gov_cl_ppp.json"

USECOLS = [
    "contract_id",
    "file_year",
    "signed",
    "procedure_raw",
    "regime_raw",
    "legal_basis",
    "special_measures",
    "contract_types",
    "buyer_nif",
    "buyer_name",
    "supplier_code",
    "supplier_kind",
    "n_suppliers",
    "price",
    "base_price",
    "effective_price",
    "status",
    "cpv",
    "place",
    "bidders",
    "proposals",
    "n_lots",
    "invited",
    "framework_agreement",
    "centralised",
]

BASIS = re.compile(r"artigo\s*(\d+)\s*\.?\s*o?\b(?:\s*,?\s*n\s*\.?\s*o?\s*(\d+))?(?:\s*,?\s*al\w*\s*([a-z])\s*\))?")


def basis_parts(text: str) -> tuple[str, str, str]:
    """(article, number, letter) of the first article cited in the legal basis; empty strings if absent."""
    m = BASIS.search(parse.fold(text))
    if not m:
        return "", "", ""
    return m.group(1) or "", m.group(2) or "", m.group(3) or ""


def basis_kind(article: str, number: str, letter: str, regime: str, family: str) -> str:
    """Why the procedure was chosen: by value (and which band), by material criteria, framework, other."""
    if article in ("24", "25", "26", "27"):
        return "material"
    if article in ("258", "259"):
        return "framework"
    goods = article == "20" and number in ("", "1") and family == "goods_services"
    works = article == "19" and family == "works"
    if not (goods or works):
        return "other"
    if regime in ("2018", "2026"):
        return {"d": "value_direct", "c": "value_consultation", "b": "value_open_national", "a": "value_open_eu"}.get(letter, "other")
    if regime == "2008":
        return {"a": "value_direct", "b": "value_open_national", "c": "value_open_eu"}.get(letter, "other")
    return "other"


def buyer_kind(name: str) -> str:
    t = parse.fold(name)
    if t.startswith("municipio d") or t.startswith("camara municipal"):
        return "municipality"
    if "freguesia" in t:
        return "parish"
    if "servicos municipalizados" in t or "empresa municipal" in t or "intermunicipal" in t or re.search(r"\be\.?m\.?\b,?\s*(s\.?a\.?)?$", t):
        return "municipal_other"
    if any(
        k in t
        for k in (
            "hospital",
            "unidade local de saude",
            "administracao regional de saude",
            "oncologia",
            "servicos partilhados do ministerio da saude",
            "instituto nacional de emergencia medica",
        )
    ):
        return "health"
    if any(k in t for k in ("universidade", "politecnico", "escola", "agrupamento de escolas", "ensino superior")):
        return "education"
    return "other"


def regime_label(raw: str) -> str:
    if "177/2026" in raw:
        return "2026"
    if "111-B/2017" in raw:
        return "2018"
    if "18/2008" in raw:
        return "2008"
    return "other"


def municipal_population() -> pd.DataFrame:
    rows = json.loads(POPULATION.read_text(encoding="utf-8"))[0]["Dados"]["2023"]
    df = pd.DataFrame([r for r in rows if len(r["geocod"]) == 7])
    df["population"] = df["valor"].astype(int)
    df["mainland"] = df["geocod"].str[0] == "1"
    df["key"] = df["geodsg"].map(parse.fold)
    return df[["geocod", "geodsg", "key", "population", "mainland"]]


def municipality_key(buyer_name: str) -> str:
    t = parse.fold(buyer_name)
    t = re.sub(r"^(municipio|camara municipal) d[aeo]s? ", "", t)
    t = re.sub(r"\s*-\s*camara municipal$", "", t)
    return t.strip()


def contracts(years: range | None = None) -> pd.DataFrame:
    """All contracts with typed columns and the classifications used in the analysis."""
    files = sorted(CONTRACTS.glob("contracts_*.csv.gz"))
    if years is not None:
        files = [f for f in files if int(f.stem.split("_")[1][:4]) in years]
    df = pd.concat([pd.read_csv(f, usecols=USECOLS, dtype=str, keep_default_na=False) for f in files], ignore_index=True)
    df["signed"] = pd.to_datetime(df["signed"], errors="coerce", format="%Y-%m-%d")
    df["year"] = df["file_year"].astype(int)
    for c in ("price", "base_price", "effective_price"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("bidders", "proposals", "n_lots", "invited", "n_suppliers"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["regime"] = df["regime_raw"].map(regime_label)
    df["mainland"] = df["regime_raw"].str.contains("Código dos Contratos Públicos") & ~df["regime_raw"].str.contains("DLR")
    df["family"] = df["contract_types"].map(parse.family)
    df["procedure"] = df["procedure_raw"].map(parse.procedure)
    parts = df["legal_basis"].map(basis_parts)
    df["basis"] = [basis_kind(a, n, ltr, r, f) for (a, n, ltr), r, f in zip(parts, df["regime"], df["family"], strict=True)]
    names = df[["buyer_nif", "buyer_name"]].drop_duplicates("buyer_nif")
    kinds = dict(zip(names["buyer_nif"], names["buyer_name"].map(buyer_kind), strict=True))
    df["buyer_kind"] = df["buyer_nif"].map(kinds)
    df["district"] = df["place"].map(parse.district)
    df["division"] = df["cpv"].str[:2]

    pop = municipal_population()
    pop = pop[pop["mainland"]]
    keymap = dict(zip(pop["key"], zip(pop["geocod"], pop["population"], strict=True), strict=True))
    muni = names[names["buyer_name"].map(buyer_kind) == "municipality"].copy()
    muni["hit"] = muni["buyer_name"].map(municipality_key).map(keymap)
    hits = muni.dropna(subset=["hit"])
    geo = dict(zip(hits["buyer_nif"], hits["hit"].str[0], strict=True))
    popn = dict(zip(hits["buyer_nif"], hits["hit"].str[1], strict=True))
    df["municipality_code"] = df["buyer_nif"].map(geo)
    df["municipality_population"] = df["buyer_nif"].map(popn)
    # Memory: the raw text columns are no longer needed; repeated strings become categories.
    df = df.drop(columns=["procedure_raw", "regime_raw", "contract_types", "place", "file_year"])
    for c in (
        "legal_basis",
        "special_measures",
        "buyer_nif",
        "buyer_name",
        "supplier_kind",
        "status",
        "cpv",
        "regime",
        "family",
        "procedure",
        "basis",
        "buyer_kind",
        "district",
        "division",
        "municipality_code",
        "framework_agreement",
        "centralised",
    ):
        df[c] = df[c].astype("category")
    return df


def read_jsonstat(path: Path) -> pd.DataFrame:
    """Flatten a Eurostat JSON-stat 2.0 response into one row per non-missing cell."""
    d = json.loads(path.read_text(encoding="utf-8"))
    ids, sizes = d["id"], d["size"]
    cats = []
    for k in ids:
        idx = d["dimension"][k]["category"]["index"]
        cats.append([c for c, _ in sorted(idx.items(), key=lambda x: x[1])])
    values = d["value"]
    items = values.items() if isinstance(values, dict) else enumerate(values)
    rows = []
    for flat, v in items:
        if v is None:
            continue
        flat = int(flat)
        coords = []
        for s in reversed(sizes):
            coords.append(flat % s)
            flat //= s
        coords = coords[::-1]
        rows.append({k: cats[i][c] for i, (k, c) in enumerate(zip(ids, coords, strict=True))} | {"value": float(v)})
    return pd.DataFrame(rows)


def ppp_off_balance() -> pd.DataFrame:
    """Off-balance PPP capital value, general government, percent of GDP, country x year."""
    t = read_jsonstat(PPP)
    t = t[(t["sector"] == "S13") & (t["unit"] == "PC_GDP")]
    out = t.pivot_table(index="time", columns="geo", values="value")
    out.index = out.index.astype(int)
    return out.sort_index()


EU27 = "AT BE BG HR CY CZ DK EE FI FR DE EL HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE".split()
NAMES = {
    "AT": "Austria",
    "BE": "Belgium",
    "BG": "Bulgaria",
    "HR": "Croatia",
    "CY": "Cyprus",
    "CZ": "Czechia",
    "DK": "Denmark",
    "EE": "Estonia",
    "FI": "Finland",
    "FR": "France",
    "DE": "Germany",
    "EL": "Greece",
    "HU": "Hungary",
    "IE": "Ireland",
    "IT": "Italy",
    "LV": "Latvia",
    "LT": "Lithuania",
    "LU": "Luxembourg",
    "MT": "Malta",
    "NL": "Netherlands",
    "PL": "Poland",
    "PT": "Portugal",
    "RO": "Romania",
    "SK": "Slovakia",
    "SI": "Slovenia",
    "ES": "Spain",
    "SE": "Sweden",
}


def size_band(pop: float) -> str:
    if np.isnan(pop):
        return ""
    if pop < 10_000:
        return "under 10k"
    if pop < 25_000:
        return "10k-25k"
    if pop < 100_000:
        return "25k-100k"
    return "100k+"
