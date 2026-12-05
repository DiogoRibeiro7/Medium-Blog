"""Turn the pinned registry files into the study's input layout, with no network access.

The analysis runs the code of the public study ``DiogoRibeiro7/portugal-gdp-bayesian-revision`` at a
fixed commit. That code reads its inputs through a cache in ``<project>/data/raw/``, one CSV per series,
and its curated tables from ``<project>/data/``. This module builds that project tree in ``work/`` from
the files ``fetch.py`` downloaded and checked, so the study's own fetch functions hit the cache and never
reach an API. It also replaces the study's HTTP function with one that raises, so a missing cache file
fails loudly instead of quietly downloading a newer vintage.
"""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
WORK = HERE / "work"

EUROSTAT = "eurostat-portugal-population-revision-2026-12-05"
OECD = "oecd-migration-employment-portugal-2026-12-05"
WORLD_BANK = "world-bank-portugal-gdp-history-2026-12-05"
ANCHORS = "portugal-gdp-population-revision-anchors-2026-12-05"
STUDY = "portugal-gdp-bayesian-revision"

WORLD_BANK_CODES = [
    "SP.POP.TOTL",
    "NY.GDP.MKTP.CN",
    "NY.GDP.MKTP.CD",
    "NY.GDP.MKTP.KD.ZG",
    "NY.GDP.DEFL.KD.ZG",
    "SL.UEM.TOTL.ZS",
    "SL.TLF.TOTL.IN",
    "SP.POP.1564.TO.ZS",
]


def read_jsonstat(path: Path) -> pd.DataFrame:
    """A JSON-stat 2.0 response as a long table: one column per dimension plus ``value``."""
    payload = json.loads(path.read_text())
    dims: list[str] = payload["id"]
    sizes: list[int] = payload["size"]
    labels = {d: {pos: code for code, pos in payload["dimension"][d]["category"]["index"].items()} for d in dims}
    records = []
    for flat, value in payload["value"].items():
        position = int(flat)
        index = []
        for size in reversed(sizes):
            index.append(position % size)
            position //= size
        index.reverse()
        records.append({**{d: labels[d][i] for d, i in zip(dims, index, strict=True)}, "value": float(value)})
    frame = pd.DataFrame.from_records(records)
    frame["year"] = frame["time"].astype(int)
    return frame


def series(frame: pd.DataFrame, **filters: str) -> pd.DataFrame:
    """One series from a long JSON-stat table, as ``year`` and ``value``; exactly one value per year."""
    mask = pd.Series(True, index=frame.index)
    for dim, code in filters.items():
        mask &= frame[dim] == code
    out = frame.loc[mask, ["year", "value"]].sort_values("year").reset_index(drop=True)
    if out.empty or out["year"].duplicated().any():
        raise ValueError(f"filters {filters} do not select exactly one series")
    return out


def cache_key(dataset: str, value_name: str, **filters: str) -> str:
    """The study's cache file stem for ``fetch_eurostat_series(dataset, value_name=..., **filters)``."""
    slug = "_".join(str(filters[k]) for k in sorted(filters))
    return f"eurostat_{dataset}_{slug}_{value_name}"


# (registry file, value column, study call filters, response filters beyond the study's)
EUROSTAT_SERIES = [
    ("nama_10_pe_pt.json", "na_population_ths", "nama_10_pe", {"geo": "PT", "na_item": "POP_NC", "unit": "THS_PER"}),
    ("demo_gind_pt.json", "population_avg", "demo_gind", {"geo": "PT", "indic_de": "AVG"}),
    ("demo_gind_pt.json", "population_jan1", "demo_gind", {"geo": "PT", "indic_de": "JAN"}),
    ("nama_10_gdp_pt.json", "gdp_meur", "nama_10_gdp", {"geo": "PT", "na_item": "B1GQ", "unit": "CP_MEUR"}),
    ("nama_10_gdp_pt.json", "na_wages_meur", "nama_10_gdp", {"geo": "PT", "na_item": "D11", "unit": "CP_MEUR"}),
    (
        "nama_10_a10_e_pt.json",
        "na_employment_ths",
        "nama_10_a10_e",
        {"geo": "PT", "na_item": "EMP_DC", "nace_r2": "TOTAL", "unit": "THS_PER"},
    ),
    (
        "nama_10_a10_e_pt.json",
        "na_employees_ths",
        "nama_10_a10_e",
        {"geo": "PT", "na_item": "SAL_DC", "nace_r2": "TOTAL", "unit": "THS_PER"},
    ),
    ("nama_10_pc_pt_eu27.json", "gdp_pc_eur", "nama_10_pc", {"geo": "PT", "na_item": "B1GQ", "unit": "CP_EUR_HAB"}),
    ("nama_10_pc_pt_eu27.json", "gdp_pc_pps", "nama_10_pc", {"geo": "PT", "na_item": "B1GQ", "unit": "CP_PPS_EU27_2020_HAB"}),
    (
        "nama_10_pc_pt_eu27.json",
        "eu_gdp_pc_pps",
        "nama_10_pc",
        {"geo": "EU27_2020", "na_item": "B1GQ", "unit": "CP_PPS_EU27_2020_HAB"},
    ),
    ("tec00114_pt.json", "published_index", "tec00114", {"geo": "PT"}),
] + [
    (
        "lfsi_emp_a_pt_es_ie_eu27.json",
        "employment_rate_pct",
        "lfsi_emp_a",
        {"geo": geo, "sex": "T", "age": "Y15-64", "unit": "PC_POP", "indic_em": "EMP_LFS"},
    )
    for geo in ("PT", "ES", "IE", "EU27_2020")
]


def oecd_birthplace_rates(path: Path) -> pd.DataFrame:
    """The study's own reduction of the OECD response: totals for both sexes and all education levels."""
    raw = pd.read_csv(io.StringIO(path.read_text()))
    subset = raw[(raw["REF_AREA"] == "PRT") & (raw["SEX"] == "_T") & (raw["Education level"] == "Total")]
    wide = subset.pivot_table(index="TIME_PERIOD", columns="Place of birth", values="OBS_VALUE")
    return (
        wide.rename(columns={"Foreign-born": "foreign_born", "Native-born": "native_born"})
        .rename_axis("year")
        .reset_index()[["year", "foreign_born", "native_born"]]
        .sort_values("year")
        .reset_index(drop=True)
    )


def world_bank_series(path: Path) -> pd.DataFrame:
    payload = json.loads(path.read_text())
    records = [{"year": int(i["date"]), "value": float(i["value"])} for i in payload[1] if i.get("value") is not None]
    return pd.DataFrame.from_records(records).sort_values("year").reset_index(drop=True)


SOURCES = HERE.parent / "data_sources"


def release_stamp(dataset: str, filename: str) -> str | None:
    """Provider's release stamp of one pinned file, as recorded in its data_sources contract."""

    contract = json.loads((SOURCES / f"{dataset}.json").read_text(encoding="utf-8"))
    for entry in contract["files"]:
        if entry["path"].rsplit("/", 1)[-1] == filename:
            return entry.get("source_updated")
    raise KeyError(f"{filename} is not pinned in {dataset}")


def require_one_release(label: str, *files: tuple[str, str]) -> str:
    """Refuse a comparison whose inputs come from different provider releases.

    Each file is ``(dataset, filename)``. Every file must carry a stamp and all stamps must agree,
    so a growth rate can never divide one release's level by another's.
    """

    stamps = {f"{dataset}/{name}": release_stamp(dataset, name) for dataset, name in files}
    if None in stamps.values() or len(set(stamps.values())) != 1:
        raise ValueError(f"{label}: inputs come from different or unknown releases: {stamps}")
    return next(iter(stamps.values()))


def build_work_tree(work: Path = WORK) -> Path:
    """Write ``work/data`` (curated tables) and ``work/data/raw`` (the cache) and return ``work``."""
    if work.exists():
        shutil.rmtree(work)
    raw = work / "data" / "raw"
    raw.mkdir(parents=True)

    anchors = DATA / ANCHORS / "raw"
    shutil.copy(anchors / "anchors.csv", work / "data" / "known_observations.csv")
    shutil.copy(anchors / "declared_remuneration_per_job.csv", work / "data" / "admin_remuneration.csv")
    shutil.copy(anchors / "rebenchmark_episodes.csv", work / "data" / "revision_episodes.csv")

    tables: dict[str, pd.DataFrame] = {}
    for filename, value_name, dataset, filters in EUROSTAT_SERIES:
        if filename not in tables:
            tables[filename] = read_jsonstat(DATA / EUROSTAT / "raw" / filename)
        study_filters = filters if dataset != "tec00114" else {"geo": "PT"}
        out = series(tables[filename], **filters).rename(columns={"value": value_name})
        out.to_csv(raw / f"{cache_key(dataset, value_name, **study_filters)}.csv", index=False)

    oecd_birthplace_rates(DATA / OECD / "raw" / "oecd_mig_emp_edu_prt.csv").to_csv(raw / "oecd_employment_by_birthplace_PRT_2005.csv", index=False)
    for code in WORLD_BANK_CODES:
        world_bank_series(DATA / WORLD_BANK / "raw" / f"{code}.json").to_csv(raw / f"worldbank_PRT_{code}.csv", index=False)
    return work


def forbid_network() -> None:
    """Make every download attempt in the study's data layer an error."""
    import pt_gdp_bayes.data_sources as sources

    def refuse(url: str, **_: object) -> None:
        raise RuntimeError(f"network access attempted for {url}: an input is missing from the pinned cache")

    sources.http_get = refuse  # type: ignore[assignment]


def price_level_index(year: int) -> float:
    frame = read_jsonstat(DATA / EUROSTAT / "raw" / "prc_ppp_ind_pt.json")
    return float(series(frame, geo="PT").set_index("year").loc[year, "value"])


def frozen_forecast() -> dict:
    return json.loads((DATA / STUDY / "forecast_2027-03.json").read_text())
