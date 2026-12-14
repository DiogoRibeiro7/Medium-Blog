"""Download, verify and build the three real populations of the frozen design.

Each contract pins every file by URL, size and SHA-256. Files are cached under
.cache/ (ignored by Git) and checked again on every use.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.request

import numpy as np

HERE = Path(__file__).resolve().parent
DESIGN = json.loads((HERE/"design.json").read_text(encoding="utf-8"))
POPULATIONS: list[str] = list(DESIGN["populations"])
Array = np.ndarray


def fetch(contract_path: Path) -> list[Path]:
    """Return verified local copies of every file of a contract."""
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    target = HERE.parents[1]/contract["target"]
    target.mkdir(parents=True, exist_ok=True)
    paths = []
    for item in contract["files"]:
        path = target/Path(item["path"]).name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            for attempt in range(4):
                try:
                    with urllib.request.urlopen(item["url"], timeout=120) as response:
                        data = response.read()
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(5*(attempt+1))
            if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Size or SHA-256 mismatch for {item['url']}")
            path.write_bytes(data)
        paths.append(path)
    return paths


def california(paths: list[Path]) -> Array:
    """The Part 10 rule and features."""
    out = []
    with paths[0].open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            names = ("longitude", "latitude", "housing_median_age", "total_rooms", "total_bedrooms",
                     "population", "households", "median_income")
            if any(row[k].strip() == "" for k in names):
                continue
            v = {k: float(row[k]) for k in names}
            if min(v["median_income"], v["total_rooms"], v["total_bedrooms"], v["population"], v["households"]) <= 0:
                continue
            out.append((v["longitude"], v["latitude"], np.log(v["median_income"]), v["housing_median_age"],
                        np.log(v["total_rooms"]/v["households"]), np.log(v["total_bedrooms"]/v["households"]),
                        np.log(v["population"]), np.log(v["population"]/v["households"])))
    return np.asarray(out, dtype=np.float64)


def white_wine(paths: list[Path]) -> Array:
    with gzip.open(paths[0], "rt", encoding="utf-8") as file:
        rows = list(csv.reader(file, delimiter="\t"))
    header, body = rows[0], rows[1:]
    seen, unique = set(), []
    for row in body:
        key = tuple(row)
        if key not in seen:
            seen.add(key)
            unique.append(row)
    cols = [header.index(c) for c in DESIGN["populations"]["White wine"]["features"]]
    return np.asarray([[float(r[c]) for c in cols] for r in unique], dtype=np.float64)


def well_logs(paths: list[Path]) -> Array:
    names = ("RHOB", "NPHI", "GR", "DTC", "RDEP", "RMED", "CALI", "PEF")
    out = []
    for path in paths:
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file, delimiter=";"):
                if any(row[k].strip() == "" for k in names):
                    continue
                v = {k: float(row[k]) for k in names}
                if v["RDEP"] <= 0 or v["RMED"] <= 0:
                    continue
                out.append((v["RHOB"], v["NPHI"], v["GR"], v["DTC"], np.log10(v["RDEP"]), np.log10(v["RMED"]),
                            v["CALI"], v["PEF"]))
    return np.asarray(out, dtype=np.float64)


BUILDERS = {"California housing": california, "White wine": white_wine, "Well logs": well_logs}


def build(population: str) -> Array:
    """All rows of a population, eight features, in file order."""
    spec = DESIGN["populations"][population]
    data = BUILDERS[population](fetch(HERE/spec["contract"]))
    if data.ndim != 2 or data.shape[1] != 8 or not np.isfinite(data).all():
        raise ValueError(f"Invalid population table: {population}")
    return data


def digest(x: Array) -> str:
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def save(population: str, path: Path) -> str:
    data = build(population)
    buffer = io.BytesIO()
    np.save(buffer, data, allow_pickle=False)
    path.write_bytes(buffer.getvalue())
    return digest(data)
