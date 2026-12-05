"""Turn the tables built by ``fetch.py build`` into the two analysis panels.

Denmark: turbine-years from the Danish Energy Agency's register of decommissioned turbines (annual metered
production, 1977-2022), with Denmark's simulated wind capacity factor (University of Reading, ERA5, 2017 fleet)
as the weather index, so the panel stops in 2019. Turbines whose yearly production repeats exactly from one
year to the next carry estimated, not metered, values and are left out.

United States: plant-years from EIA-923 net generation and EIA-860 generators, with each plant's simulated
capacity factor from PNNL (the same plant, the same year, its 2020 turbines and hub height) as the weather
baseline, 2001-2024.

Every exclusion is counted and returned so that ``ageing_numbers.py`` can print it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import ageing_core as ac

HERE = Path(__file__).resolve().parent
DERIVED = HERE / "derived"

DK_LAST_YEAR = 2019  # last year of the weather index
US_LAST_YEAR = 2022  # PNNL's 2023-2024 files leave about a third of the plants near zero
US_JUMP = 0.15  # a sustained rise in log performance ratio larger than this marks a probable repowering
MIN_CF, MAX_CF = 0.02, 0.75


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def denmark(derived: Path = DERIVED) -> tuple[pd.DataFrame, dict]:
    h = pd.read_excel(derived / "ens_historiske_vinddata.xlsx", header=2)
    h.columns = [str(c).strip() for c in h.columns]
    years = [c for c in h.columns if c[:4].isdigit()]
    h["kw"] = _num(h["Kapacitet (kW)"])
    h["start"] = pd.to_datetime(h["Dato for oprindelig nettilslutning"], errors="coerce")
    h["end"] = pd.to_datetime(h["Dato for afmeldning"], errors="coerce")
    h["offshore"] = h["Type af placering"].astype(str).str.upper().eq("HAV")
    h["rotor_m"] = _num(h["Rotor-diameter (m)"])
    h["hub_m"] = _num(h["Navhøjde (m)"])
    prod = h[years].apply(_num)
    prod.columns = [int(c) for c in years]
    estimated = (prod.where(prod > 0).diff(axis=1) == 0).any(axis=1)
    w = pd.read_csv(derived / "dk_weather_index.csv").set_index("year")["wind_cf"]
    n = {
        "dk_turbines_register": int(len(h)),
        "dk_offshore": int(h.offshore.sum()),
        "dk_estimated": int(estimated.sum()),
    }
    long = prod.stack().rename("kwh").reset_index().rename(columns={"level_0": "unit", "level_1": "year"})
    long = long.join(h[["kw", "start", "end", "offshore", "rotor_m", "hub_m"]], on="unit")
    long["est"] = long["unit"].map(estimated)
    keep = (
        (long.year > long.start.dt.year)  # first calendar year is partial
        & (long.year < long.end.dt.year)  # so is the last
        & (long.kwh > 0)
        & ~long.est
        & ~long.offshore
        & (long.year <= DK_LAST_YEAR)
        & long.year.isin(w.index)
    )
    d = long[keep].copy()
    d["cf"] = d.kwh / (d.kw * ac.hours_in_year(d.year.to_numpy()))
    n["dk_out_of_range_cf"] = int(((d.cf <= MIN_CF) | (d.cf >= MAX_CF)).sum())
    d = d[(d.cf > MIN_CF) & (d.cf < MAX_CF)]
    d["age"] = d.year - d.start.dt.year
    d["start_year"] = d.start.dt.year
    d["end_year"] = d.end.dt.year
    d["years_to_end"] = d.end_year - d.year
    d["life"] = d.end_year - d.start_year
    d["log_cf"] = np.log(d.cf)
    d["weather"] = d.year.map(w)
    d["log_w"] = np.log(d.weather)
    d["unit"] = "dk" + d["unit"].astype(str)
    n["dk_turbines"] = int(d.unit.nunique())
    n["dk_turbine_years"] = int(len(d))
    return d.reset_index(drop=True), n


def _sustained_jump(s: pd.Series, k: int = 3, sign: int = 1) -> tuple[float, float]:
    """Largest rise (or fall, sign=-1) between the mean of k consecutive values and the mean of the k before
    them; and the year the later window starts."""
    best, i = ac.max_window_change(s.to_numpy(float), k, sign)
    return best, (float(s.index[i]) if i >= 0 else np.nan)


def united_states(derived: Path = DERIVED) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    g = pd.read_csv(derived / "us_eia860_wind_generators.csv.gz", low_memory=False)
    g = g[g["sheet"].isin(["Operable", "Retired and Canceled"])].copy()
    g["plant"] = _num(g["plant code"])
    g["mw"] = _num(g["nameplate capacity (mw)"])
    g["oy"] = _num(g["operating year"])
    g["om"] = _num(g["operating month"]).fillna(1)
    g["ry"] = _num(g["retirement year"])
    g["uy"] = _num(g["year uprate or derate completed"])
    g = g[g.plant.notna() & g.oy.notna() & g.mw.notna()]
    plants = g.groupby("plant").agg(first=("oy", "min"), last=("oy", "max"), uprate=("uy", lambda s: s.notna().any()))

    cfg = pd.read_csv(derived / "us_pnnl_wind_configs.csv.gz")
    ann = pd.read_csv(derived / "us_pnnl_wind_annual.csv.gz")
    cfg["plant_code_unique"] = cfg["plant_code_unique"].astype(str)
    ann["plant_code_unique"] = ann["plant_code_unique"].astype(str)
    a = ann.merge(cfg[["plant_code_unique", "plant_code", "system_capacity"]], on="plant_code_unique")
    a["w"] = a.sim_cf * a.system_capacity
    grp = a.groupby(["plant_code", "year"])
    sim = (grp.w.sum() / grp.system_capacity.sum()).rename("sim_cf").reset_index()
    pnnl_mw = cfg.groupby("plant_code").system_capacity.sum() / 1000
    hub = cfg.groupby("plant_code").wind_turbine_hub_ht.mean()

    e = pd.read_csv(derived / "us_eia923_wind.csv.gz").groupby(["plant_id", "year"], as_index=False).net_mwh.sum()
    by_plant = {k: v for k, v in g.groupby("plant")}
    rows = []
    for r in e.itertuples(index=False):
        G = by_plant.get(r.plant_id)
        if G is None:
            continue
        yr = r.year
        full = G[((G.oy < yr) | ((G.oy == yr) & (G.om == 1))) & (G.ry.isna() | (G.ry > yr))]
        alive = G[(G.oy <= yr) & (G.ry.isna() | (G.ry >= yr))]
        rows.append((r.plant_id, yr, r.net_mwh, full.mw.sum(), len(full), len(alive)))
    p = pd.DataFrame(rows, columns=["plant", "year", "mwh", "mw", "n_full", "n_alive"])
    p = p.merge(plants, left_on="plant", right_index=True)
    p = p.merge(sim, left_on=["plant", "year"], right_on=["plant_code", "year"], how="left")
    p["pnnl_mw"] = p.plant.map(pnnl_mw)
    p["cf"] = p.mwh / (p.mw * ac.hours_in_year(p.year.to_numpy()))
    p["age"] = p.year - p["first"]

    n = {"us_plant_years_923": int(len(p)), "us_plants_923": int(p.plant.nunique())}
    steps = [
        (
            f"after {US_LAST_YEAR} (PNNL's 2023-2024 files give near-zero output for a third of plants)",
            p.year <= US_LAST_YEAR,
        ),
        ("not every generator on line all year", (p.n_full == p.n_alive) & (p.mw > 0)),
        ("commissioning year", p.age >= 1),
        ("built in more than one phase", (p["last"] - p["first"]) <= 1),
        ("no PNNL simulation (not in the 2020 fleet)", p.sim_cf.notna() & (p.sim_cf > 0.05)),
        ("capacity differs from the 2020 fleet by over 2%", (p.mw / p.pnnl_mw - 1).abs() < 0.02),
        ("capacity factor outside 0.02-0.75", (p.cf > MIN_CF) & (p.cf < MAX_CF)),
    ]
    keep = pd.Series(True, index=p.index)
    excl = []
    for name, cond in steps:
        drop = keep & ~cond.fillna(False)
        excl.append({"step": name, "plant_years_dropped": int(drop.sum())})
        keep &= cond.fillna(False)
    d = p[keep].copy()
    d["log_cf"] = np.log(d.cf)
    d["log_w"] = np.log(d.sim_cf)
    d["log_pr"] = d.log_cf - d.log_w
    med = d.groupby("plant").log_pr.median()
    mismatch = med[(med < np.log(0.5)) | (med > np.log(2.0))].index
    excl.append(
        {
            "step": "plant whose median ratio to its simulation is outside 0.5-2",
            "plant_years_dropped": int(d.plant.isin(mismatch).sum()),
        }
    )
    d = d[~d.plant.isin(mismatch)]
    jumps = {}
    for pl, s in d.set_index("year").sort_index().groupby("plant").log_pr:
        jumps[pl] = (*_sustained_jump(s), _sustained_jump(s, sign=-1)[0])
    jt = pd.DataFrame(jumps, index=["jump", "jump_year", "fall"]).T
    d["repower_flag"] = d.plant.map(jt.jump > US_JUMP)
    d["jump_year"] = d.plant.map(jt.jump_year)
    d["fall"] = d.plant.map(jt.fall)
    d["start_year"] = d["first"]
    d["hub_m"] = d.plant.map(hub)
    d["unit"] = "us" + d.plant.astype(int).astype(str)
    n["us_plants_flagged_jump"] = int(jt[jt.jump > US_JUMP].shape[0])
    n["us_plants_all_clean"] = int(d.plant.nunique())
    return d.reset_index(drop=True), n, pd.DataFrame(excl)
