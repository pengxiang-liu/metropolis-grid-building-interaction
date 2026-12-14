# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Estimate flexibility gains from replacing fossil space heating with
heat pumps and electric boilers.
"""

import os
import configparser
import argparse
import json
import yaml
import numpy as np
import pandas as pd

from tqdm import tqdm
from ast import literal_eval
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import Path as ZipPath, ZipFile


HEAT_PUMP_PERCENT = 85
HEAT_PUMP_COP = 3.0
BOILER_EFFICIENCY = 0.95
FOSSIL_FUELS = {"COAL", "NATURALGAS", "OIL"}
MODES = ("typical", "efficient", "excessive")
LOAD_COLUMNS = [f"{mode} (MWh)" for mode in MODES]
HOURS = 8760
ECDF_LIMIT = 0.30
ECDF_DECIMALS = 15
SUMMARY_COLUMNS = ["mean_before", "mean_after", "gain_share"]


# ----------------------------------------------------------------------- #
# estimate city flexibility before and after heating electrification
def main(config, args):

    city = args.city
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_agg = os.path.join(fp_dir, "estimation", "aggregation", "building")
    fp_grd = os.path.join(fp_agg, "load_annual_GRID.csv")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_out = os.path.join(fp_dmp, "estimate_flex_gain.csv")

    os.makedirs(fp_dmp, exist_ok = True)

    grid = sample_buildings(fp_dir, fp_grd, args.sample_size, args.seed)
    heat = annual_fossil_heat(fp_dir, grid.index)
    electricity, pumps, boilers = retrofit_electricity(
        heat, grid.index, city, args.seed
    )
    before, after, gain_share = calculate_flex_gain(
        grid.to_numpy(dtype = float), electricity
    )
    df = summarize_flex_gain(before, after, gain_share)

    # Replace the city export only after the full CSV has been written.
    with NamedTemporaryFile(mode = "w", encoding = "utf-8", newline = "",
                            dir = fp_dmp, delete_on_close = False) as tmp:
        df.to_csv(tmp)
        tmp.close()
        os.replace(tmp.name, fp_out)
    print(f"{city}: seed={args.seed}, sampled={len(grid)}, "
          f"retrofitted={pumps + boilers}, heat_pumps={pumps}, "
          f"electric_boilers={boilers}")


# ----------------------------------------------------------------------- #
# sample buildings with a positive equivalent annual demand
def sample_buildings(fp_dir, fp_grd, sample_size, seed):

    grid = pd.read_csv(fp_grd, usecols = ["uid", *LOAD_COLUMNS],
                       index_col = "uid", dtype = {"uid": "string"})
    grid = grid[LOAD_COLUMNS]
    if grid.index.hasnans or not grid.index.is_unique:
        raise ValueError(f"{fp_grd}: expected unique building UIDs.")

    valid = (np.isfinite(grid) & (grid >= 0)).all(axis = 1)
    zero_grid = grid.index[valid & (grid[LOAD_COLUMNS[0]] == 0)]
    if len(zero_grid):
        # A building with zero typical grid demand may still burn fuel.
        heat = annual_fossil_heat(fp_dir, zero_grid)
        valid.loc[zero_grid] = heat[:, 0] > 0
    eligible = grid.index[valid].sort_values()
    if eligible.empty:
        raise ValueError(f"{fp_grd}: no buildings with positive demand.")

    if len(eligible) > sample_size:
        rng = np.random.default_rng(seed)
        draw = rng.choice(len(eligible), sample_size, replace = False)
        eligible = eligible.take(draw)
    return grid.loc[eligible]


# ----------------------------------------------------------------------- #
# reconstruct annual thermal loads using the exported mixture weights
def annual_fossil_heat(fp_dir, uids):

    fp_est = os.path.join(fp_dir, "estimation")
    fp_ref = os.path.join(fp_est, "expertise", "expert", "reference.json")
    fp_agg = os.path.join(fp_est, "aggregation", "building")
    fp_wgt = os.path.join(fp_agg, "expert.csv")

    with open(fp_ref, encoding = "utf-8") as file:
        reference = {
            entry["ind"]: ("_".join(literal_eval(key)), entry["uid"])
            for key, entry in json.load(file).items()
        }
    groups = read_expert_weights(fp_wgt, uids)
    annual = np.zeros((len(uids), len(MODES)))
    for group, records in tqdm(groups.items(), desc = "Fossil heating",
                               unit = "group", leave = False):
        rows, weights = zip(*records)
        archetype, experts = reference[group]
        weights = np.asarray(weights, dtype = float)
        if weights.shape[1] != len(experts):
            raise ValueError(f"{fp_wgt}: wrong size in group {group}.")
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError(f"{fp_wgt}: invalid group {group} weights.")
        annual[list(rows)] = mix_expert_loads(
            fp_dir, archetype, experts, weights
        )
    return annual


# ----------------------------------------------------------------------- #
# read the mixture weights only for requested buildings
def read_expert_weights(fp_csv, uids):

    with pd.read_csv(fp_csv, index_col = "uid", dtype = str,
                     keep_default_na = False, chunksize = 100_000) as rows:
        matched = pd.concat([df.loc[df.index.isin(uids)] for df in rows])
    if not matched.index.is_unique:
        raise ValueError(f"{fp_csv}: duplicate building UIDs.")

    groups = {}
    rows = matched.loc[uids].itertuples(index = False, name = None)
    for i, cells in enumerate(rows):
        names, weights = zip(*(literal_eval(cell) for cell in cells))
        group = int(names[0].split("_")[1])
        expected = tuple(f"expert_{group}_{j}" for j in range(len(names)))
        if names != expected:
            raise ValueError(f"{fp_csv}: invalid experts for {uids[i]}.")
        groups.setdefault(group, []).append((i, weights))
    return groups


# ----------------------------------------------------------------------- #
# mix hourly expert profiles and sum the bounded modes in MWh
def mix_expert_loads(fp_dir, archetype, experts, weights):

    slots = np.flatnonzero((weights > 0).any(axis = 0))
    profiles = {}
    for slot in slots:
        uid = experts[slot]
        if uid not in profiles:
            profiles[uid] = read_expert_fossil_heat(
                fp_dir, archetype, slot, uid
            )

    annual = np.zeros((len(weights), len(MODES)))
    if not any(profile.any() for profile in profiles.values()):
        return annual

    curves = np.array([profiles[experts[slot]].ravel() for slot in slots])
    for start in range(0, len(weights), 128):
        batch = slice(start, start + 128)
        hourly = weights[batch][:, slots] @ curves
        hourly = hourly.reshape(-1, len(MODES), HOURS)
        typical, efficient, excessive = hourly.transpose(1, 0, 2)
        np.minimum(efficient, typical, out = efficient)
        np.maximum(excessive, typical, out = excessive)
        annual[batch] = hourly.sum(axis = 2) / 1000
    return annual


# ----------------------------------------------------------------------- #
# read the three operating modes of an expert or prototype
def read_expert_fossil_heat(fp_dir, archetype, slot, uid):

    no_fossil = False
    curves = []
    for mode in MODES:
        curve, standalone = read_heating_mode(
            fp_dir, archetype, slot, uid, mode, no_fossil
        )
        if mode == "typical":
            no_fossil = standalone
        curves.append(curve)
    return np.array(curves)


# ----------------------------------------------------------------------- #
# locate the detailed, simulated or archived heating report
def read_heating_mode(fp_dir, archetype, slot, uid, mode, no_fossil):

    building = "B00001" if uid == "PT2" else uid
    fp_cea = os.path.join(fp_dir, "estimation", "expertise", "cea")
    fp_sim = os.path.join(fp_dir, "simulation", mode)
    fp_scn = os.path.join(fp_sim, uid)
    if uid == "PT2":
        fp_scn = os.path.join(fp_dir, "preparation", "prototype", uid,
                              archetype, mode)
    fp_rel = os.path.join("outputs", "data", "analysis", mode)
    fp_rpt = os.path.join("correction", f"corr_{building}.csv")
    fp_dtl = os.path.join(fp_cea, archetype, f"R{slot}", fp_rel)
    fp_ana = os.path.join(fp_scn, fp_rel)
    fp_csv = os.path.join(fp_ana, fp_rpt)
    fp_zip = os.path.join(fp_sim, f"{uid}.zip")

    if mode == "typical" and os.path.isfile(os.path.join(fp_dtl, fp_rpt)):
        return read_fossil_heat(fp_dtl, building)
    if os.path.isfile(fp_csv):
        return read_fossil_heat(fp_ana, building)
    if uid != "PT2" and os.path.isfile(fp_zip):
        with ZipFile(fp_zip) as archive:
            return read_fossil_heat(fp_rel, building, archive)
    if uid != "PT2" and no_fossil:
        # Extreme modes reuse the typical standalone heating equipment.
        return np.zeros(HOURS), True
    raise FileNotFoundError(fp_csv)


# ----------------------------------------------------------------------- #
# recover the heat supplied by fossil space-heating equipment
def read_fossil_heat(fp_dir, building, archive = None):

    fp_rpt = os.path.join(fp_dir, "correction", f"corr_{building}.csv")
    fp_yml = os.path.join(fp_dir, "configuration.yml")
    fp_jsn = os.path.join(fp_dir, "configuration.json")
    fp_rpt = report_file(fp_rpt, archive)
    fp_cfg = report_file(fp_yml, archive)
    if not fp_cfg.is_file():
        fp_cfg = report_file(fp_jsn, archive)

    with fp_cfg.open("r", encoding = "utf-8") as file:
        supply = yaml.safe_load(file)["buildings"][building]
    with fp_rpt.open("rb") as file:
        data = pd.read_csv(file, usecols = lambda col: col == "case" or
                           col.startswith(("Qhs_sys_", "Qhs_booster_")))
    standalone = "case" in data and data.pop("case").eq(1).all()
    energy = data.to_numpy(dtype = float)
    if len(data) != HOURS or not np.isfinite(energy).all():
        raise ValueError(f"{fp_rpt}: expected {HOURS} hours of energy.")
    if (energy < 0).any():
        raise ValueError(f"{fp_rpt}: negative heating energy.")

    primary = supply["space_heating"] or {}
    secondary = primary.get("secondary_info") or {}
    booster = supply.get("space_heating_booster") or {}
    devices = fossil_devices(primary, secondary, booster, fp_rpt)
    total = data["Qhs_sys_kWh"].to_numpy(dtype = float)
    for col in data:
        if col.rsplit("_", 2)[-2] in FOSSIL_FUELS and col not in devices:
            raise ValueError(f"{fp_rpt}: no device for {col}.")
    if not devices:
        return np.zeros(HOURS), standalone

    # The thermal demand already measures useful heat for one fossil unit.
    only_fossil = set(data) == {"Qhs_sys_kWh", *devices}
    if only_fossil and not secondary and not booster:
        return total, False
    heat = mixed_fossil_heat(data, devices, total, fp_rpt)
    return heat, False


# ----------------------------------------------------------------------- #
# access a joined path on disk or inside the simulation archive
def report_file(fp_src, archive):

    if archive is None:
        return Path(fp_src)
    return ZipPath(archive, at = fp_src.replace(os.sep, "/"))


# ----------------------------------------------------------------------- #
# map heating fuel columns to their building-level equipment
def fossil_devices(primary, secondary, booster, fp_rpt):

    units = [("Qhs_booster", booster)]
    if primary.get("scale") == "BUILDING":
        units.extend([("Qhs_sys", primary), ("Qhs_sys", secondary)])

    devices = {}
    for prefix, unit in units:
        carrier = unit.get("carrier")
        if carrier in FOSSIL_FUELS:
            col = f"{prefix}_{carrier}_kWh"
            if col in devices:
                raise ValueError(f"{fp_rpt}: devices share {col}.")
            devices[col] = unit
    return devices


# ----------------------------------------------------------------------- #
# convert each fossil input using its original device efficiency
def mixed_fossil_heat(data, devices, total, fp_rpt):

    heat = np.zeros(HOURS)
    has_booster = any(col.startswith("Qhs_booster_") for col in data)
    for col, unit in devices.items():
        if col.startswith("Qhs_booster_") and not has_booster:
            continue  # CEA omits the booster columns when it never runs.
        if col not in data:
            raise ValueError(f"{fp_rpt}: missing {col}.")
        value = unit.get("efficiency")
        efficiency = pd.to_numeric(value, errors = "coerce")
        if not np.isfinite(efficiency) or efficiency <= 0:
            raise ValueError(f"{fp_rpt}: invalid efficiency for {col}.")
        heat += data[col].to_numpy(dtype = float) * efficiency

    # CEA rounds each hourly input and the total heat to 0.001 kWh.
    if (heat > total + (1 + len(devices)) * 0.001).any():
        raise ValueError(f"{fp_rpt}: fossil heat exceeds Qhs_sys_kWh.")
    return np.minimum(heat, total)


# ----------------------------------------------------------------------- #
# assign one technology per retrofitted building across all modes
def retrofit_electricity(heat, uids, city, seed):

    rows = np.flatnonzero((heat > 0).any(axis = 1))
    rows = rows[uids.take(rows).argsort()]
    pumps = (HEAT_PUMP_PERCENT * len(rows) + 50) // 100

    # Use a reproducible equipment draw for each city.
    rng = np.random.default_rng([seed, *city.encode("utf-8")])
    pump_rows = rng.choice(rows, pumps, replace = False)
    efficiency = np.full(len(uids), BOILER_EFFICIENCY)
    efficiency[pump_rows] = HEAT_PUMP_COP
    return heat / efficiency[:, None], pumps, len(rows) - pumps


# ----------------------------------------------------------------------- #
# compare both scenarios using the same equivalent annual demand
def calculate_flex_gain(grid_loads, added_electricity):

    grid_typical, grid_efficient, grid_excessive = grid_loads.T
    typical, efficient, excessive = added_electricity.T
    demand = grid_typical + typical
    grid_flex = 0.5 * np.maximum(grid_excessive - grid_efficient, 0)
    added_flex = 0.5 * (excessive - efficient)
    before = grid_flex / demand
    after = (grid_flex + added_flex) / demand
    return before, after, np.mean(added_flex > 0)


# ----------------------------------------------------------------------- #
# use the full sample for the means and the ECDF denominator
def summarize_flex_gain(before, after, gain_share):

    ratios = np.unique(np.r_[0, ECDF_LIMIT, before[before <= ECDF_LIMIT],
                             after[after <= ECDF_LIMIT]])
    df = pd.DataFrame(index = pd.Index(ratios.round(ECDF_DECIMALS),
                                       name = "ratio"))
    for name, values in [("cdf_before", before), ("cdf_after", after)]:
        counts = np.searchsorted(np.sort(values), ratios, side = "right")
        df[name] = counts / len(values)

    # Rounded coordinates keep their rightmost cumulative probability.
    df = df.loc[~df.index.duplicated(keep = "last")].copy()
    df.loc[0, SUMMARY_COLUMNS] = [before.mean(), after.mean(), gain_share]
    return df


# ----------------------------------------------------------------------- #
# parse the option
def parse_option():

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--sample-size", type = int, default = 10_000,
                        help = "maximum number of buildings to sample")
    parser.add_argument("--seed", type = int, default = 42,
                        help = "seed for sampling and retrofit assignment")
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    # read the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the command line arguments
    args = parse_option()

    # main function
    main(config, args)
