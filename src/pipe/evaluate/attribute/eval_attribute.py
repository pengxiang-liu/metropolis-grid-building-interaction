# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Evaluate energy use flexibility and intensity by use and construction year.
"""

import os
import sys
import argparse
import configparser
import numpy as np
import pandas as pd

from tqdm import tqdm
from itertools import product


SCHEDULED_ELECTRICITY = ["Ea_W", "El_W", "Ed_W", "Epro_W", "Ev_W"]
FOSSIL_HEAT_COLUMNS = {
    f"{service}_sys_{fuel}_kWh"
    for service in ("Qhs", "Qww", "Qhpro")
    for fuel in ("NATURALGAS", "OIL", "COAL")
}


# ----------------------------------------------------------------------- #
# analyze building attributes and their impact on energy performance
def eval_attribute(config, args):

    city = args.city
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_pro = os.path.join(fp_dir, "preparation", "prototype",
                          args.prototype)
    fp_dmp = os.path.join(fp_dir, "evaluation", "attribute")
    os.makedirs(fp_dmp, exist_ok = True)

    # evaluate each combination of building use and construction period
    fp_use = os.path.join(fp_std, "use_type.csv")
    fp_con = os.path.join(fp_std, "construction_year.csv")
    uses = read_categories(fp_use, city)
    periods = read_categories(fp_con, city)
    df_euf = pd.DataFrame(index = uses, columns = periods, dtype = float)
    df_eui = df_euf.copy()
    cases = product(uses, periods)
    for use, period in tqdm(cases, total = df_euf.size):
        fp_bld = os.path.join(fp_pro, f"{use}_{period}")
        euf, eui = prototype_metrics(config, fp_bld)
        df_euf.loc[use, period] = euf
        df_eui.loc[use, period] = eui

    # save the results
    fp_euf = os.path.join(fp_dmp, "energy_use_flexibility.csv")
    fp_eui = os.path.join(fp_dmp, "energy_use_intensity.csv")
    df_euf.to_csv(fp_euf)
    df_eui.to_csv(fp_eui)


# ----------------------------------------------------------------------- #
# read the city's ordered categories from a standardization table
def read_categories(fp_csv, city):

    df = pd.read_csv(fp_csv, dtype = str)
    return sorted(set(df[city]) - {"unknown"})


# ----------------------------------------------------------------------- #
# calculate EUF and EUI from the prototype's three operating modes
def prototype_metrics(config, fp_bld):

    fp_typ = os.path.join(fp_bld, "typical")
    fp_eff = os.path.join(fp_bld, "efficient")
    fp_exc = os.path.join(fp_bld, "excessive")
    typical = read_prototype(config, fp_typ)
    efficient = read_prototype(config, fp_eff)
    excessive = read_prototype(config, fp_exc)

    grid = typical["electricity_MWh"]
    area = typical["GFA_m2"]
    if not np.isfinite(area) or area <= 0:
        raise ValueError(f"Invalid floor area for {fp_bld}: {area}")

    # EUF is dimensionless and annual EUI is expressed in MWh/m²
    delta = excessive["electricity_MWh"] - efficient["electricity_MWh"]
    euf = abs(delta) / (2 * grid) if grid != 0 else np.nan
    eui = (grid + typical["fossil_heat_MWh"]) / area
    return euf, eui


# ----------------------------------------------------------------------- #
# read a prototype's corrected annual energy, applying correction if needed
def read_prototype(config, fp_scn):

    mode = os.path.basename(os.path.normpath(fp_scn))
    fp_dat = os.path.join(fp_scn, "outputs", "data")
    fp_cor = os.path.join(fp_dat, "analysis", mode, "correction")
    fp_ann = os.path.join(fp_cor, "corr_final_energy_buildings.csv")
    fp_fos = os.path.join(fp_cor, "corr_B00001.csv")
    fp_req = [fp_ann, fp_fos] if mode == "typical" else [fp_ann]
    ensure_corrected_files(config, fp_scn, fp_req)

    summary = pd.read_csv(fp_ann, index_col = "name")
    if not summary.index.is_unique:
        raise ValueError(f"Duplicate building names in {fp_ann}")
    annual = summary.loc["B00001"]
    demand, schedule = read_electric_loads(fp_dat)
    grid = adjusted_electricity(annual["GRID_MWh"], demand, schedule,
                                fp_scn)
    energy = {"electricity_MWh": grid, "GFA_m2": annual["GFA_m2"]}

    # only the typical scenario contributes fossil heat to annual EUI
    if mode == "typical":
        columns = FOSSIL_HEAT_COLUMNS | {"date"}
        heat = read_hourly_energy(fp_fos, lambda col: col in columns,
                                  demand.index)
        energy["fossil_heat_MWh"] = heat.to_numpy().sum() / 1000
    return energy


# ----------------------------------------------------------------------- #
# run the energy correction when a required output is missing or empty
def ensure_corrected_files(config, fp_scn, fp_req):

    if all(os.path.isfile(fp_csv) and os.path.getsize(fp_csv) > 0
           for fp_csv in fp_req):
        return

    fp_mod = os.path.join(config.get("path", "src"), "module")
    sys.path.append(fp_mod)
    import ceaforge as cf

    try:
        cf.correct_final_energy(fp_scn)
    except (FileNotFoundError, pd.errors.EmptyDataError) as error:
        raise RuntimeError(
            f"Incomplete prototype result in {fp_scn}: {error}. "
            "Run exp_geodata.py, gen_prototype.py and sim_prototype.py "
            "in src/pipe/prepare/prototype first."
        ) from error


# ----------------------------------------------------------------------- #
# align scheduled end uses with the building's hourly electricity demand
def read_electric_loads(fp_dat):

    fp_dem = os.path.join(fp_dat, "demand", "B00001.csv")
    fp_sch = os.path.join(fp_dat, "occupancy", "B00001.csv")
    demand = read_hourly_energy(fp_dem, ["date", "E_sys_kWh"])
    columns = ["date", *SCHEDULED_ELECTRICITY]
    schedule = read_hourly_energy(fp_sch, columns, demand.index)
    return demand["E_sys_kWh"], schedule


# ----------------------------------------------------------------------- #
# deduct auxiliary and ventilation loads from annual grid electricity
def adjusted_electricity(grid, demand, schedule, fp_scn):

    # raw demand includes scheduled loads, Eaux and Eve
    scheduled_kwh = schedule.sum(axis = 1) / 1000
    auxiliary_kwh = demand - scheduled_kwh
    # hourly demand (kWh) and schedules (W) are rounded to three decimals
    hourly_tolerance = 0.0005 * (1 + len(schedule.columns) / 1000) + 1e-9
    if (auxiliary_kwh < -hourly_tolerance).any():
        raise ValueError(
            f"Scheduled electricity exceeds raw demand in {fp_scn}"
        )

    # corrected grid energy already excludes scheduled EV charging
    electricity = grid - max(0.0, auxiliary_kwh.sum()) / 1000
    annual_tolerance = 0.0005 + len(demand) * hourly_tolerance / 1000
    valid_grid = np.isfinite(grid) and grid >= 0
    if not valid_grid or electricity < -annual_tolerance:
        raise ValueError(
            f"Invalid adjusted grid electricity in {fp_scn}: {electricity}"
        )
    return max(0.0, electricity)


# ----------------------------------------------------------------------- #
# read the selected hourly energy components on the same time axis
def read_hourly_energy(fp_csv, columns, expected_dates = None):

    df = pd.read_csv(fp_csv, usecols = columns, index_col = "date")
    dates = pd.to_datetime(df.index, errors = "raise")
    if dates.empty or dates.hasnans or not dates.is_unique:
        raise ValueError(
            f"Missing or duplicate hourly timestamps in {fp_csv}"
        )
    if expected_dates is not None and not dates.equals(expected_dates):
        raise ValueError(f"Hourly timestamps do not match in {fp_csv}")
    df.index = dates

    df = df.astype(float)
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"Non-finite hourly energy in {fp_csv}")
    return df


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--prototype", type = str, default = "PT2",
                        help = "prototype name")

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
    args = parse_option(config)

    # main function
    eval_attribute(config, args)
