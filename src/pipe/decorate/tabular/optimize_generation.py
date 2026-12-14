# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Export annual electricity supply and storage throughput in MWh."""

import os
import configparser
import argparse
import numpy as np
import pandas as pd

from tqdm import tqdm
from functools import partial
from itertools import product
from contextlib import nullcontext
from concurrent.futures import ProcessPoolExecutor


SCENARIOS = [f"L{i}G{j}" for i, j in product(range(1, 5), repeat = 2)]
FUELS = ("coal", "gas", "waste", "oil", "hydro", "nuclear", "biomass")
COLUMNS = (*FUELS, "wind", "solar", "grid", "storage_charge",
           "storage_discharge")


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # get the arguments and set the path
    city = args.city
    num_workers = args.num_workers
    num_cases = len(SCENARIOS) * len(args.opr_bench) * len(args.vre_scale)

    cities = [city]
    if args.all_cities:
        fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
        cities = pd.read_csv(fp_cit)["city_ascii"].tolist()

    # reuse the same worker pool across cities
    workers = num_workers or max((os.cpu_count() or 1) - 1, 1)
    workers = min(workers, num_cases, 8)
    pool = ProcessPoolExecutor(workers) if workers > 1 else nullcontext()
    with pool as executor:
        for city in cities:
            process_city(config, args, city, executor)


# ----------------------------------------------------------------------- #
# export annual results for one city
def process_city(config, args, city, executor = None):

    # get the arguments
    opr_bench = args.opr_bench
    vre_scale = args.vre_scale
    # set the paths
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_opt = os.path.join(fp_dir, "optimization")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_out = os.path.join(fp_dmp, "optimize_generation.csv")
    os.makedirs(fp_dmp, exist_ok = True)

    # summarize the annual cases in their CSV order
    cases = pd.MultiIndex.from_product(
        [SCENARIOS, opr_bench, vre_scale],
        names = ["scenario", "opr_bench", "vre_scale"]
    )
    task = partial(process_case, fp_opt)
    map_cases = map if executor is None else executor.map
    rows = map_cases(task, cases)
    data = list(tqdm(rows, total = len(cases), desc = city))
    df = pd.DataFrame(data, index = cases, columns = COLUMNS)
    missing = df.isna().all(axis = 1).sum()
    if missing:
        tqdm.write(f"{city}: {missing}/{len(cases)} annual cases "
                   "missing or incomplete")
    df.to_csv(fp_out)


# ----------------------------------------------------------------------- #
# summarize one annual case in a worker
def process_case(fp_opt, case):

    scenario, mode, scale = case
    fp_case = os.path.join(fp_opt, f"SCE_{scenario}",
                           f"{mode}_vre{scale:02d}x")
    annual = np.zeros(len(COLUMNS))
    for day in range(365):
        fp_day = os.path.join(fp_case, f"day_{day:03d}.npz")
        try:
            with np.load(fp_day, allow_pickle = True) as result:
                para = result["para"].item()
                var = result["var"].item()
        except FileNotFoundError:
            return np.full(len(COLUMNS), np.nan)
        add_daily_energy(annual, para, var, fp_day)
    return annual


# ----------------------------------------------------------------------- #
# accumulate daily generator output, grid imports and storage flows
def add_daily_energy(annual, para, var, fp_day):

    grid_key = "p_im" if "p_im" in var else "p_ug"
    check_dispatch(para, var, grid_key, fp_day)

    # One hour per interval. Clip negative solver residuals on supply.
    generation = np.maximum(var["p_tg"], 0).sum(axis = 1)
    for fuel, energy in zip(para["tg"]["fuel"], generation):
        if fuel not in FUELS:
            raise ValueError(f"Unknown generator fuel {fuel!r}: {fp_day}")
        annual[FUELS.index(fuel)] += energy

    storage = var["p_es"]
    annual[len(FUELS):] += (
        np.maximum(var["p_wt"], 0).sum(),
        np.maximum(var["p_pv"], 0).sum(),
        np.maximum(var[grid_key], 0).sum(),
        np.maximum(-storage, 0).sum(),
        np.maximum(storage, 0).sum(),
    )


# ----------------------------------------------------------------------- #
# check the hourly dispatch arrays and allow signed grid and storage flows
def check_dispatch(para, var, grid_key, fp_day):

    if para["n_hour"] != 24:
        raise ValueError(f"Invalid daily hours: {fp_day}")
    equipment = [("p_tg", "tg"), ("p_wt", "wt"), ("p_pv", "pv"),
                 (grid_key, "ug"), ("p_es", "es")]
    for key, group in equipment:
        power = var[key]
        shape = (len(para[group]), 24)
        if power.shape != shape or not np.isfinite(power).all():
            raise ValueError(f"Invalid {key} dispatch: {fp_day}")
        # Allow sub-kW solver residuals on nonnegative MW variables.
        if key not in ("p_ug", "p_es") and (power < -1e-3).any():
            raise ValueError(f"Negative {key} supply: {fp_day}")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--all-cities", action = "store_true",
                        help = "process all cities in misc/cities.csv")
    parser.add_argument("--num_workers", type = int, default = 0,
                        help = "worker processes (0: auto, 1: serial, "
                               "maximum: 8)")
    parser.add_argument("--opr_bench", type = str, nargs = "+",
                        default = ["baseline", "flexible"],
                        help = "operation benchmarks")
    parser.add_argument("--vre_scale", type = int, nargs = "+",
                        default = list(range(1, 7)),
                        help = "WT/PV capacity multipliers")
    # parse the arguments and return
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num_workers must be non-negative")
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
    main(config, args)
