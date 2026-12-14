# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Export annual carbon emissions by fuel and operating case."""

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
FUELS = ["grid", "coal", "gas", "waste", "oil", "hydro", "nuclear",
         "biomass"]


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
    fp_out = os.path.join(fp_dmp, "optimize_emission.csv")
    os.makedirs(fp_dmp, exist_ok = True)

    # summarize the annual cases in their CSV order
    cases = pd.MultiIndex.from_product(
        [SCENARIOS, opr_bench, vre_scale],
        names = ["scenario", "opr_bench", "vre_scale"]
    )
    task = partial(process_case, fp_opt, fuel = FUELS)
    map_cases = map if executor is None else executor.map
    rows = map_cases(task, cases)
    data = list(tqdm(rows, total = len(cases), desc = city))
    df = pd.DataFrame(data, index = cases, columns = FUELS)
    missing = df.isna().all(axis = 1).sum()
    if missing:
        tqdm.write(f"{city}: {missing}/{len(cases)} annual cases "
                   "missing or incomplete")
    df.to_csv(fp_out)


# ----------------------------------------------------------------------- #
# summarize one annual case in a worker
def process_case(fp_opt, case, fuel):

    scenario, mode, scale = case
    fp_case = os.path.join(fp_opt, f"SCE_{scenario}",
                           f"{mode}_vre{scale:02d}x")
    fp_days = [os.path.join(fp_case, f"day_{day:03d}.npz")
               for day in range(365)]
    if not all(os.path.isfile(fp_day) for fp_day in fp_days):
        return np.full(len(fuel), np.nan)

    annual = np.zeros(len(fuel))
    for fp_day in fp_days:
        with np.load(fp_day, allow_pickle = True) as result:
            para = result["para"].item()
            var = result["var"].item()
        if para["n_hour"] != 24:
            raise ValueError(f"Invalid daily hours: {fp_day}")
        # Older cases store signed net grid exchange.
        imports = (var["p_im"] if "p_im" in var else
                   np.maximum(var["p_ug"], 0))
        for key, power in [("tg", var["p_tg"]), ("ug", imports)]:
            annual += fuel_emissions(para[key], power, fuel, key, fp_day)
    return annual


# ----------------------------------------------------------------------- #
# convert hourly dispatch to tonnes of CO2 per fuel
def fuel_emissions(units, power, fuel, key, fp_day):

    intensity = units["carbon_intensity (tCO2/MWh)"].to_numpy()
    if (power.shape != (len(units), 24) or not np.isfinite(power).all()
            or not np.isfinite(intensity).all() or (intensity < 0).any()
            or not units["fuel"].isin(fuel).all()):
        raise ValueError(f"Invalid {key} emission data: {fp_day}")

    emissions = pd.Series(power.sum(axis = 1) * intensity,
                          index = units["fuel"])
    totals = emissions.groupby(level = 0).sum()
    return totals.reindex(fuel, fill_value = 0).to_numpy()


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
