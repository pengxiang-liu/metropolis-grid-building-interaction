# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Export the annual share of demand supplied by wind and solar."""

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
    fp_out = os.path.join(fp_dmp, "optimize_penetration.csv")
    os.makedirs(fp_dmp, exist_ok = True)

    # summarize the annual cases in their CSV order
    cases = list(product(SCENARIOS, vre_scale, opr_bench))
    task = partial(process_case, fp_opt)
    map_cases = map if executor is None else executor.map
    rows = map_cases(task, cases)
    data = list(tqdm(rows, total = len(cases), desc = city))
    index = pd.MultiIndex.from_product(
        [SCENARIOS, vre_scale], names = ["scenario", "vre_scale"]
    )
    values = np.asarray(data).reshape(len(index), len(opr_bench))
    df = pd.DataFrame(values, index = index, columns = opr_bench)
    missing = np.isnan(values).sum()
    if missing:
        tqdm.write(f"{city}: {missing}/{len(cases)} annual cases "
                   "missing or incomplete")
    df.to_csv(fp_out)


# ----------------------------------------------------------------------- #
# summarize one annual case in a worker
def process_case(fp_opt, case):

    scenario, scale, mode = case
    fp_case = os.path.join(fp_opt, f"SCE_{scenario}",
                           f"{mode}_vre{scale:02d}x")
    fp_days = [os.path.join(fp_case, f"day_{day:03d}.npz")
               for day in range(365)]
    if not all(os.path.isfile(fp_day) for fp_day in fp_days):
        return np.nan

    generation, demand = 0, 0
    for fp_day in fp_days:
        daily_generation, daily_demand = read_daily_energy(fp_day)
        generation += daily_generation
        demand += daily_demand
    if demand <= 0:
        raise ValueError(f"Annual load must be positive: {fp_case}")
    return generation / demand


# ----------------------------------------------------------------------- #
# read daily wind and solar generation and total load
def read_daily_energy(fp_day):

    with np.load(fp_day, allow_pickle = True) as result:
        para = result["para"].item()
        var = result["var"].item()
    if para["n_hour"] != 24:
        raise ValueError(f"Invalid daily hours: {fp_day}")
    for key in ["p_wt", "p_pv", "p_ld"]:
        power = var[key]
        if (power.ndim != 2 or power.shape[1] != 24
                or not np.isfinite(power).all()):
            raise ValueError(f"Invalid {key}: {fp_day}")

    generation = var["p_wt"].sum() + var["p_pv"].sum()
    return generation, var["p_ld"].sum()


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
