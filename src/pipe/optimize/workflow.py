# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script optimizes the grid operation.
"""


import os
import configparser
import argparse
import datetime
import sys
import numpy as np
import pandas as pd

from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
from parameter.supply import para_supply_side
from parameter.demand import para_demand_side
from modeling.uc_baseline import create_uc_baseline_model
from modeling.uc_midpoint import create_uc_midpoint_model
from modeling.uc_flexible import create_uc_flexible_model
from solution.pyomo_utils import pyomo_instance


# ------------------------------------------------------------------------ #
# optimize grid operation
def optimize_grid_operation(config, args, overwrite = True):

    # get the arguments
    city = args.city
    num_workers = args.num_workers
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dst = os.path.join(fp_dir, "optimization")
    # check if the optimization already exists
    if os.path.exists(fp_dst) and overwrite == False:
        print("Optimization already exists, if you want to overwrite, "
              "please set the 'overwrite' to True.")
        return
    
    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)
    max_workers = min(max_workers, 8)  # limit to 8 workers to avoid memory issue
    
    # run optimization
    case_settings = init_case_settings(config, args)
    if max_workers == 1:
        for k, v in tqdm(case_settings.items()):
            optimize_single_case(config, args, k, v)
    else:
        with ProcessPoolExecutor(max_workers = max_workers) as ppe:
            f = [ppe.submit(optimize_single_case, config, args, k, v)
                 for k, v in case_settings.items()]
            n = len(case_settings)
            for _ in tqdm(as_completed(f), total = n):
                pass
    
    # check the optimization results
    missing_cases = []
    for k, v in case_settings.items():
        for f in ["baseline", "midpoint", "flexible"]:
            fp = os.path.join(fp_dst, f"Case_{k}", f"result_{f}.npz")
            if not os.path.exists(fp):
                missing_cases.append((k, f))
    if len(missing_cases) > 0:
        raise RuntimeError(f"Missing optimization results for cases: " \
                           f"{missing_cases}")


# ----------------------------------------------------------------------- #
# optimize a single case
def optimize_single_case(config, args, k, v):

    # get augments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "optimization", f"Case_{k}")
    fp_log = os.path.join(fp_dmp, "logfile.txt")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # check if the optimization results already exist
    error = 0
    for i in ["baseline", "midpoint", "flexible"]:
        fp = os.path.join(fp_dmp, f"result_{i}.npz")
        if not os.path.exists(fp):
            error += 1
    if error == 0:
        print(f"Case {k} already exists, skipping optimization.")
        return
    
    # temporarily redirect stdout and stderr to the task-specific log file
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    with open(fp_log, "w") as log_file:
        sys.stdout = log_file
        sys.stderr = log_file
        try:
            print(f"Running case: {k}")
            parameter = {}
            parameter["supply"] = para_supply_side(config, args, v)
            parameter["demand"] = para_demand_side(config, args, v)
            # baseline
            print("Creating UC-baseline model...")
            uc_baseline = create_uc_baseline_model(parameter)
            result = pyomo_instance(config, args, uc_baseline).solve()
            np.savez_compressed(os.path.join(fp_dmp, "result_baseline.npz"),
                                **result)
            # midpoint
            print("Creating UC-midpoint model...")
            uc_midpoint = create_uc_midpoint_model(parameter)
            result = pyomo_instance(config, args, uc_midpoint).solve()
            np.savez_compressed(os.path.join(fp_dmp, "result_midpoint.npz"),
                                **result)
            # flexible
            print("Creating UC-flexible model...")
            uc_flexible = create_uc_flexible_model(parameter)
            result = pyomo_instance(config, args, uc_flexible).solve()
            np.savez_compressed(os.path.join(fp_dmp, "result_flexible.npz"),
                                **result)
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


# ----------------------------------------------------------------------- #
# initialize case settings
def init_case_settings(config, args):

    # timings
    timings = {}
    key = pd.date_range('2025-01-01 00:00', '2025-12-31 23:00', freq = 'h')
    val = []
    for time_stamp in key:
        calendar = time_stamp.isocalendar()
        month, day = time_stamp.month, time_stamp.day_of_year
        week = calendar.week if calendar.year == 2025 else 53
        val.append({"monthly": month, "weekly": week, "daily": day})
    df = pd.DataFrame(val, index = key)
    for x in range(len(np.unique(df[args.interval]))):
        v = df[df[args.interval] == x + 1].index[[0, -1]].tolist()
        timings[f"T{x + 1}"] = [v[0], v[1] + datetime.timedelta(hours = 1)]
    
    # factors
    factors = {}
    for n, factor in enumerate(np.linspace(*eval(args.res_amp))):
        factors[f"F{n + 1}"] = float(factor)

    # case settings
    cs = {}
    for t_key, t_val in timings.items():
        for f_key, f_val in factors.items():
            cs[f"{t_key}{f_key}"] = {"timing": t_val, "factor": f_val}
    return cs


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--num_workers", type = int, default = 0,
                        help = "number of workers")
    parser.add_argument("--solver", type = str, default = "gurobi",
                        help = "solver name")
    parser.add_argument("--interval", type = str, default = "monthly",
                        help = "time interval (monthly, weekly, daily)")
    parser.add_argument("--res_amp", type = str, default = "1,10,10",
                        help = "RES amplification factors")
    parser.add_argument("--mip_gap", type = float, default = 0.01,
                        help = "MIP gap")
    parser.add_argument("--time_limit", type = float, default = 1800,
                        help = "time limit (seconds)")
    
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
    optimize_grid_operation(config, args)