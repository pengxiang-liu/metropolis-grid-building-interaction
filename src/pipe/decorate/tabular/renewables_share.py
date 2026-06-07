# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script is used to calculate the penetration and utilization ratios
of renewable energy.
"""

import os
import re
import configparser
import argparse
import numpy as np
import pandas as pd

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# export renewables share
def export_renewables_share(config, args):
    # get augments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_opt = os.path.join(fp_dir, "optimization")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # find all the cases
    pattern = re.compile(r"Case_T(\d+)F(\d+)")
    cases = [pattern.match(n) for n in  os.listdir(fp_opt)]
    cases = [c.groups() for c in cases if c is not None]
    if len(cases) == 0:
        raise ValueError("No case found in the optimization folder.")
    n_timing = max([int(c[0]) for c in cases])
    n_factor = max([int(c[1]) for c in cases])
    assert n_timing * n_factor == len(cases), "Some cases are missing."
    
    # initialize the data
    mode = ["baseline", "midpoint", "flexible"]
    term = ["penetration", "utilization"]
    data = {i: np.zeros((n_factor, len(mode))) for i in term}
    
    # extract the results
    temp = {(m, t, f): {} for m in mode
            for t in range(n_timing) for f in range(n_factor)}
    for (m, t, f) in tqdm(temp.keys()):
        fd = f"Case_T{t + 1}F{f + 1}"
        fp = os.path.join(fp_opt, fd, f"result_{m}.npz")
        with np.load(fp, allow_pickle = True) as z:
            para, var = z["para"].item(), z["var"].item()
            temp[(m, t, f)] = get_optimized_results(para, var)
    
    # refactor the results
    for m in mode:
        for f in range(n_factor):
            out = [temp[(m, t, f)]["out"] for t in range(n_timing)]
            dmd = [temp[(m, t, f)]["dmd"] for t in range(n_timing)]
            cap = [temp[(m, t, f)]["cap"] for t in range(n_timing)]
            penetration = np.round(np.sum(out) / np.sum(dmd), 4)
            utilization = np.round(np.sum(out) / np.sum(cap), 4)
            data["penetration"][f, mode.index(m)] = penetration
            data["utilization"][f, mode.index(m)] = utilization

    # convert to dataframe and save
    for i in term:
        ind = [f"F{f + 1}" for f in range(n_factor)]
        df = pd.DataFrame(data[i], index = ind, columns = mode)
        fp = os.path.join(fp_dmp, f"renewables_{i}.csv")
        df.to_csv(fp)


# ----------------------------------------------------------------------- #
# get the optimized results
def get_optimized_results(para, var):
    out = var["p_wt"].sum() + var["p_pv"].sum()
    dmd = var["p_ld"].sum()
    cap = 0
    for h in range(para["n_hour"]):
        for n in range(para["n_wt"]):
            df_1 = para["wt"].iloc[n]
            df_2 = para["timetable_wt"].iloc[h]
            cap += df_1["capacity (MW)"] * df_2["output (p.u.)"]
        for n in range(para["n_pv"]):
            df_1 = para["pv"].iloc[n]
            df_2 = para["timetable_pv"].iloc[h]
            cap += df_1["capacity (MW)"] * df_2["output (p.u.)"]
    return {"out": out, "dmd": dmd, "cap": cap}


# ----------------------------------------------------------------------- #
# calculate the rates
def calc_rates(para, var):
    out = var["p_wt"].sum() + var["p_pv"].sum()
    dmd = var["p_ld"].sum()
    cap = 0
    for h in range(para["n_hour"]):
        for n in range(para["n_wt"]):
            df_1 = para["wt"].iloc[n]
            df_2 = para["timetable_wt"].iloc[h]
            cap += df_1["capacity (MW)"] * df_2["output (p.u.)"]
        for n in range(para["n_pv"]):
            df_1 = para["pv"].iloc[n]
            df_2 = para["timetable_pv"].iloc[h]
            cap += df_1["capacity (MW)"] * df_2["output (p.u.)"]
    penetration_rate = np.round(out / dmd, 4)
    utilization_rate = np.round(out / cap, 4)
    return [penetration_rate, utilization_rate]


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    # load the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the option
    args = parse_option(config)

    # main function
    export_renewables_share(config, args)