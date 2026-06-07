# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script is used to calculate the carbon emission for the urban 
energy system.
"""

import os
import re
import configparser
import argparse
import numpy as np
import pandas as pd

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# export carbon emission
def export_carbon_emission(config, args):
    # get augments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_par = os.path.join(fp_dir, "preparation", "parameter")
    fp_thg = os.path.join(fp_par, "generator.csv")
    fp_utg = os.path.join(fp_par, "grid.csv")
    fp_opt = os.path.join(fp_dir, "optimization")
    fp_dec = os.path.join(fp_dir, "decoration")
    fp_dmp = os.path.join(fp_dec, "tabular")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # load the thermal emission factor
    df_thg = pd.read_csv(fp_thg)
    df_utg = pd.read_csv(fp_utg)
    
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
    fuel = ["grid", "coal", "gas", "waste", "oil", "hydro", 
            "nuclear", "biomass"]
    mode = ["baseline", "midpoint", "flexible"]
    data = {m: np.zeros((n_factor, len(fuel))) for m in mode}
    
    # extract the optimization solution
    pair = [(t, f) for t in range(n_timing) for f in range(n_factor)]
    for k in data.keys():
        for t, f in tqdm(pair):
            fd = f"Case_T{t + 1}F{f + 1}"
            fp = os.path.join(fp_opt, fd, f"result_{k}.npz")
            with np.load(fp, allow_pickle = True) as z:
                para, var = z["para"].item(), z["var"].item()
                for i in range(len(var["p_tg"])):
                    pw = var["p_tg"][i, :]
                    # ft = para["tg"].iloc[i]["fuel"]
                    # ci = para["tg"].iloc[i]["carbon_intensity (tCO2/MWh)"]
                    ft = df_thg.iloc[i]["fuel"]
                    ci = df_thg.iloc[i]["carbon_intensity (tCO2/MWh)"]
                    data[k][f, fuel.index(ft)] += np.sum(pw) * ci
                for i in range(len(var["p_ug"])):
                    pw = var["p_ug"][i, :]
                    # ft = para["ug"].iloc[i]["fuel"]
                    # ci = para["ug"].iloc[i]["carbon_intensity (tCO2/MWh)"]
                    ft = df_utg.iloc[i]["fuel"]
                    ci = df_utg.iloc[i]["carbon_intensity (tCO2/MWh)"]
                    data[k][f, fuel.index(ft)] += np.sum(pw) * ci
    
    # convert to dataframe and save
    for k in data.keys():
        ind = [f"F{f + 1}" for f in range(n_factor)]
        df = pd.DataFrame(data[k], index = ind, columns = fuel)
        df = df.round(4)
        fp = os.path.join(fp_dmp, f"carbon_emission_{k}.csv")
        df.to_csv(fp)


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
    export_carbon_emission(config, args)