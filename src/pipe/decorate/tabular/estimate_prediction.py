# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the predicted and actual values for the urban energy 
system for calculating the prediction error.
"""

import os
import configparser
import argparse
import json
import pandas as pd

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# export prediction error
def main(config, args):
    
    # get arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dec = os.path.join(fp_dir, "decoration")
    fp_est = os.path.join(fp_dir, "estimation")
    fp_agg = os.path.join(fp_est, "aggregation", "building")
    fp_exp = os.path.join(fp_est, "expertise")
    fp_ref = os.path.join(fp_exp, "demand")
    fp_val = os.path.join(fp_exp, "dataset", "valid.json")
    fp_dmp = os.path.join(fp_dec, "tabular")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # Keep all comparisons in validation-set order.
    with open(fp_val, "r") as f:
        uids = pd.Index(list(json.load(f)), name = "uid")

    modes = ("typical", "efficient", "excessive")
    columns = [f"{mode} (MWh)" for mode in modes]
    annual = {}
    for energy in ("GRID", "FUEL"):
        fp = os.path.join(fp_agg, f"load_annual_{energy}.csv")
        annual[energy] = pd.read_csv(fp, index_col = "uid").loc[uids, columns]
    predicted = annual["GRID"] + annual["FUEL"]

    # Sum both simulated energy sources over the year and convert kWh to MWh.
    actual = {mode: [] for mode in modes}
    for uid in tqdm(uids):
        for mode in modes:
            fp = os.path.join(fp_ref, uid, f"{mode}_actual.csv")
            hourly = pd.read_csv(fp, usecols = ["GRID", "FUEL"])
            actual[mode].append(hourly.to_numpy().sum() / 1e3)

    totals = {
        mode: pd.DataFrame({"pred": predicted[column], "real": actual[mode]},
                           index = uids)
        for mode, column in zip(modes, columns)
    }
    flex = (totals["excessive"] - totals["efficient"]) / 2
    for metric, frame in (("load", totals["typical"]), ("flex", flex)):
        fp_out = os.path.join(fp_dmp, f"estimate_predicted_{metric}.csv")
        frame.to_csv(fp_out, float_format = "%.4f")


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

    # read the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the command line arguments
    args = parse_option(config)

    # main function
    main(config, args)
