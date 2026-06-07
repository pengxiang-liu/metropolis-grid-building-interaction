# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script is used to export the predicted and actual values for the
urban energy system for calculating the prediction error.
"""

import os
import configparser
import argparse
import json
import numpy as np
import pandas as pd

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# export prediction error
def export_prediction_error(config, args):
    
    # get arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dec = os.path.join(fp_dir, "decoration")
    fp_est = os.path.join(fp_dir, "estimation")
    fp_adj = os.path.join(fp_est, "calibration", "demand")
    fp_exp = os.path.join(fp_est, "prediction", "expertise")
    fp_ref = os.path.join(fp_exp, "demand")
    fp_val = os.path.join(fp_exp, "dataset", "valid.json")
    fp_dmp = os.path.join(fp_dec, "tabular")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # load the validation dataset
    with open(fp_val, "r") as f:
        valid_dataset = json.load(f)
    
    # calculate the prediction error
    error_grid, error_fuel = [], []
    for uid in tqdm(valid_dataset.keys()):
        ld_pred = np.load(os.path.join(fp_adj, f"{uid}.npz"))
        ld_real = pd.read_csv(os.path.join(fp_ref, uid, "baseline_actual.csv"))
        ld_pred_grid = np.sum(ld_pred["baseline"][:8760])
        ld_real_grid = np.sum(ld_real["GRID"].values / 1e3)  # kWh to MWh
        ld_pred_fuel = np.sum(ld_pred["baseline"][8760:])
        ld_real_fuel = np.sum(ld_real["FUEL"].values / 1e3)  # kWh to MWh
        # export the results
        error_grid.append({"uid": uid, "pred": ld_pred_grid, "real": ld_real_grid})
        error_fuel.append({"uid": uid, "pred": ld_pred_fuel, "real": ld_real_fuel})
    
    # save the results
    df_grid = pd.DataFrame(error_grid)
    df_fuel = pd.DataFrame(error_fuel)
    df_grid = df_grid.round(4)
    df_fuel = df_fuel.round(4)
    df_grid.to_csv(os.path.join(fp_dmp, "prediction_error_grid.csv"), 
                   index = True)
    df_fuel.to_csv(os.path.join(fp_dmp, "prediction_error_fuel.csv"), 
                   index = True)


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
    export_prediction_error(config, args)