# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script validates the HKUST campus meter data.
"""

import os
import configparser
import argparse
import tempfile
import pandas as pd
import numpy as np

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# evaluate the results
def evaluate_building_hourly(config, args):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "evaluation", "accuracy")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # select the city for evaluation
    if city in ["Hong_Kong"]:
        func = eval(f"evaluate_{city.lower()}")
        func(config, args)
    else:
        print(f"{city} is not supported for evaluation yet.")


# ----------------------------------------------------------------------- #
# evaluate the results in Hong Kong
def evaluate_hong_kong(config, args):

    # get the arguments
    city = args.city
    cn = next(tempfile._get_candidate_names())
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", cn)
    fp_mtr = os.path.join(config.get("path", ".tmp"), "download", 
                          "dataset", "HKUST_Meter_Brick")
    fp_src = os.path.join(fp_mtr, "All data", "Raw dataset", "Outputs", 
                          "Building_Consumption_Data.xlsx")
    fp_csv = os.path.join(fp_mtr, "Total_demand_hourly.csv")
    fp_dmp = os.path.join(fp_dir, "evaluation", "accuracy")
    fp_out = os.path.join(fp_dmp, "comparison_result.csv")
    for f in [fp_tmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print(f"{fp_out} already exists. Skip the evaluation.")
        return

    # read the source data
    df_src = pd.read_excel(fp_src)
    df_src["time"] = pd.to_datetime(df_src["time"])
    index_real = []
    for i in range(len(df_src)):
        item = df_src["time"].iloc[i]
        if item.year == 2023:
            index_real.append(i)
        if str(item) == "2024-01-01 00:00:00":
            index_real.append(i)
    temp = df_src['Building_Consumption_data']
    load_real = []
    for i in index_real[1:]:  # Skip the first element
        load_real.append(temp.iloc[i] - temp.iloc[i - 1])
    load_real = np.array(load_real)

    # read the calculated data
    df_cal = pd.read_csv(fp_csv)
    df_cal["DATE"] = pd.to_datetime(df_cal["DATE"])
    load_calc = df_cal["GRID_kWh"].values

    # save the comparison result
    df = pd.DataFrame({
        "time": pd.date_range(
            start = "2023-01-01 00:00:00", end = "2023-12-31 23:00:00", 
            freq = "h"
        ), 
        "real (kWh)": load_real, 
        "calc (kWh)": load_calc
    })
    df.to_csv(fp_out, index = False)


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
    evaluate_building_hourly(config, args)