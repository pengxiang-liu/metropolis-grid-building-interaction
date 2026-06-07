# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script categorizes buildings based on their attributes.
"""

import os
import configparser
import argparse
import json
import pandas as pd

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def categorize_building(config, args):

    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
    fp_prj = os.path.join(fp_pre, "projection")
    fp_dmp = os.path.join(fp_pre, "category")
    fp_out = os.path.join(fp_dmp, "categorized_building.json")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Building has already been categorized.")
        return
    
    # load the building data
    df_bld = pd.read_csv(fp_bld, dtype = str)

    # mapping rule
    rule = {}
    for task in ["use_type", "construction_year", "height"]:
        rule[task] = {}
        fp = os.path.join(fp_prj, f"{task}.csv")
        df = pd.read_csv(fp, dtype = str)
        for i in range(len(df)):
            v_original = df.iloc[i]["original"]
            v_standard = df.iloc[i]["standard"]
            rule[task][v_original] = v_standard
    
    # categorize the building
    data = {}
    for i in tqdm(range(len(df_bld))):
        df, info = df_bld.iloc[i], {}
        for task in ["use_type", "construction_year", "height"]:
            if not pd.isnull(df[task]):
                info[task] = {"original": df[task], 
                              "standard": rule[task][df[task]]}
            else:
                info[task] = {"original": "unknown", 
                              "standard": "unknown"}
        data[df["uid"]] = info

    # save the data
    with open(fp_out, "w") as f:
        json.dump(data, f, indent = 4)
    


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
    categorize_building(config, args)