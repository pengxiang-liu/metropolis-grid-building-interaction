# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script categorizes labels based on their attributes.
"""

import os
import configparser
import argparse
import json
import pandas as pd

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def categorize_label(config, args):

    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_prj = os.path.join(fp_pre, "projection")
    fp_dmp = os.path.join(fp_pre, "category")
    fp_cat = os.path.join(fp_dmp, "categorized_building.json")
    fp_out = os.path.join(fp_dmp, "categorized_label.json")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Label has already been categorized.")
        return
    
    # load the profiles
    profiles = {}
    for task in ["use_type", "construction_year", "height"]:
        fp = os.path.join(fp_std, f"{task}.csv")
        df = pd.read_csv(fp, dtype = str)
        labels = sorted(list(set(df[city].tolist())))
        if "unknown" in labels:
            labels.remove("unknown")
        profiles[task] = labels

    # load the categorized building data
    with open(fp_cat, "r") as f:
        categorized_building = json.load(f)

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
    
    # categorize the label
    data = {}
    for task in ["use_type", "construction_year", "height"]:
        info = {i: [] for i in profiles[task]}
        for uid, val in tqdm(categorized_building.items()):
            key = val[task]["standard"]
            if key != "unknown":
                info[key].append(uid)
        data[task] = info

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
    categorize_label(config, args)