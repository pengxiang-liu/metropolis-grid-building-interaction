# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script outputs the evaluation results of comfort parameters.
"""

import os
import sys
import configparser
import argparse
import pandas as pd


# ----------------------------------------------------------------------- #
# export the evaluation results of comfort parameters
def main(config, args):

    # get the arguments
    city = args.city
    prototype = args.prototype
    # set the paths
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_src = os.path.join(fp_dir, "evaluation", "comfort")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_out = os.path.join(fp_dmp, "evaluate_comfort.csv")
    fp_bas = os.path.join(fp_src, "baseline.csv")
    fp_sen = os.path.join(fp_src, "sensitivity.csv")
    os.makedirs(fp_dmp, exist_ok = True)

    # read the fields used by the sensitivity figure
    columns = [
        "use_type", "scenario", "parameter", "level", "parameter_change_pct",
        "heating_on", "cooling_on", "heating_efficiency", "cooling_efficiency",
        "EUF", "heating_EUF", "cooling_EUF",
    ]
    fields = ["city", "prototype"] + columns
    baseline = pd.read_csv(fp_bas, usecols = fields)
    sensitivity = pd.read_csv(fp_sen, usecols = fields)
    df = pd.concat([baseline, sensitivity], ignore_index = True)
    if not df.city.eq(city).all() or not df.prototype.eq(prototype).all():
        raise ValueError(f"{city}: expected comfort results for {prototype}.")

    # group each baseline with its sensitivities and convert EUF to percent
    groups = df.groupby(["use_type", "scenario"], sort = False).ngroup()
    df = df.loc[groups.sort_values(kind = "stable").index, columns]
    df["EUF_pct"] = df.pop("EUF") * 100
    for name in ["heating", "cooling"]:
        df[name + "_EUF_pp"] = df.pop(name + "_EUF") * 100

    # export the plotting table
    df.to_csv(fp_out, index = False)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city identifier or all cities")
    parser.add_argument("--prototype", type = str, default = "PT2",
                        help = "prototype name")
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
