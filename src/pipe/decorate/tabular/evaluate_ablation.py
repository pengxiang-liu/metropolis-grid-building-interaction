# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Export the overall energy-use errors for one city's MUBEX ablations."""

import os
import argparse
import configparser
import pandas as pd


# ----------------------------------------------------------------------- #
# export the ablation results
def main(config, args):

    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_src = os.path.join(fp_dir, "evaluation", "ablation", "summary.csv")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_out = os.path.join(fp_dmp, "evaluate_ablation.csv")
    os.makedirs(fp_dmp, exist_ok = True)

    variants = ["baseline", "switch_fc", "fusion_fc", "library_fc"]
    df = pd.read_csv(fp_src, index_col = "variant", dtype = str,
                     usecols = ["variant", "mae", "rmse"])
    df.loc[variants, ["mae", "rmse"]].to_csv(fp_out)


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
