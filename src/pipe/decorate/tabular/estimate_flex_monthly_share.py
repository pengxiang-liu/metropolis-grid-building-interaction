# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the monthly share of flexibility in one year.
"""

import os
import configparser
import argparse
import numpy as np
import pandas as pd

from glob import glob


# ----------------------------------------------------------------------- #
# estimate monthly share of flexibility resources
def main(config, args):

    # get arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_agg = os.path.join(fp_dir, "estimation", "aggregation", "timeline")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_out = os.path.join(fp_dmp, "estimate_flex_monthly_share.csv")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)

    # sum hourly loads across building categories
    df_ibt = sum(pd.read_csv(fp, index_col = 0, parse_dates = True)
                 for fp in sorted(glob(os.path.join(fp_agg, "*.csv"))))
    flex = 0.5 * (df_ibt["GRID_excessive (MWh)"] -
                  df_ibt["GRID_efficient (MWh)"])

    # export monthly electricity flexibility and its share of the annual total
    monthly = flex.groupby(flex.index.month).sum()
    df = monthly.to_frame("flexibility (MWh)")
    df.index.name = "month"
    total = monthly.sum()
    df["share"] = monthly / total if total != 0 else np.nan
    df = df.round({"flexibility (MWh)": 2, "share": 6})
    df.to_csv(fp_out, index = True, encoding = "utf-8-sig")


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
