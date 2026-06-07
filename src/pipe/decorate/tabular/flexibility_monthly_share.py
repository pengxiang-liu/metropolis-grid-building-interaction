# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2025, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Description:
    This script is used to extract monthly share of flexibility capacity
    in a typical year.
"""

import os
import calendar
import configparser
import argparse
import numpy as np
import pandas as pd

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# export monthly flexibility resource
def export_flexibility_monthly_share(config, args):

    # get augments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dis = os.path.join(fp_dir, "estimation", "distillation")
    fp_ibt = os.path.join(fp_dis, "aggregated", "GRID_indexed_by_time.csv")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_out = os.path.join(fp_dmp, "flexibility_monthly_share.csv")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)

    # seasonally aggregate the data
    df_ibt = pd.read_csv(fp_ibt, index_col = 0, parse_dates = True)
    month_days = [calendar.monthrange(2025, i)[1] for i in range(1, 13)]
    monthly_data = {}
    for m in range(1, 13):
        days = month_days[m - 1]
        flex = df_ibt[df_ibt.index.month == m].sum() / days
        data = {i: flex[i] for i in flex.index}
        monthly_data[m] = data
    # save the monthly data
    df = pd.DataFrame.from_dict(monthly_data, orient = "index")
    df = df.round(2)  # round the values to 2 decimal places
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
    export_flexibility_monthly_share(config, args)