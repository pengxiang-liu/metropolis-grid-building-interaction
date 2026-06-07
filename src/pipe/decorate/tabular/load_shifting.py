# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2025, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script is used to conduct statistical analysis for time series 
of flexibility during seasonal typical days.
"""

import os
import calendar
import configparser
import argparse
import pvlib
import numpy as np
import pandas as pd

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# export time series flexibility resource
def export_typical_load_curve(config, args):

    # get arguments
    city = args.city
    days = args.days
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city} (TMY).epw")
    fp_ref = os.path.join(fp_dir, "estimation", "distillation")
    fp_ibt = os.path.join(fp_ref, "aggregated", "GRID_indexed_by_time.csv")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_out = os.path.join(fp_dmp, "typical_load_curve.csv")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # read the epw file
    weather, _ = pvlib.iotools.read_epw(fp_epw)

    # extract the typical days
    df_ibt = pd.read_csv(fp_ibt, index_col = 0, parse_dates = True)
    time_series_data = {}
    for day in days:
        dt_day = pd.to_datetime(day, format = "%d/%m/%Y")
        flex = df_ibt[df_ibt.index.date == dt_day.date()].copy()
        flex.index = flex.index.strftime("%H:%M")
        cond_1 = weather.index.month == dt_day.month
        cond_2 = weather.index.day == dt_day.day
        temp = weather[cond_1 & cond_2]["temp_air"].values
        for i in range(len(flex)):
            time = flex.index[i]
            data = {j: flex.iloc[i][j] for j in flex.columns} | \
                   {"temperature (°C)": temp[i]}
            time_series_data[f"{day} {time}"] = data
    # save the time series data
    df = pd.DataFrame.from_dict(time_series_data, orient = "index")
    df = df.round(2)  # round the values to 2 decimal places
    df.to_csv(fp_out, index = True, encoding = "utf-8-sig")


# ----------------------------------------------------------------------- #
# export peak hour flexibility resource
def export_peak_hour_flexibility(config, args):

    # get arguments
    city = args.city
    days = args.days
    topk = args.topk
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city} (TMY).epw")
    fp_ref = os.path.join(fp_dir, "estimation", "distillation")
    fp_ibt = os.path.join(fp_ref, "aggregated", "GRID_indexed_by_time.csv")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_out = os.path.join(fp_dmp, "peak_hour_flexibility.csv")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # extract the typical days
    df_ibt = pd.read_csv(fp_ibt, index_col = 0, parse_dates = True)
    time_series_data = {}
    for day in days:
        dt_day = pd.to_datetime(day, format = "%d/%m/%Y")
        flex = df_ibt[df_ibt.index.date == dt_day.date()].copy()
        flex.index = flex.index.strftime("%H:%M")
        idx = np.argpartition(flex["baseline (MWh)"], -topk)[-topk:]
        peak = flex.iloc[np.sort(idx)]
        # save the peak hour flexibility data
        for i in range(len(peak)):
            w = peak.iloc[i]["wasteful (MWh)"]
            e = peak.iloc[i]["efficient (MWh)"]
            b = peak.iloc[i]["baseline (MWh)"]
            time = peak.index[i]
            data = {j: peak.iloc[i][j] for j in peak.columns} | \
                   {"rate": (w - e) / b / 2}
            time_series_data[f"{day} {time}"] = data
    # save the time series data
    df = pd.DataFrame.from_dict(time_series_data, orient = "index")
    df = df.round(4)  # round the values to 4 decimal places
    df.to_csv(fp_out, index = True, encoding = "utf-8-sig")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--topk", type = int, default = 6,
                        help = "top-k peak hours")
    parser.add_argument("--days", type = str, nargs = "+",
                        default = ["15/01/2025","15/04/2025","15/07/2025","15/10/2025"],
                        help = "typical days")
    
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
    export_typical_load_curve(config, args)
    export_peak_hour_flexibility(config, args)