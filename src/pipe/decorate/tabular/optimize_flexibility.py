# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""Export loads for the typical weekday of the hottest summer week."""

import os
import configparser
import argparse
import numpy as np
import pandas as pd

from pvlib.iotools import read_epw


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # get the arguments
    city = args.city
    # set the paths
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city}.epw")
    fp_opt = os.path.join(fp_dir, "optimization", "SCE_L2G1", "flexible_vre05x")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_out = os.path.join(fp_dmp, "optimize_flexibility.csv")
    os.makedirs(fp_dmp, exist_ok = True)

    cities = pd.read_csv(fp_cit, index_col = "city_ascii")
    latitude = float(cities["lat"].at[city])

    # Match local typical-year weather to the optimization calendar.
    weather, _ = read_epw(fp_epw, coerce_year = 2025)
    # EPW uses 99.9 for missing dry-bulb temperature.
    temperature = weather["temp_air"].replace([99.9, np.inf, -np.inf], np.nan)
    day = select_summer_day(temperature, latitude)
    fp_day = os.path.join(fp_opt, f"day_{day.dayofyear - 1:03d}.npz")

    with np.load(fp_day, allow_pickle = True) as result:
        demand = result["para"].item()["timetable_ld"]["typical"]
        df = demand.sum(axis = 1).to_frame("baseline_mw")
        df["flexible_mw"] = result["var"].item()["p_ld"].sum(axis = 0)
    df.to_csv(fp_out, index_label = "time")


# ----------------------------------------------------------------------- #
# select the weekday closest to the mean temperature of the hottest summer week
def select_summer_day(temperature, latitude):

    months = [6, 7, 8] if latitude >= 0 else [12, 1, 2]
    daily = temperature.resample("D").agg(["mean", "count"])
    summer = daily["mean"].where(daily["count"].eq(24))
    summer = summer.loc[summer.index.month.isin(months)]
    if latitude < 0:
        # Join December to January across the typical-year boundary.
        december = summer.loc[summer.index.month == 12]
        summer = pd.concat([december.shift(freq = pd.DateOffset(years = -1)),
                            summer.loc[summer.index.month != 12]])

    weekly = summer.rolling("7D", min_periods = 7).mean().dropna()
    if weekly.empty:
        raise ValueError("No complete seven-day summer temperature window.")
    end = weekly.idxmax()
    week = summer.loc[end - pd.Timedelta(days = 6):end]
    # Determine weekdays on the optimization calendar, including December.
    week = week.rename(index = lambda day: day.replace(year = temperature.index[0].year))
    weekdays = week.loc[week.index.dayofweek < 5]
    return (weekdays - weekly.at[end]).abs().idxmin()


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
