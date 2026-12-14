# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports climate factors and daily GIB flexibility for
residential and non-residential buildings in each city.
"""

import os
import configparser
import argparse
import pandas as pd

from glob import glob
from pvlib.iotools import read_epw


# ----------------------------------------------------------------------- #
# estimate climate factors
def main(config, args):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city}.epw")
    fp_agg = os.path.join(fp_dir, "estimation", "aggregation", "timeline")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_out = os.path.join(fp_dmp, "estimate_climate_factors.csv")

    # group timeline files by building use
    fp_collection = sorted(glob(os.path.join(fp_agg, "*.csv")))
    if not fp_collection:
        raise FileNotFoundError(f"No timeline CSV files found in {fp_agg}.")
    res = "flexibility (res)"
    com = "flexibility (com)"
    groups = {res: [], com: []}
    for fp in fp_collection:
        use_type = os.path.basename(fp).rsplit("_", 1)[0]
        column = res if use_type == "residential" else com
        groups[column].append(fp)

    # calculate hourly flexibility from the total grid loads in each group
    hourly_flex = {}
    for column, files in groups.items():
        if not files:
            continue
        loads = sum(pd.read_csv(fp, index_col = 0, parse_dates = True)
                    for fp in files)
        hourly_flex[column] = 0.5 * (loads["GRID_excessive (MWh)"] -
                                     loads["GRID_efficient (MWh)"]) / 1e3
    flex = pd.DataFrame(hourly_flex).reindex(
        columns = list(groups), fill_value = 0.0
    )

    # read the epw file
    weather, _ = read_epw(fp_epw)
    info_cols = [
        "temp_air",  # dry bulb temperature (°C)
        "relative_humidity",  # relative humidity (%)
        "atmospheric_pressure",  # atmospheric pressure (Pa)
        "ghi_infrared",  # global horizontal infrared (W/m^2)
        "etr",  # extraterrestrial horizontal radiation (W/m^2)
        "etrn",  # extraterrestrial normal radiation (W/m^2)
        "dni",  # direct normal irradiance (W/m^2)
        "dhi",  # diffuse horizontal irradiance (W/m^2)
        "zenith_luminance",  # zenith luminance (Cd/m^2)
        "wind_direction",  # wind direction (degrees)
        "wind_speed",  # wind speed (m/s)
        "opaque_sky_cover",  # opaque sky cover (tenths)
        "visibility",  # visibility (km)
        "ceiling_height",  # ceiling height (m)
        "liquid_precipitation_depth",  # liquid precipitation depth (mm)
    ]
    # align typical-year weather by month, day and hour
    weather.index = weather.index.strftime("%m-%d %H")
    info = weather.loc[flex.index.strftime("%m-%d %H"), info_cols].copy()
    info.index = flex.index
    df = flex.join(info)

    # daily mean of hourly flexibility (GWh) and weather factors
    df = df.resample("D").mean().round(2).reset_index(drop = True)
    os.makedirs(fp_dmp, exist_ok = True)
    df.to_csv(fp_out)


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
