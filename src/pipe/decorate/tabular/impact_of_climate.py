# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script is used to export climate contribution factors for the 
flexibility of urban-scale GIBs.
"""

import os
import configparser
import argparse
import pandas as pd
import numpy as np

from tqdm import tqdm
from pvlib.iotools import read_epw


# ----------------------------------------------------------------------- #
# export climate contributor
def export_impact_of_climate(config, args):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city} (TMY).epw")
    fp_ref = os.path.join(fp_dir, "estimation", "distillation")
    fp_ibt = os.path.join(fp_ref, "aggregated", "GRID_indexed_by_time.csv")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_out = os.path.join(fp_dmp, "impact_of_climate.csv")
    # create the directory if not exists
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    # load the refactored time series
    df_ibt = pd.read_csv(fp_ibt, index_col = 0, dtype = str)
    # calculate the flexibility
    flex_cols = ["flexibility (GWh)"]
    flex = np.zeros((365, 1))
    for d in tqdm(range(365)):
        val = []
        for h in range(24):
            ub = df_ibt[ "wasteful (MWh)"].values[24 * d + h]
            lb = df_ibt["efficient (MWh)"].values[24 * d + h]
            val.append(float(ub) - float(lb))
        flex[d, 0] = np.round(np.mean(val) / 1000, 2)
    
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
    info = np.zeros((365, len(info_cols)))
    for d in tqdm(range(365)):
        for i, c in enumerate(info_cols):
            val = []
            for h in range(24):
                val.append(weather[c].values[24 * d + h])
            info[d, i] = np.round(np.mean(val), 2)

    # stack the data
    data = np.column_stack((flex, info))
    # save the data
    df = pd.DataFrame(data, columns = flex_cols + info_cols)
    df.to_csv(fp_out)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Paris",
                        help = "city name")
    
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
    export_impact_of_climate(config, args)