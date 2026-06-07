# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script simulates the wind power outputs from the EPW weather data.
"""

import os
import configparser
import argparse
import datetime
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from pvlib.iotools import read_epw
from windpowerlib import ModelChain, WindTurbine
from windpowerlib import wind_speed


# ----------------------------------------------------------------------- #
# simulate the wind turbine outputs
def simulate_wt_output(config, args):
    
    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city} (TMY).epw")
    fp_dmp = os.path.join(fp_dir, "preparation", "renewable")
    fp_out = os.path.join(fp_dmp, "output_of_wt.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Simulated wind turbine output already exists")
        return

    # read the weather data
    weather = epw_to_weather(fp_epw)

    # initialize the wind turbine model
    enercon_e126 = {
        'turbine_type': 'E-126/4200',  # turbine type as in oedb turbine library
        'hub_height': 135  # in m
    }
    e126 = WindTurbine(**enercon_e126)

    # own specifications for ModelChain setup
    modelchain_data = {
        'wind_speed_model': 'logarithmic',
        'density_model': 'ideal_gas',
        'temperature_model': 'linear_gradient',
        'power_output_model': 'power_coefficient_curve',
        'density_correction': True,
        'obstacle_height': 0,
        'hellman_exp': None
    }

    # initialize ModelChain with own specifications
    mc_e126 = ModelChain(e126, **modelchain_data).run_model(weather)
    # write power output time series to WindTurbine object
    power_output = mc_e126.power_output  # Watt

    # min-max scaling
    scaler = MinMaxScaler()
    power_scaler = pd.DataFrame(
        scaler.fit_transform(power_output.values.reshape(-1, 1)), 
        index = power_output.index, columns = ["p.u."]
    )

    # modify the dataframe
    power_scaler.columns = ["output (p.u.)"]
    power_scaler = power_scaler.round(4)

    # save the results
    power_scaler.to_csv(fp_out, header = ["output (p.u.)"], index = True)


# ----------------------------------------------------------------------- #
# convert the epw file to windpowerlib weather data
def epw_to_weather(fp_epw, roughness_length = 0.03):
    
    # read the epw file
    data, meta = read_epw(fp_epw)
    tz = float(meta["TZ"])
    timezone = datetime.timezone(datetime.timedelta(hours = tz))
    if data.index.tz != timezone:  # specify timezone if not timezone-aware
        data.index = data.index.tz_convert(timezone)
    
    # create a new dataframe with the two-level column headers
    # first level: variable name, second level: height
    weather = pd.DataFrame({
        ("pressure", 0): [],
        ("temperature", 2): [],
        ("wind_speed", 10): [],
        ("roughness_length", 0): [],
        ("temperature", 10): [],
        ("wind_speed", 135): []
    })

    # update relevant columns
    weather[("pressure", 0)] = data["atmospheric_pressure"]
    weather[("temperature", 2)] = data["temp_air"] + 273.15  # convert to Kelvin
    weather[("wind_speed", 10)] = data["wind_speed"]
    weather[("roughness_length", 0)] = roughness_length
    weather[("temperature", 10)] = weather[("temperature", 2)] - 0.0065 * 8
    weather[("wind_speed", 135)] = wind_speed.logarithmic_profile(
        weather[("wind_speed", 10)], 
        wind_speed_height = 10,
        hub_height = 135, 
        roughness_length = roughness_length
    )

    # set the index to the datetime index of the original dataframe
    weather.index = data.index

    # return
    return weather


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

    simulate_wt_output(config, args)