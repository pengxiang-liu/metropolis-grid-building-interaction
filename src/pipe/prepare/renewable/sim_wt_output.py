# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script simulates wind power outputs from TMY and ERA5 weather data.
By default, TMY uses ERA5 weather for the source months selected by the EPW.
Use --tmy-source epw to simulate the original EPW station weather instead.
"""

import os
import configparser
import argparse
import datetime
import numpy as np
import pandas as pd

from tqdm import tqdm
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
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city}.epw")
    fp_era = os.path.join(fp_dir, "collection", "weather", "era5")
    fp_dmp = os.path.join(fp_dir, "preparation", "renewable")
    fp_out = os.path.join(fp_dmp, "output_of_wt.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    columns = ["TMY"] + [str(y) for y in range(2011, 2026)]
    tmy_source = getattr(args, "tmy_source", "era5")
    if tmy_source not in ["era5", "epw"]:
        raise ValueError(f"Unknown TMY weather source: {tmy_source}.")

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

    # simulate TMY and all historical years
    rated_power = e126.nominal_power
    power_scaler = pd.DataFrame()
    for name in tqdm(columns, desc = "Simulating WT output"):
        if name == "TMY":
            if tmy_source == "era5":
                weather = era5_tmy_to_weather(fp_epw, fp_era, city)
            else:
                weather = epw_to_weather(fp_epw)
        else:
            fp_csv = os.path.join(fp_era, f"{city}_{name}.csv")
            weather = era5_to_weather(fp_csv)
        mc_e126 = ModelChain(e126, **modelchain_data).run_model(weather)
        power_output = (mc_e126.power_output / rated_power).clip(lower = 0,
                                                                upper = 1)
        # align all years by local month, day and hour, omitting leap day
        power_output = power_output.loc[~((power_output.index.month == 2)
                                         & (power_output.index.day == 29))]
        power_output.index = [t.replace(year = 2025) for t in power_output.index]
        power_scaler[name] = power_output.sort_index()

    # save the results
    if (power_scaler.shape != (8760, 16)
            or not np.isfinite(power_scaler.to_numpy()).all()):
        raise ValueError(f"Incomplete wind turbine output: {city}.")
    power_scaler.round(4).to_csv(fp_out + ".part", index_label = "time")
    os.replace(fp_out + ".part", fp_out)


# ----------------------------------------------------------------------- #
# reconstruct TMY using ERA5 weather for the EPW's selected source months
def era5_tmy_to_weather(fp_epw, fp_era, city, roughness_length = 0.03):

    data, _ = read_epw(fp_epw)
    index = data.index
    index = index[~((index.month == 2) & (index.day == 29))]
    aligned = pd.DatetimeIndex([t.replace(year = 2025) for t in index])
    expected = pd.date_range("2025-01-01", periods = 8760, freq = "h",
                             tz = index.tz)
    if not aligned.sort_values().equals(expected):
        raise ValueError(f"Incomplete EPW typical year: {city}.")

    years, months = {}, []
    for month in range(1, 13):
        selected = index[index.month == month]
        source_years = selected.year.unique()
        if len(source_years) != 1:
            raise ValueError(f"Ambiguous EPW source year: {city}, month {month}.")
        year = int(source_years[0])
        if not 2011 <= year <= 2025:
            raise ValueError(f"EPW source year outside ERA5 coverage: {city}, {year}.")
        if year not in years:
            fp_csv = os.path.join(fp_era, f"{city}_{year}.csv")
            weather = era5_to_weather(fp_csv, roughness_length)
            if weather.index.tz is None or not weather.index.is_unique:
                raise ValueError(f"Invalid ERA5 time index: {city}, {year}.")
            years[year] = weather.tz_convert(index.tz)
        weather = years[year].reindex(selected)
        if not np.isfinite(weather.to_numpy()).all():
            raise ValueError(f"Incomplete ERA5 TMY weather: {city}, {year}-{month:02d}.")
        months.append(weather)

    weather = pd.concat(months)
    weather.index = [t.replace(year = 2025) for t in weather.index]
    return weather.sort_index()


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
# convert local ERA5 data to windpowerlib weather data
def era5_to_weather(fp_csv, roughness_length = 0.03):

    data = pd.read_csv(fp_csv, index_col = 0)
    data.index = pd.to_datetime(data.index)
    weather = pd.DataFrame({
        ("pressure", 0): data["sp"],
        ("temperature", 2): data["t2m"],
        ("wind_speed", 10): np.hypot(data["u10"], data["v10"]),
        ("roughness_length", 0): roughness_length,
        ("temperature", 10): data["t2m"] - 0.0065 * 8,
        ("wind_speed", 100): np.hypot(data["u100"], data["v100"])
    }, index = data.index)
    weather[("wind_speed", 135)] = wind_speed.logarithmic_profile(
        weather[("wind_speed", 100)],
        wind_speed_height = 100,
        hub_height = 135,
        roughness_length = roughness_length
    )
    return weather


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--tmy-source", choices = ["era5", "epw"],
                        default = "era5",
                        help = "TMY weather: ERA5 for EPW source months (default), "
                               "or original EPW station weather")
    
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
