# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script simulates solar power outputs from TMY and ERA5 weather data.
"""

import os
import configparser
import argparse
import datetime
import warnings
import numpy as np
import pandas as pd

from tqdm import tqdm
from pvlib.iotools import read_epw
from pvlib.irradiance import dni
from pvlib.pvsystem import retrieve_sam, PVSystem
from pvlib.location import Location
from pvlib.modelchain import ModelChain
from pvlib.temperature import TEMPERATURE_MODEL_PARAMETERS


# ----------------------------------------------------------------------- #
# simulate the solar panel outputs
def simulate_pv_output(config, args):
    
    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city}.epw")
    fp_era = os.path.join(fp_dir, "collection", "weather", "era5")
    fp_dmp = os.path.join(fp_dir, "preparation", "renewable")
    fp_out = os.path.join(fp_dmp, "output_of_pv.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    columns = ["TMY"] + [str(y) for y in range(2011, 2026)]
    tmy = None
    if os.path.exists(fp_out):
        existing = pd.read_csv(fp_out, index_col = 0)
        if (list(existing.columns) == columns and len(existing) == 8760
                and np.isfinite(existing.to_numpy()).all()):
            print("Simulated solar panel output already exists")
            return
        name = "TMY" if "TMY" in existing.columns else "output (p.u.)"
        tmy = existing[name].copy()
        tmy.index = pd.to_datetime(tmy.index)
    
    # read the meta
    data, meta = read_epw(fp_epw)
    tz = float(meta["TZ"])
    timezone = datetime.timezone(datetime.timedelta(hours = tz))
    if data.index.tz != timezone:  # specify timezone if not timezone-aware
        data.index = data.index.tz_convert(timezone)
    # load the weather data
    weather = data[["ghi", "dhi", "dni", "temp_air", "wind_speed"]]

    # define the location
    longitude = meta["longitude"]
    latitude = meta["latitude"]
    altitude = meta["altitude"]
    tz = meta["TZ"]
    location = Location(latitude, longitude, tz, altitude)

    # retrieve the module and inverter parameters
    modules = retrieve_sam('cecmod')
    module_parameters = modules['Trina_Solar_TSM_300DEG5C_07_II_']
    inverters = retrieve_sam('cecinverter')
    inverter_parameters = inverters['ABB__MICRO_0_25_I_OUTD_US_208__208V_']
    
    # set other parameters
    surface_tilt = 30  # surface tilt angle
    surface_azimuth = 180 if location.latitude > 0 else 0  # surface azimuth angle
    temperature_model_parameters = TEMPERATURE_MODEL_PARAMETERS['sapm']['open_rack_glass_glass']
    albedo = 0.2  # ground reflectance
    
    # define the PV system
    system = PVSystem(
        surface_tilt = surface_tilt, 
        surface_azimuth = surface_azimuth, 
        module_parameters = module_parameters, 
        inverter_parameters = inverter_parameters,
        temperature_model_parameters = temperature_model_parameters, 
        albedo = albedo
    )

    # simulate each weather year, retaining the existing TMY results
    rated_power = inverter_parameters["Paco"]
    power_scaler = pd.DataFrame()
    for name in tqdm(columns, desc = "Simulating PV output"):
        if name == "TMY" and tmy is not None:
            power_output = tmy.copy()
        else:
            if name != "TMY":
                fp_csv = os.path.join(fp_era, f"{city}_{name}.csv")
                weather, location = era5_to_weather(fp_csv, meta)
            mc = ModelChain(
                system, location, aoi_model = "physical",
                spectral_model = "no_loss"
            )
            with warnings.catch_warnings():
                # Zero irradiance can cause harmless 0/0 in MPP optimization.
                warnings.filterwarnings(
                    "ignore",
                    message = r"^invalid value encountered in divide$",
                    category = RuntimeWarning,
                    module = r"^scipy\.optimize\._chandrupatla$"
                )
                mc.run_model(weather)
            power_output = (mc.results.ac / rated_power).clip(lower = 0,
                                                             upper = 1)
            if name != "TMY":
                power_output.index -= pd.Timedelta(minutes = 30)
        # align all years by local month, day and hour, omitting leap day
        power_output = power_output.loc[~((power_output.index.month == 2)
                                         & (power_output.index.day == 29))]
        power_output.index = [t.replace(year = 2025) for t in power_output.index]
        power_scaler[name] = power_output.sort_index()

    # save the results
    if (power_scaler.shape != (8760, 16)
            or not np.isfinite(power_scaler.to_numpy()).all()):
        raise ValueError(f"Incomplete solar panel output: {city}.")
    power_scaler.round(4).to_csv(fp_out + ".part", index_label = "time")
    os.replace(fp_out + ".part", fp_out)


# ----------------------------------------------------------------------- #
# convert local ERA5 data to pvlib weather at the hourly midpoint
def era5_to_weather(fp_csv, meta):

    data = pd.read_csv(fp_csv, index_col = 0)
    data.index = pd.to_datetime(data.index) + pd.Timedelta(minutes = 30)
    location = Location(data["latitude"].iloc[0], data["longitude"].iloc[0],
                        meta["TZ"], meta["altitude"])
    solar_position = location.get_solarposition(data.index)
    weather = pd.DataFrame(index = data.index)
    weather["ghi"] = (data["ssrd"] / 3600).clip(lower = 0)
    direct = (data["fdir"] / 3600).clip(lower = 0, upper = weather["ghi"])
    weather["dhi"] = weather["ghi"] - direct
    weather["dni"] = dni(weather["ghi"], weather["dhi"],
                         solar_position["zenith"]).fillna(0)
    weather.loc[solar_position["zenith"] >= 90, ["ghi", "dhi", "dni"]] = 0
    weather["temp_air"] = data["t2m"] - 273.15
    weather["wind_speed"] = np.hypot(data["u10"], data["v10"])
    return weather, location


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

    simulate_pv_output(config, args)
