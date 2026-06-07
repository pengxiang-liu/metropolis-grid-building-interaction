# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script simulates the solar power outputs from the EPW weather data.
"""

import os
import configparser
import argparse
import datetime
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from pvlib.iotools import read_epw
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
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city} (TMY).epw")
    fp_dmp = os.path.join(fp_dir, "preparation", "renewable")
    fp_out = os.path.join(fp_dmp, "output_of_pv.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Simulated solar panel output already exists")
        return
    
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

    # create the ModelChain
    mc = ModelChain(
        system, location, aoi_model = "physical", spectral_model = "no_loss"
    )
    # run the model
    mc.run_model(weather)
    # extract the AC power output
    power_output = mc.results.ac

    # min-max scaling
    scaler = MinMaxScaler()
    power_scaler = pd.DataFrame(
        scaler.fit_transform(power_output.values.reshape(-1, 1)), 
        index = power_output.index
    )

    # modify the dataframe
    power_scaler.columns = ["output (p.u.)"]
    power_scaler = power_scaler.round(4)

    # save the results
    power_scaler.to_csv(fp_out, header = ["output (p.u.)"], index = True)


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