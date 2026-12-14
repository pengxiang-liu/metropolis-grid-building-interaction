# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads hourly ERA5 weather data for 2011-2025 from the CDS.
The CSV files use local standard time and retain the original units.
Solar radiation is accumulated over the hour starting at each timestamp.
"""

import os
import configparser
import argparse
import json
import csv
import datetime
import cdsapi
import h5py
import pandas as pd

from io import BytesIO
from zipfile import ZipFile, is_zipfile
from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def request_era5(config, args):

    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_csv = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_key = os.path.join(config.get("path", "res"), "private",
                          "portal.json")
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city}.epw")
    fp_dmp = os.path.join(fp_dir, "collection", "weather", "era5")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    years = range(2011, 2026)
    if all(os.path.exists(os.path.join(fp_dmp, f"{city}_{y}.csv"))
           for y in years):
        print("ERA5 weather data already exists.")
        return

    # read the city info
    df_csv = pd.read_csv(fp_csv)
    df_row = df_csv[df_csv["city_ascii"] == city].iloc[0]
    # use the same fixed time zone as the EPW data
    with open(fp_epw, "r", encoding = "utf-8-sig") as f:
        tz = float(next(csv.reader(f))[8])
    timezone = datetime.timezone(datetime.timedelta(hours = tz))
    # check the API configuration and create the client
    cfg = check_cds_api(fp_key)
    client = cdsapi.Client(url = cfg["url"], key = cfg["key"])

    # set the request parameters for the nearest 0.25-degree grid point
    dataset = "reanalysis-era5-single-levels-timeseries"
    request = {
        "variable": [
            "2m_temperature",
            "surface_pressure",
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
            "100m_u_component_of_wind",
            "100m_v_component_of_wind",
            "surface_solar_radiation_downwards",
            "total_sky_direct_solar_radiation_at_surface"
        ],
        "location": {
            "longitude": float(df_row["lon"]),
            "latitude": float(df_row["lat"])
        },
        "data_format": "netcdf"
    }

    # include the UTC dates needed at the local-year boundaries
    periods = [(str(y), f"{y}-01-01", f"{y}-12-31") for y in years]
    start = pd.Timestamp("2011-01-01", tz = timezone).tz_convert("UTC")
    end = pd.Timestamp("2026-01-01", tz = timezone).tz_convert("UTC")
    if start < pd.Timestamp("2011-01-01", tz = "UTC"):
        date = start.strftime("%Y-%m-%d")
        periods.append((date, date, date))
    if end >= pd.Timestamp("2026-01-01", tz = "UTC"):
        date = end.strftime("%Y-%m-%d")
        periods.append((date, date, date))

    # retain the original UTC files and download only missing periods
    files = []
    for name, start, end in tqdm(periods, desc = "Downloading ERA5"):
        fp_out = os.path.join(fp_dmp, f"{city}_{name}.nc")
        files.append(fp_out)
        if os.path.exists(fp_out):
            continue
        request["date"] = [start, end]
        client.retrieve(dataset, request, fp_out + ".part")
        os.replace(fp_out + ".part", fp_out)

    # align radiation to the hour start and convert to local standard time
    data = pd.concat([read_era5_data(fp) for fp in files]).sort_index()
    data.index = data.index.tz_convert(timezone)
    data[["ssrd", "fdir"]] = data[["ssrd", "fdir"]].shift(-1)
    for year in tqdm(years, desc = "Preparing ERA5"):
        fp_out = os.path.join(fp_dmp, f"{city}_{year}.csv")
        if os.path.exists(fp_out):
            continue
        start = pd.Timestamp(f"{year}-01-01", tz = timezone)
        end = pd.Timestamp(f"{year + 1}-01-01", tz = timezone)
        weather = data.loc[(data.index >= start) & (data.index < end)]
        index = pd.date_range(start, end, freq = "h", inclusive = "left")
        if not weather.index.equals(index) or weather.isna().any().any():
            raise ValueError(f"Incomplete ERA5 weather data: {city}, {year}.")
        weather.to_csv(fp_out + ".part", index_label = "time")
        os.replace(fp_out + ".part", fp_out)


# ----------------------------------------------------------------------- #
# read a CDS NetCDF file, either directly or inside a ZIP archive
def read_era5_data(fp_nc):

    source = fp_nc
    if is_zipfile(fp_nc):
        with ZipFile(fp_nc, "r") as zf:
            name = next(n for n in zf.namelist() if n.endswith(".nc"))
            source = BytesIO(zf.read(name))
    with h5py.File(source, "r") as f:
        index = pd.to_datetime(f["valid_time"][:], unit = "s", utc = True)
        variables = ["t2m", "sp", "u10", "v10", "u100", "v100",
                     "ssrd", "fdir"]
        data = pd.DataFrame({v: f[v][:] for v in variables}, index = index)
        for v in ["latitude", "longitude"]:
            data[v] = float(f[v][()])
    return data


# ----------------------------------------------------------------------- #
# check the CDS API key and create the configuration file if missing
def check_cds_api(fp_key):

    with open(fp_key, "r", encoding = "utf-8") as f:
        cfg = json.load(f)["cdsapi"]
    if not cfg["key"] or not cfg["key"].strip():
        raise ValueError("CDS API key is empty.")

    fp_cfg = os.path.expanduser("~/.cdsapirc")
    if not os.path.exists(fp_cfg):
        with open(fp_cfg, "w", encoding = "utf-8") as f:
            f.write(f"url: {cfg['url']}\nkey: {cfg['key']}\n")
    return cfg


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

    request_era5(config, args)
