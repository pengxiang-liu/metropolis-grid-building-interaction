# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script collects the raw data for the project.
"""

import os
import sys
import configparser
import argparse
import subprocess

import pandas as pd


# ----------------------------------------------------------------------- #
# collect the raw data
def collect_raw_data(config, args, overwrite = True):

    # get the arguments
    city = args.city
    # set the path
    fp_dst = os.path.join(config.get("path", "data"), city, "collection")
    # check if the collection already exists
    if os.path.exists(fp_dst) and overwrite == False:
        print("Collection already exists, if you want to overwrite, " \
              "please set the 'overwrite' to True.")
        return

    # run the collection pipeline
    collect_boundary(config, args)
    collect_osm(config, args)
    collect_auxiliary(config, args)
    collect_estate(config, args)
    collect_imagery(config, args)
    collect_power(config, args)
    collect_elevation(config, args)
    collect_weather(config, args)


# ----------------------------------------------------------------------- #
# collect boundary data
def collect_boundary(config, args, out = "boundary"):
    print("=" * 80, f"\nCollecting {out} ...")
    # check if the final output already exists
    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_dst = os.path.join(fp_dir, "collection", "boundary")
    if os.path.exists(os.path.join(fp_dst, f"{args.city}.geojson")):
        print("Boundary data already exists.")
        return
    # run the script pipeline
    script_pipeline = {
        "cal_natural_boundary": "qgis",
        "cal_precise_boundary": "qgis",
        "create_fishnet": "qgis",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# collect OSM data
def collect_osm(config, args, out = "osm"):
    print("=" * 80, f"\nCollecting {out} ...")
    # check if the final output already exists
    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_dst = os.path.join(fp_dir, "collection", "osm")
    errors = []
    for f in ["geopackage", "osmium", "wikipedia", "website"]:
        fp = os.path.join(fp_dst, f)
        if not os.path.exists(fp) or len(os.listdir(fp)) == 0:
            errors.append(f)
    if len(errors) == 0:
        print("OSM data already exists.")
        return
    # run the script pipeline
    script_pipeline = {
        "retrieve_geofabrik": "qgis",
        "query_geopackage": "qgis",
        "query_osmium": "qgis",
        "crawl_wikipedia": "qgis",
        "crawl_website": "qgis",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# collect city-specific auxiliary data
def collect_auxiliary(config, args, out = "auxiliary"):
    print("=" * 80, f"\nCollecting {out} ...")
    # check if the final output already exists
    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_dst = os.path.join(fp_dir, "collection", "auxiliary")
    if os.path.exists(fp_dst) and len(os.listdir(fp_dst)) > 0:
        print("Auxiliary data already exists.")
        return
    # run the script pipeline
    script_pipeline = {
        f"proc_{args.city.lower()}": "qgis",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# collect city-specific real estate data
def collect_estate(config, args, out = "estate"):
    print("=" * 80, f"\nCollecting {out} ...")
    # check if the final output already exists
    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_dst = os.path.join(fp_dir, "collection", "estate")
    if os.path.exists(fp_dst) and len(os.listdir(fp_dst)) > 0:
        print("Real estate data already exists.")
        return
    # run the script pipeline
    script_pipeline = {
        "crawl_atlas": "qgis",
        "crawl_anjuke": "venv",
        "crawl_baidu": "venv",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# collect imagery data
def collect_imagery(config, args, out = "imagery"):
    print("=" * 80, f"\nCollecting {out} ...")
    # check if the final output already exists
    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_dmp = os.path.join(fp_dir, "collection", "imagery")
    fp_net = os.path.join(fp_dir, "collection", "boundary", "fishnet")
    fp_csv = os.path.join(fp_net, f"fishnet_{args.spacing}x{args.spacing}.csv")
    df_csv = pd.read_csv(fp_csv)
    errors = []
    for mps in args.map_service:
        if not os.path.exists(os.path.join(fp_dmp, mps)):
            errors.append(mps)
        elif len(os.listdir(os.path.join(fp_dmp, mps))) != len(df_csv):
            errors.append(mps)
    if len(errors) == 0:
        print("Imagery data already exists.")
        return
    # run the script pipeline
    script_pipeline = {
        "get_satellite_imagery": "venv",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# collect power data
def collect_power(config, args, out = "power"):
    print("=" * 80, f"\nCollecting {out} ...")
    # check if the final output already exists
    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_osm = os.path.join(fp_dir, "collection", "power", "quickosm")
    fp_wri = os.path.join(fp_dir, "collection", "power", "wri")
    fp_pkg = os.path.join(fp_wri, "global_power_plant_database.gpkg")
    errors = []
    for i in ["line", "cable", "tower", "substation"]:
        if not os.path.exists(os.path.join(fp_osm, f"{i}.gpkg")):
            errors.append(i)
    if not os.path.exists(fp_pkg):
        errors.append("wri")
    if len(errors) == 0:
        print("Power data already exists.")
        return
    # run the script pipeline
    script_pipeline = {
        "crawl_quickosm": "qgis",
        "crawl_wri": "qgis",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# -----------------------------------------------------------------------
# collect elevation data
def collect_elevation(config, args, out = "elevation"):
    print("=" * 80, f"\nCollecting {out} ...")
    # check if the final output already exists
    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_dmp = os.path.join(fp_dir, "collection", "elevation")
    fp_out = os.path.join(fp_dmp, "terrain.tif")
    if os.path.exists(fp_out):
        print("Elevation data already exists.")
        return
    # run the script pipeline
    script_pipeline = {
        "request_joerd": "qgis",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# collect weather data
def collect_weather(config, args, out = "weather"):
    print("=" * 80, f"\nCollecting {out} ...")
    # check if the final output already exists
    fp_dir = os.path.join(config.get("path", "data"), args.city)
    fp_dmp = os.path.join(fp_dir, "collection", "weather")
    if all(
        os.path.exists(fp) for fp in 
        [os.path.join(fp_dmp, f"{args.city}.epw")] + 
        [os.path.join(fp_dmp, "era5", f"{args.city}_{y}.csv") 
         for y in range(2011, 2026)]
    ):
        print("Weather data already exists.")
        return
    # run the script pipeline
    script_pipeline = {
        "request_one_building": "qgis",
        "request_era5": "venv",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# run script with the specified interpreter and arguments
def run(config, args, script, interp, **kwargs):
    # get the path of the current script
    fp = os.path.dirname(os.path.abspath(__file__))
    # match the interpreter
    assert interp in config.options("exec"), f"'{interp}' not found!"
    interpreter = config.get("exec", interp)
    # construct the command
    cmd =  [interpreter, os.path.join(fp, *script.split('/'))]
    cmd += ['--city', args.city]
    for key, value in kwargs.items():
        if isinstance(value, str):
            cmd += ['--{}'.format(key), value]
        elif isinstance(value, bool):
            cmd += ['--{}'.format(key)] if value else []
        elif isinstance(value, (int, float)):
            cmd += ['--{}'.format(key), str(value)]
        else:
            raise ValueError("Invalid value: {}".format(value))
    # run the command
    subprocess.run(cmd)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    parser.add_argument("--map_services", type = str, nargs = "+", 
                        default = ["ESRI", "Google"],
                        help = "map service provider")
    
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

    # disable the GUI for remote execution
    if "SSH_CONNECTION" in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    # main function
    collect_raw_data(config, args)
