# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script prepares and executes the City Energy Analyst (CEA) pipeline.
"""

import os
import sys
import configparser
import argparse
import shutil


# ----------------------------------------------------------------------- #
# run cea pipeline
def run_cea_pipeline(config, args):

    # import local module: ceaforge
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    import ceaforge as cf

    # get the arguments
    city, mode, uid = args.city, args.mode, args.uid
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city}.epw")
    fp_scn = os.path.join(fp_dir, "simulation", mode)
    fp_uid = os.path.join(fp_scn, uid)
    fp_yml = os.path.join(fp_uid, "workflow.yml")
    fp_tec = os.path.join(fp_dir, "preparation", "architecture", mode)
    fp_shp = os.path.join(fp_uid, "inputs", "building-geometry")
    fp_net = os.path.join(fp_uid, "inputs", "networks")
    fp_ter = os.path.join(fp_uid, "inputs", "topography")

    # prepare CEA inputs and workflow
    cea = cf.CEA4Wrapper(
        workspace = fp_uid,
        zone = os.path.join(fp_shp, "zone.shp"),
        surroundings = os.path.join(fp_shp, "surroundings.shp"),
        streets = os.path.join(fp_net, "streets.shp"),
        weather = fp_epw,
        terrain = os.path.join(fp_ter, "terrain.tif"),
        database = fp_tec,
        executable = config.get("exec", "cea4"),
    )
    if mode == "typical":
        cea.prepare_inputs()
    else:
        # only temperature and humidity settings differ from typical
        fp_use = os.path.join("ARCHETYPES", "USE", "USE_TYPES.csv")
        shutil.copyfile(os.path.join(fp_tec, fp_use),
                        os.path.join(fp_uid, "inputs", "database", fp_use))
    pipeline = cea.build_workflow(what_if_name = mode)
    if mode != "typical":
        pipeline = [x for x in pipeline if x.get("script") != "radiation"]
        for step in pipeline:
            if step.get("script") == "archetypes-mapper":
                step["parameters"]["input-databases"] = ["comfort"]
    cf.set_workflow(pipeline, fp_yml)

    # isolate the CEA configuration for each scenario
    env = os.environ.copy()
    env["USERPROFILE" if os.name == "nt" else "HOME"] = os.path.abspath(fp_uid)
    cf.run_workflow(config.get("exec", "cea4"), fp_yml, env = env)
    # check and correct the simulation results
    cf.correct_final_energy(fp_uid, what_if_name = mode)
    cf.correct_emissions(fp_uid, what_if_name = mode)
    files = list(cea.get_result_paths(what_if_name = mode).values())
    files.append(os.path.join(
        fp_uid, "outputs", "data", "demand", "Total_demand_hourly.csv"
    ))
    for fp in files:
        if not os.path.isfile(fp):
            raise RuntimeError(f"Missing simulation result: {fp}")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--mode", type = str, default = "typical",
                        choices = ["typical", "efficient", "excessive"],
                        help = "operating mode")
    parser.add_argument("--uid", type = str, default = "OSM_R3174704",
                        help = "unique identifier")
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
    run_cea_pipeline(config, args)
