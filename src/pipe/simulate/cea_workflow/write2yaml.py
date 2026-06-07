# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates the yaml file which stores the pipeline for the 
simulation of City Energy Analyst (CEA).
"""

import os
import configparser
import argparse
import yaml


# ----------------------------------------------------------------------- #
# 
def write_to_yaml(config, args):

    # get the arguments
    city, mode, uid = args.city, args.mode, args.uid
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city} (TMY).epw")
    fp_scn = os.path.join(fp_dir, "simulation", mode)
    fp_yml = os.path.join(fp_scn, uid, "workflow" + ".yml")
    fp_tec = os.path.join(fp_dir, "preparation", "architecture", mode)
    
    pipeline = []
    pipeline.extend(initialization(fp_scn, fp_tec, fp_epw, mode, uid))
    pipeline.extend(calculation(mode))

    # save yaml file
    with open(fp_yml, "w") as f:
        yaml.dump(pipeline, f, sort_keys = False, width = 1000)


# ----------------------------------------------------------------------- #
# initialize the scenario
def initialization(fp_scn, fp_tec, fp_epw, mode, uid):
    
    # set the path
    fp_uid = os.path.join(fp_scn, uid)
    fp_shp = os.path.join(fp_uid, "geodata", "shapefile")
    fp_ter = os.path.join(fp_uid, "geodata", "terrain")
    fp_typ = os.path.join(fp_uid, "geodata", "typology")

    # workflow
    workflow = []

    # workflow of different modes
    if mode == "baseline":
        # initialization
        workflow.append({
            "config": "default",
            "general:project": fp_scn,
            "general:scenario-name": uid,
        })
        workflow.append({
            "script": "dbf-to-csv-to-dbf",
            "parameters": {
                "input-file": os.path.join(fp_typ, "typology.csv"),
                "output-file-name": "typology.dbf",
                "output-path": fp_typ,
            }
        })
        workflow.append({
            "script": "create-new-scenario",
            "parameters": {
                "project": os.path.basename(fp_scn),
                "scenario": uid,
                "output-path": os.path.abspath(os.path.join(fp_scn, "..")),
                "zone": os.path.join(fp_shp, "zone.shp"),
                "terrain": os.path.join(fp_ter, "dem.tif"),
                "streets": os.path.join(fp_shp, "streets.shp"),
                "surroundings": os.path.join(fp_shp, "surroundings.shp"),
                "typology": os.path.join(fp_typ, "typology.dbf"),
            }
        })
        # weather-helper
        workflow.append({
            "script": "weather-helper",
            "parameters": {
                "weather": fp_epw
            }
        })
        # data initializer
        workflow.append({
            "script": "data-initializer",
            "parameters": {
                "databases-path": fp_tec,
            }
        })
        # archetypes-mapper
        workflow.append({
            "script": "archetypes-mapper",
            "parameters": {
                "input-databases": [
                    "comfort", "architecture", "air-conditioning", 
                    "internal-loads", "supply", "schedules"
                ],
            }
        })
    else:
        # initialization
        workflow.append({
            "config": "default",
            "general:project": fp_scn,
            "general:scenario-name": uid,
        })
        # data initializer
        workflow.append({
            "script": "data-initializer",
            "parameters": {
                "databases-path": fp_tec,
            }
        })
        # archetypes-mapper
        workflow.append({
            "script": "archetypes-mapper",
            "parameters": {
                "input-databases": [
                    "comfort", "architecture", "air-conditioning", 
                    "internal-loads", "supply", "schedules"
                ],
            }
        })

    # return
    return workflow


# ----------------------------------------------------------------------- #
# calculation
def calculation(mode):

    # set the workflow
    workflow = []

    # workflow of different modes
    if mode == "baseline":
        # radiation
        workflow.append({
            "script": "radiation",
            "parameters": {
                "multiprocessing": False,
            }
        })
        # schedule
        workflow.append({
            "script": "schedule-maker",
            "parameters": {
                "multiprocessing": False,
            }
        })
        # demand
        workflow.append({
            "script": "demand",
            "parameters": {
                "multiprocessing": False,
                "overheating-warning": False,
            }
        })
    else:
        # schedule
        workflow.append({
            "script": "schedule-maker",
            "parameters": {
                "multiprocessing": False,
            }
        })
        # demand
        workflow.append({
            "script": "demand",
            "parameters": {
                "multiprocessing": False,
                "overheating-warning": False,
            }
        })

    # return
    return workflow


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--mode", type = str, default = "baseline",
                        help = "operating mode")
    parser.add_argument("--uid", type = str, default = "OSM_R3174704",
                        help = "unique identifier")
    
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
    write_to_yaml(config, args)