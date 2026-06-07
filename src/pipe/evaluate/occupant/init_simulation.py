# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script conducts the sensitivity analysis for occupant behavior.
"""

import os
import argparse
import configparser
import yaml


# ----------------------------------------------------------------------- #
# initialize the instance for sensitivity analysis
def proc_simulation(config, args):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_tec = os.path.join(fp_dir, "preparation", "architecture", "baseline")
    fp_epw = os.path.join(fp_dir, "collection", "weather", f"{city} (TMY).epw")
    fp_prj = os.path.join(fp_dir, "evaluation", "occupant")
    fp_ins = os.path.join(fp_prj, "instance")
    fp_yml = os.path.join(fp_ins, "workflow.yml")
    for f in [fp_prj, fp_ins]:
        if not os.path.exists(f):
            os.makedirs(f)

    # create the yaml file for the instance
    create_yaml(fp_prj, fp_yml, fp_tec, fp_epw)
    run_cea_workflow(config, fp_yml)


# ----------------------------------------------------------------------- #
# create the yaml file for the instance
def create_yaml(fp_prj, fp_yml, fp_tec, fp_epw):

    # set the path
    scn = "instance"
    fp_shp = os.path.join(fp_prj, scn, "geodata", "shapefile")
    fp_ter = os.path.join(fp_prj, scn, "geodata", "terrain")
    fp_typ = os.path.join(fp_prj, scn, "geodata", "typology")

    workflow = []
    # initialization
    workflow.append({
        "config": "default",
        "general:project": fp_prj,
        "general:scenario-name": scn,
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
            "project": os.path.basename(fp_prj),
            "scenario": scn,
            "output-path": os.path.abspath(os.path.join(fp_prj, "..")),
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

    # save yaml file
    with open(fp_yml, "w") as f:
        yaml.dump(workflow, f, sort_keys = False, width = 1000)


# ----------------------------------------------------------------------- #
# run the cea workflow
def run_cea_workflow(config, fp_yml):
    # set the path for output and error logs
    fp_out = os.path.join(os.path.dirname(fp_yml), "stdout.txt")
    fp_err = os.path.join(os.path.dirname(fp_yml), "stderr.txt")
    try:
        cmd = config.get("cea", "interpreter")
        cmd += ' workflow --workflow'
        cmd += ' {}'.format(fp_yml)
        cmd += ' >> "{}" 2>> "{}"'.format(fp_out, fp_err)
        os.system(cmd)
    except Exception as e:
        print(f"Error in task {fp_yml}: {e}")
    # check error
    error = 0
    assert os.path.exists(fp_err), "Error: {} not found!".format(fp_err)
    assert os.path.exists(fp_out), "Error: {} not found!".format(fp_out)
    # read the error file
    with open(fp_err, "r") as f:
        for line in f:
            for message in ["Error", "Exception"]:
                if message in line:
                    error += 1
    # read the output file
    with open(fp_out, "r") as f:
        lines = f.readlines()
        if not lines[-1].startswith("Execution time:"):
            error += 1
    # raise error if any
    if error > 0:
        raise RuntimeError(f"Error in task {fp_yml}")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    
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
    proc_simulation(config, args)