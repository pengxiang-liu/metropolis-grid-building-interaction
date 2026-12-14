# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script decorates the output for the project.
"""

import os
import configparser
import argparse
import subprocess


# ----------------------------------------------------------------------- #
# decorate the output
def decorate_output(config, args, overwrite = True):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dst = os.path.join(fp_dir, "decoration")
    # check if the decoration already exists
    if os.path.exists(fp_dst) and overwrite == False:
        print("Decoration already exists, if you want to overwrite, " \
              "please set the 'overwrite' to True.")
    
    # run the decoration pipeline
    decorate_geodata(config, args)
    decorate_tabular(config, args)
    

# ----------------------------------------------------------------------- #
# decorate geodata
def decorate_geodata(config, args, out = "geodata"):
    print("=" * 80, f"\nDecorating {out} ...")
    # run the script pipeline
    script_pipeline = {
        "building": "qgis",
        "fishnet": "qgis",
        "intersection": "qgis",
        "heatmap": "qgis",
        "rayshader": "qgis",
        "generator": "qgis",
        "line": "qgis",
        "center": "qgis",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# decorate tabular
def decorate_tabular(config, args, out = "tabular"):
    print("=" * 80, f"\nDecorating {out} ...")
    # run the script pipeline
    script_pipeline = {
        "annotate_backbone": "venv",
        "annotate_clustering": "venv",
        "annotate_training": "venv",
        "estimate_climate_factors": "venv",
        "estimate_flex_gain": "venv",
        "estimate_flex_in_center": "qgis",
        "estimate_flex_monthly_share": "venv",
        "estimate_jenks_breaks": "qgis",
        "estimate_prediction": "venv",
        "estimate_surrogate": "venv",
        "evaluate_ablation": "venv",
        "evaluate_accuracy": "venv",
        "evaluate_attribute": "venv",
        "evaluate_comfort": "venv",
        "evaluate_envelope": "venv",
        "optimize_emission": "venv",
        "optimize_flexibility": "venv",
        "optimize_generation": "venv",
        "optimize_penetration": "venv",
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
    decorate_output(config, args)
