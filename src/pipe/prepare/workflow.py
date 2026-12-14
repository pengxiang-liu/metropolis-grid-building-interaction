# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script prepares the cleaned data for the project.
"""

import os
import configparser
import argparse
import subprocess


# ----------------------------------------------------------------------- #
# prepare the cleaned data
def prepare_cleaned_data(config, args, overwrite = True):

    # get the arguments
    city = args.city
    # set the path
    fp_dst = os.path.join(config.get("path", "data"), city, "preparation")
    # check if the preparation already exists
    if os.path.exists(fp_dst) and overwrite == False:
        print("Preparation already exists, if you want to overwrite, " \
              "please set the 'overwrite' to True.")
        return
    
    # run the preparation pipeline
    prepare_geopackage(config, args)
    prepare_parameter(config, args)
    prepare_imagery(config, args)
    prepare_architecture(config, args)
    prepare_projection(config, args)
    prepare_category(config, args)
    prepare_dataset(config, args)
    prepare_renewable(config, args)
    prepare_prototype(config, args)
    prepare_sampling(config, args)


# ----------------------------------------------------------------------- #
# prepare geopackage
def prepare_geopackage(config, args, out = "geopackage"):
    print("=" * 80, f"\nPreparing {out} ...")
    # run the script pipeline
    script_pipeline = {
        "create_building": "qgis",
        "create_road": "qgis",
        "create_complex": "qgis",
        "create_label": "qgis",
        "create_power": "qgis",
        "create_center": "qgis",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# prepare parameter
def prepare_parameter(config, args, out = "parameter"):
    print("=" * 80, f"\nPreparing {out} ...")
    # run the script pipeline
    script_pipeline = {
        "extract_building": "qgis",
        "extract_fishnet": "qgis",
        "extract_intersection": "qgis",
        "extract_generator": "qgis",
        "extract_grid": "qgis"
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# prepare imagery
def prepare_imagery(config, args, out = "imagery"):
    print("=" * 80, f"\nPreparing {out} ...")
    # run the script pipeline
    script_pipeline = {
        "set_metadata": "venv",
        "export_footprint": "venv",
        "export_satellite": "venv",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp,
            img_shape = args.img_shape)


# ----------------------------------------------------------------------- #
# prepare architecture
def prepare_architecture(config, args, out = "architecture"):
    print("=" * 80, f"\nPreparing {out} ...")
    # run the script pipeline
    script_pipeline = {
        "define_architecture": "venv",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# prepare projection
def prepare_projection(config, args, out = "projection"):
    print("=" * 80, f"\nPreparing {out} ...")
    # run the script pipeline
    script_pipeline = {
        "map_construction_year": "venv",
        "map_height": "venv",
        "map_use_type": "venv",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# prepare category
def prepare_category(config, args, out = "category"):
    print("=" * 80, f"\nPreparing {out} ...")
    # run the script pipeline
    script_pipeline = {
        "categorize_building": "venv",
        "categorize_label": "venv",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# prepare dataset
def prepare_dataset(config, args, out = "dataset"):
    print("=" * 80, f"\nPreparing {out} ...")
    # run the script pipeline
    script_pipeline = {
        "setup_labeled_dataset": "venv",
        "setup_sampled_dataset": "venv",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# prepare renewable
def prepare_renewable(config, args, out = "renewable"):
    print("=" * 80, f"\nPreparing {out} ...")
    # run the script pipeline
    script_pipeline = {
        "sim_wt_output": "venv",
        "sim_pv_output": "venv",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# prepare prototype
def prepare_prototype(config, args, out = "prototype"):
    print("=" * 80, f"\nPreparing {out} ...")
    # run the script pipeline
    script_pipeline = {
        "exp_geodata": "qgis",
        "gen_prototype": "venv",
        "sim_prototype": "venv",
    }
    for i, (script, interp) in enumerate(script_pipeline.items()):
        print(f"Step [{i + 1}/{len(script_pipeline)}]: {script} ...")
        run(config, args, f"/{out}/{script}.py", interp)


# ----------------------------------------------------------------------- #
# prepare sampling
def prepare_sampling(config, args, out = "sampling"):
    print("=" * 80, f"\nPreparing {out} ...")
    # run the script pipeline
    script_pipeline = {
        "sample_label": "venv",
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
    parser.add_argument("--img_shape", type = str, default = "256x256",
                        help = "image shape")
    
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
    prepare_cleaned_data(config, args)