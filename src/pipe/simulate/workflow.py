# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script simulates building operations for the project.
"""

import os
import configparser
import argparse
import shutil
import json
import numpy as np

from tqdm import tqdm
from zipfile import ZipFile
from concurrent.futures import ProcessPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# simulate building operation
def simulate_building_operation(config, args, overwrite = True):

    # get the arguments
    city = args.city
    num_workers = args.num_workers
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dat = os.path.join(fp_dir, "preparation", "dataset", "sampled")
    fp_dst = os.path.join(fp_dir, "simulation")
    fp_ele = os.path.join(fp_dir, "collection", "elevation")
    fp_xml = os.path.join(fp_ele, "terrain.tif.aux.xml")
    # check if the simulation already exists
    if os.path.exists(fp_dst) and overwrite == False:
        print("Simulation already exists, if you want to overwrite, " \
              "please set the 'overwrite' to True.")
        return
    
    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)

    # get the uids in datasets
    uid_collection = []
    for n in ["train", "valid"]:
        with open(os.path.join(fp_dat, n + ".json"), "r") as f:
            data = json.load(f)
        uid_collection += list(data.keys())
    # remove the duplicates
    uid_collection = np.unique(uid_collection).tolist()

    # run the simulation
    for i, mode in enumerate(preferences):
        print(f"Step [{i + 1}/{len(preferences)}]: Simulating {mode} ...")
        match mode:
            case _ if mode in ["baseline"]:
                func = simulate_baseline
            case _ if mode in ["efficient", "wasteful"]:
                func = simulate_variants
            case _:
                raise ValueError("Invalid tag: {}".format(mode))
        # run the simulation pipeline
        if max_workers == 1:
            for uid in tqdm(uid_collection):
                func(config, args, mode, uid)
        else:
            with ProcessPoolExecutor(max_workers = max_workers) as ppe:
                f = [ppe.submit(func, config, args, mode, uid) 
                     for uid in uid_collection]
                n = len(uid_collection)
                for _ in tqdm(as_completed(f), total = n):
                    pass
    
    # check the validity of the simulation results
    print("Checking the validity ...")
    for uid in tqdm(uid_collection):
        for m in preferences:
            try:
                fp = os.path.join(fp_dst, m, f"{uid}.zip")
                with ZipFile(fp, "r") as z:
                    pass
            except:
                for x in preferences:
                    fp = os.path.join(fp_dst, x, f"{uid}.zip")
                    if os.path.exists(fp):
                        os.remove(fp)
                print("Warning: {} has invalid simulation results!".format(uid))
                continue
    
    # remove the auxiliary file
    if os.path.exists(fp_xml):
        os.remove(fp_xml)


# ----------------------------------------------------------------------- #
# simulate baseline
def simulate_baseline(config, args, mode, uid):

    # get the arguments
    city = args.city
    assert mode == "baseline", "Incorrect operating mode!"
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_uid = os.path.join(fp_dir, "simulation", mode, uid)
    fp_out = os.path.join(fp_uid, "stdout.txt")
    fp_err = os.path.join(fp_uid, "stderr.txt")
    
    # check if skip the simulation
    if os.path.exists(fp_uid + ".zip"):
        return

    # simulation pipeline
    while True:
        # run the pipeline
        run(config, args, "cea_input/shapefile.py", "qgis", mode, uid)
        run(config, args, "cea_input/terrain.py", "qgis", mode, uid)
        run(config, args, "cea_input/typology.py", "qgis", mode, uid)
        run(config, args, "cea_workflow/write2yaml.py", "default", mode, uid)
        run(config, args, "cea_workflow/run_cea_pipeline.py", "default", mode, uid)
        # re-run if there are CEA issues
        issue = check_cea_issue(fp_err)
        if issue == 0:
            break
    
    # archive the results if the simulation is completed
    error = check_sim_error(fp_err, fp_out, uid)
    if error == 0:
        shutil.make_archive(fp_uid, "zip", fp_uid)
        shutil.rmtree(fp_uid)


# ----------------------------------------------------------------------- #
# simulate variants
def simulate_variants(config, args, mode, uid):
    
    # get the arguments
    city = args.city
    assert mode != "baseline", "Incorrect operating mode!"
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_zip = os.path.join(fp_dir, "simulation", "baseline", f"{uid}.zip")
    fp_uid = os.path.join(fp_dir, "simulation", mode, uid)
    fp_out = os.path.join(fp_uid, "stdout.txt")
    fp_err = os.path.join(fp_uid, "stderr.txt")

    # check if the source folder exists
    if not os.path.exists(fp_zip):
        print("Warning: {} not found!".format(fp_zip))
        return

    # check if skip the simulation
    if os.path.exists(fp_uid + ".zip"):
        return
    
    # unzip essential files
    shutil.unpack_archive(fp_zip, fp_uid)
    
    # simulation pipeline
    while True:
        # run the pipeline
        run(config, args, "cea_workflow/write2yaml.py", 
            "default", mode, uid)
        run(config, args, "cea_workflow/run_cea_pipeline.py", 
            "default", mode, uid)
        # re-run if there are CEA issues
        issue = check_cea_issue(fp_err)
        if issue == 0:
            break
    
    # archive the results if the simulation is completed
    error = check_sim_error(fp_err, fp_out, uid)
    if error == 0:
        # remove the solar radiation results to save space
        fp_aux = os.path.join(fp_uid, "outputs", "data", "solar-radiation")
        shutil.rmtree(fp_aux, ignore_errors = True)
        # archive the results
        shutil.make_archive(fp_uid, "zip", fp_uid)
        shutil.rmtree(fp_uid)


# ----------------------------------------------------------------------- #
# run the script
def run(config, args, script, interp, mode, uid, **kwargs):
    # get the current working directory
    fp_cwd = os.path.dirname(os.path.abspath(__file__))
    # match the interpreter
    match interp:
        case "default":
            interpreter = "python"
        case "qgis":
            interpreter = config.get("qgis", "interpreter")
        case _:
            raise ValueError("Invalid interpreter: {}".format(interp))
    # construct the command
    cmd =  f"{interpreter} {os.path.join(fp_cwd, *script.split('/'))}"
    cmd += f" --city {args.city}"
    cmd += f" --mode {mode}"
    cmd += f" --uid {uid}"
    for key, value in kwargs.items():
        if isinstance(value, str):
            cmd += f" --{key} {value}"
        elif isinstance(value, bool):
            cmd += f" --{key}" if value else ""
        elif isinstance(value, (int, float)):
            cmd += f" --{key} {value}"
        else:
            raise ValueError(f"Invalid value: {value}")
    # run the command
    os.system(cmd)


# ----------------------------------------------------------------------- #
# check if has CEA issue
def check_cea_issue(fp_err):
    issue = 0
    error = ["ParsingError", "ParserError", "ScannerError", "ReaderError"]
    with open(fp_err, "r") as f:
        for line in f:
            for msg in error:
                if msg in line:
                    issue += 1
                    break
    return issue


# ----------------------------------------------------------------------- #
# check simulation completion
def check_sim_error(fp_err, fp_out, uid):
    error = 0
    assert os.path.exists(fp_err), "Error: {} not found!".format(fp_err)
    assert os.path.exists(fp_out), "Error: {} not found!".format(fp_out)
    # read the error file
    with open(fp_err, "r") as f:
        for line in f:
            for message in ["Error", "Exception"]:
                if message in line:
                    print("UID: {}, Message: {}".format(uid, line))
                    error += 1
    # read the output file
    with open(fp_out, "r") as f:
        lines = f.readlines()
        if not lines[-1].startswith("Execution time:"):
            error += 1
    # return the error
    return error


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--num_workers", type = int, default = 0,
                        help = "number of workers")
    parser.add_argument("--preferences", type = str, nargs = "+",
                        default = ["baseline", "efficient", "wasteful"],
                        help = "operating modes")
    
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
    simulate_building_operation(config, args)