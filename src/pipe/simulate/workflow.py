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
import json
import numpy as np

from tqdm import tqdm
from runner.utils import check_sim_error, archive_uid
from runner.simulate_typical_mode import simulate_typical_mode
from runner.simulate_extreme_mode import simulate_extreme_mode
from concurrent.futures import ProcessPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# simulate building operation
def simulate_building_operation(config, args, overwrite = True):

    # get the arguments
    city = args.city
    num_workers = args.num_workers
    preferences = list(dict.fromkeys(["typical"] + args.preferences))
    if any(m not in ["typical", "efficient", "excessive"] for m in preferences):
        raise ValueError(f"Invalid operating modes: {preferences}")
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dat = os.path.join(fp_dir, "preparation", "dataset", "sampled")
    fp_dst = os.path.join(fp_dir, "simulation")
    # check if the simulation already exists
    if os.path.exists(fp_dst) and overwrite == False:
        print("Simulation already exists, if you want to overwrite, " \
              "please set the 'overwrite' to True.")
        return
    
    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    num_cpus = max(os.cpu_count() or 1, 1)
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(num_cpus / 2)), 0)
    if num_workers >= 1:
        max_workers = min(max(num_cpus - 1, 1), num_workers)

    # get the uids in datasets
    uid_collection = []
    for n in ["train", "valid"]:
        with open(os.path.join(fp_dat, n + ".json"), "r") as f:
            data = json.load(f)
        uid_collection += list(data.keys())
    # remove the duplicates
    uid_collection = np.unique(uid_collection).tolist()

    # run the simulation
    print("Simulating building operations ...")
    errors = []
    if max_workers == 1:
        for uid in tqdm(uid_collection):
            error = simulate_uid(config, args, uid)
            if error:
                errors.append(error)
    else:
        with ProcessPoolExecutor(max_workers = max_workers) as ppe:
            tasks = {ppe.submit(simulate_uid, config, args, uid): uid
                     for uid in uid_collection}
            for task in tqdm(as_completed(tasks), total = len(tasks)):
                try:
                    error = task.result()
                except Exception as e:
                    error = f"{tasks[task]}: {e}"
                if error:
                    errors.append(error)
    
    # each worker validates its archives before removing working directories
    if errors:
        print(f"Simulation finished with {len(errors)} error(s).")
    return errors


# ----------------------------------------------------------------------- #
# simulate all operating modes for one uid
def simulate_uid(config, args, uid):

    # get the arguments
    city = args.city
    preferences = args.preferences
    # set the path
    fp_dst = os.path.join(config.get("path", "data"), city, "simulation")
    checked = set()

    # try to simulate all operating modes for the given uid
    try:
        # insert the typical mode at the beginning of the preferences list
        # to ensure that it is always simulated first
        preferences = list(dict.fromkeys(["typical"] + preferences))
        # run the simulation for each operating mode
        for mode in preferences:
            fp_uid = os.path.join(fp_dst, mode, uid)
            reuse = mode == "typical" and len(preferences) > 1
            if check_sim_error(fp_uid + ".zip", mode, reuse,
                               checked = checked) == 0:
                continue
            if check_sim_error(fp_uid, mode, reuse) == 0:
                continue
            mode_args = argparse.Namespace(**vars(args))
            mode_args.mode, mode_args.uid = mode, uid
            func = (simulate_typical_mode if mode == "typical"
                    else simulate_extreme_mode)
            func(config, mode_args, checked = checked)
            if check_sim_error(fp_uid, mode, reuse):
                raise RuntimeError(f"Invalid simulation results: {fp_uid}")
        # archive only after all operating modes have passed
        mode = "archive"
        archive_uid(fp_dst, preferences, uid, checked = checked)
    except Exception as e:
        error = f"UID: {uid}, Mode: {mode}, {e}"
        print(f"Warning: {error}", flush = True)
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
                        choices = ["typical", "efficient", "excessive"],
                        default = ["typical", "efficient", "excessive"],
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
