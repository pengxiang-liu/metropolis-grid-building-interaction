# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script simulates the prototypes for the project.
"""

import os
import sys
import argparse
import configparser
import pandas as pd
import numpy as np

from tqdm import tqdm
from itertools import product
from concurrent.futures import ProcessPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# simulate the prototypes
def sim_prototype(config, args):

    # get the arguments
    city = args.city
    num_workers = args.num_workers
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_pro = os.path.join(fp_dir, "preparation", "prototype")
    
    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    num_cpus = max(os.cpu_count() or 1, 1)
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(num_cpus / 2)), 0)
    if num_workers >= 1:
        max_workers = min(max(num_cpus - 1, 1), num_workers)
    
    # get the categories for the tasks
    category = {}
    for x in ["use_type", "construction_year"]:
        fp = os.path.join(fp_std, f"{x}.csv")
        df = pd.read_csv(fp, dtype = str)
        category[x] = sorted(list(set(df[city].values)))
        if "unknown" in category[x]:
            category[x].remove("unknown")
    ut_keys = category["use_type"]
    cy_keys = category["construction_year"]

    # get the yaml files for the tasks
    while True:
        yaml_files = []
        types = ["PT1", "PT2", "PT3"]
        tasks = product(types, ut_keys, cy_keys, preferences)
        for tp, ut, cy, mode in tasks:
            fp_dmp = os.path.join(fp_pro, tp, f"{ut}_{cy}", mode)
            fp_yml = os.path.join(fp_dmp, "workflow.yml")
            if find_incomplete_prototype_results(fp_dmp):
                assert os.path.exists(fp_yml), f"Error: {fp_yml} not found!"
                yaml_files.append(fp_yml)
        if len(yaml_files) == 0:
            print("All tasks are completed!")
            break
        # run the simulations
        if max_workers == 1:
            for fp_yml in tqdm(yaml_files, total = len(yaml_files)):
                run_cea_workflow(config, fp_yml)
        else:
            with ProcessPoolExecutor(max_workers = max_workers) as e:
                f = [e.submit(run_cea_workflow, config, fp_yml) 
                    for fp_yml in yaml_files]
                for task in tqdm(as_completed(f), total = len(f)):
                    task.result()


# ----------------------------------------------------------------------- #
# run the cea workflow
def run_cea_workflow(config, fp_yml):

    # import local module: ceaforge
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    import ceaforge as cf
    # isolate the CEA configuration for each scenario
    fp_yml = os.path.abspath(fp_yml)
    fp_dmp = os.path.dirname(fp_yml)
    # radiation must be prepared by gen_prototype before simulation
    fp_rad = os.path.join(fp_dmp, "outputs", "data", "solar-radiation")
    files = [os.path.join(fp_rad, f) for f in [
        "B00001_radiation.csv", "B00001_geometry.csv", "buidling_materials.csv"
    ]]
    if not all(os.path.isfile(fp) and os.path.getsize(fp) > 0 for fp in files):
        raise RuntimeError(
            f"Missing or empty radiation result in {fp_dmp}; "
            "run gen_prototype.py first."
        )
    env = os.environ.copy()
    env["USERPROFILE" if os.name == "nt" else "HOME"] = fp_dmp
    cf.run_workflow(config.get("exec", "cea4"), fp_yml, env = env)
    # check the expected prototype results
    fp_out = os.path.join(fp_dmp, "stdout.txt")
    missing = find_incomplete_prototype_results(fp_dmp, include_corrected = False)
    if missing:
        raise RuntimeError(
            f"Missing or empty result in task {fp_yml}: "
            f"{', '.join(missing)}; see {fp_out}"
        )
    cf.correct_final_energy(fp_dmp)
    cf.correct_emissions(fp_dmp)
    missing = find_incomplete_prototype_results(fp_dmp)
    if missing:
        raise RuntimeError(
            f"Missing or empty result in task {fp_yml}: "
            f"{', '.join(missing)}; see {fp_out}"
        )


# ----------------------------------------------------------------------- #
# find missing or empty prototype results
def find_incomplete_prototype_results(fp_dmp, include_corrected = True):
    """List incomplete raw results and, by default, corrected results."""
    fp_analysis = os.path.join(
        fp_dmp, "outputs", "data", "analysis",
        os.path.basename(os.path.normpath(fp_dmp))
    )
    files = [os.path.join(
        fp_dmp, "outputs", "data", "demand", "Total_demand.csv"
    )]
    for folder, name in [
        ("final-energy", "final_energy"),
        ("final-energy", "final_energy_buildings"),
        ("emissions", "emissions_buildings"),
        ("emissions", "emissions_operational"),
        ("emissions", "emissions_timeline"),
    ]:
        files.append(os.path.join(fp_analysis, folder, name + ".csv"))
        if include_corrected:
            files.append(os.path.join(
                fp_analysis, "correction", "corr_" + name + ".csv"
            ))
    if include_corrected:
        files.append(os.path.join(fp_analysis, "correction", "corr_B00001.csv"))
    return [fp for fp in files
            if not (os.path.isfile(fp) and os.path.getsize(fp) > 0)]


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--num_workers", type = int, default = 0,
                        help = "number of workers")
    parser.add_argument("--preferences", type = str, nargs = "+",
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

    # main function
    sim_prototype(config, args)
