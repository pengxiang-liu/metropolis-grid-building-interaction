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
import argparse
import configparser
import pandas as pd
import numpy as np

from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# initialize the prototypes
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
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)
    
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
        for tp in ["Type_1", "Type_2", "Type_3"]:
            for ut in ut_keys:
                for cy in cy_keys:
                    for mode in preferences:
                        fp_dmp = os.path.join(fp_pro, tp, f"{ut}_{cy}", mode)
                        fp_yml = os.path.join(fp_dmp, "workflow.yml")
                        fp_dmd = os.path.join(fp_dmp, "outputs", "data", 
                                            "demand", "Total_demand.csv")
                        assert os.path.exists(fp_yml), f"Error: {fp_yml} not found!"
                        if not os.path.exists(fp_dmd):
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
                for _ in tqdm(as_completed(f), total = len(f)):
                    pass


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
    parser.add_argument("--num_workers", type = int, default = 16,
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

    # main function
    sim_prototype(config, args)