# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script is used to export the training log for the visualization of
the loss curve.
"""

import os
import re
import configparser
import argparse
import numpy as np
import pandas as pd

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# export training log
def export_training_log(config, args):
    
    # get augments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_est = os.path.join(fp_dir, "estimation", "prediction", "checkpoints")
    fp_ann = os.path.join(fp_dir, "annotation", "checkpoints")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # training log paths
    training_logs = {
        "es": os.path.join(fp_est, f"mubex-metropolis_{city.lower()}_es"),
        "cy": os.path.join(fp_ann, f"resnet-metropolis_{city.lower()}_cy"),
        "ut": os.path.join(fp_ann, f"resnet-metropolis_{city.lower()}_ut"),
        "ht": os.path.join(fp_ann, f"resnet-metropolis_{city.lower()}_ht"),
    }

    # get the training logs
    for k, v in training_logs.items():
        fp_log = os.path.join(v, "latest", "log.txt")
        fp_out = os.path.join(fp_dmp, f"training_log_{k}.csv")
        assert os.path.exists(fp_log), f"The file {fp_log} does not exist."
        # read the log file
        with open(fp_log, "r") as f:
            lines = f.readlines()
        # parse the log file
        data = []
        for line in lines:
            if "epoch: " in line:
                # find the epoch number
                epoch_match = re.search(r"\[epoch: (\d+)\]", line)
                epoch = int(epoch_match.group(1))
                parts = line.strip().split(" ")
                data.append({
                    "epoch": epoch,
                    parts[-2].split(":")[0]: float(parts[-1])
                })
        df = pd.DataFrame(data)
        df.to_csv(fp_out, index = True)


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

    # load the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the option
    args = parse_option(config)

    # main function
    export_training_log(config, args)