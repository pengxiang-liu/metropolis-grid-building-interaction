# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script estimates the demand flexibility of buildings.
"""

import os
import configparser
import argparse
import sys
import numpy as np

from expertise.builder import build_expert_framework
from prediction.train_mubex import train_mubex_model
from prediction.infer_mubex import infer_mubex_model
from aggregation.building import aggregate_building_info
from aggregation.timeline import aggregate_timeline_info
from aggregation.residual import aggregate_residual_info
from distillation.surrogate import distill_surrogate_rc_model


# ------------------------------------------------------------------------ #
# estimate the demand flexibility
def estimate_demand_flexibility(config, args, overwrite = True):

    # get the arguments
    city = args.city
    rc_models = args.rc_models
    # validate operating modes once for the full estimation pipeline
    if (len(args.preferences) != 3 or
        set(args.preferences) != {"typical", "efficient", "excessive"}):
        raise ValueError(
            "Preferences must contain typical, efficient and excessive once each."
        )
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dst = os.path.join(fp_dir, "estimation")
    # check if the estimation already exists
    if os.path.exists(fp_dst) and overwrite == False:
        print("Estimation already exists, if you want to overwrite, " \
              "please set the 'overwrite' to True.")
        return
    
    # build the expert framework
    build_expert_framework(config, args)
    
    # run the prediction pipeline
    train_mubex_model(config, args)
    infer_mubex_model(config, args, create_model)

    # aggregate the building, timeline and residual information
    aggregate_building_info(config, args)
    aggregate_timeline_info(config, args)
    aggregate_residual_info(config, args)

    # distill the surrogate RC model
    for model in rc_models:
        distill_surrogate_rc_model(config, args, model)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--num_workers", type = int, default = 0,
                        help = "number of workers")
    parser.add_argument("--num_experts", type = int, default = 10,
                        help = "number of experts")
    parser.add_argument("--load_scale", type = float, default = 1 / 5e3,
                        help = "load normalization coefficient")
    parser.add_argument("--preferences", type = str, nargs = "+",
                        default = ["typical", "efficient", "excessive"],
                        help = "operating modes")
    parser.add_argument("--rc_models", type = str, nargs = "+",
                        default = ["1R1C", "2R1C", "3R1C", "2R2C"],
                        help = "list of RC models to be used")
    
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

    # modify system path
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    import deepvision
    from deepvision.network import create_model

    # main function
    estimate_demand_flexibility(config, args)
