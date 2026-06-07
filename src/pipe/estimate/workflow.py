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

from prediction.expertise import build_expert_database
from prediction.train_mubex import train_mubex_model
from prediction.infer_mubex import infer_mubex_model
from calibration.parameter import calibrate_building_parameter
from calibration.demand import calibrate_building_demand
from distillation.classified import distill_classified_load_curve
from distillation.aggregated import distill_aggregated_load_curve
from distillation.seasonal import distill_seasonal_load_curve


# ------------------------------------------------------------------------ #
# estimate the demand flexibility
def estimate_demand_flexibility(config, args, overwrite = True):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dst = os.path.join(fp_dir, "estimation")
    # check if the estimation already exists
    if os.path.exists(fp_dst) and overwrite == False:
        print("Estimation already exists, if you want to overwrite, " \
              "please set the 'overwrite' to True.")
        return
    
    # run the prediction pipeline
    build_expert_database(config, args)
    train_mubex_model(config, args)
    infer_mubex_model(config, args, mubex_resnet)

    # calibrate the estimation results with ground truth data
    calibrate_building_parameter(config, args)
    calibrate_building_demand(config, args)

    # distill the estimation results to the target format
    distill_classified_load_curve(config, args)
    distill_aggregated_load_curve(config, args)
    distill_seasonal_load_curve(config, args)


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

    # modify system path
    sys.path.append(os.path.join(config.get("path", "src"), "module"))
    import deepvision
    from deepvision.network import mubex_resnet, mubex_vit

    # main function
    estimate_demand_flexibility(config, args)