# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script serves as the main entry point for the project. 
"""

import os
import configparser
import argparse
import pandas as pd

from pipe.collect import collect_raw_data
from pipe.prepare import prepare_cleaned_data
from pipe.annotate import annotate_building_attribute
from pipe.simulate import simulate_building_operation
from pipe.estimate import estimate_demand_flexibility
from pipe.optimize import optimize_grid_operation
from pipe.evaluate import evaluate_performance
from pipe.decorate import decorate_output


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # city choices
    fp = os.path.join(config.get("path", "misc"), "cities.csv")
    df = pd.read_csv(fp)
    choices = df["city_ascii"].tolist()

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        choices = choices, help = "city name")
    parser.add_argument("--debug", action = "store_true",
                        help = "debugging mode")
    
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

    # workflow
    collect_raw_data(config, args)
    prepare_cleaned_data(config, args)
    annotate_building_attribute(config, args)
    simulate_building_operation(config, args)
    estimate_demand_flexibility(config, args)
    optimize_grid_operation(config, args)
    evaluate_performance(config, args)
    decorate_output(config, args)

    # clean up
    os.system(config.get("tool", "cleanup"))