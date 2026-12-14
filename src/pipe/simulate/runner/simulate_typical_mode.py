# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script prepares and simulates the typical operating mode.
"""

import os
import sys
import configparser
import argparse
import shutil

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from runner.utils import run, check_sim_error


# ----------------------------------------------------------------------- #
# simulate typical mode
def simulate_typical_mode(config, args, checked = None):
    city, mode, uid = args.city, args.mode, args.uid
    assert mode == "typical", "Incorrect operating mode!"
    fp_uid = os.path.join(config.get("path", "data"), city, "simulation", mode, uid)
    if check_sim_error(fp_uid + ".zip", mode, reuse = True,
                       checked = checked) == 0:
        return
    if check_sim_error(fp_uid, mode, reuse = True) == 0:
        return
    if os.path.isdir(fp_uid):
        shutil.rmtree(fp_uid)
    run(config, args, "cea/cea_shapefile.py", "qgis", mode, uid, terrain = True)
    run(config, args, "cea/cea_workflow.py", "default", mode, uid)
    if check_sim_error(fp_uid, mode, reuse = True):
        raise RuntimeError(f"Invalid simulation results: {fp_uid}")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--mode", type = str, default = "typical",
                        choices = ["typical"], help = "operating mode")
    parser.add_argument("--uid", type = str, default = "OSM_R3174704",
                        help = "unique identifier")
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
    simulate_typical_mode(config, args)
