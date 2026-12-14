# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script simulates an extreme operating mode using typical inputs.
"""

import os
import sys
import configparser
import argparse
import shutil

from zipfile import ZipFile

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from runner.utils import run, check_sim_error


# ----------------------------------------------------------------------- #
# simulate extreme mode
def simulate_extreme_mode(config, args, checked = None):
    city, mode, uid = args.city, args.mode, args.uid
    assert mode in ["efficient", "excessive"], "Incorrect operating mode!"
    fp_dst = os.path.join(config.get("path", "data"), city, "simulation")
    fp_src = os.path.join(fp_dst, "typical", uid)
    fp_uid = os.path.join(fp_dst, mode, uid)
    if check_sim_error(fp_uid + ".zip", mode, checked = checked) == 0:
        return
    if check_sim_error(fp_uid, mode) == 0:
        return
    if check_sim_error(fp_src, "typical", reuse = True):
        fp_src += ".zip"
        if check_sim_error(fp_src, "typical", reuse = True, checked = checked):
            raise RuntimeError(f"Run the typical simulation first: {fp_src}")
    if os.path.isdir(fp_uid):
        shutil.rmtree(fp_uid)
    folders = ["inputs/", "outputs/data/solar-radiation/"]
    if fp_src.endswith(".zip"):
        with ZipFile(fp_src, "r") as z:
            files = [f for f in z.namelist() if f.startswith(tuple(folders))]
            z.extractall(fp_uid, members = files)
    else:
        for folder in folders:
            shutil.copytree(os.path.join(fp_src, folder),
                            os.path.join(fp_uid, folder))
    run(config, args, "cea/cea_workflow.py", "default", mode, uid)
    if check_sim_error(fp_uid, mode):
        raise RuntimeError(f"Invalid simulation results: {fp_uid}")


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--mode", type = str, default = "efficient",
                        choices = ["efficient", "excessive"],
                        help = "operating mode")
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
    simulate_extreme_mode(config, args)
