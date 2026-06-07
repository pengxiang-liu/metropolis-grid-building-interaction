# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script executes the City Energy Analyst (CEA) pipeline.
"""

import os
import configparser
import argparse


# ----------------------------------------------------------------------- #
# run cea pipeline
def run_cea_pipeline(config, args):
    
    # get the arguments
    city, mode, uid = args.city, args.mode, args.uid
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_scn = os.path.join(fp_dir, "simulation", mode)
    fp_yml = os.path.join(fp_scn, uid, "workflow" + ".yml")

    run_cea_script(config, fp_yml)


# ----------------------------------------------------------------------- #
# run cea script
def run_cea_script(config, fp_yml):
    # specify the path of the output files
    fp_out = os.path.join(os.path.dirname(fp_yml), "stdout.txt")
    fp_err = os.path.join(os.path.dirname(fp_yml), "stderr.txt")
    for f in [fp_out, fp_err]:
        if os.path.exists(f):
            os.remove(f)
    # run the command
    cmd = config.get("cea", "interpreter")
    cmd += ' workflow --workflow'
    cmd += ' {}'.format(fp_yml)
    cmd += ' >> "{}" 2>> "{}"'.format(fp_out, fp_err)
    os.system(cmd)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--mode", type = str, default = "baseline",
                        help = "operating mode")
    parser.add_argument("--uid", type = str, default = "OSM_R3174704",
                        help = "unique identifier")
    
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
    run_cea_pipeline(config, args)