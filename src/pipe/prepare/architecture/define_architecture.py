# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script prepares the architecture databases for City Energy Analyst
(CEA) simulation.
"""

import os
import configparser
import argparse
import shutil
import csv

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def define_architecture(config, args):

    # get the arguments
    city = args.city
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_arc = os.path.join(config.get("path", "misc"), "architecture", city)
    fp_ref = os.path.join(fp_arc, "database")
    fp_dmp = os.path.join(fp_dir, "preparation", "architecture")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    if all([os.path.exists(os.path.join(fp_dmp, p)) for p in preferences]):
        print("The architecture databases have already been prepared.")
        return

    # temperature offset and humidity offset
    settings = {
        "typical": (0, 0),
        "efficient": (2, -5),
        "excessive": (-2, 5),
    }
    for p in tqdm(preferences):
        temperature, humidity = settings[p]
        fp_dst = os.path.realpath(os.path.join(fp_dmp, p))
        # copy the typical afresh to avoid cumulative adjustments
        if os.path.exists(fp_dst):
            shutil.rmtree(fp_dst)
        shutil.copytree(fp_ref, fp_dst)
        # modify the use type properties
        if p != "typical":
            modify_use_types(fp_dst, temperature, humidity)


# ----------------------------------------------------------------------- #
# modify the use type properties
def modify_use_types(fp_dst, temperature, humidity):

    # set the path
    fp = os.path.join(fp_dst, "ARCHETYPES", "USE", "USE_TYPES.csv")
    fields, rows = read_table(fp)
    # set the adjustment offsets
    adjustments = {
        "Tcs_set_C": temperature,  # cooling setpoint temperature
        "Ths_set_C": -temperature,  # heating setpoint temperature
        "Tcs_setb_C": temperature / 2,  # cooling setback temperature
        "Ths_setb_C": -temperature / 2,  # heating setback temperature
        "RH_min_pc": humidity,  # minimum relative humidity
        "RH_max_pc": -humidity,  # maximum relative humidity
    }
    # modify the specific columns
    for row in rows:
        for col, offset in adjustments.items():
            row[col] = format(float(row[col]) + offset, ".12g")
    # save the csv file
    write_table(fp, fields, rows)


# ----------------------------------------------------------------------- #
# read the csv file
def read_table(fp):
    with open(fp, encoding = "utf-8-sig", newline = "") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


# ----------------------------------------------------------------------- #
# write the csv file
def write_table(fp, fields, rows):
    with open(fp, "w", encoding = "utf-8", newline = "") as f:
        writer = csv.DictWriter(f, fieldnames = fields)
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--preferences", type = str, nargs = "+",
                        default = ["typical", "efficient", "excessive"],
                        help = "energy-use preferences")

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
    define_architecture(config, args)
