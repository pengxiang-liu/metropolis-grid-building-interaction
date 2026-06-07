# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script maps the height of buildings.
"""

import os
import configparser
import argparse
import pandas as pd

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def map_height(config, args):

    # get the argument
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_ref = os.path.join(fp_std, "height.csv")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
    fp_dmp = os.path.join(fp_pre, "projection")
    fp_out = os.path.join(fp_dmp, "height.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Height has already been mapped.")
        return
    
    # read the file
    df_bld = pd.read_csv(fp_bld, dtype = str)
    df_ref = pd.read_csv(fp_ref, dtype = str)
    
    # get the source and target
    k = "height"
    record = df_bld[pd.notnull(df_bld[k])][k].tolist()
    source = list(set(record))
    target = dict(zip(df_ref["original"], df_ref[city]))

    # create the mapping rules
    mapping = []
    for i in tqdm(source):
        x = i[1:] if (i.startswith("~") or i.startswith("#")) else i
        j = target.get(str(round(float(x) / 3) * 3), "unknown")
        mapping.append({
            "original": str(i),
            "standard": str(j),
            "ratio": str(round(record.count(i) / len(record), 4))
        })
    df = pd.DataFrame(mapping)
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

    # read the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the command line arguments
    args = parse_option(config)

    # main function
    map_height(config, args)