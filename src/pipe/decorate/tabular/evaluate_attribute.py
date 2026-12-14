# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports building attribute evaluation results.
"""

import os
import configparser
import argparse
import pandas as pd


# ----------------------------------------------------------------------- #
# export building attribute evaluation results
def main(config, args):

    # get the arguments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_src = os.path.join(fp_dir, "evaluation", "attribute")
    fp_dmp = os.path.join(fp_dir, "decoration", "tabular")
    fp_out = os.path.join(fp_dmp, "evaluate_attribute.csv")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # filenames
    filenames = ["energy_use_flexibility", "energy_use_intensity"]
    # load the data
    all_files = {}
    for f in filenames:
        fp = os.path.join(fp_src, f"{f}.csv")
        all_files[f] = pd.read_csv(fp, index_col = 0)
    
    # merge the data
    data = []
    for k, v in all_files.items():
        for i in range(len(v)):
            row = v.iloc[i]
            tmp = {"filename": k, "index": row.name}
            for col in row.index:
                tmp[col] = row[col]
            data.append(tmp)
    df = pd.DataFrame(data)
    # export the data
    df.to_csv(fp_out, index = False)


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
    main(config, args)
