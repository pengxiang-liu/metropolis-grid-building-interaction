# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script creates a pre-classified image folder for manual inspection of 
the labeled data.
"""

import os
import argparse
import configparser
import json
import shutil
import random

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# sample the data for architecture task
def sample_imagery(config, args, task):

    # get the arguments
    city = args.city
    map_service = args.map_service
    ratio = args.ratio
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_lab = os.path.join(fp_pre, "dataset", "labeled")
    fp_tsk = os.path.join(fp_lab, f"{task}")
    fp_img = os.path.join(fp_tsk, "image_folder", map_service)
    fp_sam = os.path.join(fp_pre, "sampling", f"{task}")
    if os.path.exists(fp_sam):
        print(f"Sampled data for '{task}' have already been prepared.")
        return
    
    # get the candidates
    candidates = {}
    for i in ["train.json", "valid.json"]:
        data = json.load(open(os.path.join(fp_tsk, i), "r"))
        for c, items in data.items():
            if c not in candidates:
                candidates[c] = []
            uid_list = list(set([x.split("@")[0] for x in items.keys()]))
            for uid in uid_list:
                fp_src = os.path.join(fp_img, uid + "@V0.png")
                fp_dst = os.path.join(fp_sam, c, uid + ".png")
                candidates[c].append([fp_src, fp_dst])
    
    # sample the data
    for c, items in tqdm(candidates.items()):
        if not os.path.exists(os.path.join(fp_sam, c)):
            os.makedirs(os.path.join(fp_sam, c))
        num_samples = max(int(len(items) * ratio), 1)
        random.shuffle(items)
        for i in range(num_samples):
            shutil.copyfile(items[i][0], items[i][1])


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city")
    parser.add_argument("--map_service", type = str, default = "ESRI",
                        help = "map service providers")
    parser.add_argument("--ratio", type = float, default = 0.05,
                        help = "ratio ratio")
    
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

    # seed
    random.seed(0)

    # main function
    sample_imagery(config, args, "use_type")
    sample_imagery(config, args, "construction_year")
    sample_imagery(config, args, "height")