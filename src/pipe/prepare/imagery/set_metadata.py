# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script sets metadata for the imagery.
"""

import os
import configparser
import argparse
import json
import pandas as pd

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def set_metadata(config, args):

    # get the argument
    city = args.city
    img_shape = args.img_shape
    scaling = args.scaling
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
    fp_int = os.path.join(fp_pre, "parameter", "intersection.csv")
    fp_dmp = os.path.join(fp_pre, "imagery")
    fp_out = os.path.join(fp_dmp, "metadata.json")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if os.path.exists(fp_out):
        print("Metadata for imagery has already been set.")
        return
    
    # load the building parameter
    df_bld = pd.read_csv(fp_bld, index_col = 0, dtype = str)
    df_int = pd.read_csv(fp_int, index_col = 0, dtype = str)
    df_int = df_int.set_index("uid")
    assert df_int.index.is_unique, "Duplicate building UIDs in df_int."

    # get all the uids in the building parameter
    uid_collection = df_bld["uid"].tolist()
    # get the information of the pixel density
    info = {}
    for i, uid in enumerate(tqdm(uid_collection)):
        dr_bld, dr_int = df_bld.iloc[i], df_int.loc[uid]
        assert dr_bld["uid"] == uid, f"UID mismatch: {uid} in df_bld."
        info[uid] = {
            "index": int(i),  # index in the dataframe
            "lon": dr_bld["lon"],
            "lat": dr_bld["lat"],
            "img_shape": img_shape,
            "fov_shape": get_fov_shape(dr_bld, scaling),
            "intersect": dr_int["intersection"],
        }
    
    # save the information to a json file
    with open(fp_out, "w") as f:
        json.dump(info, f, indent = 4)


# ----------------------------------------------------------------------- #
# calculate the shape of the field of view (FOV)
def get_fov_shape(df, scaling, standardize = False):

    # get the height and width of the bounding box
    [h, w] = df[["bbox_height", "bbox_width"]].values.astype(float)
    # determine the side length
    if standardize:
        side_length = 64
        while side_length <= max(h, w) * scaling:
            side_length *= 2
    else:
        side_length = max(h, w) * scaling
    # convert the side length to integer
    side_length = int(side_length)
    # return the side length
    return f"{side_length}x{side_length}"


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--img_shape", type = str, default = "256x256",
                        help = "image shape")
    parser.add_argument("--scaling", type = float, default = 2.0,
                        help = "scaling factor for the bounding box")
    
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
    set_metadata(config, args)