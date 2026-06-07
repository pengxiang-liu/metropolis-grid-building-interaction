# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script gets the ground truth of building attributes for the project.
"""

import os
import json
import pandas as pd

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# get original building parameters
def get_original_parameters(config, args, uid_collection):

    # get the arguments
    city = args.city  # city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_cat = os.path.join(fp_pre, "category", "categorized_building.json")
    fp_dmp = os.path.join(fp_dir, "annotation", "inquiry")
    fp_out = os.path.join(fp_dmp, "original.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # load the categorization
    with open(fp_cat, "r") as f:
        categorized_building = json.load(f)
    
    # get the original data
    data, columns = [], ["use_type", "construction_year", "height"]
    for uid in tqdm(uid_collection):
        assert uid in categorized_building, f"{uid} not found!"
        attr = categorized_building[uid]
        d1 = {"uid": uid}
        d2 = {c: attr[c]["original"] for c in columns}
        data.append({**d1, **d2})
    df = pd.DataFrame(data)
    df.to_csv(fp_out, index = True)


# ----------------------------------------------------------------------- #
# get standard building parameters
def get_standard_parameters(config, args, uid_collection):

    # get the arguments
    city = args.city  # city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_cat = os.path.join(fp_pre, "category", "categorized_building.json")
    fp_dmp = os.path.join(fp_dir, "annotation", "inquiry")
    fp_out = os.path.join(fp_dmp, "standard.csv")
    for f in [fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # load the categorization
    with open(fp_cat, "r") as f:
        categorized_building = json.load(f)
    
    # get the standard data
    data, columns = [], ["use_type", "construction_year", "height"]
    for uid in tqdm(uid_collection):
        assert uid in categorized_building, f"{uid} not found!"
        attr = categorized_building[uid]
        d1 = {"uid": uid}
        d2 = {c: attr[c]["standard"] for c in columns}
        data.append({**d1, **d2})
    df = pd.DataFrame(data)
    df.to_csv(fp_out, index = True)