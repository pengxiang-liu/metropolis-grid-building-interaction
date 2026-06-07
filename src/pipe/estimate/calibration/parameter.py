# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script calibrates the estimated parameters for all the buildings of 
the city with the ground truth data.
"""

import os
import configparser
import argparse
import json
import numpy as np
import pandas as pd

from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# adjust building parameters
def calibrate_building_parameter(config, args):

    print("Calibrating the inferred parameters...")
    export_inferred_parameters(config, args)
    print("Calibrating the adjusted parameters...")
    export_adjusted_parameters(config, args)


# ----------------------------------------------------------------------- #
# export parameters for all the buildings/times
def export_inferred_parameters(config, args):

    # get augments
    city = args.city
    num_workers = args.num_workers
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
    fp_est = os.path.join(fp_dir, "estimation")
    fp_inf = os.path.join(fp_est, "prediction", "inference")
    fp_dmp = os.path.join(fp_est, "calibration", "parameter")
    fp_out = os.path.join(fp_dmp, "building_params_inferred.csv")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # get the categories for the tasks
    category = {}
    for x in ["use_type", "construction_year"]:
        fp = os.path.join(fp_std, f"{x}.csv")
        df = pd.read_csv(fp, dtype = str)
        category[x] = sorted(list(set(df[city].values)))
        if "unknown" in category[x]:
            category[x].remove("unknown")
    
    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)
    
    # get all the buildings
    df_bld = pd.read_csv(fp_bld, index_col = 0, dtype = str)
    
    # iterate through all the buildings
    uid_collection = df_bld["uid"].tolist()
    data = {}
    if max_workers == 1:
        for uid in tqdm(uid_collection):
            ret = process_uid(fp_inf, uid, category)
            if ret:
                data[uid] = {k: v for k, v in ret.items() if k != "uid"}
    else:
        with ThreadPoolExecutor(max_workers = max_workers) as executor:
            f = [executor.submit(process_uid, fp_inf, uid, category)
                for uid in uid_collection]
            for future in tqdm(as_completed(f), total = len(f)):
                ret = future.result()
                if ret:
                    uid = ret["uid"]
                    data[uid] = {k: v for k, v in ret.items() if k != "uid"}
    # re-order the data
    re_ordered_data = []
    for uid in tqdm(uid_collection):
        assert uid in data, "Missing data for UID: {}".format(uid)
        re_ordered_data.append(data[uid])

    # convert to dataframe
    df_out = pd.DataFrame(re_ordered_data)
    df_out.index = uid_collection
    df_out.to_csv(fp_out, index = True)


# ----------------------------------------------------------------------- #
# export adjusted parameters for all the buildings/times
def export_adjusted_parameters(config, args):

    # get augments
    city = args.city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
    fp_cat = os.path.join(fp_pre, "category", "categorized_building.json")
    fp_dmp = os.path.join(fp_dir, "estimation", "calibration", "parameter")
    fp_bpi = os.path.join(fp_dmp, "building_params_inferred.csv")
    fp_out = os.path.join(fp_dmp, "building_params_adjusted.csv")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # load the category
    with open(fp_cat, "r") as f:
        categorized_building = json.load(f)
    
    # load the data
    df_bld = pd.read_csv(fp_bld, index_col = 0, dtype = str)
    df_bpi = pd.read_csv(fp_bpi, index_col = 0, dtype = str)

    # adjust the parameters
    data = []
    for i in tqdm(range(len(df_bld))):
        dr_bld = df_bld.iloc[i]
        dr_bpi = df_bpi.iloc[i]
        uid_combo = [dr_bld["uid"], dr_bpi.name]
        assert len(list(set(uid_combo))) == 1, "Mismatched UID"
        uid = uid_combo[0]
        row = {"use_type": None, "construction_year": None, "height": None}
        for k in ["use_type", "construction_year"]:
            v_truth = categorized_building[uid][k]["standard"]
            v_guess = dr_bpi[k]
            row[k] = v_truth if v_truth != "unknown" else v_guess
        for k in ["height"]:
            h_guess = max(3, float(dr_bpi[k]))
            h_truth = categorized_building[uid][k]["original"]
            if isinstance(h_truth, str):
                if any([h_truth.startswith(x) for x in ["#", "~"]]):
                    h_truth = h_truth[1:]
            h = float(h_truth) if h_truth != "unknown" else h_guess
            a = float(dr_bld["area"])
            if h_truth == "unknown" and h >= 25:
                if a >= 3000:
                    h = 24.0
                if a >= 1000 and row["use_type"] == "factory":
                    h = 18.0
            row[k] = h
        # fix site under construction
        if categorized_building[uid]["use_type"]["original"] == "construction":
            row["use_type"] = "residential" if h >= 24 else "mercantile"
            row["construction_year"] = "STANDARD8"
        # update data
        data.append(row)

    # convert to dataframe
    df_out = pd.DataFrame(data)
    df_out.index = df_bld["uid"].tolist()
    df_out.to_csv(fp_out, index = True)


# ----------------------------------------------------------------------- #
# worker for parallel processing
def process_uid(fp_inf, uid, category):
    """Process a single UID to extract parameters."""
    try:
        fp_npz = os.path.join(fp_inf, uid + ".npz")
        with np.load(fp_npz, allow_pickle = True) as f:
            baseline_data = f["baseline"].item()
            ut = baseline_data["ut"]
            cy = baseline_data["cy"]
            ht = baseline_data["ht"]
        # map to the category
        result = {
            "uid": uid,
            "use_type": category["use_type"][np.argmax(ut)],
            "construction_year": category["construction_year"][np.argmax(cy)],
            "height": np.round(ht[0], 2)
        }
        # return
        return result
    except Exception as e:
        print(f"Error processing {uid}: {e}")
        return None