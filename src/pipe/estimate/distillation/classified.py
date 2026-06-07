# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script retrieves the classified load curve for all the buildings 
of the city.
"""

import os
import json
import configparser
import argparse
import numpy as np
import pandas as pd

from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# get load curve by building type and construction year
def distill_classified_load_curve(config, args):

    # get augments
    city = args.city
    num_workers = args.num_workers
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_bld = os.path.join(fp_dir, "preparation", "parameter", "building.csv")
    fp_est = os.path.join(fp_dir, "estimation")
    fp_par = os.path.join(fp_est, "calibration", "parameter")
    fp_bpa = os.path.join(fp_par, "building_params_adjusted.csv")
    fp_dmp = os.path.join(fp_est, "distillation", "classified")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)
    max_workers = min(max_workers, 1)  # limit to 1 cpu core for stability

    # get all the buildings
    df_bld = pd.read_csv(fp_bld, index_col = 0, dtype = str)
    df_bpa = pd.read_csv(fp_bpa, index_col = 0, dtype = str)

    # get the categories for the tasks
    category = {}
    for x in ["use_type", "construction_year"]:
        fp = os.path.join(fp_std, f"{x}.csv")
        df = pd.read_csv(fp, dtype = str)
        category[x] = sorted(list(set(df[city].values)))
        if "unknown" in category[x]:
            category[x].remove("unknown")
    
    # initialize the demand dictionary
    demand = {"grid": {}, "fuel": {}}
    for ut in category["use_type"]:
        for cy in category["construction_year"]:
            demand["grid"][(ut, cy)] = np.zeros((8760, len(preferences)))
            demand["fuel"][(ut, cy)] = np.zeros((8760, len(preferences)))

    # create uid information
    uid_info = {}
    for i in range(len(df_bpa)):
        ut = df_bpa.iloc[i]["use_type"]
        cy = df_bpa.iloc[i]["construction_year"]
        uid_info[df_bpa.index[i]] = (ut, cy)

    # iterate through all the buildings
    print("Start processing classified load curve...")
    uid_collection = df_bld["uid"].tolist()
    if max_workers == 1:
        for uid in tqdm(uid_collection):
            uid, ld = process_building(fp_dir, uid, preferences)
            demand["grid"][uid_info[uid]] += ld[:8760, :]
            demand["fuel"][uid_info[uid]] += ld[8760:, :]
    else:
        with ProcessPoolExecutor(max_workers = max_workers) as e:
            f = [e.submit(process_building, fp_dir, uid, preferences)
                 for uid in uid_collection]
            for future in tqdm(as_completed(f), total = len(f)):
                uid, ld = future.result()
                demand["grid"][uid_info[uid]] += ld[:8760, :]
                demand["fuel"][uid_info[uid]] += ld[8760:, :]
    
    # save the demand data
    col_order = ["efficient", "baseline", "wasteful"]
    col_names = [i + " (MWh)" for i in col_order if i in preferences]
    new_index = pd.date_range(start = '2025-01-01', periods = 8760, 
                              freq = 'h')
    for tech in demand.keys():
        for (ut, cy), v in demand[tech].items():
            fp = os.path.join(fp_dmp, f"{tech.upper()}_{ut}_{cy}.csv")
            df = pd.DataFrame(v, columns = col_names)
            df = df.round(4)  # round the values to 4 decimal places
            df.index = new_index  # assign the new index
            df.to_csv(fp, index = True)


# ----------------------------------------------------------------------- #
# worker function for parallel processing
def process_building(fp_dir, uid, preferences):
    """Process a single building to get its load data."""
    fp_est = os.path.join(fp_dir, "estimation")
    fp_npz = os.path.join(fp_est, "calibration", "demand", uid + ".npz")
    with np.load(fp_npz, allow_pickle = True) as data:
        ld = [data[mode] for mode in preferences]
    return uid, np.array(ld).T