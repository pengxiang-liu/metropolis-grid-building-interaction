# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script retrieves the aggregated load curve for all the buildings 
of the city.
"""

import os
import configparser
import argparse
import numpy as np
import pandas as pd

from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# get load curve for all the buildings/times
def distill_aggregated_load_curve(config, args):

    # get augments
    city = args.city
    num_workers = args.num_workers
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
    fp_est = os.path.join(fp_dir, "estimation")
    fp_dmp = os.path.join(fp_est, "distillation", "aggregated")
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

    # initialize the dataframe
    grid_u_indexed = np.zeros((len(df_bld), len(preferences)))
    fuel_u_indexed = np.zeros((len(df_bld), len(preferences)))
    grid_t_indexed = np.zeros((8760, len(preferences)))
    fuel_t_indexed = np.zeros((8760, len(preferences)))

    # iterate through all the buildings
    uid_collection = df_bld["uid"].tolist()
    print("Start processing aggregated load curve...")
    uid_to_idx = {uid: i for i, uid in enumerate(uid_collection)}
    # iterate through all the buildings
    if max_workers == 1:
        for uid in tqdm(uid_collection):
            uid, ld = process_building(fp_dir, uid, preferences)
            # split
            ld_grid, ld_fuel = ld[:8760, :], ld[8760:, :]
            # update the data
            grid_u_indexed[uid_to_idx[uid], :] = np.sum(ld_grid, axis = 0)
            fuel_u_indexed[uid_to_idx[uid], :] = np.sum(ld_fuel, axis = 0)
            grid_t_indexed += ld_grid
            fuel_t_indexed += ld_fuel
    else:
        with ProcessPoolExecutor(max_workers = max_workers) as e:
            # Submit all tasks
            f = [e.submit(process_building, fp_dir, uid, preferences) 
                for uid in uid_collection]
            # Process results as they complete
            for future in tqdm(as_completed(f), total = len(f)):
                uid, ld = future.result()
                # split
                ld_grid, ld_fuel = ld[:8760, :], ld[8760:, :]
                # update the data
                grid_u_indexed[uid_to_idx[uid], :] = np.sum(ld_grid, axis = 0)
                fuel_u_indexed[uid_to_idx[uid], :] = np.sum(ld_fuel, axis = 0)
                grid_t_indexed += ld_grid
                fuel_t_indexed += ld_fuel

    # save the data_u_indexed
    data_u_indexed = {"grid": grid_u_indexed, "fuel": fuel_u_indexed}
    col_names = [i + " (MWh)" for i in preferences]
    new_index = uid_collection
    for k in data_u_indexed.keys():
        fp = os.path.join(fp_dmp, f"{k.upper()}_indexed_by_building.csv")
        df = pd.DataFrame(data_u_indexed[k], columns = col_names)
        df = df.round(4)  # round the values to 4 decimal places
        df.index = new_index  # assign the new index
        df.to_csv(fp, index = True)

    # save the data_t_indexed
    data_t_indexed = {"grid": grid_t_indexed, "fuel": fuel_t_indexed}
    new_index = pd.date_range(start = '2025-01-01', periods = 8760, 
                              freq = 'h')
    for k in data_t_indexed.keys():
        fp = os.path.join(fp_dmp, f"{k.upper()}_indexed_by_time.csv")
        df = pd.DataFrame(data_t_indexed[k], columns = col_names)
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