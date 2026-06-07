# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script retrieves the seasonal load curve for all the buildings 
of the city.
"""

import os
import configparser
import argparse
import numpy as np
import pandas as pd

from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# get load curve for all the buildings/times
def distill_seasonal_load_curve(config, args):

    # get augments
    city = args.city
    num_workers = args.num_workers
    preferences = args.preferences
    # set the path
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
    fp_est = os.path.join(fp_dir, "estimation")
    fp_dmp = os.path.join(fp_est, "distillation", "seasonal")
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
    df_cit = pd.read_csv(fp_cit, index_col = 0, dtype = str)
    df_bld = pd.read_csv(fp_bld, index_col = 0, dtype = str)

    # determine the hours for each season
    latitude = float(df_cit[df_cit["city_ascii"] == city]["lat"].values[0])
    date_series = pd.date_range(start = "2025-01-01 00:00:00", 
                                periods = 8760, freq = "h")
    hour_series = range(8760)
    mapper = pd.DataFrame({"date": date_series, "hour": hour_series})
    if latitude >= 0:
        month_of_season = {
            "spring": [3, 4, 5], "summer": [6, 7, 8], 
            "autumn": [9, 10, 11], "winter": [12, 1, 2]
        }
    else:
        month_of_season = {
            "spring": [9, 10, 11], "summer": [12, 1, 2], 
            "autumn": [3, 4, 5], "winter": [6, 7, 8]
        }
    hours_by_season = {}
    for season, months in month_of_season.items():
        index = mapper["date"].dt.month.isin(months)
        hours_by_season[season] = mapper[index]["hour"].tolist()

    # initialize the dataframe
    seasonal_grid = {season: np.zeros((len(df_bld), len(preferences))) 
                     for season in hours_by_season.keys()}
    seasonal_fuel = {season: np.zeros((len(df_bld), len(preferences))) 
                     for season in hours_by_season.keys()}

    # iterate through all the buildings
    uid_collection = df_bld["uid"].tolist()
    print("Start processing seasonal load curve...")
    uid_to_idx = {uid: i for i, uid in enumerate(uid_collection)}
    # iterate through all the buildings
    if max_workers == 1:
        for uid in tqdm(uid_collection):
            uid, ld = process_building(fp_dir, uid, preferences)
            # split
            ld_grid, ld_fuel = ld[:8760, :], ld[8760:, :]
            # update the data
            for s, hours in hours_by_season.items():
                grid_mask = np.isin(range(8760), hours)
                fuel_mask = np.isin(range(8760), hours)
                grid_data = np.sum(ld_grid[grid_mask, :], axis = 0)
                fuel_data = np.sum(ld_fuel[fuel_mask, :], axis = 0)
                seasonal_grid[s][uid_to_idx[uid], :] = grid_data
                seasonal_fuel[s][uid_to_idx[uid], :] = fuel_data
    else:
        with ThreadPoolExecutor(max_workers = max_workers) as e:
            # Submit all tasks
            f = [e.submit(process_building, fp_dir, uid, preferences) 
                for uid in uid_collection]
            # Process results as they complete
            for future in tqdm(as_completed(f), total = len(f)):
                uid, ld = future.result()
                # split
                ld_grid, ld_fuel = ld[:8760, :], ld[8760:, :]
                # update the data
                for s, hours in hours_by_season.items():
                    grid_mask = np.isin(range(8760), hours)
                    fuel_mask = np.isin(range(8760), hours)
                    grid_data = np.sum(ld_grid[grid_mask, :], axis = 0)
                    fuel_data = np.sum(ld_fuel[fuel_mask, :], axis = 0)
                    seasonal_grid[s][uid_to_idx[uid], :] = grid_data
                    seasonal_fuel[s][uid_to_idx[uid], :] = fuel_data

    # save the data
    data = {"grid": seasonal_grid, "fuel": seasonal_fuel}
    col_names = [i + " (MWh)" for i in preferences]
    new_index = uid_collection
    for k in data.keys():
        for s in data[k].keys():
            fp = os.path.join(fp_dmp, f"{k.upper()}_{s}.csv")
            df = pd.DataFrame(data[k][s], columns = col_names)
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