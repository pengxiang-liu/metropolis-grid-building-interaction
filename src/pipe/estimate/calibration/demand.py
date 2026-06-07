# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script calibrates the estimated demand for all the buildings of 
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
# legacy predictor class
class legacy_predictor(object):

    def __init__(self, config, args):
        # get augments
        city = args.city
        preferences = args.preferences
        # set the path
        fp_dir = os.path.join(config.get("path", "data"), city)
        fp_pre = os.path.join(fp_dir, "preparation")
        fp_pro = os.path.join(fp_pre, "prototype")
        fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
        fp_est = os.path.join(fp_dir, "estimation")
        fp_dat = os.path.join(fp_est, "prediction", "expertise", "dataset")
        fp_exp = os.path.join(fp_est, "prediction", "expertise", "expert")
        fp_dmd = os.path.join(fp_est, "prediction", "expertise", "demand")
        fp_jsn = os.path.join(fp_exp, "reference.json")

        # load the data
        df_bld = pd.read_csv(fp_bld, index_col = 0, dtype = str)
        dc_bld = dict(zip(df_bld["uid"], df_bld["area"]))

        # get the information of unique building IDs
        uid_database = {}
        for n in ["train", "valid"]:
            with open(os.path.join(fp_dat, n + ".json"), "r") as f:
                data = json.load(f)
            uid_database = uid_database | data
        # update the building area information
        for uid in uid_database.keys():
            uid_database[uid]["area"] = float(dc_bld[uid])

        # load the expert library
        with open(fp_jsn, "r") as f:
            expert_library = json.load(f)
        
        # define the prototype
        prototype = {tp: {} for tp in ["Type_1", "Type_2", "Type_3"]}
        for tp in tqdm(prototype.keys()):
            df = pd.read_csv(os.path.join(
                fp_pro, tp, "assembly_STANDARD1", "baseline", "outputs",
                "data", "demand", "Total_demand.csv"
            ))
            volume = round(df["GFA_m2"].values[0] * 3)
            for key in tqdm(expert_library.keys(), leave = False):
                prototype[tp][key] = {}
                for mode in preferences:
                    fp = os.path.join(
                        fp_pro, tp, "_".join(list(eval(key))), mode, 
                        "outputs", "data", "demand", 
                        "Total_demand_hourly.csv"
                    )
                    df = pd.read_csv(fp)
                    v_grid = df["GRID_kWh"].values
                    v_fuel = df["QH_sys_kWh"].values
                    if df["GRID_hs_kWh"].sum() > 0:
                        v_fuel = v_fuel - df["Qhs_sys_kWh"].values
                    if df["GRID_ww_kWh"].sum() > 0:
                        v_fuel = v_fuel - df["Qww_sys_kWh"].values
                    ld = {}
                    ld["x"] = volume
                    ld["y"] = np.sum([v_grid, v_fuel])
                    ld["z"] = np.hstack([v_grid, v_fuel])
                    prototype[tp][key][mode] = ld
        
        # define the predictor
        predictor = {}
        for key, val in tqdm(expert_library.items()):
            predictor[key] = {}
            for mode in preferences:
                predictor[key][mode] = None
                if len(val["uid"]) <= 2:
                    continue
                x, y, z = [], [], []  # volume, total demand, load curve
                for uid in val["uid"]:
                    uid_data = uid_database[uid]
                    fp = os.path.join(fp_dmd, uid, f"{mode}_actual.csv")
                    df = pd.read_csv(fp, index_col = 0)
                    x.append(uid_data["height"] * uid_data["area"])
                    y.append(df[["GRID", "FUEL"]].to_numpy().sum())
                    z.append(df[["GRID", "FUEL"]].values.T.flatten())
                # correlation
                x, y, z = np.array(x), np.array(y), np.array(z)
                pearson = np.corrcoef(x, y)[0, 1]
                if pearson >= 0.7:  # strong correlation
                    # check validation
                    slope, intercept = np.polyfit(x, y, 1)
                    for tp in prototype.keys():
                        ld = prototype[tp][key][mode]
                        v1 = slope * ld["x"] + intercept
                        v2 = ld["y"]
                        if np.isclose(v1, v2, rtol = 0.15):
                            # update coefficient
                            coef = np.mean(z / x[:, None], axis = 0)
                            predictor[key][mode] = coef
                            break
        
        # fill in the missing predictor with prototype information
        for key, val in expert_library.items():
            for mode in preferences:
                if predictor[key][mode] is None:
                    z, x = [], []
                    for tp in prototype.keys():
                        ld = prototype[tp][key][mode]
                        z.append(ld["z"])
                        x.append(ld["x"])
                    z, x = np.array(z), np.array(x)
                    predictor[key][mode] = np.mean(z / x[:, None], axis = 0)
        
        # save the predictor
        self.predictor = predictor

    def predict(self, key, area, height):
        assert key in self.predictor.keys(), "Unknown key"
        gfa = float(area) * float(height)
        ld = []
        for mode in self.predictor[key].keys():
            coef = self.predictor[key][mode]
            ld.append(coef * gfa)
        return np.array(ld).T


# ----------------------------------------------------------------------- #
# main function
def calibrate_building_demand(config, args):

    # get augments
    city = args.city
    num_workers = args.num_workers
    preferences = args.preferences
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
    fp_cal = os.path.join(fp_dir, "estimation", "calibration")
    fp_par = os.path.join(fp_cal, "parameter")
    fp_bpi = os.path.join(fp_par, "building_params_inferred.csv")
    fp_bpa = os.path.join(fp_par, "building_params_adjusted.csv")
    fp_dmp = os.path.join(fp_cal, "demand")
    if not os.path.exists(fp_dmp):
        os.makedirs(fp_dmp)
    
    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)
    
    # load the data
    df_bld = pd.read_csv(fp_bld, index_col = 0, dtype = str)
    df_bpi = pd.read_csv(fp_bpi, index_col = 0, dtype = str)
    df_bpa = pd.read_csv(fp_bpa, index_col = 0, dtype = str)

    # create legacy predictor
    predictor = legacy_predictor(config, args)

    # create uid information
    uid_information = {}
    for i in tqdm(range(len(df_bld))):
        dr_bld = df_bld.iloc[i]
        dr_bpi = df_bpi.iloc[i]
        dr_bpa = df_bpa.iloc[i]
        uid_combo = [dr_bld["uid"], dr_bpi.name, dr_bpa.name]
        assert len(list(set(uid_combo))) == 1, "Mismatched UID"
        uid = uid_combo[0]
        uid_information[uid] = {}
        # parameters
        k_inferred, k_adjusted = [], []
        for k in ["use_type", "construction_year", "height"]:
            k_inferred.append(dr_bpi[k])
            k_adjusted.append(dr_bpa[k])
        uid_information[uid] = {
            "k_inferred": "+".join(k_inferred),
            "k_adjusted": "+".join(k_adjusted),
            "area": float(dr_bld["area"]),
        }
    
    # iterate through all the buildings
    if max_workers == 1:
        for uid, info in uid_information.items():
            process_building(fp_dir, uid, info, predictor, preferences)
    else:
        with ThreadPoolExecutor(max_workers = max_workers) as e:
            # submit all tasks
            f = [e.submit(process_building, fp_dir, uid, info, 
                          predictor, preferences) 
                 for uid, info in uid_information.items()]
            # process results as they complete
            for _ in tqdm(as_completed(f), total = len(uid_information)):
                pass


# ----------------------------------------------------------------------- #
# helper function to process a single building
def process_building(fp_dir, uid, info, predictor, preferences):
    """Process a single building to get its load data."""
    # set path
    fp_est = os.path.join(fp_dir, "estimation")
    fp_npz = os.path.join(fp_est, "prediction", "inference", uid + ".npz")
    fp_out = os.path.join(fp_est, "calibration", "demand", uid + ".npz")

    # check information
    k_inferred = info["k_inferred"].split("+")
    k_adjusted = info["k_adjusted"].split("+")
    area = info["area"]

    # accurate inference of UT and CY, and non-negative height
    if k_inferred[0:2] == k_adjusted[0:2] and float(k_inferred[2]) >= 0:
        h_inferred = max(3, float(k_inferred[2]))
        h_adjusted = max(3, float(k_adjusted[2]))
        h_factor = h_adjusted / h_inferred
        with np.load(fp_npz, allow_pickle = True) as data:
            ld = [data[mode].item()["ld"] for mode in preferences]
        ld = np.array(ld).T * h_factor
    # significant adjustment of UT and/or CY, re-predict the load
    else:
        key = f"('{k_adjusted[0]}', '{k_adjusted[1]}')"
        h = float(k_adjusted[2])
        a = float(area)
        ld = predictor.predict(key, a, h)
    
    # sort
    #   there is a very small probability that efficient (wasteful) 
    #   mode has a higher (lower) demand than baseline mode, so we 
    #   need to sort the date to ensure the rationality of the data. 
    #   Further investigation is needed to find out the reason.
    ld = np.sort(ld, axis = 1)
    # change the unit from kWh to MWh
    ld = ld / 1e3
    # adjust the load by height factor
    ld = np.round(ld, 4)
    # save the results
    column = ["efficient", "baseline", "wasteful"]
    demand = {mode: ld[:, i] for i, mode in enumerate(column) 
              if mode in preferences}
    np.savez_compressed(fp_out, **demand)