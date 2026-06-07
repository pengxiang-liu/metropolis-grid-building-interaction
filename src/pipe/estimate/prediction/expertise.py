# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

import os
import configparser
import argparse
import tempfile
import shutil
import json
import numpy as np
import pandas as pd

from tqdm import tqdm
from zipfile import ZipFile
from itertools import product
from concurrent.futures import ThreadPoolExecutor, as_completed
from sklearn.metrics import pairwise_distances
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.utils.validation import check_array, check_is_fitted


# ----------------------------------------------------------------------- #
# K-Medoids clustering algorithm
class KMedoids(BaseEstimator, ClusterMixin):
    """
    K-Medoids clustering algorithm implementation
    Args
        n_clusters: int, number of clusters
        max_iter: int, maximum number of iterations
        random_state: int, random seed
    Returns
        self: KMedoids object
    """
    
    def __init__(self, n_clusters = 3, max_iter = 100, random_state = 42):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
    
    def fit(self, X):
        """Train the K-Medoids model"""
        # input validation
        X = check_array(X)
        # set random seed
        np.random.seed(self.random_state)
        
        # initialize medoids - randomly select n_clusters samples as 
        # initial centers
        n_samples = X.shape[0]
        self.medoid_indices_ = np.random.choice(n_samples, self.n_clusters, 
                                                replace = False)
        self.medoids_ = X[self.medoid_indices_]
        
        # compute distance matrix
        distances = pairwise_distances(X)
        for _ in range(self.max_iter):
            # assign samples to the nearest medoid
            labels = np.argmin(distances[self.medoid_indices_], axis = 0)
            # update medoids
            new_medoid_indices = np.copy(self.medoid_indices_)
            for i in range(self.n_clusters):
                # Get all sample indices in current cluster
                cluster_indices = np.where(labels == i)[0]
                if len(cluster_indices) > 0:
                    # compute total distances between all points in the cluster
                    cluster_distances = distances[
                        np.ix_(cluster_indices, cluster_indices)
                    ]
                    total_distances = np.sum(cluster_distances, axis = 1)
                    # select the point with minimum total distance as the 
                    # new medoid
                    min_index = np.argmin(total_distances)
                    new_medoid_indices[i] = cluster_indices[min_index]
            # Check for convergence
            if np.array_equal(self.medoid_indices_, new_medoid_indices):
                break
            self.medoid_indices_ = new_medoid_indices
            self.medoids_ = X[self.medoid_indices_]
        
        self.labels_ = labels
        self.inertia_ = self._compute_inertia(distances)
        
        return self
    
    def _compute_inertia(self, distances):
        """Compute total distance (inertia)"""
        inertia = 0.0
        for i in range(self.n_clusters):
            cluster_indices = np.where(self.labels_ == i)[0]
            inertia += np.sum(
                distances[self.medoid_indices_[i], cluster_indices]
            )
        return inertia
    
    def predict(self, X):
        """Predict cluster labels for new samples"""
        check_is_fitted(self)
        X = check_array(X)
        distances = pairwise_distances(X, self.medoids_)
        return np.argmin(distances, axis = 1)


# ----------------------------------------------------------------------- #
# build expert database
def build_expert_database(config, args, keeping = 0.5):

    # get the arguments
    city = args.city  # city
    num_workers = args.num_workers  # number of workers for parallel processing
    preferences = args.preferences  # operating modes
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_bld = os.path.join(fp_dir, "preparation", "parameter", "building.csv")
    fp_sam = os.path.join(fp_dir, "preparation", "dataset", "sampled")
    fp_imm = os.path.join(fp_dir, "preparation", "imagery", "metadata.json")
    fp_par = os.path.join(fp_dir, "annotation", "parameters.json")
    fp_dmp = os.path.join(fp_dir, "estimation", "prediction", "expertise")
    fp_dts = os.path.join(fp_dmp, "dataset")
    fp_dmd = os.path.join(fp_dmp, "demand")
    fp_exp = os.path.join(fp_dmp, "expert")
    for f in [fp_dts, fp_dmd, fp_exp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    df_bld = pd.read_csv(fp_bld, index_col = 0, dtype = str)
    dc_bld = dict(zip(df_bld["uid"], df_bld["area"]))
    
    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)
    # limit to 8 workers maximum for file I/O intensive tasks
    max_workers = min(max_workers, 8)
    
    # load the parameters
    with open(fp_par, "r") as f:
        para = json.load(f)
    # load the metadata of the imagery
    with open(fp_imm, "r") as f:
        meta = json.load(f)

    # get the uids in datasets with lower deviation
    print("Filtering UIDs with lower deviation...")
    uid_information = {}
    for stage in ["train", "valid"]:
        # retrieve the original uid collection
        with open(os.path.join(fp_sam, stage + ".json"), "r") as f:
            data = json.load(f)
        uid_staged = {uid: np.linalg.norm(eval(para[uid]["deviation"]))
                      for uid in data.keys()}
        uid_sorted = sorted(uid_staged.items(), key = lambda x: x[1], 
                            reverse = False)
        # filter
        uid_filter = []
        for uid, _ in uid_sorted:
            gfa = float(dc_bld[uid]) * float(para[uid]["height"])
            if gfa >= 1e2 and gfa <= 1e6:
                uid_filter.append(uid)
            if len(uid_filter) >= int(len(uid_sorted) * keeping):
                break
        print(f"Deviation of the last filtered UID for {stage} stage:", 
              para[uid_filter[-1]]["deviation"])
        # save the uids
        info = {}
        for uid in tqdm(uid_filter):
            info[uid] = {}
            for i in ["use_type", "construction_year"]:
                info[uid][i] = para[uid][i].split(" ")[0]
            for i in ["height"]:
                info[uid][i] = float(para[uid][i])
            for i in ["footprint"]:
                info[uid][i] = para[uid][i]
        with open(os.path.join(fp_dts, stage + ".json"), "w") as f:
            json.dump(info, f, indent = 4)
        # update the uid information
        uid_information.update(info)

    # export load demand for each uid
    print("Exporting load demand...")
    for mode in preferences:
        if max_workers == 1:
            for uid in tqdm(uid_information):
                export_load_demand(config, args, meta, mode, uid)
        else:
            with ThreadPoolExecutor(max_workers = max_workers) as tpe:
                f = [tpe.submit(export_load_demand, config, args, meta, mode, uid) 
                     for uid in uid_information]
                for future in tqdm(as_completed(f), total = len(f)):
                    future.result()
    
    # select the experts using K-Medoids clustering
    print("Exporting experts using K-Medoids clustering...")
    export_experts(config, args, uid_information)


# ----------------------------------------------------------------------- #
# export load demand
def export_load_demand(config, args, meta, mode, uid):

    # get augments
    city = args.city
    cn = next(tempfile._get_candidate_names())
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", cn)
    fp_zip = os.path.join(fp_dir, "simulation", mode, f"{uid}.zip")
    fp_csv = os.path.join(fp_tmp, "Total_demand_hourly.csv")
    fp_dmd = os.path.join(fp_dir, "estimation", "prediction", "expertise", "demand")
    fp_dmp = os.path.join(fp_dmd, uid)
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if all([os.path.exists(os.path.join(fp_dmp, f"{mode}_{x}.csv")) 
            for x in ["actual", "scaled"]]):
        return
    
    # extract the zip file
    with ZipFile(fp_zip, "r") as z:
        with z.open("outputs/data/demand/Total_demand_hourly.csv") as f:
            with open(fp_csv, "wb") as g:
                shutil.copyfileobj(f, g)
    
    # scale factor (customizable)
    fov_shape = meta[uid]["fov_shape"]
    factor = np.prod(fov_shape.split("x"), dtype = float) / 5e3

    # get the actual data
    df = pd.read_csv(fp_csv)
    data_actual = {}
    data_actual["GRID"] = df["GRID_kWh"].values
    data_actual["FUEL"] = df["QH_sys_kWh"].values
    if df["GRID_hs_kWh"].sum() > 0:
        data_actual["FUEL"] = data_actual["FUEL"] - df["Qhs_sys_kWh"].values
    if df["GRID_ww_kWh"].sum() > 0:
        data_actual["FUEL"] = data_actual["FUEL"] - df["Qww_sys_kWh"].values
    # filter small values
    data_actual["GRID"] = data_actual["GRID"] * (data_actual["GRID"] > 1e-2)
    data_actual["FUEL"] = data_actual["FUEL"] * (data_actual["FUEL"] > 1e-2)
    df_actual = pd.DataFrame(data_actual).round(4)

    # get the scaled data
    data_scaled = {k: v / factor for k, v in data_actual.items()}
    df_scaled = pd.DataFrame(data_scaled).round(4)

    # save the data
    df_actual.to_csv(os.path.join(fp_dmp, f"{mode}_actual.csv"), 
                     index = True)
    df_scaled.to_csv(os.path.join(fp_dmp, f"{mode}_scaled.csv"), 
                     index = True)


# ----------------------------------------------------------------------- #
# export experts
def export_experts(config, args, uid_information):

    # get the arguments
    city = args.city  # city
    num_experts = args.num_experts  # number of experts to build
    preferences = args.preferences  # operating modes
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_dmp = os.path.join(fp_dir, "estimation", "prediction", "expertise")
    fp_dmd = os.path.join(fp_dmp, "demand")
    fp_exp = os.path.join(fp_dmp, "expert")
    # create the expert directory if it does not exist
    for f in [fp_exp]:
        if not os.path.exists(f):
            os.makedirs(f)
    
    tasks = ["use_type", "construction_year"]
    # get the profiles of the tasks
    expertise = []
    for n, x in enumerate(tasks):
        fp = os.path.join(fp_std, f"{x}.csv")
        df = pd.read_csv(fp, dtype = str)
        expertise.append(sorted(list(set(df[city].values))))
        if "unknown" in expertise[n]:
            expertise[n].remove("unknown")
    categorized_uid = {str(i): [] for i in list(product(*expertise))}
    for uid, info in uid_information.items():
        key = str(tuple([info[i] for i in tasks]))
        assert key in categorized_uid, f"Invalid key: {key}"
        categorized_uid[key].append(uid)

    # check if the experts already exist
    if len(os.listdir(fp_exp)) == len(categorized_uid) + 1:
        return
    
    # clustering based on geometry (latent features)
    clusters = {}
    for n, (c, uid_list) in enumerate(categorized_uid.items()):
        clusters[c] = {"ind": n, "uid": []}
        n_buildings = len(uid_list)
        match n_buildings:
            case _ if n_buildings == 0:
                clusters[c]["uid"] = []
            case _ if n_buildings >= 1 and n_buildings < num_experts:
                clusters[c]["uid"] = [uid_list[i] for i in range(n_buildings)]
            case _ if n_buildings >= num_experts:
                features = [eval(uid_information[uid]["footprint"])
                            for uid in uid_list]
                km = KMedoids(n_clusters = num_experts)
                km.fit(features)
                clusters[c]["uid"] = [uid_list[i] for i in km.medoid_indices_]
    # save the clusters
    with open(os.path.join(fp_exp, "reference.json"), "w") as f:
        json.dump(clusters, f, indent = 4)

    # export the load demand of the buildings
    for cluster in tqdm(clusters.values()):
        expert = {}
        for mode in preferences:
            expert[mode] = {}
            for c in ["GRID", "FUEL"]:
                data = np.zeros((num_experts, 8760), dtype = np.float32)
                for i, uid in enumerate(cluster["uid"]):
                    fp = os.path.join(fp_dmd, uid, f"{mode}_scaled.csv")
                    df = pd.read_csv(fp, index_col = 0)
                    ld = df[c].values.flatten()
                    data[i] += ld / uid_information[uid]["height"]
                expert[mode][c.lower()] = data
        # save the data
        fp_npz = os.path.join(fp_exp, f"expert_{cluster['ind']}.npz")
        np.savez(fp_npz, **expert)