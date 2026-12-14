# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script builds the expert framework for estimating the demand 
flexibility of buildings.
"""

import os
import configparser
import argparse
import tempfile
import shutil
import json
import numpy as np
import pandas as pd

from tqdm import tqdm
from itertools import product
from zipfile import ZipFile
from kmedoids import KMedoids
from concurrent.futures import (
    ThreadPoolExecutor, ProcessPoolExecutor, as_completed
)
from .simulator import simulate_expert

ENERGY_COLUMNS = {
    "GRID": ["GRID"],
    "FUEL": ["BIOGAS", "COAL", "DRYBIOMASS", "HYDROGEN", "NATURALGAS",
             "OIL", "WETBIOMASS", "WOOD"]
}


# ----------------------------------------------------------------------- #
# build expert framework
def build_expert_framework(config, args):

    # get the arguments
    city = args.city  # city
    num_workers = args.num_workers  # parallel workers
    preferences = args.preferences  # operating modes
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_imm = os.path.join(fp_pre, "imagery", "metadata.json")
    fp_dmp = os.path.join(fp_dir, "estimation", "expertise")
    fp_dts = os.path.join(fp_dmp, "dataset")
    fp_exp = os.path.join(fp_dmp, "expert")
    fp_ref = os.path.join(fp_exp, "reference.json")
    for f in [fp_dts, fp_exp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)
    # limit to 8 workers maximum for file I/O intensive tasks
    max_workers = min(max_workers, 8)

    # load the metadata of the imagery
    with open(fp_imm, "r") as f:
        meta = json.load(f)

    # create dataset
    print("Creating dataset with filtered UIDs ...")
    uid_information = {}
    if all([
        os.path.exists(os.path.join(fp_dts, k + ".json"))
        for k in ["train", "valid"]
    ]):
        for k in ["train", "valid"]:
            with open(os.path.join(fp_dts, k + ".json"), "r") as f:
                uid_information.update(json.load(f))
    else:
        for k, v in filter_buildings(config, args, keeping = 0.5).items():
            with open(os.path.join(fp_dts, k + ".json"), "w") as f:
                json.dump(v, f, indent = 4)
            uid_information.update(v)

    # locate the cluster centers based on building attributes and geometry
    print("Locating cluster centers ...")
    if os.path.exists(fp_ref):
        with open(fp_ref, "r") as f:
            clusters = json.load(f)
    else:
        clusters = locate_cluster_center(config, args, uid_information)
        with open(fp_ref, "w") as f:
            json.dump(clusters, f, indent = 4)

    # rerun only the selected experts in typical mode with thermal results
    print("Simulating selected experts with technical results ...")
    tasks = {}
    for key, cluster in clusters.items():
        ut, cy = eval(key)
        for i, uid in enumerate(cluster["uid"]):
            tasks.setdefault((ut, cy, uid), []).append(i)
    completed = {}
    if max_workers == 1:
        for task, indices in tqdm(tasks.items()):
            completed[task] = simulate_expert(config, args, *task, indices)
    else:
        with ProcessPoolExecutor(max_workers = max_workers) as e:
            f = {e.submit(simulate_expert, config, args, *task, indices): task
                 for task, indices in tasks.items()}
            for future in tqdm(as_completed(f), total = len(f)):
                completed[f[future]] = future.result()

    # export building load profiles
    print("Exporting building load profiles ...")
    for (_, _, uid), fp_scn in completed.items():
        if uid != "PT2":
            source = os.path.join(
                fp_scn, "outputs", "data", "analysis", "typical",
                "correction", "corr_final_energy.csv"
            )
            export_building_loads(
                config, args, meta, "typical", uid, source
            )
    for mode in preferences:
        if max_workers == 1:
            for uid in tqdm(uid_information):
                export_building_loads(config, args, meta, mode, uid)
        else:
            with ThreadPoolExecutor(max_workers = max_workers) as e:
                f = [e.submit(export_building_loads, config, args,
                              meta, mode, uid)
                        for uid in uid_information]
                for future in tqdm(as_completed(f), total = len(f)):
                    future.result()

    # create the expert library
    print("Creating expert library ...")
    for key, cluster in tqdm(clusters.items()):
        fp_npz = os.path.join(fp_exp, f"expert_{cluster['ind']}.npz")
        if os.path.exists(fp_npz):
            continue
        expert = create_expert_library(
            config, args, key, cluster, uid_information
        )
        # save the data
        np.savez(fp_npz, **expert)


# ----------------------------------------------------------------------- #
# filter the buildings based on the deviation and GFA
def filter_buildings(config, args, keeping = 0.5):

    # get the arguments
    city = args.city  # city
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_par = os.path.join(fp_dir, "annotation", "parameter.json")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_sam = os.path.join(fp_pre, "dataset", "sampled")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")

    # load the parameters
    with open(fp_par, "r") as f:
        para = json.load(f)

    df_bld = pd.read_csv(fp_bld, index_col = 0, dtype = str)
    dc_bld = dict(zip(df_bld["uid"], df_bld["area"]))

    # process the training and validation stages
    uid_stage = {}
    for stage in ["train", "valid"]:
        # retrieve the original uid collection
        with open(os.path.join(fp_sam, stage + ".json"), "r") as f:
            data = json.load(f)
        uid_vector = {uid: np.linalg.norm(eval(para[uid]["deviation"]))
                      for uid in data.keys()}
        uid_sorted = sorted(uid_vector.items(), key = lambda x: x[1],
                            reverse = False)
        # filter
        uid_filter = []
        for uid, _ in uid_sorted:
            gfa = float(dc_bld[uid]) * float(para[uid]["height"])
            if gfa >= 1e2 and gfa <= 1e6:
                uid_filter.append(uid)
            if len(uid_filter) >= int(len(uid_sorted) * keeping):
                break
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
        uid_stage[stage] = info

    # return
    return uid_stage


# ----------------------------------------------------------------------- #
# export building load profiles
def export_building_loads(config, args, meta, mode, uid, source = None):

    # get the arguments
    city = args.city
    load_scale = args.load_scale
    cn = next(tempfile._get_candidate_names())
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_tmp = os.path.join(config.get("path", ".tmp"), "trash", cn)
    fp_zip = os.path.join(fp_dir, "simulation", mode, f"{uid}.zip")
    fp_csv = os.path.join(fp_tmp, "corr_final_energy.csv")
    fp_est = os.path.join(fp_dir, "estimation")
    fp_dmd = os.path.join(fp_est, "expertise", "demand")
    fp_dmp = os.path.join(fp_dmd, uid)
    if all([
        os.path.exists(os.path.join(fp_dmp, f"{mode}_{x}.csv"))
        for x in ["actual", "scaled"]
    ]):
        return
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)

    # extract the zip file
    if source is None:
        with ZipFile(fp_zip, "r") as z:
            fp_src = (f"outputs/data/analysis/{mode}/correction/"
                      "corr_final_energy.csv")
            with z.open(fp_src) as f:
                with open(fp_csv, "wb") as g:
                    shutil.copyfileobj(f, g)
    else:
        fp_csv = source

    # scale factor shared with inference
    fov_shape = meta[uid]["fov_shape"]
    fov_scale = np.prod(fov_shape.split("x"), dtype = float) * load_scale

    # get the actual data
    df = pd.read_csv(fp_csv)
    load_curve = {}
    for k, v in ENERGY_COLUMNS.items():
        load_curve[k] = df.reindex(
            columns = [i + "_kWh" for i in v], fill_value = 0
        ).sum(axis = 1).values

    # filter small values
    load_curve["GRID"] = (load_curve["GRID"] * (load_curve["GRID"] > 1e-2))
    load_curve["FUEL"] = (load_curve["FUEL"] * (load_curve["FUEL"] > 1e-2))
    df_actual = pd.DataFrame(load_curve).round(4)

    # get the scaled data
    data_scaled = {k: v / fov_scale for k, v in load_curve.items()}
    df_scaled = pd.DataFrame(data_scaled).round(4)

    # save the data
    df_actual.to_csv(os.path.join(fp_dmp, f"{mode}_actual.csv"),
                     index = True)
    df_scaled.to_csv(os.path.join(fp_dmp, f"{mode}_scaled.csv"),
                     index = True)
    shutil.rmtree(fp_tmp)


# ----------------------------------------------------------------------- #
# cluster by building attribute and geometry
def locate_cluster_center(config, args, uid_information):

    # get the arguments
    city = args.city  # city
    num_experts = args.num_experts  # number of experts to build
    # set the path
    fp_std = os.path.join(config.get("path", "misc"), "standardization")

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

    # clustering based on geometry (latent features)
    clusters = {}
    for n, (c, uid_list) in enumerate(categorized_uid.items()):
        clusters[c] = {"ind": n, "uid": []}
        n_buildings = len(uid_list)
        match n_buildings:
            case _ if n_buildings == 0:
                clusters[c]["uid"] = []
            case _ if n_buildings >= 1 and n_buildings < num_experts:
                clusters[c]["uid"] = [
                    uid_list[i] for i in range(n_buildings)
                ]
            case _ if n_buildings >= num_experts:
                features = [eval(uid_information[uid]["footprint"])
                            for uid in uid_list]
                km = KMedoids(
                    n_clusters = num_experts, metric = "euclidean",
                    method = "fasterpam", max_iter = 100, random_state = 42
                )
                km.fit(np.asarray(features))
                clusters[c]["uid"] = [
                    uid_list[i] for i in km.medoid_indices_
                ]
        clusters[c]["uid"] += ["PT2"] * (
            num_experts - len(clusters[c]["uid"])
        )

    # return
    return clusters


# ----------------------------------------------------------------------- #
# create the expert library
def create_expert_library(config, args, key, cluster, uid_information):

    # get the arguments
    city = args.city
    num_experts = args.num_experts
    preferences = args.preferences
    load_scale = args.load_scale
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "estimation", "expertise")

    expert = {}
    for mode in preferences:
        expert[mode] = {}
        # normalize the PT2 prototype using a 60 m FOV and 18 m height
        if "PT2" in cluster["uid"]:
            ut, cy = eval(key)
            if mode == "typical":
                ind = cluster["uid"].index("PT2")
                fp = os.path.join(fp_dmp, "cea", f"{ut}_{cy}", f"R{ind}")
            else:
                fp = os.path.join(
                    fp_dir, "preparation", "prototype", "PT2",
                    f"{ut}_{cy}", mode
                )
            fp = os.path.join(
                fp, "outputs", "data", "analysis", mode, "correction",
                "corr_final_energy.csv"
            )
            df = pd.read_csv(fp)
            prototype = {}
            for c, v in ENERGY_COLUMNS.items():
                ld = df.reindex(
                    columns = [i + "_kWh" for i in v], fill_value = 0
                ).sum(axis = 1).values
                prototype[c] = ld * (ld > 1e-2) / (
                    60 * 60 * load_scale * 18
                )
        for c in ["GRID", "FUEL"]:
            data = np.zeros((num_experts, 8760), dtype = np.float32)
            for i, uid in enumerate(cluster["uid"]):
                if uid == "PT2":
                    data[i] += prototype[c]
                else:
                    fp = os.path.join(
                        fp_dmp, "demand", uid, f"{mode}_scaled.csv"
                    )
                    df = pd.read_csv(fp, index_col = 0)
                    ld = df[c].values.flatten()
                    data[i] += ld / uid_information[uid]["height"]
            expert[mode][c.lower()] = data

    # return
    return expert
