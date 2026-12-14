# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script aggregates building attributes, expert weights, and annual and
seasonal GRID/FUEL loads by building UID.
"""

import os
import configparser
import argparse
import warnings
import json
import hashlib
import sqlite3
import numpy as np
import pandas as pd

from tqdm import tqdm
from contextlib import ExitStack, closing
from functools import partial
from itertools import islice
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

from .anomaly import (
    LOAD_ANOMALY_SETTINGS, HEIGHT_LIMIT_SETTINGS, limit_building_height,
    detect_load_anomalies, save_load_anomalies, order_load_modes
)


# ----------------------------------------------------------------------- #
# aggregate the building information
def aggregate_building_info(config, args, weight_decimals = 4):
    """Save building attributes, expert weights and load totals by UID.

    Expert IDs use reference.json's group ind and zero-based slot.
    Sum weight * load from *_actual.csv or the group's PT2 prototype.
    PT2 uses builder.py's energy columns and > 1e-2 filter.
    Weights include FOV/height scaling; rounding introduces small errors.
    Large footprints use capped heights for attributes, weights and loads.
    Extreme typical loads are limited with one factor shared by all modes.
    Efficient and excessive loads are bounded by typical before summation.
    Load totals are in MWh. Interrupted runs resume from building.tmp.db.
    Remove this checkpoint if the inference database has changed.
    """

    # get the arguments
    city = args.city
    num_workers = args.num_workers
    preferences = list(args.preferences)
    # set the path
    fp_cit = os.path.join(config.get("path", "misc"), "cities.csv")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
    fp_imm = os.path.join(fp_pre, "imagery", "metadata.json")
    fp_est = os.path.join(fp_dir, "estimation")
    fp_exp = os.path.join(fp_est, "expertise")
    fp_inf = os.path.join(fp_est, "prediction", "inference", "inference.db")
    fp_dmp = os.path.join(fp_est, "aggregation", "building")
    fp_ano = os.path.join(fp_est, "aggregation", "anomaly")
    fp_tmp = os.path.join(fp_dmp, "building.tmp.db")
    for f in [fp_dmp, fp_ano]:
        os.makedirs(f, exist_ok = True)

    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    num_cpus = os.cpu_count() or 1
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(num_cpus / 2)), 0)
    else:
        max_workers = min(max(num_cpus - 1, 1), num_workers)

    # get all the buildings
    df_bld = pd.read_csv(
        fp_bld, usecols = ["uid", "area"], dtype = {"uid": str},
        keep_default_na = False
    )
    if (df_bld["uid"] == "").any() or df_bld["uid"].duplicated().any():
        raise ValueError("Building UIDs must be non-empty and unique.")
    input_files = [fp_bld, fp_imm, fp_cit, fp_inf]

    # validate the inference settings
    inference = load_inference_settings(fp_inf, city)
    load_scale = inference["load_scale"]

    # load the expert references and normalization properties
    fp_ref = os.path.join(os.path.dirname(fp_inf), inference["reference_dir"])
    fp = os.path.join(fp_ref, "reference.json")
    input_files.append(fp)
    with open(fp, "r") as f:
        reference = json.load(f)
    reference = {item["ind"]: item for item in reference.values()}
    # load each shared curve once; buildings store only mixture weights
    for group, cluster in reference.items():
        fp = os.path.join(fp_ref, f"expert_{group}.npz")
        input_files.append(fp)
        cluster["load"] = {}
        with np.load(fp, allow_pickle = True) as data:
            for mode in dict.fromkeys(preferences + ["typical"]):
                vector = data[mode].item()
                curves = [np.asarray(vector[k], dtype = np.float32)
                          for k in ["grid", "fuel"]]
                if any(value.shape != (10, 8760) or
                       not np.all(np.isfinite(value)) for value in curves):
                    raise ValueError(f"Invalid expert curves: {fp}, {mode}.")
                cluster["load"][mode] = np.hstack(curves)
    with open(fp_imm, "r") as f:
        meta = json.load(f)
    uid_information = {}
    for stage in ["train", "valid"]:
        fp = os.path.join(fp_exp, "dataset", stage + ".json")
        input_files.append(fp)
        with open(fp, "r") as f:
            uid_information.update(json.load(f))
    expert_scale = {"PT2": 60 * 60 * 18}
    for cluster in reference.values():
        for uid in cluster["uid"]:
            if uid not in expert_scale:
                area = np.prod(
                    meta[uid]["fov_shape"].split("x"), dtype = float
                )
                expert_scale[uid] = (
                    area * float(uid_information[uid]["height"])
                )

    # use height-corrected city-wide loads to fix the anomaly baseline
    anomaly_factors, anomalies = detect_load_anomalies(fp_inf, df_bld,
                                                       reference)
    footprint_areas = df_bld.set_index("uid")["area"].astype(float).to_dict()

    # determine the hours for each season
    df_cit = pd.read_csv(fp_cit, index_col = 0, dtype = str)
    latitude = float(df_cit[df_cit["city_ascii"] == city]["lat"].values[0])
    date_series = pd.date_range(start = "2025-01-01 00:00:00",
                                periods = 8760, freq = "h")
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
    hours_by_season = {
        season: np.flatnonzero(date_series.month.isin(months))
        for season, months in month_of_season.items()
    }

    # initialize the columns and checkpoint settings
    uid_collection = df_bld["uid"].tolist()
    col_names = {
        "attribute": ["cy", "ut", "ht"],
        "expert": [f"expert_{i}" for i in range(10)]
    }
    for energy in ["GRID", "FUEL"]:
        col_names[f"load_annual_{energy}"] = [
            f"{mode} (MWh)" for mode in preferences
        ]
        col_names[f"load_seasonal_{energy}"] = [
            f"{season}_{mode} (MWh)" for season in hours_by_season
            for mode in preferences
        ]
    settings = {
        "version": 3, "city": city, "preferences": preferences,
        "weight_decimals": weight_decimals,
        "month_of_season": month_of_season,
        "height_limit": dict(HEIGHT_LIMIT_SETTINGS),
        "outlier": dict(LOAD_ANOMALY_SETTINGS), "sources": {}
    }
    # compare file contents so copied inputs remain compatible
    for fp in input_files:
        with open(fp, "rb") as f:
            settings["sources"][os.path.basename(fp)] = (
                hashlib.file_digest(f, "sha256").hexdigest()
            )
    worker = partial(
        process_building, fp_inf, preferences = preferences,
        reference = reference, load_scale = load_scale,
        expert_scale = expert_scale, hours_by_season = hours_by_season,
        footprint_areas = footprint_areas,
        weight_decimals = weight_decimals, anomaly_factors = anomaly_factors
    )

    # save completed buildings in a single checkpoint
    connection = sqlite3.connect(fp_tmp)
    try:
        init_timetable_checkpoint(connection, fp_tmp, settings)
        sync_timetable_checkpoint(connection, uid_collection, worker,
                                  max_workers)

        # export completed results without loading the full city into memory
        save_building_parameters(connection, fp_dmp, col_names)
        save_load_anomalies(anomalies, fp_ano)
    finally:
        try:
            connection.commit()
        finally:
            connection.close()
    os.remove(fp_tmp)


# ----------------------------------------------------------------------- #
# load and validate the inference settings
def load_inference_settings(fp_inf, city):
    with closing(sqlite3.connect(
        Path(fp_inf).resolve().as_uri() + "?mode=ro", uri = True
    )) as connection:
        metadata = dict(connection.execute("SELECT key, value FROM metadata"))
    inference = json.loads(metadata["settings"])
    if inference.get("version") != 2:
        raise ValueError(
            "Unsupported inference version. Regenerate inference "
            "with overwrite set to True."
        )
    if inference["city"] != city:
        raise ValueError("Inference city does not match.")
    if not json.loads(metadata["complete"]):
        raise ValueError("Inference is incomplete; resume inference first.")
    load_scale = inference["load_scale"]
    if not np.isfinite(load_scale) or load_scale <= 0:
        raise ValueError("Load scale must be finite and positive.")
    min_height = inference["min_height"]
    if not np.isfinite(min_height) or min_height <= 0:
        raise ValueError("Inference minimum height must be finite and positive.")
    return inference


# ----------------------------------------------------------------------- #
# initialize and validate the checkpoint
def init_timetable_checkpoint(connection, fp_tmp, settings):
    connection.execute(
        "CREATE TABLE IF NOT EXISTS metadata "
        "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS building "
        "(uid TEXT PRIMARY KEY, ind INTEGER NOT NULL UNIQUE, "
        "result TEXT NOT NULL)"
    )
    stored = connection.execute(
        "SELECT value FROM metadata WHERE key = 'settings'"
    ).fetchone()
    if stored is None:
        connection.execute(
            "INSERT INTO metadata VALUES (?, ?)",
            ("settings", json.dumps(settings))
        )
        connection.commit()
    elif json.loads(stored[0]) != settings:
        raise ValueError(
            f"Checkpoint settings or inputs have changed. "
            f"Remove {fp_tmp} before running again."
        )


# ----------------------------------------------------------------------- #
# process the remaining buildings and update the checkpoint
def sync_timetable_checkpoint(connection, uid_collection, worker, max_workers):
    uid_completion = {
        row[0] for row in connection.execute("SELECT uid FROM building")
    }
    uid_processing = (
        (i, uid) for i, uid in enumerate(uid_collection)
        if uid not in uid_completion
    )
    num_complete = len(uid_completion)
    print("Start aggregating building parameters...")
    with tqdm(total = len(uid_collection),
              initial = len(uid_completion)) as progress:
        for ind, (uid, result) in process_buildings(
            worker, uid_processing, max_workers
        ):
            connection.execute(
                "INSERT INTO building VALUES (?, ?, ?)",
                (uid, ind, json.dumps(result))
            )
            num_complete += 1
            progress.update(1)
            if num_complete % 1000 == 0:
                connection.commit()
    connection.commit()


# ----------------------------------------------------------------------- #
# worker function for a single building
def process_building(fp_inf, uid, preferences, reference, load_scale,
                     expert_scale, hours_by_season, footprint_areas,
                     weight_decimals = 4, anomaly_factors = None):
    """Return attributes, expert weights and annual/seasonal MWh totals."""
    with closing(sqlite3.connect(
        Path(fp_inf).resolve().as_uri() + "?mode=ro", uri = True
    )) as connection:
        row = connection.execute(
            "SELECT ut, cy, ht, expert_group, wt, fov_scale "
            "FROM building WHERE uid = ?", (uid,)
        ).fetchone()
    if row is None:
        raise ValueError(f"Missing inference parameters for {uid}.")
    ut, cy, ht, group, weights, fov_scale = row
    wt = np.frombuffer(weights, dtype = "<f4")
    cluster = reference[group]
    if (len(wt) != 10 or len(cluster["uid"]) != 10 or
        not np.isfinite(ht) or not np.all(np.isfinite(wt)) or
        not np.isfinite(fov_scale) or fov_scale <= 0):
        raise ValueError(f"Invalid building parameters for {uid}.")

    # scale mixture weights to actual loads; load_scale cancels
    ht = limit_building_height(ht, footprint_areas[uid])
    factor = anomaly_factors.get(uid, 1.0) if anomaly_factors else 1.0
    area = fov_scale / load_scale
    experts = []
    for i, expert_uid in enumerate(cluster["uid"]):
        weight = float(wt[i]) * area * ht / expert_scale[expert_uid] * factor
        expert_id = f"expert_{cluster['ind']}_{i}"
        experts.append(f"({expert_id!r}, {weight:.{weight_decimals}f})")

    # split GRID/FUEL and sum the hourly loads in MWh
    ld = np.array([wt @ cluster["load"][mode] for mode in preferences],
                  dtype = float).T * ht * fov_scale / 1e3
    if ld.shape != (17520, len(preferences)) or not np.all(np.isfinite(ld)):
        raise ValueError(f"Invalid load data for {uid}: {ld.shape}.")
    ld *= factor
    order_load_modes(ld, preferences)
    result = {"attribute": [cy, ut, round(ht, 1)], "expert": experts}
    for energy, loads in [("GRID", ld[:8760, :]), ("FUEL", ld[8760:, :])]:
        result[f"load_annual_{energy}"] = np.sum(loads, axis = 0).tolist()
        result[f"load_seasonal_{energy}"] = np.concatenate([
            np.sum(loads[hours, :], axis = 0)
            for hours in hours_by_season.values()
        ]).tolist()
    return uid, result


# ----------------------------------------------------------------------- #
# process a bounded number of buildings at a time
def process_buildings(worker, uid_processing, max_workers):
    if max_workers == 1:
        for ind, uid in uid_processing:
            try:
                result = worker(uid)
            except Exception as error:
                raise RuntimeError(f"Failed to process building {uid}.") \
                    from error
            yield ind, result
        return

    with ThreadPoolExecutor(max_workers = max_workers) as e:
        yield from process_parallel_buildings(
            e, worker, uid_processing, max_workers
        )


# ----------------------------------------------------------------------- #
# submit bounded tasks and collect completed buildings
def process_parallel_buildings(e, worker, uid_processing, max_workers):
    futures = {}
    failure = None
    try:
        while True:
            if failure is None:
                for ind, uid in islice(uid_processing,
                                       2 * max_workers - len(futures)):
                    futures[e.submit(worker, uid)] = (ind, uid)
            if not futures:
                break
            done, _ = wait(futures, return_when = FIRST_COMPLETED)
            for future in done:
                ind, uid = futures.pop(future)
                if future.cancelled():
                    continue
                try:
                    result = future.result()
                except Exception as error:
                    if failure is None:
                        failure = (uid, error)
                else:
                    yield ind, result
            if failure is not None:
                for future in futures:
                    future.cancel()
        if failure is not None:
            uid, error = failure
            raise RuntimeError(f"Failed to process building {uid}.") \
                from error
    finally:
        for future in futures:
            future.cancel()


# ----------------------------------------------------------------------- #
# export the checkpoint to six CSV files in the original building order
def save_building_parameters(connection, fp_dmp, col_names):
    with ExitStack() as stack:
        files = {}
        for name, columns in col_names.items():
            fp = os.path.join(fp_dmp, name + ".csv.tmp")
            files[name] = stack.enter_context(
                open(fp, "w", encoding = "utf-8", newline = "")
            )
            df = pd.DataFrame(columns = columns)
            df.index.name = "uid"
            df.to_csv(files[name], index = True)
        write_building_parameters(connection, files, col_names)
    for name in col_names:
        os.replace(os.path.join(fp_dmp, name + ".csv.tmp"),
                   os.path.join(fp_dmp, name + ".csv"))


# ----------------------------------------------------------------------- #
# write completed results to open CSV files in chunks
def write_building_parameters(connection, files, col_names):
    cursor = connection.execute(
        "SELECT uid, result FROM building ORDER BY ind"
    )
    while True:
        rows = cursor.fetchmany(1000)
        if not rows:
            break
        index = [row[0] for row in rows]
        data = [json.loads(row[1]) for row in rows]
        for name, columns in col_names.items():
            df = pd.DataFrame(
                [result[name] for result in data],
                index = index, columns = columns
            )
            if name.startswith("load_"):
                df = df.round(4)
            df.index.name = "uid"
            df.to_csv(files[name], header = False, index = True)
