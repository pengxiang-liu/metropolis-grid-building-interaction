# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script aggregates hourly GRID/FUEL loads by use type and construction
year.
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
from contextlib import closing
from functools import partial
from itertools import islice
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

from .anomaly import (
    LOAD_ANOMALY_SETTINGS, HEIGHT_LIMIT_SETTINGS, limit_building_height,
    detect_load_anomalies, save_load_anomalies, order_load_modes
)


# ----------------------------------------------------------------------- #
# aggregate the timeline information
def aggregate_timeline_info(config, args):
    """Save hourly GRID/FUEL totals by use type and construction year in MWh.

    Interrupted runs resume from timeline.tmp.db. Completed UIDs and
    category totals are checkpointed together, without rounding loads.
    Loads are summed in completion order; small floating-point differences
    are possible between runs. Remove the checkpoint if inputs have changed.
    Extreme typical loads use the same correction as building aggregation.
    Large footprints use the same capped heights as building aggregation.
    Efficient and excessive loads are bounded by typical before summation.
    """

    # get the arguments
    city = args.city
    num_workers = args.num_workers
    preferences = list(args.preferences)
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_std = os.path.join(config.get("path", "misc"), "standardization")
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
    fp_est = os.path.join(fp_dir, "estimation")
    fp_inf = os.path.join(fp_est, "prediction", "inference", "inference.db")
    fp_dmp = os.path.join(fp_est, "aggregation", "timeline")
    fp_ano = os.path.join(fp_est, "aggregation", "anomaly")
    fp_tmp = os.path.join(fp_dmp, "timeline.tmp.db")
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
    input_files = [fp_bld, fp_inf]

    # get the categories and initialize all combinations, including empty ones
    category = {}
    for x in ["use_type", "construction_year"]:
        fp = os.path.join(fp_std, f"{x}.csv")
        input_files.append(fp)
        df = pd.read_csv(fp, dtype = str)
        category[x] = sorted(set(df[city].values) - {"unknown"})
    demand = {
        (ut, cy): np.zeros((8760, 2 * len(preferences)))
        for ut in category["use_type"]
        for cy in category["construction_year"]
    }

    # validate the inference settings
    inference = load_inference_settings(fp_inf, city)

    # load each shared expert curve once, using the saved group IDs
    fp_ref = os.path.join(os.path.dirname(fp_inf), inference["reference_dir"])
    reference = load_expert_reference(
        fp_ref, list(dict.fromkeys(preferences + ["typical"]))
    )
    input_files.append(os.path.join(fp_ref, "reference.json"))
    input_files += [os.path.join(fp_ref, f"expert_{group}.npz")
                    for group in reference]
    anomaly_factors, anomalies = detect_load_anomalies(fp_inf, df_bld,
                                                       reference)
    footprint_areas = df_bld.set_index("uid")["area"].astype(float).to_dict()

    # initialize the checkpoint settings
    uid_collection = df_bld["uid"].tolist()
    settings = {
        "version": 2, "city": city, "preferences": preferences,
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
        calculate_building_load, fp_inf, preferences = preferences,
        reference = reference, category = set(demand),
        footprint_areas = footprint_areas,
        anomaly_factors = anomaly_factors
    )

    # save completed UIDs and category totals in a single checkpoint
    connection = sqlite3.connect(fp_tmp)
    try:
        init_timetable_checkpoint(connection, fp_tmp, settings)
        sync_timetable_checkpoint(connection, uid_collection, demand,
                                  worker, max_workers)

        # export the demand data only after all buildings have completed
        save_timetable_demand(demand, fp_dmp, preferences)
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
# load the expert references and shared hourly curves
def load_expert_reference(fp_ref, preferences):
    with open(os.path.join(fp_ref, "reference.json"), "r") as f:
        reference = json.load(f)
    reference = {item["ind"]: item for item in reference.values()}
    for group, cluster in reference.items():
        fp = os.path.join(fp_ref, f"expert_{group}.npz")
        cluster["load"] = {}
        with np.load(fp, allow_pickle = True) as data:
            for mode in preferences:
                vector = data[mode].item()
                curves = [np.asarray(vector[k], dtype = np.float32)
                          for k in ["grid", "fuel"]]
                if any(value.shape != (10, 8760) or
                       not np.all(np.isfinite(value)) for value in curves):
                    raise ValueError(f"Invalid expert curves: {fp}, {mode}.")
                cluster["load"][mode] = np.hstack(curves)
    return reference


# ----------------------------------------------------------------------- #
# initialize and validate the checkpoint
def init_timetable_checkpoint(connection, fp_tmp, settings):
    connection.execute(
        "CREATE TABLE IF NOT EXISTS metadata "
        "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS building "
        "(uid TEXT PRIMARY KEY, ind INTEGER NOT NULL UNIQUE)"
    )
    connection.execute(
        "CREATE TABLE IF NOT EXISTS demand "
        "(ut TEXT NOT NULL, cy TEXT NOT NULL, load BLOB NOT NULL, "
        "PRIMARY KEY (ut, cy))"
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
def sync_timetable_checkpoint(connection, uid_collection, demand,
                             worker, max_workers):
    for ut, cy, loads in connection.execute("SELECT ut, cy, load FROM demand"):
        demand[ut, cy] = np.frombuffer(loads, dtype = "<f8").reshape(
            demand[ut, cy].shape
        ).copy()
    uid_completion = {
        row[0] for row in connection.execute("SELECT uid FROM building")
    }
    uid_processing = (
        (i, uid) for i, uid in enumerate(uid_collection)
        if uid not in uid_completion
    )
    num_complete = len(uid_completion)
    pending = {}
    print("Start aggregating timeline information...")
    try:
        with tqdm(total = len(uid_collection),
                  initial = num_complete) as progress:
            for ind, uid, (key, ld) in iter_building_loads(
                worker, uid_processing, max_workers
            ):
                values, rows = pending.get(key, (demand[key], []))
                values = values + np.hstack([ld[:8760, :], ld[8760:, :]])
                # replace the total and its UID list together on interruption
                pending[key] = (values, rows + [(uid, ind)])
                num_complete += 1
                progress.update(1)
                if num_complete % 1000 == 0:
                    save_timetable_checkpoint(connection, demand, pending)
    finally:
        save_timetable_checkpoint(connection, demand, pending)


# ----------------------------------------------------------------------- #
# commit category totals and completed UIDs in the same transaction
def save_timetable_checkpoint(connection, demand, pending):
    with connection:
        for (ut, cy), (values, rows) in pending.items():
            connection.execute(
                "INSERT OR REPLACE INTO demand VALUES (?, ?, ?)",
                (ut, cy, values.astype("<f8", copy = False).tobytes())
            )
            connection.executemany(
                "INSERT OR IGNORE INTO building VALUES (?, ?)", rows
            )
    for key, (values, _) in pending.items():
        demand[key] = values
    pending.clear()


# ----------------------------------------------------------------------- #
# worker function for a single building
def calculate_building_load(fp_inf, uid, preferences, reference, category,
                            footprint_areas, anomaly_factors = None):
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
    if (group not in reference or len(weights) != 40 or
        not np.isfinite(ht) or not np.isfinite(fov_scale) or
        fov_scale <= 0):
        raise ValueError(f"Invalid building parameters for {uid}.")
    wt = np.frombuffer(weights, dtype = "<f4")
    cluster = reference[group]
    if len(cluster["uid"]) != 10 or not np.all(np.isfinite(wt)):
        raise ValueError(f"Invalid building parameters for {uid}.")
    key = (ut, cy)
    if key not in category:
        raise ValueError(f"Invalid building categories for {uid}: {key}.")
    ht = limit_building_height(ht, footprint_areas[uid])
    ld = np.array([wt @ cluster["load"][mode] for mode in preferences],
                  dtype = float).T * ht * fov_scale / 1e3
    if ld.shape != (17520, len(preferences)) or not np.all(np.isfinite(ld)):
        raise ValueError(f"Invalid load data for {uid}: {ld.shape}.")
    if anomaly_factors:
        ld *= anomaly_factors.get(uid, 1.0)
    order_load_modes(ld, preferences)
    return key, ld


# ----------------------------------------------------------------------- #
# process a bounded number of buildings at a time
def iter_building_loads(worker, uid_processing, max_workers):
    if max_workers == 1:
        for ind, uid in uid_processing:
            yield ind, uid, worker(uid)
        return

    with ThreadPoolExecutor(max_workers = max_workers) as e:
        yield from collect_parallel_loads(
            e, worker, uid_processing, max_workers
        )


# ----------------------------------------------------------------------- #
# submit bounded tasks and collect completed buildings
def collect_parallel_loads(e, worker, uid_processing, max_workers):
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
                        failure = error
                else:
                    yield ind, uid, result
            if failure is not None:
                for future in futures:
                    future.cancel()
        if failure is not None:
            raise failure
    finally:
        for future in futures:
            future.cancel()


# ----------------------------------------------------------------------- #
# save the demand data, with GRID columns followed by FUEL columns
def save_timetable_demand(demand, fp_dmp, preferences):
    col_names = [f"{energy}_{mode} (MWh)" for energy in ["GRID", "FUEL"]
                 for mode in preferences]
    new_index = pd.date_range(start = "2025-01-01", periods = 8760, freq = "h")
    for (ut, cy), values in demand.items():
        fp = os.path.join(fp_dmp, f"{ut}_{cy.lower()}.csv.tmp")
        df = pd.DataFrame(values, index = new_index, columns = col_names)
        df = df.round(4)  # round only after summing all buildings
        df.to_csv(fp, index = True)
    for ut, cy in demand:
        fp = os.path.join(fp_dmp, f"{ut}_{cy.lower()}.csv")
        os.replace(fp + ".tmp", fp)
