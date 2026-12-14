# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script exports the satellite imagery for buildings.
"""

import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import configparser
import argparse
import subprocess
import tempfile
import zipfile
import json
import pandas as pd
import numpy as np
import cv2 as cv

from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures import as_completed
from joblib import Parallel, delayed


# ----------------------------------------------------------------------- #
# main function
def export_satellite(config, args):

    # get the argument
    city = args.city
    num_workers = args.num_workers
    batch_size = args.batch_size
    map_services = args.map_services
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_bld = os.path.join(fp_pre, "parameter", "building.csv")
    fp_jsn = os.path.join(fp_pre, "imagery", "metadata.json")
    
    # load the property file
    with open(fp_jsn, "r", encoding = "utf-8") as f:
        metadata = json.load(f)
    
    # load the building parameter
    df_bld = pd.read_csv(fp_bld, index_col = 0, dtype = str)
    uid_collection = df_bld["uid"].tolist()

    # process each map service
    for map_service in map_services:
        print(f"Processing the {map_service} map service...")
        process_map_service(config, args, map_service, uid_collection, 
                            metadata)


# ----------------------------------------------------------------------- #
# process map service
def process_map_service(config, args, map_service, uid_collection, 
                        metadata, archive = False):

    # get the argument
    city = args.city
    num_workers = args.num_workers
    batch_size = args.batch_size
    # set the path
    fp_tmp = os.path.join(config.get("path", ".tmp"), "archive", "imagery",
                          city, "satellite")
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_pre = os.path.join(fp_dir, "preparation")
    fp_dmp = os.path.join(fp_pre, "imagery", "satellite", map_service)
    fp_zip = os.path.join(fp_tmp, f"{map_service}.zip")
    for f in [fp_tmp, fp_dmp]:
        if not os.path.exists(f):
            os.makedirs(f)
    if len(uid_collection) == len(os.listdir(fp_dmp)):
        print(f"All the {map_service} imagery has already been exported.")
        return
    if archive and os.path.exists(fp_zip):
        print(f"Archive {map_service} has already been exported.")
        return
    
    # determine the maximum number of workers
    assert num_workers >= 0, "Number of workers must be non-negative."
    if num_workers == 0:
        max_workers = 2 ** max(int(np.log2(os.cpu_count() / 2)), 0)
    if num_workers >= 1:
        max_workers = min(os.cpu_count() - 1, num_workers)

    # clean up the existing files that are not in the uid_collection
    expected_files = {f"{uid}.png" for uid in uid_collection}
    with os.scandir(fp_dmp) as entries:
        for entry in entries:
            if (
                entry.is_file()
                and entry.name.endswith(".png")
                and entry.name not in expected_files
            ):
                os.remove(entry.path)

    # identify the uids that have been completed
    uid_completion = []
    uid_processing = []
    if max_workers == 1:
        for uid in tqdm(uid_collection):
            if is_uid_finished(fp_dmp, uid):
                uid_completion.append(uid)
    else:
        with ThreadPoolExecutor(max_workers = max_workers) as tpe:
            f = {tpe.submit(is_uid_finished, fp_dmp, uid): uid 
                 for uid in uid_collection}
            for future in tqdm(as_completed(f), total = len(f)):
                uid = f[future]
                if future.result():
                    uid_completion.append(uid)
    # identify the uids that still need processing
    uid_processing = list(set(uid_collection) - set(uid_completion))

    # export the imagery
    if len(uid_processing) != 0:
        uid_batch = create_batch(uid_processing, batch_size, metadata)
        fp_trs = os.path.join(config.get("path", ".tmp"), "trash")
        os.makedirs(fp_trs, exist_ok = True)
        # keep metadata alive until all subprocesses have exited
        with tempfile.TemporaryDirectory(
            prefix = "satellite-metadata-", dir = fp_trs
        ) as fp_mtd:
            cmd_queue = create_cmd_queue(
                config, args, map_service, uid_batch, metadata, fp_mtd
            )
            if max_workers == 1:
                for cmd in tqdm(cmd_queue):
                    subprocess.run(cmd, check = True)
                return
            with ProcessPoolExecutor(max_workers = max_workers) as ppe:
                f = [ppe.submit(subprocess.run, cmd, check = True)
                        for cmd in cmd_queue]
                for future in tqdm(as_completed(f), total = len(cmd_queue)):
                    future.result()
    
    # archive the imagery
    if archive:
        print(f"Archiving the {map_service} imagery...")
        files = []
        for uid in uid_collection:
            fp = os.path.join(fp_dmp, f"{uid}.png")
            assert os.path.exists(fp), f"File not found: {fp}"
            files.append(fp)
        results = Parallel(n_jobs = max_workers)(
            delayed(read_file)(f) for f in files
        )
        with zipfile.ZipFile(fp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for fp, data in tqdm(results):
                zf.writestr(os.path.basename(fp), data)


# ----------------------------------------------------------------------- #
# check if finished
def is_uid_finished(fp_dmp, uid):
    fp = os.path.join(fp_dmp, f"{uid}.png")
    if os.path.exists(fp):
        img = cv.imread(fp, cv.IMREAD_UNCHANGED)
        if img is not None:
            if img.ndim == 3 and img.shape[2] == 4:
                return bool((img[:, :, 3] > 0).all())
            # retain the existing check for legacy PNGs without a mask
            if img.ndim == 2:
                img = img[:, :, np.newaxis]
            s_0 = img.sum(axis = (0, 2))
            s_1 = img.sum(axis = (1, 2))
            if (s_0 != 0).all() and (s_1 != 0).all():
                return True
    return False


# ----------------------------------------------------------------------- #
# create uid batch
def create_batch(uid_processing, batch_size, metadata):
    # group by intersection
    uid_group = {}
    for uid in uid_processing:
        intersected_zid = metadata[uid]["intersect"]
        if intersected_zid not in uid_group:
            uid_group[intersected_zid] = []
        uid_group[intersected_zid].append(uid)
    # construct the batch
    uid_batch = []
    for x in list(uid_group.values()):
        if len(x) > batch_size:
            for i in range(0, len(x), batch_size):
                uid_batch.append(x[i:i + batch_size])
        else:
            uid_batch.append(x)
    # return the batch
    return uid_batch


# ----------------------------------------------------------------------- #
# define the function to read file content
def read_file(file_path):
    with open(file_path, 'rb') as f:
        return file_path, f.read()


# ----------------------------------------------------------------------- #
# create command queue with batch metadata
def create_cmd_queue(config, args, map_service, uid_batch, metadata,
                     fp_mtd):
    cmd_queue = []
    for i, batch in enumerate(uid_batch):
        fp_jsn = os.path.abspath(os.path.join(fp_mtd, f"batch-{i}.json"))
        with open(fp_jsn, "w", encoding = "utf-8") as f:
            json.dump({uid: metadata[uid] for uid in batch}, f,
                      ensure_ascii = False, separators = (",", ":"))
        cmd_queue.append(define_cmd_param(
            config, args, map_service, batch, fp_jsn
        ))
    return cmd_queue


# ----------------------------------------------------------------------- #
# define command parameters
def define_cmd_param(config, args, map_service, batch, fp_jsn):

    fp_scr = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "process_batched_uid.py")
    cmd = [config.get("exec", "qgis"), fp_scr]
    cmd += ["--city", args.city]
    cmd += ["--img_shape", args.img_shape]
    cmd += ["--job_title", "satellite"]
    cmd += ["--map_service", map_service]
    cmd += ["--metadata_file", os.path.abspath(fp_jsn)]
    cmd += ["--batch"] + batch
    return cmd


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--num_workers", type = int, default = 0,
                        help = "number of workers (0 for auto-detect)")
    parser.add_argument("--img_shape", type = str, default = "256x256",
                        help = "image shape")
    parser.add_argument("--batch_size", type = int, default = 64,
                        help = "batch size")
    parser.add_argument("--map_services", type = str, nargs = "+", 
                        default = ["ESRI", "Google"],
                        help = "map service provider")
    
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# entry point
if __name__ == "__main__":

    # read the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the command line arguments
    args = parse_option(config)

    # disable the GUI for remote execution
    if "SSH_CONNECTION" in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    # main function
    export_satellite(config, args)
