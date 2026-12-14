# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script downloads the satellite imagery for the city.
"""

import os
import configparser
import argparse
import subprocess
import pandas as pd

from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # get the argument
    city = args.city
    spacing = args.spacing
    batch_size = args.batch_size  # batch size for processing
    num_workers = args.num_workers  # number of workers
    map_service = args.map_service  # map service provider
    # set the path
    fp_dir = os.path.join(config.get("path", "data"), city)
    fp_dmp = os.path.join(fp_dir, "collection", "imagery")
    fp_net = os.path.join(fp_dir, "collection", "boundary", "fishnet")
    fp_csv = os.path.join(fp_net, f"fishnet_{spacing}x{spacing}.csv")

    df_csv = pd.read_csv(fp_csv)
    zid_collection = df_csv["zone_id"].to_list()
    
    # download the satellite imagery
    for mps in map_service:
        fp_mps = os.path.join(fp_dmp, mps)
        os.makedirs(fp_mps, exist_ok = True)
        # remove the uids that have been processed
        zid_processing = []
        for zone_id in zid_collection:
            fp = os.path.join(fp_mps, f"{zone_id}.tif")
            if not os.path.exists(fp):
                zid_processing.append(zone_id)
        zid_processing.sort()
        if len(zid_processing) == 0:
            print(f"{mps} satellite data have already been collected.")
            continue
    
        # construct the batch
        zid_batch = [zid_processing[i:i + batch_size]
                     for i in range(0, len(zid_processing), batch_size)]
        cmd_group = [generate_cmd(config, args, mps, batch) 
                     for batch in zid_batch]
        # export the imagery
        if num_workers <= 1:
            for cmd in tqdm(cmd_group):
                subprocess.run(cmd, shell = False, check = True)
        else:
            with ProcessPoolExecutor(max_workers = num_workers) as e:
                f = [e.submit(subprocess.run, cmd, check = True)
                     for cmd in cmd_group]
                for future in tqdm(as_completed(f), total = len(f)):
                    future.result()


# ----------------------------------------------------------------------- #
# generate command
def generate_cmd(config, args, mps, batch):

    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "downloader.py")
    cmd = []
    cmd += [config.get("qgis", "interpreter"), script_path]
    cmd += ["--city", args.city]
    cmd += ["--spacing", str(args.spacing)]
    cmd += ["--ppm", str(args.ppm)]
    cmd += ["--mps", mps]
    cmd += ["--batch"] + batch
    return cmd


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = "Hong_Kong",
                        help = "city name")
    parser.add_argument("--spacing", type = int, default = 1000,
                        help = "H/V spacing of each cell in meters")
    parser.add_argument("--ppm", type = int, default = 3,
                        help = "pixel per meter")
    parser.add_argument("--batch_size", type = int, default = 32,
                        help = "batch size for processing")
    parser.add_argument("--num_workers", type = int, default = 8,
                        help = "number of workers for parallel processing")
    parser.add_argument("--map_service", type = str, nargs = "+", 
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

    # main function
    main(config, args)
