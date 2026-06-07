# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026, 
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
This script retrieves the data from remote servers.
"""

import os
import configparser
import argparse
import copy
import pathlib
import pandas as pd

from datetime import datetime


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # remote ip settings
    remote_ip = {
        "Beijing": "pengxliu@144.214.209.218",
        "Chicago": "pengxliu@144.214.209.218",
        "Hong_Kong": "pengxliu@144.214.209.218",
        "London": "pengxliu@144.214.209.218",
        "Los_Angeles": "pengxliu@144.214.209.218",
        "Melbourne": "pengxliu@144.214.209.218",
        "New_York": "pengxliu@144.214.209.220",
        "Paris": "pengxliu@144.214.209.220",
        "Shanghai": "pengxliu@144.214.209.220",
        "Singapore": "pengxliu@144.214.209.220",
        "Tokyo": "pengxliu@144.214.209.220",
        "Toronto": "pengxliu@144.214.209.220"
    }

    # process each city
    for city in remote_ip.keys():
        if args.city is not None:
            if city != args.city:
                continue
        print("-" * 80)
        print("Processing: {}...".format(city))
        # change city and ip_address in args
        args_tmp = copy.deepcopy(args)
        args_tmp.city = city
        args_tmp.ip_address = remote_ip[city]
        # synchronize the data
        sync_data(config, args_tmp)


# ----------------------------------------------------------------------- #
# sync the data
def sync_data(config, args):

    # get the augments
    city = args.city
    ip_address = args.ip_address
    # set the path
    fp_loc = os.path.join(config.get("path", "data"), city)
    fp_rmt = f"/home/pengxliu/github/metropolis-dev/data/{city}"
    # folders to be synced
    folder_list = [
        "estimation/prediction/checkpoints",
        "estimation/calibration/parameter",
        "estimation/distillation",
        "optimization",
        "decoration/geodata",
        "decoration/tabular",
    ]

    # sync each folder
    for folder in folder_list:
        print("Syncing folder: {}...".format(folder))
        fp_loc_full = os.path.abspath(os.path.join(fp_loc, folder, ".."))
        fp_rmt_full = os.path.join(fp_rmt, folder)
        if not os.path.exists(fp_loc_full):
            os.makedirs(fp_loc_full)
        cmd = "scp -r {}:{} {}".format(
            ip_address, fp_rmt_full, fp_loc_full
        )
        os.system(cmd)


# ----------------------------------------------------------------------- #
# get the local folder modification time
def get_loc_mtime(folder_path):
    # get the modification time of the local folder
    mtime = str(int(os.path.getmtime(folder_path)))
    mtime = datetime.fromtimestamp(int(mtime))
    return mtime


# ----------------------------------------------------------------------- #
# get the remote folder modification time
def get_rmt_mtime(ip_address, folder_path):
    # command to get the modification time of the remote folder
    folder_path = pathlib.Path(folder_path).as_posix()
    cmd = 'ssh {} "stat -c %y {}"'.format(ip_address, folder_path)
    # execute the command and get the output
    mtime = os.popen(cmd).read().strip()
    mtime = mtime.split('.')[0]
    mtime = datetime.strptime(mtime, "%Y-%m-%d %H:%M:%S")
    return mtime


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = None,
                        help = "city name")
    parser.add_argument("--ip_address", type = str, default = None,
                        help = "remote ip address")
    
    # parse the arguments and return
    args = parser.parse_args()
    return args


# ----------------------------------------------------------------------- #
# 
if __name__ == "__main__":

    # read the configuration file
    config = configparser.ConfigParser()
    config.read("config.ini")
    # parse the command line arguments
    args = parse_option(config)

    # main function
    main(config, args)