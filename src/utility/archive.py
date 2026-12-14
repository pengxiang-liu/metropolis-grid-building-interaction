# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Archive files/folders for server-assigned cities or all local cities.
"""

import os
import configparser
import argparse
import subprocess
import platform
import pathlib
import shutil
import json

from tqdm import tqdm


# ----------------------------------------------------------------------- #
# main function
def main(config, args):

    # find the cities for the current environment
    cloud_ip = get_cloud_ip(config)
    local_ips = []
    if platform.system() == "Linux":
        try:
            local_ips = subprocess.check_output(
                ["hostname", "-I"], text = True
            ).split()
        except (OSError, subprocess.CalledProcessError):
            pass
    cities = [city for city, ip_address in cloud_ip.items()
              if ip_address.rsplit("@", 1)[-1] in local_ips] or list(cloud_ip)
    cities = [city for city in cities
              if args.city is None or args.city == city]
    if not cities:
        print("Skipping archive: no matching cities.")
        return

    # keep the paths inside each city directory
    paths = [pathlib.Path(path) for path in args.path]
    for path in paths:
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError("Invalid relative path: {}".format(path))

    # process each city
    for city in cities:
        if not args.dryrun:
            print("-" * 80)
            print("Processing: {}...".format(city))
        fp_loc = os.path.join(config.get("path", "data"), city)
        fp_arc = os.path.join(config.get("path", ".tmp"),
                              "archive", "cities", city)
        with tqdm(total = len(paths), desc = city, unit = "path",
                  position = 0, dynamic_ncols = True,
                  disable = args.dryrun) as progress:
            for path in paths:
                fp_src = os.path.abspath(os.path.join(fp_loc, path))
                fp_dst = os.path.abspath(os.path.join(fp_arc, path))
                archive(fp_src, fp_dst, dryrun = args.dryrun)
                progress.update(1)


# ----------------------------------------------------------------------- #
# get the cloud ip settings
def get_cloud_ip(config):

    fp_srv = os.path.join(config.get("path", "res"), "private", "server.json")
    with open(fp_srv, "r", encoding = "utf-8") as f:
        server = json.load(f)
    return {city: f"{server['whoami']}@{ip_address}"
            for ip_address, cities in server["hostname"].items()
            for city in cities}


# ----------------------------------------------------------------------- #
# archive the file or folder
def archive(fp_src, fp_dst, dryrun = True):

    exists = os.path.lexists(fp_src)
    if dryrun:
        print("{} -> {} (exists: {})".format(fp_src, fp_dst, exists))
        return
    if not exists:
        return

    os.makedirs(os.path.dirname(fp_dst), exist_ok = True)
    if os.path.lexists(fp_dst):
        if os.path.islink(fp_dst) or not os.path.isdir(fp_dst):
            os.remove(fp_dst)
        else:
            shutil.rmtree(fp_dst)
    shutil.move(fp_src, fp_dst)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # define the path for archiving
    path = [
        "decoration/tabular/estimate_flex_gain.csv",
    ]

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = None,
                        help = "city name (None for all selected cities)")
    parser.add_argument("--path", nargs = "+", default = path,
                        help = "relative files or folders to archive")
    parser.add_argument("--dryrun", default = True,
                        action = argparse.BooleanOptionalAction,
                        help = "preview the paths without moving (default: true)")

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
