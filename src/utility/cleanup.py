# ----------------------------------------------------------------------- #
# MIT license
# Copyright (c) 2026,
# Data Analytics and Computational Intelligence (DACI) Laboratory,
# Department of Data Science, College of Computing,
# City University of Hong Kong,
# Dr. Pengxiang Liu, All Rights Reserved.
# ----------------------------------------------------------------------- #

"""
Clean up files/folders for server-assigned cities or all local cities.
"""

import os
import configparser
import argparse
import subprocess
import platform
import pathlib
import contextlib
import itertools
import stat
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
        print("Skipping cleanup: no matching cities.")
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
        with tqdm(total = len(paths), desc = city, unit = "path",
                  position = 0, dynamic_ncols = True,
                  disable = args.dryrun) as progress:
            for path in paths:
                fp = os.path.abspath(os.path.join(fp_loc, path))
                cleanup(fp, dryrun = args.dryrun)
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
# remove the file or folder
def cleanup(fp, dryrun = True):

    exists = os.path.lexists(fp)
    if dryrun:
        print("{} (exists: {})".format(fp, exists))
        return
    if not exists:
        return
    if os.path.islink(fp) or not os.path.isdir(fp):
        os.remove(fp)
        return
    if os.path.isjunction(fp):
        os.rmdir(fp)
        return

    with tqdm(desc = "Scanning: {}".format(fp), unit = "entry",
              position = 1, leave = False, dynamic_ncols = True,
              mininterval = 0.1, miniters = 1) as progress:
        total = 1  # include the root directory
        progress.update(1)
        with contextlib.closing(_walk_tree(fp, topdown = True)) as tree:
            for _, directories, files, _ in tree:
                count = len(directories) + len(files)
                total += count
                progress.update(count)

        progress.set_description("Deleting: {}".format(fp), refresh = False)
        progress.reset(total = total)
        with contextlib.closing(_walk_tree(fp, topdown = False)) as tree:
            for root, directories, files, dir_fd in tree:
                for name in itertools.chain(files, directories):
                    target = os.path.join(root, name) if dir_fd is None else name
                    _remove_entry(target, dir_fd = dir_fd)
                    progress.update(1)
        _remove_entry(fp)
        progress.update(1)


# ----------------------------------------------------------------------- #
# traverse without following directory links; use directory fds when possible
def _walk_tree(fp, topdown):

    if hasattr(os, "fwalk"):
        yield from os.fwalk(fp, topdown = topdown, onerror = _walk_error,
                           follow_symlinks = False)
    else:
        for root, directories, files in pathlib.Path(fp).walk(
                top_down = topdown, on_error = _walk_error,
                follow_symlinks = False):
            yield root, directories, files, None


# ----------------------------------------------------------------------- #
# propagate traversal errors
def _walk_error(error):

    raise error


# ----------------------------------------------------------------------- #
# remove one entry without following links
def _remove_entry(fp, dir_fd = None):

    mode = os.stat(fp, dir_fd = dir_fd, follow_symlinks = False).st_mode
    remove = os.rmdir if stat.S_ISDIR(mode) else os.unlink
    remove(fp, dir_fd = dir_fd)


# ----------------------------------------------------------------------- #
# parse the option
def parse_option(config):

    # define the path for cleanup
    path = [
        "preparation/architecture",
    ]

    # create the essential parser
    parser = argparse.ArgumentParser(description = "Argument Parser")
    parser.add_argument("--city", type = str, default = None,
                        help = "city name (None for all selected cities)")
    parser.add_argument("--path", nargs = "+", default = path,
                        help = "relative files or folders to remove")
    parser.add_argument("--dryrun", default = True,
                        action = argparse.BooleanOptionalAction,
                        help = "preview the paths without deleting (default: true)")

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
